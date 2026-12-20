"""Corpus-only two-sided masked-frame ranking refinement of Wide Ising fields."""
from __future__ import annotations
import gzip,hashlib,json,time
from pathlib import Path
import numpy as np
from scipy import sparse
from word_energy.w2e import e1_direct as D,e1_scale as S,ising_ensemble as E

K=128
MARGIN=.005
TAU=.005
RADIUS=.12
STEPS=(1,2,4,8,12)
ARMS=('exact','quad')
BATCH=256


def inputs(root,diverse,wide):
    ids,h=S.load_wide(wide);old,_,_,eligible,_,_=S.load_inputs(root)
    meta=json.loads((diverse/'diverse.json').read_text());file=diverse/'diverse.npz'
    if E.sha(file)!=meta['sha256']:raise RuntimeError('Diverse candidate hash mismatch')
    with np.load(file,allow_pickle=False) as f:q,c,p0=f['queries'],f['candidates'],f['p0']
    if not np.array_equal(q,np.flatnonzero(eligible)) or c.shape!=(len(q),K):raise RuntimeError('Wrong candidate set')
    return ids,h,old,eligible,q,c,p0,meta['sha256']


def normalized(p):
    norm=np.sqrt(np.asarray(p.multiply(p).sum(axis=1)).ravel())
    result=(sparse.diags(np.divide(1,norm,out=np.zeros_like(norm),where=norm>0))@p).tocsr()
    result.sort_indices();return result


def frame_profile(codes,n):
    unique,count=np.unique(codes,return_counts=True)
    word=unique//(n*n);frame=unique%(n*n)
    _,inv,df=np.unique(frame,return_inverse=True,return_counts=True)
    support=df[inv];keep=(support>=2)&(support<=256)
    _,col=np.unique(inv[keep],return_inverse=True)
    weight=(np.log1p(count[keep])*np.log(257./support[keep])).astype(np.float32)
    p=sparse.csr_matrix((weight,(word[keep],col)),shape=(n,int(col.max())+1 if len(col) else 0))
    return normalized(p),{'unique_triples':len(unique),'features':p.shape[1],'nnz':p.nnz}


def coord_matrix(codes,n):
    key,count=np.unique(codes,return_counts=True)
    return sparse.csr_matrix((count.astype(np.int32),(key//n,key%n)),shape=(n,n))


def scan(corpus,vocab,ids,out):
    index={vocab[int(i)]:j for j,i in enumerate(ids)};n=len(ids);total=80315054
    markers=np.array([index[w] for w in ('and','but','versus','vs','than') if w in index],np.int32)
    arrays={k:np.empty(total,dtype=np.int64) for k in ('fit','val','fit_coord','val_coord')};size={k:0 for k in arrays}
    digest=hashlib.sha256();tokens={'fit':0,'val':0}
    with gzip.open(corpus,'rb') as stream:
        for line in stream:
            digest.update(line);fold='val' if int.from_bytes(hashlib.sha256(line).digest()[:8],'big')%5==0 else 'fit'
            x=np.asarray([index.get(w,-1) for w in line.decode('ascii').split()],dtype=np.int32);tokens[fold]+=len(x)
            if len(x)<3:continue
            left,w,right=x[:-2],x[1:-1],x[2:];valid=(left>=0)&(w>=0)&(right>=0)
            key=(w[valid].astype(np.int64)*n+left[valid])*n+right[valid]
            arrays[fold][size[fold]:size[fold]+len(key)]=key;size[fold]+=len(key)
            if len(markers):
                valid=(left>=0)&(right>=0)&np.isin(w,markers);a=left[valid];b=right[valid]
                key=np.minimum(a,b).astype(np.int64)*n+np.maximum(a,b);k=fold+'_coord'
                arrays[k][size[k]:size[k]+len(key)]=key;size[k]+=len(key)
    if digest.hexdigest()!=E.CORPUS_SHA or sum(tokens.values())!=total:raise RuntimeError('Corpus mismatch')
    out.mkdir(parents=True,exist_ok=True)
    stats={}
    for fold in ('fit','val'):
        p,stat=frame_profile(arrays[fold][:size[fold]],n);c=coord_matrix(arrays[fold+'_coord'][:size[fold+'_coord']],n)
        sparse.save_npz(out/f'{fold}_frames.npz',p);sparse.save_npz(out/f'{fold}_coord.npz',c)
        stats[fold]={**stat,'tokens':tokens[fold],'valid_frame_events':size[fold],'coord_events':size[fold+'_coord']}
        print('FRAME_COUNTS',fold,stats[fold],flush=True)
    return stats


def labels(frame,coord,directed,queries,candidates):
    # Span agreement plus both directional contexts; observed coordination only downweights.
    ft=frame.T.tocsr();binary=frame.copy();binary.data.fill(1.);bt=binary.T.tocsr()
    right=normalized(D.ppmi(directed))
    # Left is independently normalized from the unnormalized transposed directional PPMI matrix.
    left=normalized(D.ppmi(directed).T.tocsr())
    selected=np.full(len(queries),-1,np.int32);strength=np.zeros(len(queries),np.float32)
    max_shared=np.zeros(len(queries),np.int32)
    for lo in range(0,len(queries),64):
        hi=min(lo+64,len(queries));q=queries[lo:hi];cs=candidates[lo:hi];local=np.arange(len(q))[:,None]
        fc=(frame[q]@ft)[local,cs].toarray().astype(np.float32);shared=(binary[q]@bt)[local,cs].toarray().astype(np.float32)
        valid=shared>=2;f=fc*shared/(shared+3);scores=np.zeros_like(f)
        ar,col=np.where(valid)
        if len(ar):
            a=q[ar];b=cs[ar,col]
            lr=np.asarray(left[a].multiply(left[b]).sum(axis=1)).ravel();rr=np.asarray(right[a].multiply(right[b]).sum(axis=1)).ravel()
            cc=np.asarray(coord[np.minimum(a,b),np.maximum(a,b)]).ravel()
            scores[ar,col]=np.sqrt(np.maximum(f[ar,col]*np.sqrt(np.maximum(lr*rr,0)),0))/(1+.5*np.log1p(cc))
        order=np.argsort(-scores,axis=1,kind='stable');best=order[:,0];second=order[:,1]
        first=scores[np.arange(len(q)),best];runner=scores[np.arange(len(q)),second]
        use=(first>0)&(first>=1.1*runner)
        selected[lo:hi]=np.where(use,best,-1);strength[lo:hi]=first;max_shared[lo:hi]=shared[np.arange(len(q)),best].astype(np.int32)
    return selected,strength,max_shared


def prepare(corpus,vocab,root,diverse,wide,out,commit=lambda:None):
    ids,_,_,_,q,c,_,candidate_sha=inputs(root,diverse,wide);start=time.monotonic()
    meta=json.loads((root/'counts.json').read_text())
    for name in ('fit1','val1'):
        if E.sha(root/f'{name}.npz')!=meta['hashes'][name]:raise RuntimeError('Directional count mismatch')
    stats=scan(corpus,vocab,ids,out);all_labels={};reports={}
    for fold in ('fit','val'):
        p=sparse.load_npz(out/f'{fold}_frames.npz');coord=sparse.load_npz(out/f'{fold}_coord.npz');mat=sparse.load_npz(root/f'{fold}1.npz')
        pos,strength,shared=labels(p,coord,mat,q,c);all_labels[fold]=pos
        file=out/f'{fold}_labels.npz';np.savez(file,queries=q,positive=pos,strength=strength,shared=shared)
        keep=pos>=0;reports[fold]={'eligible':int(keep.sum()),'legacy':int(((pos>=0)&(pos<64)).sum()),'novel':int((pos>=64).sum()),
            'mean_shared':float(shared[keep].mean()) if keep.any() else 0.,'mean_strength':float(strength[keep].mean()) if keep.any() else 0.,'sha256':E.sha(file)}
        print('LABELS',fold,reports[fold],flush=True)
    both=(all_labels['fit']>=0)&(all_labels['val']>=0)
    result={'candidate_sha256':candidate_sha,'corpus_sha256':E.CORPUS_SHA,'stats':stats,'labels':reports,'overlap_queries':int(both.sum()),
            'positive_agreement':float(np.mean(all_labels['fit'][both]==all_labels['val'][both])) if both.any() else None,'seconds':time.monotonic()-start}
    (out/'manifest.json').write_text(json.dumps(result,indent=2));commit();return result


def packed(q,c,pos):
    for lo in range(0,len(q),BATCH):
        hi=min(lo+BATCH,len(q));size=hi-lo;pad=BATCH-size
        yield np.pad(q[lo:hi],(0,pad)),np.pad(c[lo:hi],((0,pad),(0,0))),np.pad(pos[lo:hi],(0,pad)),(np.arange(BATCH)<size).astype(np.float32)


def make_ops(score):
    import jax
    import jax.numpy as jnp
    def logits(h,q,c,pos):
        a=h[q,None,:];b=h[c];s=score(a,b);z=(s+MARGIN*(jnp.arange(K)[None,:]!=pos[:,None]))/TAU
        return a,b,z
    @jax.jit
    def loss(h,q,c,pos,mask):
        _,_,z=logits(h,q,c,pos);return ((jax.scipy.special.logsumexp(z,axis=1)-z[jnp.arange(len(q)),pos])*mask).sum()
    @jax.jit(donate_argnums=(0,))
    def acc(g,h,q,c,pos,mask):
        a,b,z=logits(h,q,c,pos);coef=(jax.nn.softmax(z,axis=-1)-jax.nn.one_hot(pos,K))*mask[:,None]/TAU
        if score is D.stable:
            mid=jnp.tanh((a+b)*.5);ga=.5*(mid-jnp.tanh(a))*coef[...,None];gb=.5*(mid-jnp.tanh(b))*coef[...,None]
        else:ga=(b-a)*coef[...,None]/4;gb=-ga
        return g.at[q].add(ga.sum(axis=1)).at[c].add(gb)
    @jax.jit
    def mrr(h,q,c,pos,mask):
        s=D.stable(h[q,None,:],h[c]);p=s[jnp.arange(len(q)),pos];p_id=c[jnp.arange(len(q)),pos]
        rank=1+jnp.sum((s>p[:,None])|((s==p[:,None])&(c<p_id[:,None])),axis=1)
        rr=jnp.where(rank<=10,1./rank,0.)*mask
        return jnp.sum(rr*(pos<64)),jnp.sum(rr*(pos>=64)),jnp.sum(rr)
    return loss,acc,mrr


def train(root,diverse,wide,labels_root,arm,out,commit=lambda:None):
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_default_matmul_precision','highest')
    ids,initial,old,eligible,queries,c,p0,candidate_sha=inputs(root,diverse,wide)
    manifest=json.loads((labels_root/'manifest.json').read_text())
    if manifest['candidate_sha256']!=candidate_sha:raise RuntimeError('Candidate identity mismatch')
    tags={}
    for fold in ('fit','val'):
        file=labels_root/f'{fold}_labels.npz'
        if E.sha(file)!=manifest['labels'][fold]['sha256']:raise RuntimeError('Label hash mismatch')
        with np.load(file,allow_pickle=False) as f:q,pos=f['queries'],f['positive']
        if not np.array_equal(q,queries):raise RuntimeError('Query mismatch')
        tags[fold]=pos
    f,v=tags['fit'],tags['val'];fm=f>=0;vm=v>=0
    nfit=int(fm.sum());nv=int(vm.sum());legacy=int(((v>=0)&(v<64)).sum());novel=int((v>=64).sum())
    if nfit<100:raise RuntimeError('Insufficient FIT positives; no justified training')
    mode='macro' if min(legacy,novel)>=100 else 'pooled' if min(legacy,novel)>=20 and nv>=100 else 'step1'
    loss,acc,mrr=make_ops(D.quadratic if arm=='quad' else D.stable)
    fb=[tuple(jnp.asarray(x) for x in batch) for batch in packed(queries[fm],c[fm],f[fm])]
    vb=[tuple(jnp.asarray(x) for x in batch) for batch in packed(queries[vm],c[vm],v[vm])]
    h=base=jnp.asarray(initial);incoming=np.bincount(c[fm].ravel(),weights=p0[fm].ravel(),minlength=len(ids))
    normalizer=1+jnp.asarray(incoming,dtype=h.dtype)[:,None];mask=jnp.asarray(eligible[:,None]);nearest=D.make_miner()
    probes=np.random.default_rng(4821).choice(queries,512,replace=False)
    def retention(h):
        vals=[]
        for lo in range(0,512,BATCH):
            p=probes[lo:lo+BATCH];r=np.asarray(nearest(h,p)[0])[:,:10]
            vals.extend(len(set(a)&set(b))/10 for a,b in zip(r,old[p,:10]))
        return float(np.mean(vals))
    def fit(h):return sum(float(loss(h,*batch)) for batch in fb)/nfit
    def metric(h):
        sums=np.sum([np.asarray(mrr(h,*batch)) for batch in vb],axis=0) if vb else np.zeros(3)
        scores={'legacy':float(sums[0]/legacy) if legacy else None,'novel':float(sums[1]/novel) if novel else None,
                'pooled':float(sums[2]/nv) if nv else None}
        scores['selection']=float((scores['legacy']+scores['novel'])/2) if mode=='macro' else scores['pooled'] if mode=='pooled' else None
        return scores
    started=time.monotonic();current=fit(h);v0=metric(h);best=h;best_step=0;best_metric=v0;last_step=0
    history=[{'step':0,'fit_loss':current,'proxy':v0,'retention':retention(h)}]
    for step in range(1,13):
        g=jnp.zeros_like(h)
        for batch in fb:g=acc(g,h,*batch)
        delta=jnp.where(mask,-D.STEP*g/normalizer,0);delta=S.project(delta,jnp.zeros_like(delta),D.ROW_CAP)
        trials=[];passed=False
        for alpha in (1.,.5,.25):
            candidate=S.project(h+alpha*delta,base,RADIUS);value=fit(candidate)
            ok=bool(np.isfinite(value) and value<current-1e-10)
            trials.append({'alpha':alpha,'fit_loss':value,'accepted':ok})
            if ok:h=candidate;current=value;passed=True;break
        row={'step':step,'accepted':passed,'trials':trials}
        if passed:
            last_step=step
            if step in STEPS:
                vscore=metric(h);row['proxy']=vscore;row['retention']=retention(h)
                if (mode=='step1' and step==1) or (mode!='step1' and vscore['selection']>best_metric['selection']+1e-12):best,best_step,best_metric=h,step,vscore
        history.append(row);print('RANK_UPDATE',arm,row,flush=True)
        if not passed:break
    out.mkdir(parents=True,exist_ok=True);artifacts={}
    for label,arr,step in (('selected',best,best_step),('last',h,last_step)):
        fields=np.asarray(arr);drift=np.linalg.norm(fields-initial,axis=1)
        if not np.isfinite(fields).all() or drift.max()>RADIUS+1e-6 or not np.array_equal(fields[~eligible],initial[~eligible]):raise RuntimeError('Invalid projected fields')
        file=out/f'{label}.npz';np.savez(file,ids=ids,fields=fields)
        artifacts[label]={'step':step,'sha256':E.sha(file),'proxy':metric(arr),'mean_drift':float(drift.mean()),'max_drift':float(drift.max()),'max_field':float(abs(fields).max())}
    result={'arm':arm,'initial_sha256':S.WIDE_SHA,'candidate_sha256':candidate_sha,'selection_mode':mode,'nfit':nfit,'nval':nv,'val_legacy':legacy,'val_novel':novel,
            'history':history,'artifacts':artifacts,'seconds':time.monotonic()-started,'device':jax.devices()[0].device_kind,'jax':jax.__version__}
    (out/'done.json').write_text(json.dumps(result,indent=2));commit();return result


def fixture():
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64',True);rng=np.random.default_rng(4821);h=jnp.asarray(rng.normal(0,.1,(150,6)))
    q=np.array([0,0,1]);cand=np.tile(np.arange(1,129),(3,1));pos=np.array([2,7,1]);mask=np.array([1.,1.,0.])
    for score in (D.stable,D.quadratic):
        loss,acc,mrr=make_ops(score);expected=jax.grad(loss,argnums=0)(h,q,cand,pos,mask);actual=acc(jnp.zeros_like(h),h,q,cand,pos,mask)
        np.testing.assert_allclose(expected,actual,atol=1e-10)
    return 'exact and quadratic listwise gradients, repeated IDs and padding passed'

