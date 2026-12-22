"""Target-masked corpus context bags and leakage-screened shared Ising-field pooling."""
from __future__ import annotations
from collections import defaultdict
import gzip,hashlib,json,time
import numpy as np
from word_energy.w2e import wikilex as W,wikilex_v2 as V,e1_lexical as L,ising_ensemble as E,e1_direct as D

CONTEXTS=32
SIDE=4
CDIM=64
SEEDS=(17,29,43)
ARMS=('context','shuffled_context')
RADIUS=.28
EPOCHS=(0,1,3,6)

def scan(corpus,vocab,ids):
    """Use FIT lines only and preserve OOV positions and line boundaries."""
    index={vocab[int(i)]:j for j,i in enumerate(ids)}
    tokens=np.empty(80315054,np.int32);size=0;starts=[];digest=hashlib.sha256()
    counts={'fit':0,'val':0};lines={'fit':0,'val':0}
    with gzip.open(corpus,'rb') as stream:
        for line in stream:
            digest.update(line);fold='val' if int.from_bytes(hashlib.sha256(line).digest()[:8],'big')%5==0 else 'fit'
            words=line.decode('ascii').split();counts[fold]+=len(words);lines[fold]+=1
            if fold=='fit' and words:
                starts.append(size);row=np.asarray([index.get(w,-1) for w in words],np.int32)
                tokens[size:size+len(row)]=row;size+=len(row)
    if digest.hexdigest()!=E.CORPUS_SHA or sum(counts.values())!=80315054 or size!=counts['fit']:
        raise RuntimeError('Corpus identity mismatch')
    return tokens[:size],np.asarray(starts,np.int64),{'tokens':counts,'lines':lines,'corpus_sha256':digest.hexdigest()}

def selected_positions(tokens,n,seed=481221):
    pos=np.flatnonzero(tokens>=0);center=tokens[pos]
    freq=np.bincount(center,minlength=n);prior=np.random.default_rng(seed).integers(0,2**32,size=len(pos),dtype=np.uint32)
    order=np.lexsort((prior,center));start=np.r_[0,np.cumsum(freq[:-1])]
    rank=np.arange(CONTEXTS)[None,:];valid=rank<freq[:,None]
    index=np.minimum(start[:,None]+rank,len(pos)-1)
    chosen=np.where(valid,pos[order[index]],-1)
    assert np.array_equal(tokens[chosen[valid]],np.broadcast_to(np.arange(n)[:,None],valid.shape)[valid])
    return chosen,freq

def neighbor_rows(tokens,starts,positions,allowed,families):
    """Mask out all excluded rows, target-family rows, OOVs and across-line positions."""
    n=len(positions);out=np.full((n,CONTEXTS,2*SIDE),-1,np.int32)
    offsets=np.r_[np.arange(-SIDE,0),np.arange(1,SIDE+1)]
    for lo in range(0,n,1024):
        hi=min(lo+1024,n);p=positions[lo:hi];valid=p>=0
        line=np.maximum(0,np.searchsorted(starts,p,side='right')-1);begin=starts[line]
        end=np.r_[starts[1:],len(tokens)][line]
        q=p[:,:,None]+offsets;inside=valid[:,:,None]&(q>=begin[:,:,None])&(q<end[:,:,None])
        ng=tokens[np.clip(q,0,len(tokens)-1)];safe=np.maximum(ng,0)
        keep=inside&(ng>=0)&allowed[safe]&(families[safe]!=families[lo:hi,None,None])
        out[lo:hi]=np.where(keep,ng,-1)
    return out

def donor_map(allowed,eval_allowed,counts,freq):
    """Derange within eligibility and valid-view count, favoring adjacent frequencies."""
    groups=defaultdict(list);n=len(freq);out=np.arange(n,dtype=np.int32)
    rng=np.random.default_rng(481222);tie=rng.random(n)
    for i in range(n):groups[(bool(allowed[i]),bool(eval_allowed[i]),int(counts[i]))].append(i)
    for group in groups.values():
        ordered=sorted(group,key=lambda i:(np.floor(np.log2(freq[i]+1)),freq[i],tie[i]))
        # Adjacent pairs and one triple for odd group sizes; only singletons remain fixed.
        stop=len(ordered)-3 if len(ordered)%2 and len(ordered)>=3 else len(ordered)
        for j in range(0,stop-1,2):a,b=ordered[j:j+2];out[a]=b;out[b]=a
        if stop<len(ordered):
            a,b,c=ordered[stop:];out[a]=b;out[b]=c;out[c]=a
    assert len(np.unique(out))==n and np.array_equal(allowed,allowed[out]) and np.array_equal(eval_allowed,eval_allowed[out]) and np.array_equal(counts,counts[out])
    return out

def features(neighbors,project,families,donors,dest):
    n=len(neighbors);bags=np.lib.format.open_memmap(dest,mode='w+',dtype=np.float16,shape=(n,CONTEXTS,2*CDIM));mask=np.empty((n,CONTEXTS),bool)
    for lo in range(0,n,512):
        hi=min(n,lo+512);ng=neighbors[donors[lo:hi]].copy();safe=np.maximum(ng,0)
        # Remove recipient family too in shuffled control.
        valid=(ng>=0)&(families[safe]!=families[lo:hi,None,None])
        parts=[]
        for flank in (slice(0,SIDE),slice(SIDE,2*SIDE)):
            m=valid[:,:,flank];z=project[safe[:,:,flank]]
            mean=(z*m[:,:,:,None]).sum(2)/np.maximum(m.sum(2)[:,:,None],1)
            parts.append(mean)
        bags[lo:hi]=np.concatenate(parts,axis=-1).astype(np.float16);mask[lo:hi]=valid.any(2)
    bags.flush();return mask

def prepare(corpus,vocab,stage,initial,lists,count_file,out,commit=lambda:None):
    start=time.monotonic();ids,h=L.load_initial(initial);data=W.load_stage(stage);allowed=data['fit_allowed'];families=data['family_ids']
    file=lists/'fit_lists.npz'
    if E.sha(file)!=V.LIST_SHA:raise RuntimeError('Fit list identity mismatch')
    with np.load(file,allow_pickle=False) as f:rows,cand,weight,mu,basis=[f[k] for k in ('rows','candidates','weights','mu','basis')]
    V.verify_fit(data,rows,cand,weight)
    tokens,starts,meta=scan(corpus,vocab,ids);print('CONTEXT_SCAN',meta,flush=True)
    pos,freq=selected_positions(tokens,len(ids))
    with np.load(count_file,allow_pickle=False) as f:
        if not np.array_equal(freq,f['fit']):raise RuntimeError('FIT counts differ from earlier split')
    neighbors=neighbor_rows(tokens,starts,pos,allowed,families);del tokens,starts
    good=neighbors>=0;safe=np.maximum(neighbors,0)
    if not allowed[safe[good]].all():raise RuntimeError('Forbidden context feature')
    if (good&(families[safe]==families[:,None,None])).any():raise RuntimeError('Target family in context')
    del safe
    views=good.any(2).sum(1);donors=donor_map(allowed,data['eval_allowed'],views,freq);del good
    out.mkdir(parents=True,exist_ok=True)
    np.save(out/'neighbors.npy',neighbors)
    project=(h-mu)@basis[:,-CDIM:]
    true=features(neighbors,project,families,np.arange(len(ids)),out/'context.npy')
    shuffled=features(neighbors,project,families,donors,out/'shuffled_context.npy')
    np.savez(out/'context_meta.npz',masks=true,shuffled_masks=shuffled,donors=donors,freq=freq,positions=pos)
    result={**meta,'context_count':CONTEXTS,'side':SIDE,'projection_dim':CDIM,'initial_sha256':L.INIT_SHA,'stage_sha256':W.STAGE_SHA,'list_sha256':V.LIST_SHA,
        'hashes':{f:E.sha(out/f) for f in ('neighbors.npy','context.npy','shuffled_context.npy','context_meta.npz')},
        'words':len(ids),'nonempty_words':int((views>0).sum()),'full32_words':int((views==CONTEXTS).sum()),'mean_views':float(views.mean()),
        'fit_mean_views':float(views[allowed].mean()),'val_anchor_mean_views':float(views[data['val_anchors']].mean()),
        'fixed_donor_rows':int((donors==np.arange(len(ids))).sum()),'fixed_donor_fit':int(((donors==np.arange(len(ids)))&allowed).sum()),
        'donor_changed_view_count':int((true.sum(1)!=shuffled.sum(1)).sum()),'forbidden_context_features':0,'self_family_context_features':0,'seconds':time.monotonic()-start}
    (out/'manifest.json').write_text(json.dumps(result,indent=2));commit();return result

def rms(x):
    import jax.numpy as jnp
    return jnp.sqrt(jnp.mean(x*x,axis=-1,keepdims=True)+1e-12)

def pool_context(x,c,mask,q):
    import jax
    import jax.numpy as jnp
    # All-masked rows have a finite dummy softmax denominator, then zero weights.
    c=c.astype(x.dtype);key=c/rms(c);query=(x/rms(x))@q
    logits=jnp.sum(key*query[...,None,:],axis=-1)/jnp.sqrt(c.shape[-1])
    weights=jax.nn.softmax(jnp.where(mask,logits,-1e9),axis=-1)*mask
    return jnp.sum(weights[...,None]*c,axis=-2)

def transform(h,x,basis,c,mask,p):
    import jax
    import jax.numpy as jnp
    b,w1,w2,q,wc=p;scale=rms(x)
    pooled=pool_context(x,c,mask,q)
    delta=(x@b+scale*(jax.nn.gelu((x/scale)@w1)@w2)+scale*((pooled/rms(pooled))@wc))@basis.T
    cap=RADIUS/jnp.sqrt(jnp.maximum(jnp.sum(delta*delta,axis=-1,keepdims=True),RADIUS**2))
    return jnp.clip(h+delta*cap,-.5,.5)

def make_loss():
    import jax
    def loss(p,h,x,basis,c,mask,rows,cand,w,active):
        a=transform(h[rows],x[rows],basis,c[rows],mask[rows],p)
        b=transform(h[cand],x[cand],basis,c[cand],mask[cand],p)
        return (V.loss_scores(D.stable(a[:,None,:],b),w,'original')*active).sum()/active.sum()
    return jax.jit(loss),jax.jit(jax.value_and_grad(loss))

def train(stage,initial,lists,context,arm,seed,out,commit=lambda:None):
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_default_matmul_precision','highest')
    start=time.monotonic();ids,fields=L.load_initial(initial);data=W.load_stage(stage);file=lists/'fit_lists.npz'
    if E.sha(file)!=V.LIST_SHA:raise RuntimeError('Fit list hash mismatch')
    with np.load(file,allow_pickle=False) as f:rows,cand,w,mu,basis=[f[k] for k in ('rows','candidates','weights','mu','basis')]
    V.verify_fit(data,rows,cand,w)
    meta=json.loads((context/'manifest.json').read_text());path=context/f'{arm}.npy';mfile=context/'context_meta.npz'
    if meta['stage_sha256']!=W.STAGE_SHA or meta['list_sha256']!=V.LIST_SHA or E.sha(path)!=meta['hashes'][path.name] or E.sha(mfile)!=meta['hashes'][mfile.name]:
        raise RuntimeError('Context identity mismatch')
    with np.load(mfile,allow_pickle=False) as f:mask_np=f['masks' if arm=='context' else 'shuffled_masks']
    table=np.load(path,allow_pickle=False,mmap_mode='r')
    if table.shape!=(len(ids),CONTEXTS,2*CDIM) or mask_np.shape!=table.shape[:2]:raise RuntimeError('Context shape mismatch')
    # Only FIT table is passed to the optimizer; reserved rows reach materialization/evaluation only.
    fit_ids=np.flatnonzero(data['fit_allowed']);remap=np.full(len(ids),-1,np.int32);remap[fit_ids]=np.arange(len(fit_ids))
    assert (remap[rows]>=0).all() and (remap[cand]>=0).all()
    rng=np.random.default_rng(seed);h=jnp.asarray(fields);u=jnp.asarray(basis);x=(h-jnp.asarray(mu))@u
    fit_h=h[fit_ids];fit_x=x[fit_ids];fit_c=jnp.asarray(np.asarray(table[fit_ids]));fit_m=jnp.asarray(mask_np[fit_ids])
    # Use the exact V1 W1 RNG stream and a separate context-query RNG stream.
    p=(jnp.zeros((W.PC,W.PC),h.dtype),jnp.asarray(rng.normal(0,W.PC**-.5,(W.PC,W.PC)),h.dtype),jnp.zeros((W.PC,W.PC),h.dtype),
       jnp.asarray(np.random.default_rng(seed+67676).normal(0,W.PC**-.5,(W.PC,2*CDIM)),h.dtype),jnp.zeros((2*CDIM,W.PC),h.dtype))
    mom=jax.tree.map(jnp.zeros_like,p);var=jax.tree.map(jnp.zeros_like,p);_,vg=make_loss()
    @jax.jit
    def update(p,m,v,g,step):
        norm=jnp.sqrt(sum(jnp.sum(a*a) for a in g));g=jax.tree.map(lambda a:a*jnp.minimum(1.,1./jnp.maximum(norm,1e-20)),g)
        m=jax.tree.map(lambda a,b:.9*a+.1*b,m,g);v=jax.tree.map(lambda a,b:.999*a+.001*b*b,v,g)
        p=jax.tree.map(lambda a,b,c:a*(1-1e-7)-.001*(b/(1-.9**step))/(jnp.sqrt(c/(1-.999**step))+1e-8),p,m,v)
        return p,m,v
    @jax.jit
    def materialize_chunk(p,h,x,c,mask):return transform(h,x,u,c,mask,p)
    def materialize(params,indices):
        chunks=[]
        for lo in range(0,len(indices),2048):
            ix=indices[lo:lo+2048];chunks.append(materialize_chunk(params,h[ix],x[ix],jnp.asarray(np.asarray(table[ix])),jnp.asarray(mask_np[ix])))
        return jnp.concatenate(chunks,axis=0)
    @jax.jit
    def top(f,a,mask):
        s=jnp.where(mask,D.stable(f[a],f),-jnp.inf).at[a].set(-jnp.inf);return jax.lax.top_k(s,10)[1]
    val=data['val_anchors'];gold=defaultdict(set)
    for a,b in data['val_pos']:gold[int(a)].add(int(b))
    eval_ids=np.flatnonzero(data['eval_allowed']);eval_remap=np.full(len(ids),-1,np.int32);eval_remap[eval_ids]=np.arange(len(eval_ids));valmask=jnp.ones(len(eval_ids),bool)
    def evaluate(params):
        f=materialize(params,eval_ids);rr=[];ranks=[]
        for a in val:
            order=eval_ids[np.asarray(top(f,eval_remap[a],valmask))];rank=next((j+1 for j,b in enumerate(order) if b in gold[int(a)]),None)
            rr.append(1./rank if rank else 0.);ranks.extend(order.tolist())
        return {'MRR10':float(np.mean(rr)),'hit_count':int(np.count_nonzero(rr)),'rr':rr,'hub_top_count':int(np.unique(ranks,return_counts=True)[1].max())}
    snapshots={0:p};history=[{'epoch':0}];step=0
    for epoch in range(1,7):
        order=rng.permutation(len(rows));losses=[]
        for lo in range(0,len(rows),W.BATCH):
            ind=order[lo:lo+W.BATCH];active=np.arange(W.BATCH)<len(ind);ind=np.pad(ind,(0,W.BATCH-len(ind)),mode='edge')
            l,g=vg(p,fit_h,fit_x,u,fit_c,fit_m,jnp.asarray(remap[rows[ind]]),jnp.asarray(remap[cand[ind]]),jnp.asarray(w[ind]),jnp.asarray(active))
            step+=1;p,mom,var=update(p,mom,var,g,jnp.asarray(step,jnp.float32));losses.append(float(l))
        if not np.isfinite(losses).all():raise RuntimeError('Nonfinite training')
        row={'epoch':epoch,'loss':float(np.mean(losses))}
        if epoch in EPOCHS:snapshots[epoch]=p
        history.append(row);print('CTX_EPOCH',arm,seed,epoch,row['loss'],flush=True)
    # Complete every gradient update before any validation computation.
    best=None;best_metric=None;best_epoch=None
    for epoch,params in snapshots.items():
        metric=evaluate(params);history[epoch]['validation']=metric
        if best_metric is None or metric['MRR10']>best_metric['MRR10']+1e-12:best,best_metric,best_epoch=params,metric,epoch
        print('CTX_VALIDATION',arm,seed,epoch,metric['MRR10'],flush=True)
    out.mkdir(parents=True,exist_ok=True);artifacts={}
    for label,params,epoch in [('selected',best,best_epoch),('last',p,6)]:
        new=np.asarray(materialize(params,np.arange(len(ids))));drift=np.linalg.norm(new-fields,axis=1)
        if not np.isfinite(new).all() or drift.max()>RADIUS+2e-6 or abs(new).max()>.500001:raise RuntimeError('Field bounds')
        dest=out/f'{label}.npz';np.savez(dest,ids=ids,fields=new)
        mp=out/f'{label}_map.npz';np.savez(mp,mu=mu,basis=basis,**dict(zip(('b','w1','w2','q','wc'),map(np.asarray,params))))
        artifacts[label]={'epoch':epoch,'sha256':E.sha(dest),'map_sha256':E.sha(mp),'max_drift':float(drift.max()),'mean_drift':float(drift.mean()),'max_field':float(abs(new).max()),'validation':best_metric if label=='selected' else history[-1]['validation']}
    result={'arm':arm,'seed':seed,'history':history,'artifacts':artifacts,'stage_sha256':W.STAGE_SHA,'lists_sha256':V.LIST_SHA,'context_sha256':meta['hashes'][path.name],'initial_sha256':L.INIT_SHA,'device':jax.devices()[0].device_kind,'jax':jax.__version__,'seconds':time.monotonic()-start}
    (out/'done.json').write_text(json.dumps(result,indent=2));commit();return result

def fixture():
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64',True)
    rng=np.random.default_rng(741);h=jnp.asarray(rng.normal(0,.03,(48,12)));u=jnp.asarray(np.linalg.qr(rng.normal(size=(12,5)))[0]);x=h@u
    c=jnp.asarray(rng.normal(0,.1,(48,4,6)));mask=jnp.ones((48,4),bool).at[0].set(False)
    p=(jnp.zeros((5,5)),jnp.asarray(rng.normal(0,.4,(5,5))),jnp.zeros((5,5)),jnp.asarray(rng.normal(0,.4,(5,6))),jnp.zeros((6,5)))
    np.testing.assert_array_equal(transform(h,x,u,c,mask,p),h);np.testing.assert_array_equal(pool_context(x,c,mask,p[3])[0],np.zeros(6))
    # Nonzero Wc makes the attention query gradient identifiable.
    p=(*p[:4],jnp.asarray(rng.normal(0,.02,(6,5))))
    rows=jnp.array([0,1]);cand=jnp.array([[1,2]+[1]*6+list(range(3,35)),[2]*8+list(range(3,35))]);w=jnp.array([[1,.5]+[0]*6,[1]+[0]*7])
    args=(h,x,u,c,mask,rows,cand,w,jnp.array([True,True]));f,g=make_loss();value,grad=g(p,*args)
    direction=tuple(jnp.asarray(rng.normal(size=a.shape)) for a in p);eps=1e-6
    fd=(f(jax.tree.map(lambda a,b:a+eps*b,p,direction),*args)-f(jax.tree.map(lambda a,b:a-eps*b,p,direction),*args))/(2*eps)
    analytic=sum(jnp.sum(a*b) for a,b in zip(grad,direction));np.testing.assert_allclose(fd,analytic,atol=1e-7);assert np.linalg.norm(grad[3])>0
    return {'identity':True,'empty_bag':True,'gradient_error':float(abs(fd-analytic)),'query_gradient_norm':float(np.linalg.norm(grad[3]))}

