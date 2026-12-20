"""E1 direct field update from split, train-only positional substitutability."""
from __future__ import annotations
import gzip
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.special import logsumexp
from word_energy.w2e import ising_ensemble as E

INIT_SHA='e73f5a7d3c19fac0ac25fcbbc3be9438c4e30026fa48837f9ce889e2bb211f08'
K=64
SHORT=128
TAU=.005
TILT=2.
BATCH=256
STEP=.001
ROW_CAP=.015
ARMS=('adj','wide','adj_quad','wide_quad')


def checkpoint(path):
    if E.sha(path)!=INIT_SHA:raise RuntimeError('Wrong E1 checkpoint')
    with np.load(path,allow_pickle=False) as f:ids,h=f['ids'],f['fields']
    if h.shape!=(149459,900) or not np.isfinite(h).all() or not np.all(np.diff(ids)>0):raise RuntimeError('Invalid E1')
    return ids,h


def stable(a,b):
    import jax.numpy as jnp
    m=(a+b)*.5;d=(a-b)*.5
    return -.5*jnp.log1p((jnp.sinh(d)/jnp.cosh(m))**2).sum(axis=-1)


def quadratic(a,b):
    import jax.numpy as jnp
    return -((a-b)**2).sum(axis=-1)/8


def distribution(scores):
    z=scores.astype(np.float64)/TAU
    return np.exp(z-logsumexp(z,axis=-1,keepdims=True)).astype(np.float32)


def targets(p0,r):
    w=p0.astype(np.float64)*np.exp(TILT*r)
    return (w/w.sum(axis=1,keepdims=True)).astype(np.float32)


def make_miner():
    import jax
    import jax.numpy as jnp
    @jax.jit
    def nearest(h,query):
        q=h[query];l2=2*(q@h.T)-jnp.sum(h*h,axis=-1)
        l2=l2.at[jnp.arange(len(query)),query].set(-jnp.inf)
        cand=jax.lax.top_k(l2,SHORT)[1]
        s=stable(q[:,None,:],h[cand]);order=jax.lax.top_k(s,K)[1]
        return jnp.take_along_axis(cand,order,axis=1),jnp.take_along_axis(s,order,axis=1)
    return nearest


def mine(path,out,commit=lambda:None):
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_default_matmul_precision','highest')
    ids,fields=checkpoint(path);h=jnp.asarray(fields);n=len(h)
    out.mkdir(parents=True,exist_ok=True);nearest=make_miner();start=time.monotonic()
    cand=np.empty((n,K),np.int32);scores=np.empty((n,K),np.float32)
    for start_id in range(0,n,BATCH):
        q=np.arange(start_id,min(start_id+BATCH,n),dtype=np.int32);size=len(q);q=np.pad(q,(0,BATCH-size))
        c,s=map(np.asarray,nearest(h,q));cand[start_id:start_id+size]=c[:size];scores[start_id:start_id+size]=s[:size]
        if start_id%(BATCH*128)==0:print('MINE',start_id,n,flush=True)
    @jax.jit
    def full(h,i):return stable(h[i],h)
    probes=np.random.default_rng(4801).choice(n,32,replace=False)
    recall=[]
    for i in probes:
        s=np.asarray(full(h,i)).copy();s[i]=-np.inf
        ref=np.lexsort((ids,-s))[:K]
        recall.append(len(set(ref)&set(cand[i]))/K)
    if min(recall)<.95 or np.mean(recall)<.99:raise RuntimeError('L2 shortlist recall failed '+str(recall))
    p0=distribution(scores);np.savez(out/'mined.npz',candidates=cand,p0=p0)
    result={'initial_sha256':INIT_SHA,'mined_sha256':E.sha(out/'mined.npz'),'min_recall64':min(recall),'mean_recall64':float(np.mean(recall)),
            'words':n,'candidate_count':K,'shortlist':SHORT,'seconds':time.monotonic()-start}
    (out/'mined.json').write_text(json.dumps(result,indent=2));commit();return result


def build_counts(corpus,vocab,ids,out,commit=lambda:None):
    # Line-content hash keeps duplicate lines in the same fold; OOV tokens remain in positions as -1.
    index={vocab[int(i)]:j for j,i in enumerate(ids)};n=len(ids);total=80315054
    codes={k:np.empty(total,dtype=np.int64) for k in ('fit1','fit2','val1')};used={k:0 for k in codes}
    counts={k:np.zeros(n,dtype=np.int64) for k in ('fit','val')};tokens={'fit':0,'val':0};lines={'fit':0,'val':0}
    digest=hashlib.sha256();started=time.monotonic()
    with gzip.open(corpus,'rb') as f:
        for line in f:
            digest.update(line);fold='val' if int.from_bytes(hashlib.sha256(line).digest()[:8],'big')%5==0 else 'fit'
            x=np.asarray([index.get(w,-1) for w in line.decode('ascii').split()],dtype=np.int32)
            tokens[fold]+=len(x);lines[fold]+=1;np.add.at(counts[fold],x[x>=0],1)
            for lag in ((1,2) if fold=='fit' else (1,)):
                a,b=x[:-lag],x[lag:];valid=(a>=0)&(b>=0);k=fold+str(lag)
                v=a[valid].astype(np.int64)*n+b[valid];codes[k][used[k]:used[k]+len(v)]=v;used[k]+=len(v)
    if digest.hexdigest()!=E.CORPUS_SHA or sum(tokens.values())!=total:raise RuntimeError('Corpus hash or token count mismatch')
    out.mkdir(parents=True,exist_ok=True)
    for k,arr in codes.items():
        uniq,cnt=np.unique(arr[:used[k]],return_counts=True)
        m=sparse.coo_matrix((cnt.astype(np.int32),(uniq//n,uniq%n)),shape=(n,n)).tocsr()
        sparse.save_npz(out/f'{k}.npz',m);print('COUNT',k,used[k],m.nnz,flush=True)
    np.savez(out/'counts.npz',**counts)
    result={'corpus_sha256':digest.hexdigest(),'tokens':tokens,'lines':lines,'events':used,'seconds':time.monotonic()-started,
            'hashes':{k:E.sha(out/f'{k}.npz') for k in (*codes,'counts')}}
    (out/'counts.json').write_text(json.dumps(result,indent=2));commit();return result


def ppmi(m):
    row=np.asarray(m.sum(axis=1)).ravel().astype(np.float64);col=np.asarray(m.sum(axis=0)).ravel().astype(np.float64)
    co=m.tocoo();x=co.data.astype(np.float64)
    z=np.maximum(np.log(x*row.sum()/(row[co.row]*col[co.col])),0)*x/(x+5)
    keep=(x>=2)&(z>0)
    return sparse.csr_matrix((z[keep].astype(np.float32),(co.row[keep],co.col[keep])),shape=m.shape)


def profiles(parts):
    mats=[]
    for part in parts:
        z=ppmi(part);mats.extend([z,z.T.tocsr()])
    p=sparse.hstack(mats,format='csr')
    norm=np.sqrt(np.asarray(p.multiply(p).sum(axis=1)).ravel())
    p=sparse.diags(np.divide(1,norm,out=np.zeros_like(norm),where=norm>0))@p
    p.sort_indices();return p


def similarities(p,cand,counts):
    n=len(cand);r=np.zeros((n,K),np.float32);shared=np.zeros((n,K),bool)
    supported=(counts>=20)&(p.getnnz(axis=1)>=8)
    for lo in range(0,n,128):
        hi=min(lo+128,n);a=np.repeat(np.arange(lo,hi),K);b=cand[lo:hi].ravel()
        prod=p[a].multiply(p[b]).tocsr();dot=np.asarray(prod.sum(axis=1)).ravel();overlap=prod.getnnz(axis=1)>=2
        valid=overlap&supported[b];r[lo:hi]=np.where(valid,dot,0).reshape(hi-lo,K);shared[lo:hi]=valid.reshape(hi-lo,K)
    eligible=supported&(shared.sum(axis=1)>=4)
    if not np.isfinite(r).all() or np.max(r)>1.0001:raise RuntimeError('Invalid cosine')
    return r,eligible


def prepare_targets(root,commit=lambda:None):
    started=time.monotonic();m=json.loads((root/'mined.json').read_text());c=json.loads((root/'counts.json').read_text())
    if E.sha(root/'mined.npz')!=m['mined_sha256'] or any(E.sha(root/f'{k}.npz')!=v for k,v in c['hashes'].items()):raise RuntimeError('Inputs changed')
    with np.load(root/'mined.npz') as f:cand,p0=f['candidates'],f['p0']
    with np.load(root/'counts.npz') as f:fit,val=f['fit'],f['val']
    fit1=sparse.load_npz(root/'fit1.npz');fit2=sparse.load_npz(root/'fit2.npz');val1=sparse.load_npz(root/'val1.npz')
    report={}
    for label,parts,counts in (('adj',[fit1],fit),('wide',[fit1,fit2],fit),('val',[val1],val)):
        p=profiles(parts);r,eligible=similarities(p,cand,counts);q=targets(p0,r)
        np.savez(root/f'{label}_targets.npz',q=q,eligible=eligible)
        report[label]={'eligible':int(eligible.sum()),'mean_r':float(r[eligible].mean()) if eligible.any() else 0.,'sha256':E.sha(root/f'{label}_targets.npz')}
        print('TARGET',label,report[label],flush=True)
        del p,r,q
    if report['val']['eligible']<100 or min(report['adj']['eligible'],report['wide']['eligible'])<100:raise RuntimeError('Insufficient eligible context targets')
    result={'targets':report,'seconds':time.monotonic()-started,'mined_sha256':m['mined_sha256']}
    (root/'targets.json').write_text(json.dumps(result,indent=2));commit();return result


def batches(n):
    for lo in range(0,n,BATCH):
        ix=np.arange(lo,min(lo+BATCH,n));size=len(ix);yield np.pad(ix,(0,BATCH-size)),np.arange(BATCH)<size


def make_ops(score):
    import jax
    import jax.numpy as jnp
    @jax.jit
    def loss(h,ids,cand,q,mask):
        logits=score(h[ids,None,:],h[cand])/TAU
        return (jnp.sum(q*(jnp.log(jnp.maximum(q,1e-30))-jax.nn.log_softmax(logits,axis=-1)),axis=-1)*mask).sum()
    @jax.jit(donate_argnums=(0,))
    def acc(g,h,ids,cand,q,mask):
        a=h[ids,None,:];b=h[cand];l=score(a,b)/TAU;p=jax.nn.softmax(l,axis=-1)
        coeff=((p-q)*mask[:,None]/TAU)[...,None]
        if score is stable:
            mid=jnp.tanh((a+b)*.5)
            da=.5*(mid-jnp.tanh(a))*coeff;db=.5*(mid-jnp.tanh(b))*coeff
        else:
            da=(b-a)*coeff/4;db=-da
        return g.at[ids].add(da.sum(axis=1)).at[cand].add(db)
    return loss,acc


def train(root,path,arm,out,commit=lambda:None):
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_default_matmul_precision','highest')
    ids,original=checkpoint(path);h=jnp.asarray(original);n=len(ids);out.mkdir(parents=True,exist_ok=True)
    label=arm.split('_')[0];score=quadratic if arm.endswith('_quad') else stable
    report=json.loads((root/'targets.json').read_text())
    if E.sha(root/'mined.npz')!=report['mined_sha256'] or any(E.sha(root/f'{k}_targets.npz')!=v['sha256'] for k,v in report['targets'].items()):raise RuntimeError('Frozen target artifact mismatch')
    with np.load(root/'mined.npz') as f:cand,p0=f['candidates'],f['p0']
    with np.load(root/f'{label}_targets.npz') as f:q,eligible=f['q'],f['eligible']
    with np.load(root/'val_targets.npz') as f:vq,ve=f['q'],f['eligible']
    loss,acc=make_ops(score);val_loss,_=make_ops(stable)
    def total(fun,x,t,mask):
        value=0.
        for ix,pad in batches(n):
            use=pad&mask[ix]
            if use.any():value+=float(fun(x,ix,cand[ix],t[ix],use.astype(np.float32)))
        return value/int(mask.sum())
    begin=time.monotonic();base_fit=total(loss,h,q,eligible);base_val=total(val_loss,h,vq,ve)
    incoming=np.bincount(cand[eligible].ravel(),weights=p0[eligible].ravel(),minlength=n)
    g=jnp.zeros_like(h)
    for ix,pad in batches(n):
        use=pad&eligible[ix]
        if use.any():g=acc(g,h,ix,cand[ix],q[ix],use.astype(np.float32))
    delta=-STEP*g/(1+jnp.asarray(incoming,dtype=h.dtype)[:,None]);delta=jnp.where(eligible[:,None],delta,0)
    norm=jnp.linalg.norm(delta,axis=1);delta*=jnp.minimum(1.,ROW_CAP/jnp.maximum(norm,1e-20))[:,None]
    probes=np.random.default_rng(4802).choice(n,512,replace=False);nearest=make_miner()
    history=[];alpha=0.;chosen=h
    for step_scale in (1.,.5,.25):
        candidate=h+step_scale*delta
        fit=total(loss,candidate,q,eligible)
        rr=[]
        for start in range(0,len(probes),BATCH):
            ps=probes[start:start+BATCH];new=np.asarray(nearest(candidate,ps)[0])[:,:10]
            rr.extend(len(set(a)&set(b))/10 for a,b in zip(new,cand[ps,:10]))
        overlap=float(np.mean(rr));passed=bool(np.isfinite(fit) and fit<base_fit-1e-10 and overlap>=.9)
        history.append({'scale':step_scale,'fit_kl':fit,'retention_top10':overlap,'accepted':passed})
        print('LINE_SEARCH',arm,history[-1],flush=True)
        if passed:alpha=step_scale;chosen=candidate;break
    val=total(val_loss,chosen,vq,ve);fields=np.asarray(chosen)
    if not np.isfinite(fields).all() or not np.array_equal(fields[~eligible],original[~eligible]):raise RuntimeError('Invalid field update')
    drift=np.linalg.norm(fields-original,axis=1)
    if drift.max()>ROW_CAP+1e-6:raise RuntimeError('Trust radius exceeded')
    file=out/'student.npz';np.savez(file,ids=ids,fields=fields)
    result={'arm':arm,'checkpoint_sha256':E.sha(file),'initial_sha256':INIT_SHA,'alpha':alpha,'fit_initial':base_fit,
            'val_initial':base_val,'val_final':val,'eligible':int(eligible.sum()),'val_eligible':int(ve.sum()),
            'history':history,'drift_mean':float(drift.mean()),'drift_max':float(drift.max()),'max_field':float(abs(fields).max()),
            'seconds':time.monotonic()-begin,'device':jax.devices()[0].device_kind,'jax':jax.__version__}
    (out/'done.json').write_text(json.dumps(result,indent=2));commit();return result


def fixture():
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64',True)
    rng=np.random.default_rng(4801);h=jnp.asarray(rng.normal(0,.3,(12,6)))
    a,b=h[0],h[1]
    np.testing.assert_allclose(float(stable(a,b)),E.affinity(a,b),atol=1e-12)
    exact=jax.grad(stable,argnums=0)(a,b);manual=.5*(jnp.tanh((a+b)/2)-jnp.tanh(a))
    np.testing.assert_allclose(exact,manual,atol=1e-12)
    q=np.array([[.4,.6],[.7,.3],[.5,.5]]);idx=np.array([0,0,1]);cand=np.array([[1,2],[2,1],[0,2]]);mask=np.array([1.,1.,0.])
    for s in (stable,quadratic):
        l,acc=make_ops(s);expected=jax.grad(l,argnums=0)(h,idx,cand,q,mask);actual=acc(jnp.zeros_like(h),h,idx,cand,q,mask)
        np.testing.assert_allclose(expected,actual,atol=1e-12)
    return {'score_error':float(abs(stable(a,b)-E.affinity(a,b))),'gradient_error':float(np.max(abs(exact-manual))),'scatter':'passed'}
