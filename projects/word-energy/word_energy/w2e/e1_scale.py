"""Scale the Wide direct Ising-field objective with fixed legacy and diversified lists."""
from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.special import logsumexp
from word_energy.w2e import e1_direct as D, ising_ensemble as E

WIDE_SHA='5ee264060976549d6b848ebc544b113752ef3763fc9a701fc8703eded168ebe1'
ARMS=('legacy','legacy_quad','diverse','diverse_quad')
CHECKS=(1,2,4,8,12)
RADIUS=.06
BATCH=256
WIDTH=128


def load_wide(path):
    if E.sha(path)!=WIDE_SHA:raise RuntimeError('Wrong Wide checkpoint')
    with np.load(path,allow_pickle=False) as f:ids,h=f['ids'],f['fields']
    if h.shape!=(149459,900) or not np.isfinite(h).all() or not np.all(np.diff(ids)>0):raise RuntimeError('Invalid Wide checkpoint')
    return ids,h


def load_inputs(root):
    meta=json.loads((root/'targets.json').read_text())
    if E.sha(root/'mined.npz')!=meta['mined_sha256']:raise RuntimeError('Mined artifact mismatch')
    for name in ('wide','val'):
        if E.sha(root/f'{name}_targets.npz')!=meta['targets'][name]['sha256']:raise RuntimeError('Targets mismatch')
    with np.load(root/'mined.npz') as f:cand,p0=f['candidates'],f['p0']
    with np.load(root/'wide_targets.npz') as f:q,eligible=f['q'],f['eligible']
    with np.load(root/'val_targets.npz') as f:vq,ve=f['q'],f['eligible']
    return cand,p0,q,eligible,vq,ve


def pair_cosine(p,queries,candidates,supported):
    n,k=candidates.shape
    r=np.empty((n,k),np.float32);evidence=np.empty((n,k),bool)
    for lo in range(0,n,128):
        hi=min(lo+128,n);a=np.repeat(queries[lo:hi],k);b=candidates[lo:hi].ravel()
        prod=p[a].multiply(p[b]).tocsr();dot=np.asarray(prod.sum(axis=1)).ravel()
        valid=(prod.getnnz(axis=1)>=2)&supported[b]
        r[lo:hi]=np.where(valid,dot,0).reshape(hi-lo,k);evidence[lo:hi]=valid.reshape(hi-lo,k)
    return r,evidence


def make_diverse_lists(root,path,out,commit=lambda:None):
    """Exact sparse context candidate retrieval in bounded slabs; no gold or held-back data."""
    started=time.monotonic();ids,fields=load_wide(path);old,_,_,eligible,_,_=load_inputs(root)
    meta=json.loads((root/'counts.json').read_text())
    for name in ('fit1','fit2','counts'):
        if E.sha(root/f'{name}.npz')!=meta['hashes'][name]:raise RuntimeError('Count artifact mismatch')
    with np.load(root/'counts.npz') as f:fit=f['fit']
    p=D.profiles([sparse.load_npz(root/'fit1.npz'),sparse.load_npz(root/'fit2.npz')]);supported=(fit>=20)&(p.getnnz(axis=1)>=8)
    support=np.flatnonzero(supported).astype(np.int32);queries=np.flatnonzero(eligible).astype(np.int32)
    if not np.all(supported[queries]):raise RuntimeError('Old eligible unsupported')
    pos=np.full(len(ids),-1,np.int32);pos[support]=np.arange(len(support),dtype=np.int32)
    pt=p[support].T.tocsr();lists=np.empty((len(queries),WIDTH),np.int32);novel=np.zeros(len(queries),np.int32)
    rng=np.random.default_rng(4812);k=min(128,len(support)-65)
    if k<48:raise RuntimeError('Insufficient supported candidates')
    for lo in range(0,len(queries),128):
        hi=min(lo+128,len(queries));q=queries[lo:hi]
        sim=(p[q]@pt).toarray();sim[np.arange(len(q)),pos[q]]=-np.inf
        oldpos=pos[old[q]]
        ar,col=np.where(oldpos>=0);sim[ar,oldpos[ar,col]]=-np.inf
        top=np.argpartition(sim,sim.shape[1]-k,axis=1)[:,-k:]
        options=support[top];r,valid=pair_cosine(p,q,options,supported)
        for j,word in enumerate(q):
            order=np.lexsort((options[j],-r[j]));extra=[int(options[j,u]) for u in order if valid[j,u]][:48]
            keep=list(map(int,old[word]))+extra;seen=set(keep);seen.add(int(word));novel[lo+j]=len(extra)
            if len(seen)!=len(keep)+1:raise RuntimeError('Duplicate or self candidate')
            while len(keep)<WIDTH:
                for v in rng.choice(support,size=WIDTH-len(keep)+8,replace=True):
                    v=int(v)
                    if v not in seen:keep.append(v);seen.add(v)
                    if len(keep)==WIDTH:break
            lists[lo+j]=keep
        if lo%8192==0:print('CONTEXT_MINE',hi,len(queries),flush=True)
    r,valid=pair_cosine(p,queries,lists,supported)
    if not np.all(valid.sum(axis=1)>=4):raise RuntimeError('Missing eligible context evidence')
    score=np.empty_like(r)
    for lo in range(0,len(queries),128):
        hi=min(lo+128,len(queries));a=fields[queries[lo:hi],None,:];b=fields[lists[lo:hi]]
        # Stable exact log BC, identical equation used by JAX trainer.
        score[lo:hi]=-.5*np.log1p((np.sinh((a-b)*.5)/np.cosh((a+b)*.5))**2).sum(axis=-1)
    p0=D.distribution(score);z=np.where(valid,8*r,-np.inf).astype(np.float64)
    ctx=np.exp(z-logsumexp(z,axis=1,keepdims=True));q=(.75*p0+.25*ctx).astype(np.float32)
    if not np.isfinite(q).all() or np.max(abs(q.sum(axis=1)-1))>2e-6:raise RuntimeError('Target normalization')
    out.mkdir(parents=True,exist_ok=True);file=out/'diverse.npz';np.savez(file,queries=queries,candidates=lists,p0=p0,q=q)
    novel_mass=np.asarray([q[i,64:64+m].sum() for i,m in enumerate(novel)])
    report={'sha256':E.sha(file),'initial_sha256':WIDE_SHA,'eligible':len(queries),'support':len(support),'candidates':WIDTH,
            'mean_novel':float(novel.mean()),'no_novel':int((novel==0).sum()),'mean_novel_target_mass':float(novel_mass.mean()),
            'mean_total_new_target_mass':float(q[:,64:].sum(axis=1).mean()),'seconds':time.monotonic()-started}
    (out/'diverse.json').write_text(json.dumps(report,indent=2));commit();return report


def packed_batches(queries,candidates,q):
    for lo in range(0,len(queries),BATCH):
        hi=min(lo+BATCH,len(queries));size=hi-lo;pad=BATCH-size
        yield (np.pad(queries[lo:hi],(0,pad)),np.pad(candidates[lo:hi],((0,pad),(0,0))),
               np.pad(q[lo:hi],((0,pad),(0,0))), (np.arange(BATCH)<size).astype(np.float32))


def project(x,base,radius):
    import jax.numpy as jnp
    delta=x-base;norm=jnp.linalg.norm(delta,axis=1,keepdims=True)
    return base+delta*jnp.minimum(1.,radius/jnp.maximum(norm,1e-20))


def train(root,path,wide,diverse,arm,out,commit=lambda:None):
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_default_matmul_precision','highest')
    ids,original=D.checkpoint(path);wide_ids,initial=load_wide(wide)
    if not np.array_equal(ids,wide_ids):raise RuntimeError('Vocabulary mismatch')
    old,p0,q,eligible,vq,ve=load_inputs(root);queries=np.flatnonzero(eligible).astype(np.int32)
    val_ids=np.flatnonzero(ve).astype(np.int32)
    if arm.startswith('diverse'):
        meta=json.loads((diverse/'diverse.json').read_text());file=diverse/'diverse.npz'
        if E.sha(file)!=meta['sha256']:raise RuntimeError('Diverse artifact mismatch')
        with np.load(file) as f:qr,cand,p0,q=f['queries'],f['candidates'],f['p0'],f['q']
        if not np.array_equal(queries,qr):raise RuntimeError('Eligible query mismatch')
    else:cand,p0,q=old[queries],p0[queries],q[queries]
    score=D.quadratic if arm.endswith('_quad') else D.stable
    loss,acc=D.make_ops(score);val_loss,_=D.make_ops(D.stable)
    fit_batches=[tuple(jnp.asarray(x) for x in batch) for batch in packed_batches(queries,cand,q)]
    val_batches=[tuple(jnp.asarray(x) for x in batch) for batch in packed_batches(val_ids,old[val_ids],vq[val_ids])]
    def total(fn,h,bs,count):return sum(float(fn(h,*batch)) for batch in bs)/count
    h=base=jnp.asarray(initial);n=len(h);incoming=np.bincount(cand.ravel(),weights=p0.ravel(),minlength=n)
    normalizer=1+jnp.asarray(incoming,dtype=h.dtype)[:,None];mask=jnp.asarray(eligible[:,None])
    nearest=D.make_miner();probes=np.random.default_rng(4813).choice(queries,512,replace=False)
    def retention(h):
        v=[]
        for lo in range(0,len(probes),BATCH):
            ps=probes[lo:lo+BATCH];rr=np.asarray(nearest(h,ps)[0])[:,:10]
            v.extend(len(set(a)&set(b))/10 for a,b in zip(rr,old[ps,:10]))
        return float(np.mean(v))
    start=time.monotonic();fit=total(loss,h,fit_batches,len(queries));val=total(val_loss,h,val_batches,len(val_ids));best=h;best_val=val;best_step=0
    history=[{'step':0,'fit_kl':fit,'val_kl':val,'retention':retention(h)}];last_step=0
    for step in range(1,13):
        g=jnp.zeros_like(h)
        for batch in fit_batches:g=acc(g,h,*batch)
        delta=-D.STEP*g/normalizer;delta=jnp.where(mask,delta,0)
        delta=project(delta,jnp.zeros_like(delta),D.ROW_CAP)
        passed=False;trials=[]
        for alpha in (1.,.5,.25):
            candidate=project(h+alpha*delta,base,RADIUS)
            f=total(loss,candidate,fit_batches,len(queries));r=retention(candidate)
            ok=bool(np.isfinite(f) and f<fit-1e-10 and r>=.90)
            trials.append({'alpha':alpha,'fit_kl':f,'retention':r,'accepted':ok})
            if ok:h=candidate;fit=f;passed=True;break
        row={'step':step,'accepted':passed,'trials':trials}
        if passed:
            last_step=step
            if step in CHECKS:
                v=total(val_loss,h,val_batches,len(val_ids));row['val_kl']=v
                if v<best_val-1e-12:best,best_val,best_step=h,v,step
        history.append(row);print('UPDATE',arm,row,flush=True)
        if not passed:break
    out.mkdir(parents=True,exist_ok=True)
    artifacts={}
    for label,arr,step in (('selected',best,best_step),('last',h,last_step)):
        fields=np.asarray(arr);drift=np.linalg.norm(fields-initial,axis=1)
        if not np.isfinite(fields).all() or drift.max()>RADIUS+1e-6 or not np.array_equal(fields[~eligible],initial[~eligible]):raise RuntimeError('Trust region failure')
        file=out/f'{label}.npz';np.savez(file,ids=ids,fields=fields)
        artifacts[label]={'step':step,'sha256':E.sha(file),'mean_drift':float(drift.mean()),'max_drift':float(drift.max()),'max_field':float(abs(fields).max()),'val_kl':total(val_loss,arr,val_batches,len(val_ids))}
    result={'arm':arm,'initial_sha256':WIDE_SHA,'eligible':len(queries),'val_eligible':len(val_ids),'history':history,'artifacts':artifacts,
            'seconds':time.monotonic()-start,'device':jax.devices()[0].device_kind,'jax':jax.__version__}
    (out/'done.json').write_text(json.dumps(result,indent=2));commit();return result


def fixture():
    import jax.numpy as jnp
    p=np.asarray(project(jnp.array([[3.,4.],[.01,.02]]),jnp.zeros((2,2)),.06))
    np.testing.assert_allclose(np.linalg.norm(p[0]),.06,atol=1e-7)
    np.testing.assert_allclose(p[1],[.01,.02],atol=1e-7)
    q=np.arange(9,dtype=np.int32);c=np.tile(np.arange(128),(9,1));t=np.full((9,128),1/128,np.float32)
    b=next(packed_batches(q,c,t));assert b[3].sum()==9 and b[1].shape==(256,128)
    return {'projection':'passed','padding':'passed'}

