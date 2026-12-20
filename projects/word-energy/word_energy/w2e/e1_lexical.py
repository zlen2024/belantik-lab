"""Shared low-rank Ising field mapping trained on leakage-screened lexical judgments."""
from __future__ import annotations
import json,time
from pathlib import Path
from collections import defaultdict
import numpy as np
from word_energy.w2e import e1_direct as D,e1_scale as S,ising_ensemble as E

INIT_SHA='b2cda48a19e00d39c10a9c11c8b7129b65b840fa092f08893fad6f893fc7f5e2'
STAGE_SHA='9fd70d960e56e425d642af018b552531cd63e5c694b80ec27fe5175f33565217'
PC=64;K=33;BATCH=128;STEPS=(0,4,12,24);TAU=.005;MARGIN=.005;RADIUS=.18;SPECTRAL=.35
ARMS=('exact','quad','shuffled')


def load_initial(path):
    if E.sha(path)!=INIT_SHA:raise RuntimeError('Wrong E1-R checkpoint')
    with np.load(path,allow_pickle=False) as f:ids,fields=f['ids'],f['fields']
    if fields.shape!=(149459,900) or not np.isfinite(fields).all() or not np.all(np.diff(ids)>0):raise RuntimeError('Invalid model')
    return ids,fields


def load_stage(path):
    if E.sha(path)!=STAGE_SHA:raise RuntimeError('Wrong lexical split artifact')
    with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in f.files}


def prepare(stage,initial,root,diverse,out,commit=lambda:None):
    t0=time.monotonic();ids,h=load_initial(initial);data=load_stage(stage);allowed=data['fit_allowed'];fit=data['fit_pos']
    old,_,_,_,_,_=S.load_inputs(root)
    dmeta=json.loads((diverse/'diverse.json').read_text());path=diverse/'diverse.npz'
    if E.sha(path)!=dmeta['sha256']:raise RuntimeError('Wrong diversified list')
    with np.load(path,allow_pickle=False) as f:dq,dc=f['queries'],f['candidates']
    lookup={int(i):j for j,i in enumerate(dq)}
    cmeta=json.loads((root/'counts.json').read_text())
    if E.sha(root/'counts.npz')!=cmeta['hashes']['counts']:raise RuntimeError('Wrong frequency counts')
    with np.load(root/'counts.npz') as f:freq=f['fit']
    buckets=np.floor(np.log2(freq.astype(float)+1)).astype(int);pool=np.flatnonzero(allowed);bp={k:pool[buckets[pool]==k] for k in np.unique(buckets[pool])}
    weak=defaultdict(set);neg=defaultdict(set);pos=defaultdict(list)
    for a,b in data['fit_weak']:weak[int(a)].add(int(b))
    for a,b in data['fit_neg']:neg[int(a)].add(int(b))
    for a,b in fit:pos[int(a)].append(int(b))
    rng=np.random.default_rng(4831);rows=[];candidates=[];weights=[];sources=np.zeros(4,int)
    for a,positives in sorted(pos.items()):
        banned=set(weak[a])|set(positives)|{a};seen=set(banned);chosen=[]
        def add(items,count,source):
            n=0
            for b in items:
                if n>=count:break
                b=int(b)
                if allowed[b] and b not in seen:
                    chosen.append(b);seen.add(b);n+=1;sources[source]+=1
        ex=np.array(sorted(neg[a]),np.int32)
        if len(ex):add(ex[np.lexsort((ex,-E.affinity(h[a],h[ex])))],8,0)
        add(old[a],8,1)
        extra=dc[lookup[a],64:] if a in lookup else np.empty(0,np.int32)
        add(extra,8,2)
        # Keep at least eight frequency-matched random competitors, filling shortfalls without false positive evidence.
        matched=bp.get(buckets[a],pool);desired=32-len(chosen)
        while len(chosen)<32:
            available=matched if len(matched)>len(seen)+32 else pool
            add(rng.choice(available,size=64,replace=True),32-len(chosen),3)
        assert len(chosen)==32 and desired>=8
        for b in positives:
            rows.append(a);candidates.append([b,*chosen]);weights.append(1/len(positives))
    rows=np.asarray(rows,np.int32);candidates=np.asarray(candidates,np.int32);weights=np.asarray(weights,np.float32)
    if not np.all(allowed[rows]) or not np.all(allowed[candidates]):raise RuntimeError('Excluded identity in training list')
    if any(a in c or len(set(c))!=K for a,c in zip(rows,candidates)):raise RuntimeError('Invalid candidates')
    # Fit the projection basis only on distinct labeled FIT positive endpoints.
    endpoints=np.unique(fit.ravel());x=h[endpoints].astype(np.float64);mu=x.mean(axis=0);xc=x-mu
    eigen,u=np.linalg.eigh((xc.T@xc)/len(x));basis=u[:,-PC:].astype(np.float32)
    # Fix arbitrary eigenvector signs to make byte-stable given the eigensolver result.
    piv=np.argmax(abs(basis),axis=0);basis*=np.where(basis[piv,np.arange(PC)]<0,-1.,1.)
    if np.max(abs(basis.T@basis-np.eye(PC)))>1e-5:raise RuntimeError('PCA basis not orthonormal')
    out.mkdir(parents=True,exist_ok=True);file=out/'fit_lists.npz';np.savez(file,rows=rows,candidates=candidates,weights=weights,mu=mu.astype(np.float32),basis=basis)
    result={'sha256':E.sha(file),'stage_sha256':STAGE_SHA,'initial_sha256':INIT_SHA,'positive_rows':len(rows),'anchors':len(pos),'pca_fit_endpoints':len(endpoints),
            'negative_counts_by_anchor':dict(zip(('explicit','legacy','novel','random'),map(int,sources))), 'candidate_count':K,
            'excluded_fit_endpoint_count':int((~allowed[np.unique(np.r_[rows,candidates.ravel()])]).sum()),'explained_variance64':float(eigen[-PC:].sum()/eigen.sum()),'seconds':time.monotonic()-t0}
    (out/'fit_lists.json').write_text(json.dumps(result,indent=2));commit();return result


def transform(h,x,basis,b):
    import jax.numpy as jnp
    delta=(x@b)@basis.T
    radius=jnp.sqrt(jnp.maximum(jnp.sum(delta*delta,axis=-1,keepdims=True),RADIUS**2))
    delta=delta*(RADIUS/radius)
    return jnp.clip(h+delta,-.5,.5)


def make_loss(score):
    import jax
    import jax.numpy as jnp
    @jax.jit
    def loss(b,h,x,basis,rows,cand,pos,weight):
        a=transform(h[rows],x[rows],basis,b);c=transform(h[cand],x[cand],basis,b)
        s=score(a[:,None,:],c);z=(s+MARGIN*(jnp.arange(K)[None,:]!=pos[:,None]))/TAU
        return jnp.sum((jax.scipy.special.logsumexp(z,axis=1)-z[jnp.arange(len(rows)),pos])*weight)
    return loss,jax.jit(jax.value_and_grad(loss,argnums=0))


def train(stage,initial,lists,arm,out,commit=lambda:None):
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_default_matmul_precision','highest')
    ids,fields=load_initial(initial);data=load_stage(stage);m=json.loads((lists/'fit_lists.json').read_text());file=lists/'fit_lists.npz'
    if E.sha(file)!=m['sha256']:raise RuntimeError('Fixed training list mismatch')
    with np.load(file,allow_pickle=False) as f:rows,cand,weight,mu,basis=f['rows'],f['candidates'],f['weights'],f['mu'],f['basis']
    assert np.all(data['fit_allowed'][rows]) and np.all(data['fit_allowed'][cand])
    h=jnp.asarray(fields);u=jnp.asarray(basis);x=(h-jnp.asarray(mu))@u
    pos=np.zeros(len(rows),np.int32)
    if arm=='shuffled':pos=np.random.default_rng(4832).integers(1,K,size=len(rows),dtype=np.int32)
    weight=weight/weight.sum();b=jnp.zeros((PC,PC),dtype=h.dtype);mom=jnp.zeros_like(b);var=jnp.zeros_like(b)
    scorer=D.quadratic if arm=='quad' else D.stable
    loss,vg=make_loss(scorer)
    batches=[]
    for lo in range(0,len(rows),BATCH):
        hi=min(lo+BATCH,len(rows));pad=BATCH-(hi-lo)
        batches.append(tuple(jnp.asarray(t) for t in (np.pad(rows[lo:hi],(0,pad)),np.pad(cand[lo:hi],((0,pad),(0,0))),np.pad(pos[lo:hi],(0,pad)),np.pad(weight[lo:hi],(0,pad)))))
    @jax.jit
    def materialize(b):return transform(h,x,u,b)
    @jax.jit
    def full_score(f,i):return D.stable(f[i],f)
    val_anchors=data['val_anchors'];gold=defaultdict(set)
    for a,v in data['val_pos']:gold[int(a)].add(int(v))
    allowed=data['eval_allowed'];n=len(ids)
    def evaluate(b):
        f=materialize(b);rr=[];hit=[]
        for a in val_anchors:
            s=np.asarray(full_score(f,a)).copy();s[~allowed]=-np.inf;s[a]=-np.inf
            order=np.lexsort((ids,-s))[:10];rank=next((j+1 for j,k in enumerate(order) if k in gold[int(a)]),None)
            rr.append(0. if rank is None else 1./rank);hit.append(rank is not None)
        return {'MRR10':float(np.mean(rr)),'hit_count':int(sum(hit)),'anchors':len(rr)}
    @jax.jit
    def update(b,m,v,g,step):
        g=g*jnp.minimum(1.,1./jnp.maximum(jnp.linalg.norm(g),1e-20));m=.9*m+.1*g;v=.999*v+.001*g*g
        candidate=b-.01*(m/(1-.9**step))/(jnp.sqrt(v/(1-.999**step))+1e-8)
        norm=jnp.linalg.svd(candidate,compute_uv=False)[0];candidate=candidate*jnp.minimum(1.,SPECTRAL/jnp.maximum(norm,1e-20))
        return candidate,m,v
    start=time.monotonic();baseline=evaluate(b);best=b;best_step=0;best_metric=baseline;history=[{'step':0,'validation':baseline}]
    for step in range(1,25):
        total=0.;g=jnp.zeros_like(b)
        for batch in batches:
            l,grad=vg(b,h,x,u,*batch);total+=float(l);g+=grad
        total+=.001*float(jnp.sum(b*b));g+=.002*b
        if not np.isfinite(total) or not np.isfinite(np.asarray(g)).all():raise RuntimeError('Nonfinite training')
        b,mom,var=update(b,mom,var,g,jnp.asarray(step,dtype=jnp.float32))
        row={'step':step,'loss_before_update':total,'spectral_norm':float(jnp.linalg.svd(b,compute_uv=False)[0])}
        if step in STEPS:
            metric=evaluate(b);row['validation']=metric
            if metric['MRR10']>best_metric['MRR10']+1e-12:best,best_step,best_metric=b,step,metric
        history.append(row);print('LEX_STEP',arm,row,flush=True)
    out.mkdir(parents=True,exist_ok=True);artifacts={}
    for label,params,step in (('selected',best,best_step),('last',b,24)):
        new=np.asarray(materialize(params));drift=np.linalg.norm(new-fields,axis=1)
        if not np.isfinite(new).all() or drift.max()>RADIUS+1e-6 or abs(new).max()>.500001:raise RuntimeError('Compiled field bound failed')
        path=out/f'{label}.npz';np.savez(path,ids=ids,fields=new)
        artifacts[label]={'step':step,'sha256':E.sha(path),'validation':evaluate(params),'mean_drift':float(drift.mean()),'max_drift':float(drift.max()),'max_field':float(abs(new).max())}
        np.savez(out/f'{label}_map.npz',basis=basis,mu=mu,b=np.asarray(params))
        artifacts[label]['map_sha256']=E.sha(out/f'{label}_map.npz')
    result={'arm':arm,'initial_sha256':INIT_SHA,'stage_sha256':STAGE_SHA,'list_sha256':m['sha256'],'history':history,'artifacts':artifacts,'seconds':time.monotonic()-start,
            'device':jax.devices()[0].device_kind,'jax':jax.__version__}
    (out/'done.json').write_text(json.dumps(result,indent=2));commit();return result


def fixture():
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64',True);rng=np.random.default_rng(4831)
    h=jnp.asarray(rng.normal(0,.03,(40,10)));u=jnp.asarray(np.linalg.qr(rng.normal(size=(10,4)))[0]);x=h@u;b=jnp.asarray(rng.normal(0,.01,(4,4)))
    np.testing.assert_array_equal(np.asarray(transform(h,x,u,jnp.zeros_like(b))),np.asarray(h))
    assert np.linalg.norm(np.asarray(transform(h,x,u,b)-h),axis=1).max()<=RADIUS+1e-10
    rows=jnp.array([0,1]);c=jnp.array([list(range(1,34)),list(range(2,35))]);pos=jnp.array([0,0]);w=jnp.array([.5,.5])
    loss,vg=make_loss(D.stable);val,grad=vg(b,h,x,u,rows,c,pos,w)
    zero_loss,zero_grad=vg(jnp.zeros_like(b),h,x,u,rows,c,pos,w)
    assert np.isfinite(float(zero_loss)) and np.isfinite(np.asarray(zero_grad)).all()
    direction=jnp.asarray(rng.normal(size=(4,4)));eps=1e-5
    numeric=(loss(b+eps*direction,h,x,u,rows,c,pos,w)-loss(b-eps*direction,h,x,u,rows,c,pos,w))/(2*eps)
    np.testing.assert_allclose(numeric,(grad*direction).sum(),atol=1e-7)
    return {'map_identity':True,'radius_bound':True,'directional_gradient_error':float(abs(numeric-(grad*direction).sum()))}

