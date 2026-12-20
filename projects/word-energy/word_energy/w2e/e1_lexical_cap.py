"""Paired lexical spectral-cap mechanism diagnostic, validation only."""
from __future__ import annotations
import json,time
from pathlib import Path
import numpy as np
from collections import defaultdict
from word_energy.w2e import e1_lexical as L,e1_direct as D,ising_ensemble as E

CAPS=(.35,.70)
SHUFFLE_SEEDS=(4832,4834,4835,4836,4837)


def train(stage,initial,lists,cap,seed,out,commit=lambda:None):
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_default_matmul_precision','highest')
    if cap not in CAPS or seed not in (0,*SHUFFLE_SEEDS):raise ValueError('Unfrozen arm')
    ids,fields=L.load_initial(initial);data=L.load_stage(stage);m=json.loads((lists/'fit_lists.json').read_text());path=lists/'fit_lists.npz'
    if E.sha(path)!=m['sha256']:raise RuntimeError('Frozen lists mismatch')
    with np.load(path,allow_pickle=False) as f:rows,cand,weight,mu,basis=f['rows'],f['candidates'],f['weights'],f['mu'],f['basis']
    assert np.all(data['fit_allowed'][rows]) and np.all(data['fit_allowed'][cand])
    h=jnp.asarray(fields);u=jnp.asarray(basis);x=(h-jnp.asarray(mu))@u
    pos=np.zeros(len(rows),np.int32) if seed==0 else np.random.default_rng(seed).integers(1,L.K,size=len(rows),dtype=np.int32)
    weight/=weight.sum();b=jnp.zeros((L.PC,L.PC),dtype=h.dtype);mom=jnp.zeros_like(b);var=jnp.zeros_like(b)
    _,vg=L.make_loss(D.stable);batches=[]
    for lo in range(0,len(rows),L.BATCH):
        hi=min(lo+L.BATCH,len(rows));pad=L.BATCH-(hi-lo)
        batches.append(tuple(jnp.asarray(t) for t in (np.pad(rows[lo:hi],(0,pad)),np.pad(cand[lo:hi],((0,pad),(0,0))),np.pad(pos[lo:hi],(0,pad)),np.pad(weight[lo:hi],(0,pad)))))
    @jax.jit
    def update(b,m,v,g,step):
        g=g*jnp.minimum(1.,1./jnp.maximum(jnp.linalg.norm(g),1e-20));m=.9*m+.1*g;v=.999*v+.001*g*g
        candidate=b-.01*(m/(1-.9**step))/(jnp.sqrt(v/(1-.999**step))+1e-8)
        s=jnp.linalg.svd(candidate,compute_uv=False)[0];return candidate*jnp.minimum(1.,cap/jnp.maximum(s,1e-20)),m,v
    @jax.jit
    def materialize(b):return L.transform(h,x,u,b)
    @jax.jit
    def score(f,i):return D.stable(f[i],f)
    gold=defaultdict(set)
    for a,v in data['val_pos']:gold[int(a)].add(int(v))
    def validation(f):
        values=[]
        for a in data['val_anchors']:
            s=np.asarray(score(f,a)).copy();s[~data['eval_allowed']]=-np.inf;s[a]=-np.inf;order=np.lexsort((ids,-s))[:10]
            rank=next((i+1 for i,t in enumerate(order) if t in gold[int(a)]),None);values.append(1./rank if rank else 0.)
        return {'MRR10':float(np.mean(values)),'hit_count':int(np.count_nonzero(values)),'rr':values}
    started=time.monotonic();baseline=validation(h) if seed==0 and cap==.35 else None;history=[]
    for step in range(1,25):
        total=0.;g=jnp.zeros_like(b)
        for batch in batches:
            loss,grad=vg(b,h,x,u,*batch);total+=float(loss);g+=grad
        total+=.001*float(jnp.sum(b*b));g+=.002*b
        if not np.isfinite(total) or not np.isfinite(np.asarray(g)).all():raise RuntimeError('Nonfinite gradient')
        b,mom,var=update(b,mom,var,g,jnp.asarray(step,dtype=jnp.float32));history.append(total)
    f=materialize(b);fields=np.asarray(f);drift=np.linalg.norm(fields-np.asarray(h),axis=1);sv=np.asarray(jnp.linalg.svd(b,compute_uv=False));raw=np.asarray(jnp.linalg.norm((x@b)@u.T,axis=-1))
    if not np.isfinite(fields).all() or drift.max()>L.RADIUS+1e-6 or abs(fields).max()>.500001:raise RuntimeError('Compile bound failure')
    result={'cap':cap,'seed':seed,'true_labels':seed==0,'stage_sha256':L.STAGE_SHA,'initial_sha256':L.INIT_SHA,'fit_lists_sha256':m['sha256'],'losses':history,'validation':validation(f),'baseline':baseline,'max_singular':float(sv.max()),
            'fraction_singular_near_cap':float(np.mean(sv>=.99*cap)),'fraction_unprojected_rows_at_radius':float(np.mean(raw>=L.RADIUS)),
            'mean_drift':float(drift.mean()),'max_drift':float(drift.max()),'max_field':float(abs(fields).max()),'seconds':time.monotonic()-started}
    out.mkdir(parents=True,exist_ok=True);np.savez(out/'map.npz',basis=basis,mu=mu,b=np.asarray(b))
    result['map_sha256']=E.sha(out/'map.npz')
    if seed==0:
        np.savez(out/'student.npz',ids=ids,fields=fields);result['student_sha256']=E.sha(out/'student.npz')
    (out/'done.json').write_text(json.dumps(result,indent=2));commit();return result


def compare(stage,results,draws=20000):
    data=L.load_stage(stage);anchors=data['val_anchors'];where={int(a):i for i,a in enumerate(anchors)}
    # Lexical connected components by positive endpoint identity, including shared substitute.
    parent={int(i):int(i) for i in np.unique(data['val_pos'])}
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for a,b in data['val_pos']:
        x,y=root(int(a)),root(int(b));parent[max(x,y)]=min(x,y)
    groups=defaultdict(list)
    for a in anchors:groups[root(int(a))].append(where[int(a)])
    groups=list(groups.values());truth={cap:np.array(results[(cap,0)]['validation']['rr']) for cap in CAPS}
    shuff={cap:np.stack([results[(cap,s)]['validation']['rr'] for s in SHUFFLE_SEEDS]) for cap in CAPS}
    effect=(truth[.70]-truth[.35])[None,:]-(shuff[.70]-shuff[.35]);point=float(effect.mean())
    rng=np.random.default_rng(4840);boot=np.empty(draws)
    for k in range(draws):
        ix=np.concatenate([np.array(groups[i]) for i in rng.integers(0,len(groups),size=len(groups))]);seeds=rng.integers(0,len(SHUFFLE_SEEDS),size=len(SHUFFLE_SEEDS))
        boot[k]=effect[np.ix_(seeds,ix)].mean()
    lo,hi=map(float,np.quantile(boot,[.025,.975]));baseline=results[(.35,0)]['baseline']['MRR10']
    return {'interaction':point,'L95':lo,'U95':hi,'clusters':len(groups),'draws':draws,'baseline':baseline,
            'true':{str(k):float(v.mean()) for k,v in truth.items()},'shuffle':{str(k):float(v.mean()) for k,v in shuff.items()},
            'advance':bool(lo>0 and truth[.70].mean()>baseline),'scope':'fixed step24, paired lexical validation anchors and shuffle seed bootstrap; historical panel closed'}
