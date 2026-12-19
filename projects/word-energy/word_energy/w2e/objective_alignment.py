"""Joint energy-distribution affinity and train-only shared-context positives."""
from __future__ import annotations
import json
import math
import time
from pathlib import Path

import numpy as np

from word_energy.w2e import plan_a

SEED=1808
N=1_048_576
PASSES=4
BATCH=2048
V=150_000
SPINS=128
ARMS=("O0","O1","O2")
A0_SHA="417c33a0059cd751fb44489fab76f4d1e86333d7666c914ffe8c68818d1e0a64"
PASS_SHA="ad7855044ef8103de1e154900cf6f74c980399e5e4edb1daf2e010581be708f1"


def partition_terms(rows):
    import jax.numpy as jnp
    import jax.scipy as jsp
    h,j,a=plan_a.unpack(rows,SPINS)
    sign=jnp.asarray([-1.,1.],dtype=rows.dtype)
    fields=h[...,None,:,:]+sign[:,None,None]*j[...,None,:,:]
    log_weights=sign[:,None]*a[...,None,:]+jnp.logaddexp(fields,-fields).sum(axis=-1)
    free=rows[...,126:128]
    return jnp.concatenate([jsp.special.logsumexp(log_weights,axis=-2),jnp.logaddexp(free,-free)],axis=-1)


def log_partition(rows):
    return partition_terms(rows).sum(axis=-1)


def joint_score(a,b):
    return (partition_terms((a+b)*.5)-.5*(partition_terms(a)+partition_terms(b))).sum(axis=-1)


def prepare(source,out,commit=lambda:None):
    import scipy.sparse as sp
    out.mkdir(parents=True,exist_ok=True)
    if plan_a.sha(source)!=PASS_SHA:
        raise RuntimeError("Unexpected Plan A pass1 manifest hash")
    data=np.load(source,mmap_mode="r",allow_pickle=False)
    if data.shape!=(13_107_200,7) or data.dtype!=np.int32:
        raise RuntimeError("Unexpected frozen source shape")
    counts=sp.coo_matrix((np.ones(len(data),dtype=np.int32),(data[:,0],data[:,1])),
                         shape=(V,V)).tocsr()
    row=np.asarray(counts.sum(axis=1)).ravel()
    col=np.asarray(counts.sum(axis=0)).ravel()
    nz=counts.tocoo()
    ppmi=np.maximum(np.log(nz.data.astype(np.float64)*len(data)/(row[nz.row].astype(np.float64)*col[nz.col])),0.)
    keep=(nz.data>=2)&(ppmi>0)&(nz.row!=nz.col)
    positive=sp.csr_matrix((ppmi[keep],(nz.row[keep],nz.col[keep])),shape=(V,V))
    csc=positive.tocsc()
    w,c=data[:,0],data[:,1]
    eligible=np.flatnonzero((w!=c)&(np.diff(csc.indptr)[c]>=2)&(np.asarray(positive[w,c]).ravel()>0))
    if len(eligible)<N:
        raise RuntimeError(f"Only {len(eligible)} eligible positives")
    rng=np.random.default_rng(SEED)
    selected=rng.choice(eligible,N,replace=False)
    samples=np.asarray(data[selected]).copy()
    w,c=samples[:,0],samples[:,1]
    # CSC keys sorted by column and then row. Exclude the selected center exactly.
    col_ids=np.repeat(np.arange(V,dtype=np.int64),np.diff(csc.indptr))
    keys=col_ids*V+csc.indices.astype(np.int64)
    own=np.searchsorted(keys,c.astype(np.int64)*V+w)
    if not np.array_equal(keys[own],c.astype(np.int64)*V+w):
        raise RuntimeError("Center/context not in positive-PMI edge list")
    prefix=np.r_[0.,np.cumsum(csc.data,dtype=np.float64)]
    start=prefix[csc.indptr[c]]
    end=prefix[csc.indptr[c+1]]
    ownlo,ownhi=prefix[own],prefix[own+1]
    u=rng.random(N)*(end-start-ownhi+ownlo)+start
    u=np.where(u>=ownlo,u+ownhi-ownlo,u)
    u=np.minimum(u,np.nextafter(end,start))
    chosen=np.searchsorted(prefix,u,side="right")-1
    peer=csc.indices[chosen].astype(np.int32)
    if np.any(peer==w) or np.any(peer==c) or np.any(chosen<csc.indptr[c]) or np.any(chosen>=csc.indptr[c+1]):
        raise RuntimeError("Invalid peer sample")
    path=out/"pairs.npz"
    np.savez(path,observed=samples,peer=peer)
    result={"seed":SEED,"source_sha256":PASS_SHA,"pairs_sha256":plan_a.sha(path),
            "eligible_events":len(eligible),"ppmi_edges":int(positive.nnz),"selected":N,
            "unique_centers":int(len(np.unique(w))),"unique_observed":int(len(np.unique(c))),
            "unique_peers":int(len(np.unique(peer))),
            "peer_equals_observed":int((peer==c).sum()),"observed_top_target_count":int(np.bincount(c).max()),
            "peer_top_target_count":int(np.bincount(peer).max()),
            "observed_median_corpus_count":float(np.median(col[c])),
            "peer_median_corpus_count":float(np.median(row[peer])),
            "observed_negative_collisions":int((samples[:,2:]==c[:,None]).sum()),
            "peer_negative_collisions":int((samples[:,2:]==peer[:,None]).sum())}
    plan_a.atomic_json(out/"manifest.json",result)
    commit()
    return result


def calibrate(rows,w,v,score):
    import jax.numpy as jnp
    from scipy.special import expit
    logits=np.asarray(score(rows[w[:,None]],rows[v]),dtype=np.float64)
    lo,hi=-float(logits.max())-20.,-float(logits.min())+20.
    for _ in range(60):
        mid=(lo+hi)/2
        if expit(logits+mid).mean()>1/6:hi=mid
        else:lo=mid
    return jnp.asarray((lo+hi)/2,dtype=jnp.float32)


def train(source,checkpoint,out,arm,commit=lambda:None):
    import jax
    import jax.numpy as jnp
    if arm not in ARMS or plan_a.sha(checkpoint)!=A0_SHA:
        raise RuntimeError("Wrong arm or checkpoint")
    out.mkdir(parents=True,exist_ok=True)
    if (out/"done.json").exists():
        raise RuntimeError("Immutable completed run")
    manifest=json.loads((source/"manifest.json").read_text())
    if plan_a.sha(source/"pairs.npz")!=manifest["pairs_sha256"]:
        raise RuntimeError("Training pair identity mismatch")
    with np.load(source/"pairs.npz",allow_pickle=False) as f:
        data=f["observed"].copy()
        if arm=="O2":data[:,1]=f["peer"]
    if data.shape!=(N,7):raise RuntimeError("Wrong data size")
    with np.load(checkpoint,allow_pickle=False) as f:
        h=jnp.asarray(f["fields"])
        q=jnp.asarray(f["bias"])
    lam=jnp.asarray(plan_a.couplings(SPINS))
    def score(a,b):
        return plan_a.score(a,b,lam) if arm=="O0" else joint_score(a,b)
    inherited_bias=float(q)
    q=calibrate(h,data[:BATCH,0],data[:BATCH,1:],score)
    initial_bias=float(q)
    @jax.jit(donate_argnums=(0,))
    def step(h,q,w,v):
        def loss(a,b,q):
            logits=score(a[:,None,:],b)+q
            return (jax.nn.softplus(-logits[:,0])+jax.nn.softplus(logits[:,1:]).sum(axis=1)).sum()
        loss,(da,db,dq)=jax.value_and_grad(loss,argnums=(0,1,2))(h[w],h[v],q)
        return h.at[w].add(-.02*da).at[v].add(-.02*db),q-.02*dq/BATCH,loss
    history=[]
    start=time.monotonic()
    for epoch in range(PASSES):
        order=np.random.default_rng([SEED,epoch]).permutation(N)
        total=0.
        for i in range(0,N,BATCH):
            batch=data[order[i:i+BATCH]]
            h,q,l=step(h,q,batch[:,0],batch[:,1:])
            total+=float(l)
        if not math.isfinite(total) or not np.isfinite(np.asarray(h)).all():
            raise RuntimeError("Nonfinite model")
        history.append({"pass":epoch+1,"loss":total/N,"seconds":time.monotonic()-start})
        print("TRAIN",arm,history[-1],flush=True)
    final=out/"final.npz"
    np.savez(final,fields=np.asarray(h),bias=np.asarray(q),lam=np.asarray(lam))
    info={"arm":arm,"pairs":N*PASSES,"inherited_bias":inherited_bias,"initial_bias":initial_bias,"final_bias":float(q),"history":history,
          "checkpoint_sha256":plan_a.sha(final),"pair_manifest_sha256":manifest["pairs_sha256"],
          "device":jax.devices()[0].device_kind,"jax":jax.__version__,"seconds":time.monotonic()-start}
    plan_a.atomic_json(out/"done.json",info)
    commit()
    return info


def joint_similarity(rows,anchors):
    import itertools
    from scipy.special import logsumexp
    h,j,a=plan_a.unpack(rows,128)
    states=np.asarray(list(itertools.product((-1.,1.),repeat=7)),dtype=rows.dtype)
    leaves,selector=states[:,:6],states[:,-1]
    result=np.zeros((len(anchors),len(rows)),dtype=np.float64)
    for block in range(21):
        score=h[:,block]@leaves.T+(j[:,block]@leaves.T)*selector+a[:,block,None]*selector
        prob=np.exp(.5*(score-logsumexp(score,axis=-1,keepdims=True)))
        result+=np.log(np.maximum(prob[anchors]@prob.T,1e-30))
    x=rows[:,126:128].astype(np.float64)
    y=x[anchors,None,:]
    return result+(np.logaddexp((x+y)/2,-(x+y)/2)-.5*np.logaddexp(x,-x)-.5*np.logaddexp(y,-y)).sum(axis=-1)
