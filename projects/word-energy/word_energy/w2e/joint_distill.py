"""Listwise transfer into a standalone tied Ising joint-affinity embedding."""
from __future__ import annotations
import hashlib
import json
import math
import time
from pathlib import Path
import numpy as np
from scipy.special import logsumexp

from word_energy.w2e import plan_a as A,objective_alignment as O

COMMON=149459
CANDIDATES=96
BATCH=256
PASSES=4
MINE_BATCH=256
TEACHER_STAGE_SHA="f21bb5e73782e07eb4ec804552439fbaf78daf7ee3699623782025c526ced7a3"


def softmax(scores,temp):
    z=scores.astype(np.float64)/temp
    return np.exp(z-logsumexp(z,axis=-1,keepdims=True))


def entropy(p):
    return -np.sum(p*np.log(np.maximum(p,1e-300)),axis=-1)


def fit_temperature(scores):
    target=math.log(16)
    lo,hi=-12.,12.
    if not entropy(softmax(scores,math.exp(lo))).mean()<target<entropy(softmax(scores,math.exp(hi))).mean():
        raise RuntimeError("Entropy calibration not bracketed")
    for _ in range(60):
        mid=(lo+hi)/2
        if entropy(softmax(scores,math.exp(mid))).mean()<target:lo=mid
        else:hi=mid
    temp=math.exp((lo+hi)/2)
    achieved=float(entropy(softmax(scores,temp)).mean())
    if abs(achieved-target)>1e-6:raise RuntimeError("Temperature calibration failed")
    return temp,achieved


def teacher_load(path):
    if A.sha(path)!=TEACHER_STAGE_SHA:raise RuntimeError("Teacher stage hash mismatch")
    with np.load(path,allow_pickle=False) as f:
        ids,vectors=f["ids"],f["vectors"]
    if ids.shape!=(COMMON,) or vectors.shape!=(COMMON,300) or not np.all(np.diff(ids)>0):
        raise RuntimeError("Invalid staged teacher")
    return ids,vectors


def candidates_union(w,a,seed=1812):
    rng=np.random.default_rng(seed)
    n=len(w)
    result=np.empty((n,CANDIDATES),dtype=np.int32)
    overlap=np.empty(n,dtype=np.int32)
    for i,(wi,ai) in enumerate(zip(w,a)):
        chosen=list(dict.fromkeys([int(x) for x in wi]+[int(x) for x in ai]))
        overlap[i]=64-len(chosen)
        used=set(chosen);used.add(i)
        if i in chosen:raise RuntimeError("Self in mined neighbors")
        while len(chosen)<CANDIDATES:
            for item in rng.integers(n,size=CANDIDATES-len(chosen)+8):
                item=int(item)
                if item not in used:
                    used.add(item);chosen.append(item)
                    if len(chosen)==CANDIDATES:break
        result[i]=chosen
    return result,overlap


def mine(teacher,checkpoint,out,commit=lambda:None):
    import itertools
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_default_matmul_precision","highest")
    if A.sha(checkpoint)!=O.A0_SHA:raise RuntimeError("Wrong A0")
    out.mkdir(parents=True,exist_ok=True)
    if (out/"manifest.json").exists():raise RuntimeError("Immutable mining artifact")
    common,vec=teacher_load(teacher)
    with np.load(checkpoint,allow_pickle=False) as f:
        rows=np.ascontiguousarray(f["fields"][common])
    h=jnp.asarray(rows);w=jnp.asarray(vec)
    visible,j,selector=A.unpack(h,128)
    states=jnp.asarray(list(itertools.product((-1.,1.),repeat=7)),dtype=h.dtype)
    leaves=states[:,:6];s=states[:,-1]
    @jax.jit
    def probabilities(a,b,c):
        logw=a@leaves.T+(b@leaves.T)*s+c[:,None]*s
        return jnp.exp(.5*jax.nn.log_softmax(logw,axis=-1))
    tables=jnp.stack([probabilities(visible[:,b,:],j[:,b,:],selector[:,b]) for b in range(21)])
    free=h[:,126:128]
    free_tables=jnp.exp(.5*jax.nn.log_softmax(free[:,:,None]*jnp.array([-1.,1.],dtype=h.dtype),axis=-1))
    n=len(rows)

    @jax.jit
    def nearest_joint(tables,free_tables,query):
        accumulator=jnp.zeros((len(query),n),dtype=jnp.float32)
        def block(i,acc):
            p=tables[i]
            return acc+jnp.log(jnp.maximum(p[query]@p.T,1e-30))
        accumulator=jax.lax.fori_loop(0,21,block,accumulator)
        for i in range(2):
            p=free_tables[:,i,:]
            accumulator+=jnp.log(jnp.maximum(p[query]@p.T,1e-30))
        accumulator=accumulator.at[jnp.arange(len(query)),query].set(-jnp.inf)
        return jax.lax.top_k(accumulator,32)[1]

    @jax.jit
    def nearest_word(w,query):
        scores=w[query]@w.T
        scores=scores.at[jnp.arange(len(query)),query].set(-jnp.inf)
        return jax.lax.top_k(scores,32)[1]
    topa=np.empty((n,32),dtype=np.int32);topw=np.empty_like(topa)
    start=time.monotonic()
    for start_id in range(0,n,MINE_BATCH):
        query=np.arange(start_id,min(start_id+MINE_BATCH,n),dtype=np.int32)
        size=len(query);query=np.pad(query,(0,MINE_BATCH-size))
        topa[start_id:start_id+size]=np.asarray(nearest_joint(tables,free_tables,query))[:size]
        topw[start_id:start_id+size]=np.asarray(nearest_word(w,query))[:size]
        if start_id%(MINE_BATCH*64)==0:
            print("MINING",start_id,n,"seconds",time.monotonic()-start,flush=True)
    del tables,free_tables
    probes=np.random.default_rng(1813).choice(n,32,replace=False)
    a_scores=O.joint_similarity(rows,probes)
    w_scores=vec[probes]@vec.T
    oracle_a=[];oracle_w=[]
    all_ids=np.arange(n)
    for k,probe in enumerate(probes):
        a_scores[k,probe]=-np.inf;w_scores[k,probe]=-np.inf
        oracle_a.append(np.lexsort((all_ids,-a_scores[k]))[:32])
        oracle_w.append(np.lexsort((all_ids,-w_scores[k]))[:32])
    recall_a=float(np.mean([len(set(x)&set(y))/32 for x,y in zip(oracle_a,topa[probes])]))
    recall_w=float(np.mean([len(set(x)&set(y))/32 for x,y in zip(oracle_w,topw[probes])]))
    if min(recall_a,recall_w)<.99:raise RuntimeError(f"Mining parity failed {recall_a} {recall_w}")
    del a_scores,w_scores
    lists,overlap=candidates_union(topw,topa)
    ascores=np.empty((n,CANDIDATES),dtype=np.float32);wscores=np.empty_like(ascores)
    @jax.jit
    def list_scores(h,w,q,c):
        return O.joint_score(h[q,None,:],h[c]),jnp.sum(w[q,None,:]*w[c],axis=-1)
    for start_id in range(0,n,MINE_BATCH):
        q=np.arange(start_id,min(start_id+MINE_BATCH,n))
        size=len(q);c=lists[q]
        q=np.pad(q,(0,MINE_BATCH-size));c=np.pad(c,((0,MINE_BATCH-size),(0,0)))
        av,wv=map(np.asarray,list_scores(h,w,q,c))
        ascores[start_id:start_id+size]=av[:size];wscores[start_id:start_id+size]=wv[:size]
    calibration=np.random.default_rng(1813).choice(n,2048,replace=False)
    ta,ea=fit_temperature(ascores[calibration]);tw,ew=fit_temperature(wscores[calibration])
    targets=np.empty_like(ascores)
    for start_id in range(0,n,8192):
        stop=min(start_id+8192,n)
        targets[start_id:stop]=.5*(softmax(ascores[start_id:stop],ta)+softmax(wscores[start_id:stop],tw))
    if not np.isfinite(targets).all() or np.max(np.abs(targets.sum(axis=1)-1))>2e-6:
        raise RuntimeError("Teacher target normalization failed")
    path=out/"lists.npz"
    np.savez(path,ids=common,candidates=common[lists],targets=targets,a_logits=ascores)
    exposure=np.bincount(lists.ravel(),minlength=n)
    result={"common":n,"candidates":CANDIDATES,"teacher_stage_sha256":TEACHER_STAGE_SHA,
            "initial_checkpoint_sha256":O.A0_SHA,"lists_sha256":A.sha(path),
            "mean_overlap":float(overlap.mean()),"mean_random_fill":float(32+overlap.mean()),
            "max_candidate_exposure":int(exposure.max()),"median_candidate_exposure":float(np.median(exposure)),
            "min_candidate_exposure":int(exposure.min()),"parity_recall_A":recall_a,"parity_recall_W":recall_w,
            "T_A":ta,"T_W":tw,"entropy_A":ea,"entropy_W":ew,"seconds":time.monotonic()-start,
            "device":jax.devices()[0].device_kind,"jax":jax.__version__}
    A.atomic_json(out/"manifest.json",result);commit();return result


def list_loss(rows_q,rows_c,targets,mask,temp):
    import jax
    logits=O.joint_score(rows_q[:,None,:],rows_c)/temp
    return -(targets*jax.nn.log_softmax(logits,axis=-1)).sum(axis=-1).dot(mask)


def make_step(temp):
    import jax
    import jax.numpy as jnp
    @jax.jit(donate_argnums=(0,))
    def step(h,w,v,target,mask):
        loss,(dq,dk)=jax.value_and_grad(list_loss,argnums=(0,1))(h[w],h[v],target,mask,temp)
        g=jnp.zeros_like(h).at[w].add(dq).at[v].add(dk)
        norm=jnp.linalg.norm(g,axis=1)
        factor=jnp.minimum(1.,(1/temp)/jnp.maximum(norm,1e-20))
        active=(norm>0).sum()
        clipped=(factor<1.).sum()
        return h-.02*temp*(g*factor[:,None]),loss,clipped,active
    return step


def train(source,checkpoint,out,commit=lambda:None):
    import jax
    import jax.numpy as jnp
    if A.sha(checkpoint)!=O.A0_SHA:raise RuntimeError("Incorrect initial student")
    manifest=json.loads((source/"manifest.json").read_text())
    if A.sha(source/"lists.npz")!=manifest["lists_sha256"]:
        raise RuntimeError("Distillation artifact hash mismatch")
    with np.load(source/"lists.npz",allow_pickle=False) as f:
        ids,candidates,targets,teacher_a=f["ids"],f["candidates"],f["targets"],f["a_logits"]
    if ids.shape!=(COMMON,) or candidates.shape!=(COMMON,CANDIDATES) or targets.shape!=candidates.shape:
        raise RuntimeError("Invalid training lists")
    with np.load(checkpoint,allow_pickle=False) as f:
        initial=f["fields"];bias=f["bias"];lam=f["lam"]
    temp=float(manifest["T_A"])
    h=jnp.asarray(initial)
    probe=np.arange(256)
    student_a=np.asarray(O.joint_score(h[ids[probe],None,:],h[candidates[probe]]))
    error=float(np.max(np.abs(student_a-teacher_a[probe])))
    if error>1e-4:raise RuntimeError(f"Initial teacher/student score discrepancy {error}")
    del teacher_a
    entropy_sum=float(entropy(targets.astype(np.float64)).sum())
    step=make_step(temp)
    history=[];start=time.monotonic()
    for epoch in range(PASSES):
        order=np.random.default_rng([1814,epoch]).permutation(len(ids))
        total=0.;clips=0;active=0
        for lo in range(0,len(order),BATCH):
            ind=order[lo:lo+BATCH];n=len(ind)
            ind=np.pad(ind,(0,BATCH-n));mask=np.arange(BATCH)<n
            h,loss,c,a=step(h,ids[ind],candidates[ind],targets[ind],mask.astype(np.float32))
            total+=float(loss);clips+=int(c);active+=int(a)
        if not math.isfinite(total) or not np.isfinite(np.asarray(h)).all():raise RuntimeError("Nonfinite student")
        rec={"pass":epoch+1,"cross_entropy":total/len(ids),"KL":(total-entropy_sum)/len(ids),
             "clip_fraction":clips/max(active,1),"seconds":time.monotonic()-start}
        history.append(rec);print("STUDENT",json.dumps(rec),flush=True)
    fields=np.asarray(h)
    untouched=np.setdiff1d(np.arange(len(initial)),ids,assume_unique=True)
    if not np.array_equal(fields[untouched],initial[untouched]):raise RuntimeError("Unmatched student rows changed")
    out.mkdir(parents=True,exist_ok=True)
    path=out/"student.npz";np.savez(path,fields=fields,bias=bias,lam=lam)
    drift=np.linalg.norm(fields-initial,axis=1)
    result={"checkpoint_sha256":A.sha(path),"lists_sha256":manifest["lists_sha256"],
            "queries":len(ids)*PASSES,"score_pairs":len(ids)*PASSES*CANDIDATES,"T_student":temp,
            "initial_teacher_score_error":error,"unmatched_unchanged":len(untouched),
            "drift_mean":float(drift.mean()),"drift_max":float(drift.max()),"history":history,
            "seconds":time.monotonic()-start,"device":jax.devices()[0].device_kind,"jax":jax.__version__}
    A.atomic_json(out/"done.json",result);commit();return result
