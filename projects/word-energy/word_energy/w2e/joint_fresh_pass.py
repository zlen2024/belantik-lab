"""One fresh full-corpus pass, comparing signed score and joint affinity."""
from __future__ import annotations
import json
import math
import time
import numpy as np
from word_energy.w2e import plan_a as A,objective_alignment as O

SEED=1811
N=13_107_200
BATCH=2048


def prepare(source,directory,commit=lambda:None):
    directory.mkdir(parents=True,exist_ok=True)
    if A.sha(source)!=A.TRAIN_SHA:
        raise RuntimeError("Unexpected training dataset")
    with np.load(source,allow_pickle=False) as f:
        ids,count=f["ids"],f["count"]
    freq=count/count.sum()
    keep=np.ones_like(freq)
    active=freq>0
    keep[active]=np.minimum(1,np.sqrt(.001/freq[active])+.001/freq[active])
    noise=count.astype(np.float64)**.75
    cdf=np.cumsum(noise/noise.sum());cdf[-1]=1
    rng=np.random.default_rng(SEED)
    chunks=[]
    for w,v in A.batches(ids,keep,rng):
        negative=np.searchsorted(cdf,rng.random((len(w),5))).astype(np.int32)
        chunks.append(np.column_stack((w,v,negative)).astype(np.int32))
    pool=np.concatenate(chunks);del chunks
    if len(pool)<N:raise RuntimeError("Insufficient full-corpus positives")
    selected=np.random.default_rng([SEED,713]).choice(len(pool),N,replace=False)
    data=pool[selected]
    available=len(pool);del pool
    path=directory/"pairs.npy";np.save(path,data,allow_pickle=False)
    center=np.bincount(data[:,0],minlength=len(count));context=np.bincount(data[:,1],minlength=len(count))
    ids_active=np.flatnonzero(count>0)
    groups=np.array_split(ids_active[np.argsort(count[ids_active],kind="stable")],3)
    manifest={"seed":SEED,"source_sha256":A.TRAIN_SHA,"pairs_sha256":A.sha(path),
        "pairs":N,"pool_pairs":available,"unique_centers":int((center>0).sum()),
        "unique_contexts":int((context>0).sum()),"center_median":float(np.median(center)),
        "context_median":float(np.median(context)),"self_positive":int((data[:,0]==data[:,1]).sum()),
        "positive_negative_collisions":int((data[:,1,None]==data[:,2:]).sum()),
        "strata":[{"types":len(g),"center_coverage":float((center[g]>0).mean()),
                   "context_coverage":float((context[g]>0).mean())} for g in groups]}
    A.atomic_json(directory/"manifest.json",manifest)
    commit();return manifest


def train(directory,checkpoint,out,arm,commit=lambda:None):
    import jax
    import jax.numpy as jnp
    if arm not in ("F0","F1") or A.sha(checkpoint)!=O.A0_SHA:
        raise RuntimeError("Invalid arm or initial checkpoint")
    out.mkdir(parents=True,exist_ok=True)
    if (out/"done.json").exists():
        raise RuntimeError("Immutable completed arm")
    manifest=json.loads((directory/"manifest.json").read_text())
    path=directory/"pairs.npy"
    if A.sha(path)!=manifest["pairs_sha256"]:raise RuntimeError("Manifest SHA mismatch")
    data=np.load(path,allow_pickle=False,mmap_mode="r")
    if data.shape!=(N,7) or data.dtype!=np.int32:raise RuntimeError("Pair shape mismatch")
    with np.load(checkpoint,allow_pickle=False) as f:
        h=jnp.asarray(f["fields"]);old_bias=float(f["bias"])
    lam=jnp.asarray(A.couplings(128))
    def score(a,b):
        return A.score(a,b,lam) if arm=="F0" else O.joint_score(a,b)
    bias=O.calibrate(h,data[:BATCH,0],data[:BATCH,1:],score)
    initial_bias=float(bias)
    @jax.jit(donate_argnums=(0,))
    def step(h,b,w,v):
        def loss(a,c,b):
            logits=score(a[:,None,:],c)+b
            return (jax.nn.softplus(-logits[:,0])+jax.nn.softplus(logits[:,1:]).sum(axis=1)).sum()
        loss,(da,dc,db)=jax.value_and_grad(loss,argnums=(0,1,2))(h[w],h[v],b)
        return h.at[w].add(-.02*da).at[v].add(-.02*dc),b-.02*db/BATCH,loss
    total=0.;history=[];started=time.monotonic()
    for i in range(0,N,BATCH):
        batch=data[i:i+BATCH]
        h,bias,loss=step(h,bias,batch[:,0],batch[:,1:])
        total+=float(loss)
        if not math.isfinite(total):raise RuntimeError("Nonfinite loss")
        if (i+BATCH)%(N//4)==0:
            rec={"pairs":i+BATCH,"loss":total/(i+BATCH),"seconds":time.monotonic()-started}
            history.append(rec);print("TRAIN",arm,rec,flush=True)
    fields=np.asarray(h)
    if not np.isfinite(fields).all() or not np.isfinite(float(bias)):raise RuntimeError("Nonfinite checkpoint")
    path=out/"final.npz"
    np.savez(path,fields=fields,bias=np.asarray(bias),lam=np.asarray(lam))
    result={"arm":arm,"pairs":N,"seed":SEED,"initial_sha256":O.A0_SHA,"checkpoint_sha256":A.sha(path),
            "pair_manifest_sha256":manifest["pairs_sha256"],"inherited_bias":old_bias,
            "initial_bias":initial_bias,"final_bias":float(bias),"loss":total/N,"history":history,
            "seconds":time.monotonic()-started,"device":jax.devices()[0].device_kind,"jax":jax.__version__}
    A.atomic_json(out/"done.json",result);commit()
    return result
