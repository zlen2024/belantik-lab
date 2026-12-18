"""Cheap exact controls for batch and full-corpus training exposure."""
import json,time
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/"experiments/w2e/corpus103/w2e_scale_train.npz"
image=(modal.Image.from_id("im-XBsJotZ03hrX4GP5jLMTWO")
       .add_local_file(ROOT/"word_energy/__init__.py","/root/word_energy/__init__.py")
       .add_local_dir(ROOT/"word_energy/w2e","/root/word_energy/w2e",ignore=["**/__pycache__/**"])
       .add_local_file(SOURCE,"/input/train.npz"))
volume=modal.Volume.from_name("word2energy-wt103-scale")
app=modal.App("word2energy-recipe-control")
@app.function(image=image,gpu="L4",cpu=2,memory=8192,timeout=900,retries=0,volumes={"/results":volume})
def run():
    import hashlib
    import jax,jax.numpy as jnp,numpy as np
    from word_energy.w2e.scale_independent import batches,LAMBDA
    from word_energy.w2e.scale_selector import score
    source=Path("/input/train.npz")
    def sha(path):
        with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
    checkpoint=Path("/results/selector_128_s17_295ca5d31b73/fields.npz")
    assert sha(source)=="295ca5d31b739e9c780ef356deef21c478ed50faf8817c17cf8051ee0c3cfee3"
    assert sha(checkpoint)=="1a2572a94c0c46dcfbf5b4ec260298e0ffe0d467f4d87457ee3b7c65110fefb5"
    out=Path("/results/w2e_recipe_s1803")
    out.mkdir(exist_ok=True)
    with np.load(source) as f: ids,count=f["ids"],f["count"]
    freq=count/count.sum(); keep=np.ones_like(freq); positive=freq>0
    keep[positive]=np.minimum(1,np.sqrt(.001/freq[positive])+.001/freq[positive])
    noise=count.astype(np.float64)**.75; cdf=np.cumsum(noise/noise.sum());cdf[-1]=1
    rng=np.random.default_rng(1803)
    packed=[]
    for w,v in batches(ids,keep,rng):
        neg=np.searchsorted(cdf,rng.random((len(w),5))).astype(np.int32)
        packed.append(np.column_stack([w,v,neg]).astype(np.int32))
    pool=np.concatenate(packed);del packed
    n=4194304; B=2048
    spread=np.random.default_rng(1806).choice(len(pool),size=n,replace=False)
    with np.load(checkpoint) as f: original=jnp.asarray(f["fields"]);bias=jnp.asarray(f["bias"])
    def update(h,q,w,v):
        def loss(a,b,q):
            logits=score(a[:,None,:],b,LAMBDA)+q
            return (jax.nn.softplus(-logits[:,0])+jax.nn.softplus(logits[:,1:]).sum(axis=1)).sum()
        loss,(dw,dv,db)=jax.value_and_grad(loss,argnums=(0,1,2))(h[w],h[v],q)
        return h.at[w].add(-.02*dw).at[v].add(-.02*dv),q-.02*db/B,loss
    step=jax.jit(update,donate_argnums=(0,))
    result={"pairs":n,"pool_pairs":len(pool),"seed":1803,"spread_seed":1806,"batch":B,"rate":.02,"arms":{}}
    for name,selected in (("prefix",np.arange(n)),("spread",spread)):
        data=pool[selected];h=original.copy();q=bias;total=0.; t0=time.monotonic()
        for lo in range(0,n,B):
            batch=data[lo:lo+B]
            h,q,l=step(h,q,batch[:,0],batch[:,1:]);total+=float(l)
        rows=np.asarray(h)
        assert np.isfinite(rows).all() and np.isfinite(total)
        record={"loss":total/n,"seconds":time.monotonic()-t0,"unique_centers":int(len(np.unique(data[:,0]))),
                "unique_positive_targets":int(len(np.unique(data[:,1]))),
                "prefix_first_sha256":hashlib.sha256(data[:B].tobytes()).hexdigest()}
        result["arms"][name]=record
        np.savez(out/f"{name}.npz",fields=rows,bias=np.asarray(q),lam=LAMBDA)
        print(name,json.dumps(record),flush=True)
        volume.commit()
    (out/"done.json").write_text(json.dumps(result,indent=2))
    volume.commit()
    return result
@app.local_entrypoint()
def main():
    call=run.spawn();print("FUNCTION_CALL",call.object_id,flush=True); print(json.dumps(call.get()),flush=True)
