"""Exact check of joint-affinity gradients and implementation on real A0 rows."""
import itertools
from pathlib import Path
import sys
import numpy as np
from scipy.special import logsumexp

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from word_energy.w2e import objective_alignment as O, plan_a
import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64",True)

states=np.asarray(list(itertools.product((-1.,1.),repeat=7)))
leaves,selector=states[:,:6],states[:,-1]
features=np.column_stack([leaves,leaves*selector[:,None],selector])

def brute(row):
    h,j,a=plan_a.unpack(row,128)
    result=0.;mom=np.zeros(275)
    for b in range(21):
        f=np.r_[h[b],j[b],a[b]]
        logs=features@f
        z=logsumexp(logs)
        result+=z
        i=np.r_[np.arange(6*b,6*b+6),128+np.arange(6*b,6*b+6),254+b]
        mom[i]=np.exp(logs-z)@features
    free=row[126:128]
    result+=np.logaddexp(free,-free).sum()
    mom[126:128]=np.tanh(free)
    return result,mom

def main():
    rng=np.random.default_rng(1808)
    rows=rng.normal(0,.4,(4,275))
    checkpoint=ROOT/"experiments/w2e/plan_a_v1/seed17/A0/final.npz"
    if plan_a.sha(checkpoint)!=O.A0_SHA:raise RuntimeError("A0 SHA mismatch")
    with np.load(checkpoint) as f:
        real=f["fields"][rng.choice(len(f["fields"]),4,replace=False)].astype(np.float64)
    for data in (rows,real):
        a,b=data[0],data[1]
        la,ma=brute(a);lb,mb=brute(b);lc,mc=brute((a+b)/2)
        value,(ga,gb)=jax.value_and_grad(O.joint_score,argnums=(0,1))(a,b)
        err=max(abs(float(value)-(lc-(la+lb)/2)),np.max(np.abs(ga-(mc-ma)/2)),
                np.max(np.abs(gb-(mc-mb)/2)))
        assert err<1e-10,err
        assert abs(float(O.joint_score(a,a)))<1e-10
        assert float(value)<=1e-10 and abs(float(value-O.joint_score(b,a)))<1e-10
        np.testing.assert_allclose(O.joint_similarity(data,[0])[0],np.asarray(O.joint_score(a,data)),atol=1e-10)
        f32=float(O.joint_score(a.astype(np.float32),b.astype(np.float32)))
        assert abs(f32-float(value))<5e-4
        print("exact/gradient/readout error",err,"float32 error",abs(f32-float(value)),flush=True)
    h=jnp.asarray(rows)
    w=jnp.asarray([0,0,1]);v=jnp.asarray([[1,2,1,3,1,0],[2,1,0,3,2,1],[0,0,1,2,3,0]])
    q=jnp.asarray(.5)
    def loss(a,b,q):
        logits=O.joint_score(a[:,None,:],b)+q
        return (jax.nn.softplus(-logits[:,0])+jax.nn.softplus(logits[:,1:]).sum(axis=1)).sum()
    whole,d_whole=jax.value_and_grad(lambda x:loss(x[w],x[v],q))(h)
    gathered,(da,db)=jax.value_and_grad(lambda a,b:loss(a,b,q),argnums=(0,1))(h[w],h[v])
    d_scatter=jnp.zeros_like(h).at[w].add(da).at[v].add(db)
    np.testing.assert_allclose(whole,gathered,atol=1e-10)
    np.testing.assert_allclose(d_whole,d_scatter,atol=1e-10)
    print("repeated-token scatter passed")
    print("all fixtures passed")
if __name__=="__main__": main()
