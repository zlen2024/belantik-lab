"""How much can the gradient-slope check see? Slope of wrong gradients on the exact K=1 gradient (no sampling)."""
import sys; sys.path[:0]=["."]
import chain as C, rw, jax, jax.numpy as jnp, numpy as np
o=np.load("../sgns_spin_v1/runs/data.npz"); dp,noise=o["dev_pairs"],o["noise"]
for D,nme in ((24,"sampled_D24_K1.0_J1.0_lr.4_s012"),(48,"sampled_D48_K1.0_J1.0_lr.28_s012")):
    e=np.load(f"runs/many/{nme}.npz")["emb"][0]; N=20000; r=np.random.default_rng(3); w,x=dp[r.integers(0,len(dp),N)].T.copy(); neg=r.random(N)<5/6; x[neg]=r.choice(1000,neg.sum(),p=noise); h,g=jnp.asarray(e[0][w]),jnp.asarray(e[1][x]); lab=jnp.asarray(~neg,jnp.float32)
    ex=np.concatenate(rw.own_grad(1.,3)(None,h,g,lab),1)
    for n,G in (("own K=0",rw.own_grad(0.,3)),("P=1/6 constant",rw.blind_grad(1.,3))):
        b=np.concatenate(G(None,h,g,lab),1); print(D,n,"slope on exact K=1 %.3f, relative rms diff %.3f"%((b*ex).sum()/(ex**2).sum(),(((b-ex)**2).sum()/(ex**2).sum())**.5),flush=True)
