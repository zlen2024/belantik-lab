"""Critic 3 helpers. OLD v1 data only: fit_pairs, noise, dev_*. Never touches sgns_scale_v1/runs/data.npz."""
import sys, time, json
from pathlib import Path
HERE=Path(__file__).resolve().parent; EXP=HERE.parents[1]/"experiments/w2e/sgns_scale_v1"; sys.path.insert(0,str(EXP))
import numpy as np, jax, jax.numpy as jnp, rw, rw_fast as F, train_many as TM, blocks as B
z=np.load(EXP.parent/"sgns_spin_v1/runs/data.npz"); FIT,NOISE=z["fit_pairs"],z["noise"]
_r=np.random.default_rng(0); _i=np.sort(_r.choice(len(z["dev_pairs"]),min(60000,len(z["dev_pairs"])),replace=False)); DP,DN=z["dev_pairs"][_i],z["dev_neg"][_i]
def gain(e,arm="wheel",K=.5):
    s=jax.jit((lambda a,b:(a*b).sum(-1)) if arm=="w2v" else (lambda a,b:rw.readout(a,b,K,4))); q=lambda c:np.asarray(s(jnp.asarray(e[0][DP[:,0]]),jnp.asarray(e[1][c])))
    p=q(DP[:,1]); return float(np.mean([((p>n)+.5*(p==n)).mean() for n in (q(DN[:,k]) for k in range(DN.shape[1]))])-.5)
