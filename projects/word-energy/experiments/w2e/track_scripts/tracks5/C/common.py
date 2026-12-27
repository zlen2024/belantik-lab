import sys, json, time, os; from pathlib import Path
P = Path("C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy"); O = P/".tmp/tracks5/C"; sys.path[:0] = [str(O), str(P/".tmp/tracks5/plan"), str(P/"experiments/w2e/sgns_distill_v1")]
import distill as d, big, numpy as np, jax, jax.numpy as jnp; from big import rw, F, eng, c
import pool
un = d.unit; rk = lambda v: np.argsort(np.argsort(v))
def teacher():
    f = O/"teacher.npy"
    if not f.exists():      # plan default: gnews + v3 + .7 wide, rank 300, power .5 (as plan/stu.py with TW=300,.5)
        z = np.load(P/".tmp/tracks5/plan/T.npz"); ok = z["gnews_ok"]>0; X = [un(z[k].astype(np.float32)) for k in ("gnews","v3","wide")]
        W = X[2]; X[0][~ok] = un(W[~ok]@np.linalg.solve(W[ok].T@W[ok]+np.eye(900), W[ok].T@X[0][ok])); X = np.concatenate([un(x-x.mean(0))*a for x,a in zip(X,(1,1,.7))],1); X = un(X-X.mean(0))
        u,s,_ = np.linalg.svd(X-X.mean(0), full_matrices=False); np.save(f, (u[:,:300]*s[:300]**.5).astype(np.float16))
    return np.load(f).astype(np.float32)
CF = dict(d.DEF, V=5000, D=96, tau=2, K=1.25)
def T(cf, X=None): X = teacher()[:cf["V"]] if X is None else X; return d.Teacher(X, np.ones(len(X), bool), cf)
def exact_err(h, g, y, K): M = h.shape[1]//c; P = rw.marginals(rw.log_R(h,g,c)+rw.field_f(M,K),K); return P, 8*P.sum(1)-M*y
def exact_diff(h, g, S): a,b,t = jnp.tanh(h),jnp.tanh(g),np.tanh(rw.J); z = 1+t*a*b; return S*jnp.concatenate([(a+t*b)/z-a,(b+t*a)/z-b],1)
