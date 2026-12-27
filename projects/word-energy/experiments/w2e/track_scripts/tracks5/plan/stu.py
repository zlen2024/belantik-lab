"""exact-gradient student probes on 5,000 words (4,500 frequent + dev words). rule own | pool (hub-mean error)."""
import sys, json, time; from pathlib import Path
P = Path("C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy"); O = P/".tmp/tracks5/plan"; sys.path[:0] = [str(O), str(P/"experiments/w2e/sgns_distill_v1")]
import distill as d, numpy as np, tch; from tch import un
if any("surr" in a for a in sys.argv): import sur, big; big.surr = sur.surr
z = np.load(O/"T.npz"); ok = z["gnews_ok"]>0; X = [un(z[k].astype(np.float32)) for k in ("gnews","v3","wide")]
W = X[2]; A = np.linalg.solve(W[ok].T@W[ok]+np.eye(900), W[ok].T@X[0][ok]); X[0][~ok] = un(W[~ok]@A)
X = np.concatenate([un(x-x.mean(0))*a for x,a in zip(X,(1,1,.7))],1); X = un(X-X.mean(0)); u,s,_ = np.linalg.svd(X-X.mean(0), full_matrices=False); X = (u[:,:500]*s[:500]).astype(np.float32); ok[:] = True
C0 = un(X-X.mean(0)); r = np.random.default_rng(5); a,b = r.choice(5000,(2,400000)); m = d.held(a,b)&(a!=b); a,b = a[m],b[m]; ct = (C0[a]*C0[b]).sum(1)
rk = lambda v: np.argsort(np.argsort(v))
def rep(n, E, t=0):
    E = un(E-E.mean(0)); c = (E[a]*E[b]).sum(1); q = tch.sc(E); f = d.fidelity(E, C0); top = ct > np.quantile(ct,.9)
    print(f"{n} | mturk {q[0]:.1f} simverb {q[1]:.1f} mean {np.mean(q):.1f} | rho rand {np.corrcoef(rk(c),rk(ct))[0,1]:.3f} top10% {np.corrcoef(rk(c[top]),rk(ct[top]))[0,1]:.3f} perword {f[0]:.3f} r10 {f[1]:.3f} | max {abs(E).max():.2f} {t:.0f}s", flush=True)
rep("teacher", C0); 
for D in (48,96,192): rep(f"PCA-{D} p.5", u[:,:D]*s[:D]**.5); rep(f"PCA-{D} p1", u[:,:D]*s[:D])
import os
if os.environ.get("TW"): k, pw = os.environ["TW"].split(","); X = (u[:,:int(k)]*s[:int(k)]**float(pw)).astype(np.float32); rep("TARGET = PCA "+os.environ["TW"], X)
t0 = time.time(); last = 0
for j in sys.argv[1:]:
    cf = dict(d.DEF, V=5000, tau=2, **{k:v for k,v in json.loads(j).items() if k!="tau"}); cf.update(json.loads(j))
    if time.time()-t0+last > 230: print("not run", j); continue
    t1 = time.time(); p,i = d.train(d.Teacher(X, ok, cf), cf); last = time.time()-t1; rep(j, d.fields(p,cf), last)
