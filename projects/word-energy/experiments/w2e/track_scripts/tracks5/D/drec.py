"""Track D recipe probes, exact moments, V=5,000. python drec.py jobs.json : runs every config not yet in res.jsonl until ~280 s."""
import sys, json, time; t00=time.time(); from pathlib import Path
P = Path("C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy"); O = P/".tmp/tracks5/plan"; D_ = P/".tmp/tracks5/D"; sys.path[:0] = [str(O), str(P/"experiments/w2e/sgns_distill_v1")]
import distill as d, numpy as np, tch; from tch import un
B = d.big.B; OFF = B.OFFSET; f = D_/"tgt.npz"
if not f.exists():
    z = tch.z; ok = z["gnews_ok"]>0; X = [un(z[k].astype(np.float32)) for k in ("gnews","v3","wide")]
    W = X[2]; A = np.linalg.solve(W[ok].T@W[ok]+np.eye(900), W[ok].T@X[0][ok]); X[0][~ok] = un(W[~ok]@A)
    X = np.concatenate([un(x-x.mean(0))*a for x,a in zip(X,(1,1,.7))],1); X = un(X-X.mean(0)); u,s,_ = np.linalg.svd(X-X.mean(0), full_matrices=False)
    w = tch.w; ix = tch.ix; s0 = np.load(P/"experiments/w2e/sim9_v1/runs/src.npz")["words"].tolist(); q = np.load(P/"experiments/w2e/sim9_v1/runs/banned_pairs.npy")
    b = np.array([(ix[s0[i]], ix[s0[j]]) for i,j in q if s0[i] in ix and s0[j] in ix]); b.sort(1); dv = np.concatenate([np.stack([a,c],1) for a,c,_ in tch.Dv.values()]); dv.sort(1); code = np.unique(b[:,0]*5000+b[:,1]); print("banned", len(q), "inside V", len(code), "dev pairs covered", np.isin(dv[:,0]*5000+dv[:,1], code).mean())
    np.savez(f, C0=(u[:,:500]*s[:500]).astype(np.float32), X=(u[:,:300]*s[:300]**.5).astype(np.float32), ban=code)
z = np.load(f); C0 = un(z["C0"]-z["C0"].mean(0)); X = z["X"]; TX = un(X-X.mean(0)); BAN = z["ban"]; ok = np.ones(5000, bool); nb=[0,0]
r = np.random.default_rng(5); a,b = r.choice(5000,(2,400000)); m = d.held(a,b)&(a!=b); a,b = a[m],b[m]; rk = lambda v: np.argsort(np.argsort(v)); ct = rk((TX[a]*TX[b]).sum(1))
class T(d.Teacher):
    def draw(s, seed, q):
        w,x,y,m = super().draw(seed, q); lo,hi = np.minimum(w,x).astype(np.int64), np.maximum(w,x).astype(np.int64); g = np.isin(lo*5000+hi, BAN); nb[0]+=int((g&m).sum()); nb[1]+=g.size
        l,h = s.cf.get("ylo",0.), s.cf.get("yhi",1.); return [w,x,(8*l+(h-l)*y).astype(np.float32),m&~g]
DV = tch.Dv; cosv = lambda E: np.concatenate([(E[i]*E[j]).sum(1) for i,j,_ in DV.values()])
def rep(n, E, cf, t=0, extra=""):
    E = un(E-E.mean(0)); q = tch.sc(E); f1 = d.fidelity(E, TX); f0 = d.fidelity(E, C0); o = dict(cf=cf, n=n, mturk=q[0], simverb=q[1], mean=float(np.mean(q)), rho=float(np.corrcoef(rk((E[a]*E[b]).sum(1)),ct)[0,1]), pw=f1[0], r10=f1[1], r10_raw=f0[1], sec=round(t), cos=np.round(cosv(E),5).tolist())
    print(f"{n} | mturk {q[0]:.1f} simverb {q[1]:.1f} MEAN {np.mean(q):.1f} | flat target rho {o['rho']:.3f} r10 {f1[1]:.3f} | raw r10 {f0[1]:.3f} | {extra} {t:.0f}s", flush=True); return o
if __name__ == "__main__":
    R = D_/"res.jsonl"; done = {json.loads(l)["n"] for l in open(R)} if R.exists() else set()
    if "target" not in done:
        u = z["C0"]; s = np.linalg.norm(u, axis=0); L = [rep("teacher raw", C0, {}), rep("target", X, {})]+[rep(f"PCA-{k} p{p}", u[:,:k]*s[:k]**(p-1), {}) for k in (96,144) for p in (.25,.5,1)]
        with open(R,"a") as g: [g.write(json.dumps(o)+"\n") for o in L]
    import sur; d.big.surr = sur.surr
    TT = {}; last = 0; jobs = json.load(open(sys.argv[1]))
    for j in jobs:
        n = json.dumps(j, sort_keys=True)
        if n in done: continue
        if time.time()-t00+1.15*last > 270: print("not run", n); break
        cf = dict(d.DEF, V=5000, tau=2, D=96, arm="hostavg"); cf.update(j); B.OFFSET = cf.get("off", OFF); t1 = time.time(); t = TT.get(cf["tau"]) or TT.setdefault(cf["tau"], T(X, ok, cf)); t.cf = cf
        p,i = d.train(t, cf); E = d.fields(p,cf); last = time.time()-t1; o = rep(n, E, j, last, f"max {abs(E).max():.2f} banned {nb[0]/nb[1]:.5f}")
        with open(R,"a") as g: g.write(json.dumps(o)+"\n")
        if j.get("seed",0)==0 and "save" in j: np.save(D_/(j["save"]+".npy"), E.astype(np.float16))
