"""small pilot, 1,000 words (dev words first, then frequent). pilot.py '{"arm":"reads","lr":-18,...}' ...  Benchmark and dev pairs are masked. Resumes from part files."""
from common import *; import tch
z = np.load(P/".tmp/tracks5/plan/T.npz"); words = z["words"].tolist(); dv = sorted({i for a,b,_ in tch.Dv.values() for i in np.r_[a,b].tolist()}); V = 1000; use = (dv+[i for i in range(5000) if i not in set(dv)])[:max(V,0)]
pos = {o:i for i,o in enumerate(use)}; X = teacher()[use]; tw = np.load(P/"experiments/w2e/sim9_v1/runs/teacher_default.npz")["words"]; ban = np.load(P/"experiments/w2e/sim9_v1/runs/banned_pairs.npy"); wi = {words[o]:i for o,i in pos.items()}
M = np.zeros((V,V),bool); k = 0
for a,b in ban:
    a,b = wi.get(tw[a]),wi.get(tw[b])
    if a is not None and b is not None: M[a,b] = M[b,a] = True; k += 1
d.CH = 10; h0 = d.held; d.held = lambda a,b: h0(a,b)|M[a,b]; d.G = int(os.environ.get("PG",1024)); d.sampled = pool.sampled; import sur; big.surr = sur.surr
def dev(E):
    E = un(E-E.mean(0)); from scipy.stats import spearmanr; o = []
    for a,b,g in tch.Dv.values():
        m = np.array([p in pos and q in pos for p,q in zip(a,b)]); i,j = [np.array([pos[p] for p in v[m]]) for v in (a,b)]; o.append(100*spearmanr((E[i]*E[j]).sum(1),g[m]).statistic)
    return o+[int(m.sum())]
C0 = un(X-X.mean(0)); print("dev words", len(dv), "masked pairs in vocab", k, "teacher dev", np.round(dev(X),1), flush=True); lim = float(os.environ.get("LIM",250))
iu = np.triu_indices(V,1); hm = d.held(*iu); a_,b_ = iu[0][hm],iu[1][hm]; ct = (C0[a_]*C0[b_]).sum(1)
for j in sys.argv[1:]:
    q = json.loads(j); kw = q.pop("set",None); pool.SET[1.25] = dict(reads=8,warm=512,gap=128)
    if kw: pool.SET[1.25] = kw
    cf = dict(CF, V=V, k=60, pairs=4*40*1024, **{}); cf.update(q); Q = int(cf["pairs"])//(d.G*d.CH); name = "p_"+"_".join(f"{k}{v}" for k,v in q.items())+("_"+"-".join(map(str,kw.values())) if kw else ""); part = O/f"{name}.npz" if cf["arm"]=="reads" else None; t1 = time.time()
    if part and not part.exists(): pass
    n = int(os.environ.get("CHUNKS",Q)); q0 = 0
    if part and part.exists(): q0 = int(np.load(part)["q"])
    p,i = d.train(T(cf,X), cf, part=part, limit=min(Q,q0+n) if part else None, log=lambda *a,**k: None); E = d.fields(p,cf); q1 = min(Q,q0+n) if part else Q
    if not part: np.save(O/f"{name}.npy", p.astype(np.float32))
    Eu = un(E-E.mean(0)); s = (Eu[a_]*Eu[b_]).sum(1); f = d.fidelity(E,C0,500); print(j, f"{q1}/{Q} | dev {np.round(dev(E),1)} | held-pair rho {np.corrcoef(rk(s),rk(ct))[0,1]:.3f} r10 {f[1]:.3f} max {abs(E).max():.2f} sd {E.std():.2f} {time.time()-t1:.0f}s", flush=True)
