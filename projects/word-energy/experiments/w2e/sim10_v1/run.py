"""run.py '{"update":..,"lr":..,"s":..,"pairs":..,"seed":..}' ... : exact arms on the laptop, resumable; scores only the SELECT words and DEV."""
import sys, json, time, os; import bal, sim, numpy as np; from pathlib import Path; H = bal.H; import arms as A; O = H / "runs"; import distill as d
def name(a): return "_".join(f"{k}{a[k]}" for k in sorted(a)).replace(".0_", "_")
def fid(E, X, n, seed, skip=()):
    ids = np.random.default_rng(seed).permutation(len(X)); ids = [i for i in ids if i not in skip][:n]; E = A.cen(E); o = []; rk = lambda v: np.argsort(np.argsort(v))
    for i in ids: m = d.held(np.full(len(X), i), np.arange(len(X))); m[i] = False; m = np.flatnonzero(m); s, t = E[m] @ E[i], X[m] @ X[i]; o.append((np.corrcoef(rk(s), rk(t))[0, 1], len(set(np.argpartition(-s, 10)[:10]) & set(np.argpartition(-t, 10)[:10])) / 10))
    return np.array(o), ids
def score(E, X):
    D = A.Dev(B=1); D.d = [(a, b, (X[a] * X[b]).sum(1), g, I) for a, b, _, g, I in D.d]; v = D(E)[:, 0]; f, _ = fid(E, X, 500, 3); return dict(rho=float(f[:, 0].mean()), r10=float(f[:, 1].mean()), dev_teacher=float(v[0]), dev_human=float(v[1]))
if __name__ == "__main__":
    Z = np.load(H.parent / "sim9_v3/runs/teacher_v3.npz")["X"].astype(np.float32); X = A.cen(Z); ban = np.load(H.parent / "sim9_final/runs/banned_final.npy")
    for a in map(json.loads, sys.argv[1:]):
        n = name(a); f = O / f"{n}.npy"
        if f.exists(): continue
        cf = dict(sim.DEF, **a); T = sim.Teacher(Z.astype(np.float16), ban, cf); p, i = sim.train(T, cf, O / f"{n}.part.npz", every=20, log=lambda *a, **k: 0)
        if i["status"] == "finished": np.save(f, p); i.update(score(p.astype(np.float32), X), rms=float(p.std()))
        i["name"] = n; (O / f"{n}.part.npz").unlink(missing_ok=True); open(O / "dev.jsonl", "a").write(json.dumps(i) + "\n"); print(n, i["status"], {k: round(i[k], 4) for k in ("rho", "r10", "dev_teacher", "dev_human", "rms") if k in i}, "max", i["max_field"], i["seconds"], "s", flush=True)
