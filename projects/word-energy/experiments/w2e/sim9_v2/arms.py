"""python arms.py run NAME... (resumes, stops near 270 s) | gate. DEV pairs and teacher only; the nine sets are never read."""
import sys, json, time; t0 = time.time(); from pathlib import Path; H = Path(__file__).resolve().parent; V1 = H.parent / "sim9_v1"; R, R1 = H / "runs", V1 / "runs"; sys.path.insert(0, str(V1)); P = H.parents[2]
import sim, lut, numpy as np; from scipy.stats import rankdata
N0 = dict(K=0., half=.3, cap=.5); C = dict(spin=dict(s=1.2, lr=.8), old={}, lut=dict(update="lut_exact", s=1.2, lr=.8), w2v=dict(update="w2v", s=1.2, lr=.5), nca=dict(N0, s=1.8, lr=.8), ncb=dict(N0, s=2.5, lr=1.6), ncc=dict(N0, s=1.8, lr=1.6))
un = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9); cen = lambda x: un(x - x.mean(0))
def path(n): k, s = n.rsplit("_s", 1); o = R1 / dict(old=f"exact_spin_s{s}.npy", ncc=f"exact_nochain_s{s}.npy").get(k, "-"); return o if o.exists() else R / f"{n}.npy"
def run(n):
    if path(n).exists(): return True
    k, s = n.rsplit("_s", 1); cf = dict(sim.DEF, **C[k], seed=int(s)); pl = np.load(R1 / "payload_final.npz"); T = sim.Teacher(pl["X"], pl["banned"], cf); p, i = sim.train(T, cf, R / f"{n}.part.npz", every=20, limit_s=270 - (time.time() - t0), log=lambda *a, **k: 0); print(n, i["status"], i["chunks_done"], i["seconds"], "s max", i["max_field"], flush=True)
    if i["status"] != "finished": return False
    np.save(R / f"{n}.npy", p); (R / f"{n}.json").write_text(json.dumps(i)); (R / f"{n}.part.npz").unlink(); return True
class Dev:
    def __init__(s, B=4000):
        w = np.load(R1 / "src.npz")["words"].tolist(); ix = {a: i for i, a in enumerate(w)}; T = cen(np.load(R1 / "teacher_default.npz")["X"].astype(np.float32)); s.d = []; r = np.random.default_rng(0)
        for n in ("mturk287", "simverb"): q = [l.split("\t") for l in (P / f"data/similarity_v4/clean/dev_{n}.tsv").read_text(encoding="utf8").splitlines()]; a, b, g = map(np.array, zip(*[(ix[a], ix[b], float(g)) for a, b, g in q if a in ix and b in ix])); s.d.append((a, b, (T[a] * T[b]).sum(1), g, np.vstack([np.arange(len(a)), r.integers(0, len(a), (B, len(a)))])))
    def __call__(s, E):
        """(2, B+1): teacher agreement and human score, mean of the two DEV sets; column 0 is the point"""
        E = cen(E.astype(np.float32)); o = np.zeros((2, s.d[0][4].shape[0]))
        for a, b, t, g, I in s.d:
            x = rankdata((E[a] * E[b]).sum(1)[I], axis=1); x -= x.mean(1, keepdims=True)
            for k, y in enumerate((t, g)): y = rankdata(y[I], axis=1); y -= y.mean(1, keepdims=True); o[k] += 50 * (x * y).sum(1) / np.sqrt((x * x).sum(1) * (y * y).sum(1))
        return o
ci = lambda x: [round(float(x[0]), 2), *np.percentile(x[1:], (2.5, 97.5)).round(2).tolist()]
if __name__ == "__main__":
    if sys.argv[1] == "run": sys.exit(0 if all(run(n) for n in sys.argv[2:]) else 3)
    d = Dev(); nc = {k: d(np.load(path(f"{k}_s0"))) for k in ("nca", "ncb", "ncc")}; best = max(nc, key=lambda k: nc[k][0, 0]); print("K=0 seed 0", {k: v[:, 0].round(2).tolist() for k, v in nc.items()}, "->", best)
    if sys.argv[1] == "pick": sys.exit()
    S = {k: [d(np.load(path(f"{k}_s{s}"))) for s in (1, 2, 3)] for k in ("spin", "old", "lut", "w2v", best)}; m = {k: np.mean(v, 0) for k, v in S.items()}; o = dict(no_chain=best, per_seed={k: [x[:, 0].round(2).tolist() for x in v] for k, v in S.items()}, mean={k: dict(teacher=ci(v[0]), human=ci(v[1])) for k, v in m.items()})
    a = [ci(x[0] - y[0]) for x, y in zip(S["spin"], S["old"])]; h = ci(m["spin"][1] - m["old"][1]); o.update(A1=dict(per_seed=a, passed=all(x[0] >= 2 and x[1] > 0 for x in a)), A2=dict(diff=h, passed=h[0] >= -1), contrasts={k: dict(teacher=ci(m["spin"][0] - m[k][0]), human=ci(m["spin"][1] - m[k][1])) for k in ("lut", "w2v", best)}); o["A3"] = dict(diff=o["contrasts"]["lut"]["teacher"], passed=o["contrasts"]["lut"]["teacher"][1] > 0); (H / "result_dev.json").write_text(json.dumps(o, indent=1)); print(json.dumps(o, indent=1))
