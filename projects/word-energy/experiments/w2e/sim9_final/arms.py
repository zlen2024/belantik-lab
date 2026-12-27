"""arms.py run KIND_sSEED ... (resumes) | dev. Exact-moment references on the laptop: same teacher, pairs, seeds and bans as the THRML run. dev reads DEV only."""
import sys, json, time; t0 = time.time(); from pathlib import Path; H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent / "sim9_v2")); import arms as A, sim, numpy as np; O = H / "runs"; R1 = A.R1
C = {k: A.C[k] for k in ("lut", "w2v", "spin")}; L = {f"w2vlr{x}": dict(A.C["w2v"], lr=x / 100) for x in (18, 25, 35)}; thr = lambda s: R1 / f"fin_K0.0_J1.0_D96_p56M_s{s}.npy"
def run(n):
    f = O / f"{n}.npy"
    if f.exists(): return True
    k, s = n.rsplit("_s", 1); cf = dict(sim.DEF, **{**C, **L}[k], pairs=56e6, seed=int(s)); z = np.load(H.parent / "sim9_v3/runs/teacher_v3.npz"); assert (z["words"] == np.load(R1 / "src.npz")["words"]).all(); T = sim.Teacher(z["X"].astype(np.float16), np.load(O / "banned_final.npy"), cf)
    p, i = sim.train(T, cf, O / f"{n}.part.npz", every=20, limit_s=265 - (time.time() - t0), log=lambda *a, **k: 0); print(n, i["status"], i["chunks_done"], i["seconds"], "max", i["max_field"], flush=True)
    if i["status"] == "field_limit": sys.exit(4)
    if i["status"] != "finished": return False
    np.save(f, p); f.with_suffix(".json").write_text(json.dumps(i)); (O / f"{n}.part.npz").unlink(); return True
if __name__ == "__main__":
    if sys.argv[1] == "run": sys.exit(0 if all(run(n) for n in sys.argv[2:]) else 3)
    d = A.Dev(); T = A.cen(np.load(H.parent / "sim9_v3/runs/teacher_v3.npz")["X"].astype(np.float32)); d.d = [(a, b, (T[a] * T[b]).sum(1), g, I) for a, b, _, g, I in d.d]
    if sys.argv[1] == "pick":
        r = {k: d(np.load(O / f"{k}_s1.npy"))[0, 0].round(2) for k in L if (O / f"{k}_s1.npy").exists()}; print(r, "->", max(r, key=r.get)); sys.exit()
    m = {k: np.mean([d(np.load(f(s))) for s in (1, 2, 3)], 0) for k, f in dict(thrml=thr, **{k: (lambda s, k=k: O / f"{dict(w2v="w2vlr35").get(k, k)}_s{s}.npy") for k in C}).items()}; q = A.ci(m["thrml"][0] / m["lut"][0]); o = dict(mean={k: dict(teacher=A.ci(v[0]), human=A.ci(v[1])) for k, v in m.items()}, thrml_over_exact=q, entry=bool(q[0] >= .95)); (H / "result_dev.json").write_text(json.dumps(o, indent=1)); print(json.dumps(o, indent=1))
