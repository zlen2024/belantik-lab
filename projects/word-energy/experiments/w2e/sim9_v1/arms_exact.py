"""Local exact arms and DEV scores. python arms_exact.py run NAME... | dev [files]   Resumes from part files, stops itself near 270 s."""
import sys, json, time; t0 = time.time(); import sim, lut, numpy as np; from pathlib import Path; from scipy.stats import spearmanr
H = Path(__file__).resolve().parent; R = H / "runs"; P = H.parents[2]; T0 = dict(K=0., lr=1.6, s=1.8, half=.3, cap=.5)
A = {f"exact_{n}_s{s}": dict(c, seed=s) for s in range(3) for n, c in dict(spin={}, nochain=T0, own=dict(update="own_exact"), w2v=dict(update="w2v", lr=.2), nov3={}, lut=dict(update="lut_exact")).items()}; A["pilotx_spin_s0"] = dict(pairs=4.67e6); A["pilotx_nochain_s0"] = dict(T0, pairs=4.67e6)
def score(E, rows=None):
    w = np.load(R / "src.npz")["words"]; w = w if rows is None else w[rows]; ix = {a: i for i, a in enumerate(w.tolist())}; E = E - E.mean(0); E = E / np.linalg.norm(E, axis=1, keepdims=True); o = []
    for n in ("mturk287", "simverb"): q = [l.split("\t") for l in (P / f"data/similarity_v4/clean/dev_{n}.tsv").read_text(encoding="utf8").splitlines()]; q = [(ix[a], ix[b], float(g)) for a, b, g in q if a in ix and b in ix]; a, b, g = map(np.array, zip(*q)); o.append(100 * spearmanr((E[a] * E[b]).sum(1), g).statistic)
    return [round(float(x), 2) for x in (*o, np.mean(o))]
if __name__ == "__main__":
    if sys.argv[1] == "run":
        for n in sys.argv[2:]:
            if (R / f"{n}.npy").exists(): continue
            pl = np.load(R / ("payload_pilot.npz" if n[:6] == "pilotx" else "payload_final.npz")); X = np.load(H.parents[2] / ".tmp/tracks5/A/teacher_nov3.npz")["X"] if "nov3" in n else pl["X"]; cf = dict(sim.DEF, **A[n]); T = sim.Teacher(X, pl["banned"], cf); p, i = sim.train(T, cf, R / f"{n}.part.npz", every=20, limit_s=270 - (time.time() - t0), log=lambda *a, **k: 0)
            print(n, i["status"], i["chunks_done"], "/", i["chunks"], i["seconds"], "s", flush=True)
            if i["status"] != "finished": break
            np.save(R / f"{n}.npy", p); (R / f"{n}.json").write_text(json.dumps(i)); (R / f"{n}.part.npz").unlink()
    else:
        for f in sys.argv[2:]: f = Path(f); i = json.loads(f.with_suffix(".json").read_text()); print(f.stem, score(sim.fields(np.load(f), i), np.load(R / "pilot_rows.npy") if "pilot" in f.name else None), "max", i["max_field"], i["seconds"], "s")
