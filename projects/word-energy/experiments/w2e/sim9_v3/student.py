"""student.py run ARM_sSEED ... (resumes) | gate. Exact-moment students of the new teacher; DEV human score only."""
import sys, json, time; t0 = time.time(); from pathlib import Path; H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent / "sim9_v2")); import arms, sim, numpy as np; from arms import R, R1, C, ci, cen; O = H / "runs"
def run(n):
    f = O / f"t3_{n}.npy"
    if f.exists(): return True
    k, s = n.rsplit("_s", 1); cf = dict(sim.DEF, **C[k], seed=int(s)); z = np.load(O / "teacher_v3.npz"); q = np.load(R1 / "teacher_default.npz"); assert (z["words"] == q["words"]).all() and z["X"].shape == q["X"].shape
    T = sim.Teacher(z["X"].astype(np.float16), np.load(R1 / "payload_final.npz")["banned"], cf); p, i = sim.train(T, cf, O / f"t3_{n}.part.npz", every=20, limit_s=265 - (time.time() - t0), log=lambda *a, **k: 0); print(n, i["status"], i["chunks_done"], i["seconds"], "max", i["max_field"], flush=True)
    if i["status"] != "finished": return False
    np.save(f, p); f.with_suffix(".json").write_text(json.dumps(i)); (O / f"t3_{n}.part.npz").unlink(); return True
if __name__ == "__main__":
    if sys.argv[1] == "run": sys.exit(0 if all(run(n) for n in sys.argv[2:]) else 3)
    d = arms.Dev(); both = d.d; o = {}
    def sets(E):
        r = []
        for x in both: d.d = [x]; r.append(d(E)[1] * 2)               # Dev averages two sets; one set alone counts half
        d.d = both; return np.array(r)
    for k in ("lut", "spin"):
        new = np.mean([sets(np.load(O / f"t3_{k}_s{s}.npy")) for s in (1, 2, 3)], 0); old = np.mean([sets(np.load(R / f"{k}_s{s}.npy")) for s in (1, 2, 3)], 0); x = ci((new - old).mean(0)); per = dict(zip(("mturk287", "simverb"), [ci(v) for v in new - old]))
        o[k] = dict(new=ci(new.mean(0)), old=ci(old.mean(0)), diff=x, per_set=per, T1=bool(x[1] > 0), T2=all(v[0] >= -1 for v in per.values()))
    o["passed"] = all(v["T1"] and v["T2"] for v in o.values()); (H / "result_teacher.json").write_text(json.dumps(o, indent=1)); print(json.dumps(o, indent=1))
