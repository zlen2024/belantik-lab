"""Local queue of all frozen arms; resumes sampled runs from part files. python arms.py sampled|exact"""
import sys, json, hashlib; import distill as d, numpy as np; from pathlib import Path
R = d.H / "runs"; T = dict(teacher="gnews+v3", tau=2); sm = dict(arm="reads", lr=-13, **T)
SAMPLED = [dict(sm, seed=s) for s in range(3)] + [dict(sm, K=0., seed=s) for s in range(3)] + [dict(sm, J=0., seed=0), dict(sm, shuffle=1, seed=0)]
EXACT = [dict(x, seed=s) for s in range(3) for x in (dict(T, arm="own", lr=.8), dict(T, arm="own", lr=.4, K=0.), dict(T, arm="hostavg", lr=1.6, K=0.), dict(T, arm="w2v", lr=.4), dict(arm="own", lr=.8, tau=2))]
name = lambda c: f"final_{c['arm']}_K{float(c.get('K', 1.25))}_J{float(c.get('J', 1))}{'_shuf' * c.get('shuffle', 0)}_{c.get('teacher', 'gnews')}_s{c['seed']}"
if __name__ == "__main__":
    L = dict(sampled=SAMPLED, exact=EXACT)[sys.argv[1]]
    for c in ([L[int(i)] for i in sys.argv[2].split(",")] if len(sys.argv) > 2 else L):      # optional indices: run separate arms side by side
        f = R / f"{name(c)}.npy"
        if f.exists(): continue
        cf = dict(d.DEF, **c); X, ok = d.rows(cf["teacher"], cf["V"]); t = d.Teacher(X, ok, cf); print("start", f.name, flush=True); p, i = d.train(t, cf, R / f"part_{name(c)}.npz" if c["arm"] == "reads" else None); np.save(f, p); i["sha256"] = hashlib.sha256(f.read_bytes()).hexdigest(); f.with_suffix(".json").write_text(json.dumps(i)); print("done", f.name, i["seconds"], flush=True)
