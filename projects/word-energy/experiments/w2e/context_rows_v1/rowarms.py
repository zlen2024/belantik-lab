"""Frozen sampled arms and their jobs.  python rowarms.py dev|test  writes runs/jobs_<part>.npz (integers only: no words, no sentences)."""
import sys, numpy as np
ARMS = {"dev": [("rows", 1.25, s) for s in range(3)], "test": [("rows", 1.25, s) for s in range(3)] + [("rows", 0., s) for s in range(3)] + [("one", 1.25, 0), ("random", 1.25, 0)]}
ARMS["real"] = [("rows", 1.25, s) for s in range(3)]
ARMS["rword"] = [(k, 1.25, s) for s in range(3) for k in ("rows", "random")]
ARMS["rawc"] = [("rows", 1.25, s) for s in range(3)]
ARMS["rword2"] = ARMS["rword"]
ARMS["pack"] = [("rows", 1.25, g) for g in range(16)] + [("random", 1.25, 1), ("random", 1.25, 2)]
name = lambda part, a: f"{part}_{a[0]}_K{a[1]}_s{a[2]}"
def labels(P, kind, sd): return np.random.default_rng([sd, 9]).integers(0, 2, len(P.pair)) if kind == "random" else P.clusters(sd)
def targets(P, kind, sd):
    from core import X
    return P.base if kind == "one" else P.protos(X, labels(P, kind, sd), P.base).reshape(-1, X.shape[1])
if __name__ == "__main__":
    from core import *; part = sys.argv[1]; P = Panel(part); o = {}
    for a in ARMS[part]: j = job(P, targets(P, a[0], a[2]), a[2]); k = name(part, a); o.update({k + "|h": j["h"].astype(np.float32), k + "|v": j["v"].astype(np.uint16), k + "|y": j["y"].astype(np.uint8), k + "|E": tabint("reads", a[1], a[2]).astype(np.int32)})
    np.savez_compressed(RUN / f"jobs_{part}.npz", **o); print(part, len(ARMS[part]), "jobs", {k: v.shape for k, v in o.items() if k.startswith(name(part, ARMS[part][0]))})
