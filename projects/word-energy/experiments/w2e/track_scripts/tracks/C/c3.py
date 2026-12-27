import json, numpy as np, time
import tau as X, periodic as PP
P = "../../../.tmp/tracks/C/"; q = json.load(open("periodic_c3_L2.json")); print("v", q["v"])
for M in (3, 8, 22, 86): print("D", 3 * M, PP.verify(3, 2, q["v"], q["pos"], M), flush=True)
for K in (0., .75, 1.):
    r = X.measure(np.load(P + f"emb_chain_K{K}_own_D24_c3_lr0.28_s0.npy"), 3, "chain", K, 2, 5000, N=64); print({k: r[k] for k in r}, flush=True)
