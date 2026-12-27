import sys, json, time, numpy as np
import tau as X
P = "../../../.tmp/tracks/C/"
for spec in sys.argv[2].split(","):
    e, topo, K, L = spec.split(":"); t = time.time(); r = X.measure(np.load(P + f"emb_{e}.npy"), 4, topo, float(K), int(L), int(sys.argv[1]), N=64); r["emb"] = e
    print({k: r[k] for k in ("D", "topo", "K", "L", "spins", "edges", "degree", "tau_hub", "tau_Pbar", "noise_32", "Pbar_rms_err", "slope", "emb")}, f"{time.time()-t:.0f}s", flush=True); open(P + "tau.jsonl", "a").write(json.dumps(r) + "\n")
