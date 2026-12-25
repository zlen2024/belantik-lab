"""POST-HOC: plain Word2Vec at lower lr than the frozen grid (which stopped at .1). Exact gradient, local, seeds 0-2. Weights in runs/."""
import sys, json, hashlib
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent / "sgns_chain_v1")); import chain as CH
z = np.load(H.parent / "sgns_scale_v1/runs/data.npz"); lrs = (.02, .035, .05, .07, .1); cf = [(s, l) for l in lrs for s in range(3)]
for D in (24, 48):
    o = H / f"runs/w2v_low_D{D}.npz"
    if not o.exists(): e, i = CH.train(z["fit_pairs"], z["noise"], cf, D, "w2v"); np.savez_compressed(o, emb=e, cf=np.array(cf)); print(D, round(i["seconds"], 1), "s", flush=True)
from metric import *; from diag_readout import sim, hows, m, n
C = H.parent / "sgns_chain_v1/runs/many"; old = np.load(C / "w2v_D48_K1.0_J1.0_lr.1-.14-.2-.28_s012.npz")["emb"]; r = {}
for D in (24, 48):
    E = np.load(H / f"runs/w2v_low_D{D}.npz")["emb"]
    if D == 48: print("repeat of lr .1 vs Modal run, max abs diff", float(abs(E[cf.index((0, .1))] - old[0]).max()))
    for l in lrs:
        r[f"w2v|{D}|{l}"] = v = {h: [float(np.mean([x(sim(E[cf.index((s, l))], h))[0] for s in range(3)])) for x in (m, n)] for h in hows}; print(D, l, *[f"{h} {v[h][0]:.3f}/{v[h][1]:.3f}" for h in hows], flush=True)
(H / "diag_w2v_lr.json").write_text(json.dumps(dict(results=r, weights={f"w2v_low_D{D}.npz": hashlib.sha256((H / f"runs/w2v_low_D{D}.npz").read_bytes()).hexdigest() for D in (24, 48)}), indent=1))
