"""POST-HOC diagnosis (after result.json): does Word2Vec catch up with another lr or another way of reading similarity? The best lr is picked on this very metric, which favours each arm equally."""
import json
from pathlib import Path
import numpy as np
from metric import *
H = Path(__file__).resolve().parent; C = H.parent / "sgns_chain_v1/runs/many"; m = Metric("usage", 1, B=2); n = Metric("men", 1, B=2)
def sim(e, how):
    u = dict(centre=e[0], context=e[1], sum=e[0] + e[1]).get(how.split("-")[0]).astype(float)
    if "c0" in how: u = u - u.mean(0)
    if "wh" in how: a, s, _ = np.linalg.svd(u - u.mean(0), full_matrices=False); u = a * s ** .5
    u = u / np.linalg.norm(u, axis=1, keepdims=True); return u @ u.T
hows = ("centre", "centre-c0", "centre-wh", "sum", "sum-c0", "context")
if __name__ == "__main__":
    out = {}; print(" " * 26, *[f"{h:>14s}" for h in hows], " (usage/MEN)")
    for p in sorted(C.glob("*D48*.json")) + sorted(C.glob("w2v_D24*.json")) + sorted(C.glob("sampled_D24_K1.0_J1.0_lr*.json")):
        i = json.loads(p.read_text()); E = np.load(p.with_suffix(".npz"))["emb"]
        for lr in sorted({l for _, l in i["configs"]}):
            k = [q for q, (s, l) in enumerate(i["configs"]) if l == lr]; r = {h: [float(np.mean([x(sim(E[q], h))[0] for q in k])) for x in (m, n)] for h in hows}; key = f"{i['arm']}|{i['D']}|{i['K']}|{lr}"; out[key] = r; print(f"{key:26s}", *[f"{r[h][0]:7.3f}/{r[h][1]:.3f} " for h in hows], flush=True)
    (H / "diag_readout.json").write_text(json.dumps(out, indent=1))
