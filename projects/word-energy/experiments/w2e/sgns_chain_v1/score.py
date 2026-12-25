"""Exploratory scores on the OLD v1 DEV: mean over hubs of the exact P(y_b=+1). python score.py"""
import json, chain as C, rw, jax, jax.numpy as jnp, numpy as np
from pathlib import Path
o = np.load("../sgns_spin_v1/runs/data.npz"); d, n = o["dev_pairs"], o["dev_neg"]; R = {}
def gain(e, arm, K):
    f = jax.jit(lambda a, b: (a * b).sum(1) if arm == "w2v" else rw.marginals(rw.log_R(a, b, 3) + rw.field_f(a.shape[1] // 3, K), K).mean(1)); e = jnp.asarray(e); s = f(e[0][d[:, 0]], e[1][d[:, 1]])
    return float(np.mean([float(((s > t) + .5 * (s == t)).mean()) for t in (f(e[0][d[:, 0]], e[1][n[:, k]]) for k in range(n.shape[1]))])) - .5
for p in sorted(Path("runs/many").glob("*.json")):
    i = json.loads(p.read_text())
    if i["J"] != 1 or i["shuffle"]: continue
    E = np.load(p.with_suffix(".npz"))["emb"]; k = f"{i['arm']}|{i['D']}|{i['K']}"
    for (s, l), e in zip(i["configs"], E): R.setdefault(k, {}).setdefault(str(l), {})[s] = gain(e, i["arm"], i["K"])
for k, v in R.items():
    for l, g in sorted(v.items(), key=lambda q: float(q[0])): print(k, l, "%.4f" % np.mean(list(g.values())), [round(g[s], 4) for s in sorted(g)], flush=True)
json.dump(R, open("old_dev_scores.json", "w"), indent=1)
