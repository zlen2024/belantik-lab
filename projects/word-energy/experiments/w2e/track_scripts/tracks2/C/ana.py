"""Paired article bootstrap (DEV articles, one seed or seed mean) of gain ratios to the best-lr Word2Vec. Reads res/*.npy."""
import json, re, numpy as np
from pathlib import Path
from pipe import dev_set, HERE
R = {}
for f in ("results.jsonl", "results_k.jsonl"):
    for l in (HERE / f).read_text().splitlines(): o = json.loads(l); R.setdefault((o["V"], o["D"], o["positives"], o["articles"]), {}).setdefault(o["arm"] if o["arm"] != "own" else "own@1", {}).setdefault(o["lr"], {})[o["seed"]] = (o["gain"], f"res/{o['V']}_{o['D']}_{o['positives']}_{o['arm']}_{o['lr']}_{o['seed']}_{o['batch']}_{o['articles']}.npy")
docs = {}
for k in sorted(R):
    V = k[0]; doc = docs.setdefault(V, dev_set(V)[2]); n = doc.max() + 1; W = np.random.default_rng(3).multinomial(n, np.ones(n) / n, 2000).astype(float); q = {}
    for a, L in R[k].items(): l = max(L, key=lambda l: np.mean([g for g, _ in L[l].values()])); q[a] = (l, L[l])
    if "w2v" not in q: continue
    for a, (l, S) in q.items():
        s = sorted(set(S) & set(q["w2v"][1])); g = {x: np.mean([np.load(HERE / q[x][1][i][1]).astype(float) for i in s], 0) for x in (a, "w2v")}; T = {x: W @ np.bincount(doc, y, n) for x, y in g.items()}; r = T[a] / T["w2v"]
        print(*k, a, "lr", l, "seeds", s, "gain %.4f" % g[a].mean(), "ratio %.3f [%.3f, %.3f]" % (g[a].mean() / g["w2v"].mean(), *np.percentile(r, (2.5, 97.5))), flush=True)
