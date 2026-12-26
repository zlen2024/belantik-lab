"""Scores TEST ONCE. Lock before tokenising; result file before printing."""
import hashlib, json, big as G, numpy as np
H, R = G.H, G.H / "runs"; OUT, LOCK = H / "test_result.json", H / "test_opened.lock"; assert not OUT.exists() and not LOCK.exists(), "already opened"; T = {}
for p in sorted(R.glob("*.json")):
    i = json.loads(p.read_text())
    if i["arm"] == "surr" or i["positives"] != 4792320 or i["D"] != 48: continue
    for n, s in enumerate(i["seeds"]): T.setdefault((i["arm"], i["K"] if i["arm"] != "w2v" else 1., i["J"], i["shuffle"]), {}).setdefault(i["step"], {})[s] = (p.with_suffix(".npz"), n, i)
best = lambda k: max((l for l in T[k] if {0, 1, 2} <= set(T[k][l])), key=lambda l: np.mean([T[k][l][s][2]["dev"][T[k][l][s][1]] for s in range(3)]))
arms = dict(w2v=("w2v", 1., 1., False), exact_K125=("own", 1.25, 1., False), exact_K0=("own", 0., 1., False), spin_K125=("reads", 1.25, 1., False), spin_K0=("reads", 0., 1., False)); L = {a: best(k) for a, k in arms.items()}
ctl = dict(J0=("reads", 1.25, 0., False), shuffled=("reads", 1.25, 1., True)); assert all(k in T for k in ctl.values()), "controls missing"; L |= {a: list(T[k])[0] for a, k in ctl.items()}; arms |= ctl
use = {a: [T[k][L[a]][s] for s in sorted(T[k][L[a]])] for a, k in arms.items()}; sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
LOCK.write_text(json.dumps({p.name: sha(p) for p in [H / "PROTOCOL.md", H / "big.py", H / "pipe.py", H / "test_final.py"] + sorted({x[0] for v in use.values() for x in v})}, indent=1))
from test_data import build
data_sha = build(); from pipe import dev_set
d, neg, doc = dev_set(G.V, part="test"); W = {a: [G.auc(np.load(p)["emb"][n], i, d, neg) for p, n, i in v] for a, v in use.items()}; g = {a: float(np.mean(w)) for a, w in W.items()}; _, ix = np.unique(doc, return_inverse=True); k = ix.max() + 1; B = np.random.default_rng(7).multinomial(k, np.ones(k) / k, 2000).astype(float); m = np.bincount(ix, minlength=k)
S = lambda a: np.bincount(ix, np.mean(W[a], 0), k); ci = lambda v: [float(x) for x in np.percentile(v, (2.5, 97.5))]; sd = {a: [float(w.mean()) for w in ws] for a, ws in W.items()}
ratio = lambda a, b: dict(ratio=g[a] / g[b], ci95=ci(B @ S(a) / (B @ S(b))), per_seed=[x / y for x, y in zip(sd[a], sd[b])]); diff = lambda a, b: dict(diff=g[a] - g[b], ci95=ci(B @ (S(a) - S(b)) / (B @ m)), per_seed=[x - y for x, y in zip(sd[a], sd[b])])
r = dict(V1=ratio("spin_K125", "exact_K125"), V2=diff("spin_K125", "spin_K0"), V3=ratio("exact_K125", "w2v"), spin_over_w2v=ratio("spin_K125", "w2v")); big = min(g["w2v"], g["exact_K125"]) >= .03
q = lambda v: bool(big and v["ratio"] >= .9 and v["ci95"][0] >= .85 and min(v["per_seed"]) >= .8); ok = dict(V1=q(r["V1"]), V2=bool(r["V2"]["ci95"][0] > 0 and min(r["V2"]["per_seed"]) > 0), V3=q(r["V3"]), controls=bool(max(abs(g["J0"]), abs(g["shuffled"])) <= .01))
OUT.write_text(json.dumps(dict(passed=ok, results=r, gains=g, seeds=sd, steps=L, articles=int(k), data_sha256=data_sha), indent=1)); print(OUT.read_text())
