import json, numpy as np; from pathlib import Path; H = Path(__file__).resolve().parent; R_ = H / "runs"; g_ = np.random.default_rng(0)
Z = [np.load(R_ / f"spinreal_test2_s{i}_thrml.npz") for i in range(3)]; A = [np.load(R_ / f"spinA_s{i}.npz") for i in range(3)]; off = np.load(R_ / "spinreal_test2_s0_off.npz")
def st(x, g): m = np.asarray(x).mean(0); return dict(mean=round(float(m.mean()), 4), ci=np.percentile(m[g].mean(1), (2.5, 97.5)).round(4).tolist(), seeds=np.asarray(x).mean(1).round(4).tolist())
a = lambda k: np.array([z[k] for z in A]); r = lambda k: np.array([z[k] for z in Z]); ga, gr = [g_.integers(0, n, (10000, n)) for n in (a("near").shape[1], r("rows").shape[1])]; G = {}
p, q = a("near").mean(0) - .5, a("formula").mean(0) - .5; b = np.percentile(p[ga].mean(1) / q[ga].mean(1), (2.5, 97.5)); G["A1"] = dict(ratio=round(float(p.mean() / q.mean()), 4), ci=b.round(4).tolist(), spin=round(float(p.mean() + .5), 4), formula=round(float(q.mean() + .5), 4), ok=bool(p.mean() / q.mean() >= .9 and b[0] >= .8))
x = st(a("near") - a("shuffled"), ga); G["A2"] = dict(x, ok=x["mean"] >= .1 and x["ci"][0] > 0)
x = st(r("rows") - .5, gr); G["B1"] = dict(x, ok=x["mean"] >= .03 and x["ci"][0] > 0 and min(x["seeds"]) > 0)
for k, o in (("B2", "rows|far"), ("B3", "random")): x = st(r("rows") - r(o), gr); G[k] = dict(x, ok=x["ci"][0] > 0)
m = (r("rows|minority") >= .2).mean(1); G["B4"] = dict(words=m.round(3).tolist(), ok=bool(m.mean() >= .5)); u = float(off["rows"].mean()); G["control couplings 0"] = dict(U=round(u, 4), ok=abs(u - .5) <= .015); G["PASS"] = all(v["ok"] for v in G.values())
T = {k: st(r(k) - .5, gr) for k in Z[0].files if "min" not in k}; T["rows minus context only"] = st(r("rows") - r("context only"), gr); T["pseudo M, read"] = st(a("near|M"), ga); T["pseudo true, shuffled"] = st(a("shuffled"), ga)
(H / "result_s.json").write_text(json.dumps(dict(words=300, gates=G, other=T), indent=1)); [print(k, v) for k, v in {**G, **T}.items()]
