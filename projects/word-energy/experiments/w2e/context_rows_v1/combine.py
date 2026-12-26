"""Frozen D1 gates over seeds 0-2; bootstrap 95% over the 100 DEV pairs of the seed-mean per-pair values."""
import numpy as np, json; from pathlib import Path; H = Path(__file__).resolve().parent; Z = [np.load(H / f"runs/d1_s{i}.npz") for i in range(3)]; g = np.random.default_rng(0).integers(0, 100, (10000, 100))
def st(x): x = np.array(x); m = x.mean(0); return dict(mean=round(float(m.mean()), 4), ci=np.percentile(m[g].mean(1), (2.5, 97.5)).round(4).tolist(), seeds=x.mean(1).round(4).tolist())
a = lambda k: np.array([z[k] for z in Z]); v = lambda t, k="v2": a(f"valley {t}|{k}"); K0 = ("K0", "K0 host average"); R = {}
mn = np.array([np.mean(z["K1.25|minima"] >= 2) for z in Z]); df = a("K1.25|names differ").mean(1); R["V1"] = dict(two_minima=mn.round(3).tolist(), names_differ=df.round(3).tolist(), ok=bool(mn.min() >= .90 and df.min() >= .75))
x = st(v("K1.25")); R["V2"] = dict(x, ok=x["mean"] >= .10 and x["ci"][0] > .05 and min(x["seeds"]) > 0)
q = {t: st(v("K1.25") - v(t)) for t in K0}; R["V3"] = dict(q, ok=all(z["ci"][0] > 0 for z in q.values()))
x = st(v("K1.25", "near-far")); R["V4"] = dict(x, ok=x["ci"][0] > 0)
M = lambda k: a(k)[:, :, :2].mean(2); q = {r: st(M("K1.25|M rows") - M(f"spin|M {r}")) for r in ("add", "shortlist")}; R["V6 (reported, not a gate)"] = dict(q, ok=all(z["ci"][0] > 0 for z in q.values()))
R["GO TO MODAL"] = all(R[k]["ok"] for k in ("V1", "V2", "V3", "V4")); print(json.dumps(R, indent=1))
T = {k[:-3]: dict(true=round(float(a(k[:-3] + "|true").mean()), 3), v2=st(a(k)), near_far=round(float(a(k[:-3] + "|near-far").mean()), 3)) for k in Z[0].files if k.endswith("|v2")}; QM = {k: st(M(k)) for k in Z[0].files if "|M " in k}
D = {k: st(v("K1.25") - a(k)) for k in Z[0].files if k.endswith("|v2") and not k.startswith("valley")}
for n, t in (("naming the right sense", T), ("quality M", QM), ("valley K1.25 minus rival", D)): print("\n" + n); [print("  ", k, z) for k, z in t.items()]
(H / "d1_result.json").write_text(json.dumps(dict(gates=R, naming=T, quality=QM, minus_rivals=D), indent=1))
