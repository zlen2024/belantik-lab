"""python evaluate.py dev|test SEED  -> runs/eval_<part>_s<seed>.npz ; python evaluate.py dev|test combine  -> frozen gates"""
import sys, json, numpy as np; from pathlib import Path; H = Path(__file__).resolve().parent; part, w = sys.argv[1:3]; RUN = H / "runs"
if w != "combine":
    from core import *; import rowarms; sd = int(w); O = {}
    if part == "test" and not (RUN / "test_opened.lock").exists(): (RUN / "test_opened.lock").write_text(time.ctime())
    P = Panel(part); lab = P.clusters(sd); j = job(P, rowarms.targets(P, "rows", sd), sd); T = {"K1.25": ("own", "reads", 1.25), "K0": ("own", "reads", 0.), "K0 host average": ("hostavg", "hostavg", 0.)}; got = lambda a: np.load(RUN / f"rows_{rowarms.name(part, a)}.npy").reshape(-1, 48) * LSB
    for tag, (arm, tb, K) in T.items(): E = table(tb, K, sd); score(P, O, "exact " + tag, exact(j, E, K, arm).reshape(P.NP, 2, 48), E, K, lab, minima=False)
    for a in rowarms.ARMS[part]:
        if a[2] != sd: continue
        E = table("reads", a[1], sd); h = got(a); tag = f"sampled {'' if a[0] == 'rows' else a[0] + ' '}K{a[1]:g}"
        if a[0] == "one": JE = E[P.cand]; O[tag + "|M rows"] = P.cross({s: P.per(ev((h[P.pid] * s)[:, None], JE, a[1])) for s in (.35, .5, .7, 1.)}); print("one row, quality", O[tag + "|M rows"].mean().round(3)); continue
        score(P, O, tag, h.reshape(P.NP, 2, 48), E, a[1], rowarms.labels(P, a[0], sd))
    rivals(P, O, lab, table("reads", 1.25, sd)); O["has"] = P.has; np.savez(RUN / f"eval_{part}_s{sd}.npz", **O); print(round(time.time() - t0), "s"); sys.exit()
Z = [np.load(RUN / f"eval_{part}_s{i}.npz") for i in range(3)]; has = Z[0]["has"]; N = int(has.sum()); g = np.random.default_rng(0).integers(0, N, (10000, N)); a = lambda k: np.array([z[k][has] for z in Z if k in z.files])
def st(x): m = np.asarray(x).mean(0); return dict(mean=round(float(m.mean()), 4), ci=np.percentile(m[g].mean(1), (2.5, 97.5)).round(4).tolist(), seeds=np.asarray(x).mean(1).round(4).tolist())
v = lambda t, k="v2": a(f"valley {t}|{k}"); M = lambda k: a(k).mean(2); R = {}; S = "sampled K1.25"
mn = np.array([np.mean(z[S + "|minima"] >= 2) for z in Z]); df = a(S + "|names differ").mean(1); R["V1"] = dict(two_minima=mn.round(3).tolist(), names_differ=df.round(3).tolist(), ok=bool(mn.min() >= .90 and df.min() >= .75))
x = st(v(S)); R["V2"] = dict(x, ok=x["mean"] >= .10 and x["ci"][0] > .05 and min(x["seeds"]) > 0)
q = {t: st(v(S) - v(t)) for t in ("sampled K0", "exact K0 host average") if f"valley {t}|v2" in Z[0].files}; R["V3"] = dict(q, ok=len(q) == 2 and all(z["ci"][0] > 0 for z in q.values()))
x = st(v(S, "near-far")); R["V4"] = dict(x, ok=x["ci"][0] > 0)
s_, e_ = v(S).mean(0), v("exact K1.25").mean(0); r = s_[g].mean(1) / e_[g].mean(1); lo = np.percentile(r, (2.5, 97.5)); R["V5"] = dict(ratio=round(float(s_.mean() / e_.mean()), 4), ci=lo.round(4).tolist(), ok=bool(s_.mean() / e_.mean() >= .90 and lo[0] >= .80))
q = {k: st(M(S + "|M rows") - M(f"spin|M {k}")) for k in ("add", "shortlist")}; R["V6 separate"] = dict(q, ok=all(z["ci"][0] > 0 for z in q.values()))
R["PASS V1-V5"] = all(R[f"V{i}"]["ok"] for i in range(1, 6)); T = {k[:-3]: dict(true=round(float(a(k[:-3] + "|true").mean()), 3), **st(a(k)), near_far=round(float(a(k[:-3] + "|near-far").mean()), 3)) for k in Z[0].files if k.endswith("|v2")}; QM = {k: st(M(k)) for k in Z[0].files if "|M " in k}; DV = {k[:-3]: st(v(S) - a(k)) for k in Z[0].files if k.endswith("|v2") and not k.startswith("valley")}
out = dict(part=part, pairs=N, gates=R, naming=T, quality=QM, valley_minus_rivals=DV); (H / f"result_{part}.json").write_text(json.dumps(out, indent=1)); print(json.dumps(R, indent=1))
for t, u in (("naming", T), ("quality M", QM), ("sampled valley minus rival", DV)): print("\n" + t); [print("  ", k, z) for k, z in u.items()]
