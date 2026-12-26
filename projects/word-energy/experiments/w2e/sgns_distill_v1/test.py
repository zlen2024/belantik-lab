"""One scoring of the frozen arms. python test.py --dry (DEV judge, whatever checkpoints exist, exact arms may stand in) | --open-test (once; writes the lock first)"""
import sys, json, hashlib, time; import distill as d, refs, land, arms, numpy as np; from pathlib import Path
DRY = "--dry" in sys.argv; assert DRY or "--open-test" in sys.argv; R = d.H / "runs"; part = "dev" if DRY else "test"; A = dict(reads=arms.SAMPLED[:3], reads_K0=arms.SAMPLED[3:6], J0=arms.SAMPLED[6:7], shuffled=arms.SAMPLED[7:8])
for j, n in enumerate(("own", "own_K0", "hostavg", "w2v", "own_gnews")): A[n] = arms.EXACT[j::5]
def load(c):
    f = R / f"{arms.name(c)}.npy"
    if DRY and not f.exists(): c = dict(c, arm="own"); f = R / f"{arms.name(c)}.npy"
    return d.fields(np.load(f), c) if f.exists() else None
E = {n: [load(c) for c in cs] for n, cs in A.items()}; miss = [n for n, e in E.items() if any(x is None for x in e)]; print("missing", miss); assert DRY or not miss
if DRY: E = {n: [x for x in e if x is not None] for n, e in E.items()}; E = {n: e for n, e in E.items() if e}
if not DRY:
    L = d.H / "opened.lock"; assert not L.exists(); L.write_text(json.dumps(dict(time=time.ctime(), judge=hashlib.sha256((R / "judge_test_V5000.json").read_bytes()).hexdigest(), checkpoints={arms.name(c): hashlib.sha256((R / f"{arms.name(c)}.npy").read_bytes()).hexdigest() for cs in A.values() for c in cs}), indent=1))
Q = refs.load(5000, part); X, ok = d.rows("gnews+v3", 5000); X = X.astype(np.float32); G, ok1 = d.rows("gnews", 5000)
E["teacher"] = [d.unit(X - X[ok].mean(0)) * ok[:, None]]; E["pca48"] = [refs.pca(X, 48, .5)]; E["pca48_gnews"] = [refs.pca(G.astype(np.float32), 48, 1.)]
E["scratch"] = [(lambda e: (e[0] + e[1]).astype(np.float32) * 2. ** -14)(np.load(refs.S / f"reads_D48_K1.25_J1.0_st-14.0_p4792320_s{s}.npz")["emb"][0]) for s in range(3)]
g = {n: np.stack([refs.gain(e, Q) for e in es]) for n, es in E.items()}; W = np.random.default_rng(11).multinomial(len(Q), np.ones(len(Q)) / len(Q), 4000) / len(Q); ci = lambda x: np.percentile(x, (2.5, 97.5)).round(4).tolist()
diff = lambda a, b: dict(diff=round(float(a.mean() - b.mean()), 4), ci95=ci(W @ a.mean(0) - W @ b.mean(0)), per_seed=(a.mean(1) - b.mean(1)).round(4).tolist() if len(a) == len(b) else None); ratio = lambda a, b: dict(ratio=round(float(a.mean() / b.mean()), 4), ci95=ci((W @ a.mean(0)) / (W @ b.mean(0))))
o = dict(judge=part, queries=len(Q), gain={n: dict(mean=round(float(x.mean()), 4), seeds=x.mean(1).round(4).tolist()) for n, x in g.items()}); ld = {}
for n, K in (("reads", 1.25), ("reads_K0", 0.)):
    r = [land.readouts(e, Q, K) for e in E.get(n, [])]
    if r: ld[n] = r; o["landscape_" + n] = {k: [round(float(np.median(x[k]) if k == "share" else x[k].mean()), 4) for x in r] for k in r[0]}
s = g["reads"]; sh = np.stack([x["shape"] for x in ld["reads"]]); o["checks"] = c = dict(G1=diff(s, g["scratch"]), G3=ratio(s, g["own"]), G4=ratio(sh, s), G5=o["landscape_reads"]["share"], G6=ratio(s, g["pca48"]), G6_diff=diff(s, g["pca48"]), vs_w2v=ratio(s, g["w2v"]))
if "reads_K0" in g: c["G2"] = diff(s, g["reads_K0"])
if "hostavg" in g: c["vs_hostavg"] = diff(s, g["hostavg"])
if "J0" in g and "shuffled" in g and "reads_K0" in g: o["passed"] = dict(G0=bool(g["teacher"].mean() >= .1 and abs(g["J0"].mean()) <= .02 and abs(g["shuffled"].mean()) <= .02), G1=c["G1"]["ci95"][0] > 0, G2=bool(c["G2"]["ci95"][0] > 0 and min(s.mean(1) - g["reads_K0"].mean(1)) > 0), G3=c["G3"]["ratio"] >= .9 and c["G3"]["ci95"][0] >= .85, G4=c["G4"]["ratio"] >= .85 and c["G4"]["ci95"][0] >= .8, G5=min(c["G5"]) >= .1, G6=c["G6"]["ratio"] >= .95 and c["G6"]["ci95"][0] >= .9)
o["fidelity_heldout"] = {n: np.mean([d.fidelity(e, E["teacher"][0]) for e in es], 0).round(3).tolist() for n, es in E.items() if n in ("reads", "reads_K0", "own", "w2v", "pca48", "scratch")}
w = np.load(R / "teacher.npz")["words"][:5000].tolist(); ix = {x: i for i, x in enumerate(w)}; e = d.unit(E["reads"][0] - E["reads"][0].mean(0)); o["neighbours"] = {x: [w[i] for i in np.argsort(-(e @ e[ix[x]]))[1:9]] for x in ("money", "car", "river", "king", "happy", "doctor", "war", "music", "red", "run") if x in ix}
if not DRY or "--human" in sys.argv:
    sys.path.insert(0, str(d.H.parent / "meaning_v2")); import metric
    for k in ("men", "simlex", "wordsim"): m = metric.Metric(k); o[k] = {n: round(float(np.mean([m((lambda u: u @ u.T)(d.unit(e - e.mean(0))))[0] for e in es])), 3) for n, es in E.items() if n in ("reads", "reads_K0", "own", "w2v", "pca48", "scratch", "teacher")}
(R / "dry.json" if DRY else d.H / "result.json").write_text(json.dumps(o, indent=1)); print(json.dumps(o))
