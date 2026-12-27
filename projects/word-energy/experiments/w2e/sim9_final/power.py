"""Power check before spending: width of the 95% pair-bootstrap CI of (student - comparator), mean of the three final sets. No real score is read:
gold = shared signal of both models + noise, scaled so that both sit near an assumed Spearman. Student = the older THRML lookup tables (seeds 1-3)."""
import sys, json; from pathlib import Path; H = Path(__file__).resolve().parent; sys.path[:0] = [str(H), str(H.parent / "sim9_v2")]
import numpy as np, judge9 as J; from pairs import pairs, F; R1 = H.parent / "sim9_v1/runs"; R2 = H.parent / "sim9_v2/runs"
z = np.load(R1 / "src.npz"); w = z["words"].tolist(); ix = {a: i for i, a in enumerate(w)}; S = {n: tuple(np.array(x) for x in zip(*[(ix[a], ix[b]) for a, b in pairs(n) if a in ix and b in ix])) for n in F}; V = np.unique(np.concatenate([np.concatenate(v) for v in S.values()])); S = {n: tuple(np.searchsorted(V, x) for x in v) for n, v in S.items()}
sc = lambda X: J.scorer(X.astype(np.float32), "cos", V, True); M = dict(st=[sc(np.load(R1 / f"lut_K0.0_J1.0_D96_p28M_s{s}.npy")) for s in (1, 2, 3)], gnews=[sc(z["gnews"])], w2v=[sc(np.load(R2 / f"w2v_s{s}.npy")) for s in (1, 2, 3)])
Q = {n: {m: [J.pair_scores(t, *v) for t in ts] for m, ts in M.items()} for n, v in S.items()}; st = lambda x: (x - x.mean()) / x.std(); r = np.random.default_rng(0); o = {}
for c in ("gnews", "w2v"):
    for rho in (.45, .65):
        W, L = [], []
        for rep in range(4):
            D = []
            for n in F:
                a, b = (np.mean(Q[n][m], 0) for m in ("st", c)); g = st(st(a) + st(b)); k = min(rho / np.corrcoef(g, st(a))[0, 1], .99); g = J.cuts(k * g + np.sqrt(1 - k * k) * r.normal(size=len(g))); q = r.poisson(1., (len(a), 500)).astype(float)
                D.append(J.wspear([J.cuts(x) for x in Q[n]["st"]], g, q).mean(0) - J.wspear([J.cuts(x) for x in Q[n][c]], g, q).mean(0))
            p = np.percentile(D, (2.5, 97.5), axis=1); L.append(p[1] - p[0]); m = np.percentile(np.mean(D, 0), (2.5, 97.5)); W.append(m[1] - m[0])
        o[f"{c} rho {rho}"] = dict(width_mean3=round(float(np.mean(W)), 2), width_per_set=dict(zip(F, np.mean(L, 0).round(2).tolist()))); print(c, rho, o[f"{c} rho {rho}"], flush=True)
(H / "power.json").write_text(json.dumps(o, indent=1))
