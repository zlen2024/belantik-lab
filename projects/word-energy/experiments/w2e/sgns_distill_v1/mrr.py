"""Descriptive MRR@10 on the already opened synonym judge (added after the test; no gate). Candidates: every known word except the query."""
import sys, json; sys.argv = ["mrr.py", "--open-test"]; import distill as d, refs, arms, numpy as np
R = d.H / "runs"; Q = refs.load(5000, "test"); X, ok = d.rows("gnews+v3", 5000); X = X.astype(np.float32); q = np.array([a["q"] for a in Q]); G = np.zeros((len(Q), 5000), bool)
for i, a in enumerate(Q): G[i, a["gold"]] = True
L = lambda cs: [d.fields(np.load(R / f"{arms.name(c)}.npy"), c) for c in cs]; S = refs.S
E = {"teacher 1068D": [d.unit(X - X[ok].mean(0))], "PCA-48 teacher": [refs.pca(X, 48, .5)], "Word2Vec, teacher pairs": L(arms.EXACT[3::5]), "spin distill, THRML": L(arms.SAMPLED[:3]), "spin distill, no chain": L(arms.SAMPLED[3:6])}
E["spin scratch, THRML"] = [(lambda e: (e[0] + e[1]).astype(np.float32))(np.load(S / f"reads_D48_K1.25_J1.0_st-14.0_p4792320_s{s}.npz")["emb"][0]) for s in range(3)]; w = np.load(S / "w2v_D48_K1.0_J1.0_st0.1_p4792320_s012.npz")["emb"]; E["Word2Vec scratch"] = [w[s][0] + w[s][1] for s in range(3)]; E["random"] = [np.random.default_rng(s).normal(size=(5000, 48)) for s in range(3)]
def mrr(e):
    e = refs.un(e - e.mean(0)); s = e[q] @ e.T; s[:, ~ok] = -9; s[np.arange(len(q)), q] = -9; t = np.argsort(-s, 1)[:, :10]; h = np.take_along_axis(G, t, 1); return np.where(h.any(1), 1 / (h.argmax(1) + 1), 0.)
o = {}; W = np.random.default_rng(3)
for n, es in E.items(): m = np.stack([mrr(e) for e in es]); a = m.mean(0); o[n] = dict(mrr10=round(float(a.mean()), 4), ci95=np.percentile(a[W.integers(0, len(a), (4000, len(a)))].mean(1), (2.5, 97.5)).round(4).tolist(), seeds=m.mean(1).round(4).tolist(), hit10=round(float((m > 0).mean()), 4)); print(n, o[n])
(d.H / "result_mrr10.json").write_text(json.dumps(dict(queries=len(q), mean_gold=round(float(G.sum(1).mean()), 2), candidates=int(ok.sum()), arms=o), indent=1)); print(len(q), G.sum(1).mean(), ok.sum())
