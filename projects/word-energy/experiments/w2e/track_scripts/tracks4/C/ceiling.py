"""ORACLE upper reference on DEV: the two true Google News vectors of each pair, gated by the context mean. Not a trained method."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import load; from panel import *
D = load.dev(); K = D["key"]; y = D["ev"]["ctx"]; pr = np.array([p["rank"] for p in D["pairs"]])[D["ev"]["pair"]]; g = unit(np.stack([(idf[c] @ X[c]) for c in (r[use_[r]] for r in y)])); c = X[K["cand"]]; A, B = X[pr[:, 0]], X[pr[:, 1]]; oo = X[K["orig"]]; d = ((A - B) * g).sum(1); e = lambda a, C: np.einsum("nd,nkd->nk", a, C); R = {}
for b in (0, 5, 10, 20, 50): q = 1 / (1 + np.exp(-b * d))[:, None]; a = q * A + (1 - q) * B; m = load.metrics(D, e(a, c), e(a, oo)); R[b] = m; print("ORACLE two vectors, beta", b, {k: v for k, v in m.items() if "_" not in k})
w = unit(A + B)
for l in (.25, .5, 1, 2): m = load.metrics(D, e(w + l * g, c)); print("one mean vector + context", l, {k: v for k, v in m.items() if "_" not in k}, "| paired SD of M against ORACLE beta 10", (R[10]["M_pairs"] - m["M_pairs"]).std().round(3), "SENSE", (R[10]["SENSE_pairs"] - m["SENSE_pairs"]).std().round(3))
