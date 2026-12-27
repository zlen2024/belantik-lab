"""references: teacher(s), PCA48, from-scratch models, on the same measures"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
from t import *; import pipe
X, ok, words = teacher(); hold = split(); d, neg, _ = pipe.dev_set(V); d, neg = d[:20000], neg[:20000]; print("ok", ok.sum(), "missing", words[~ok][:12])
def corp(U):
    U = unit(U); h = U[d[:, 0]]; s = (h * U[d[:, 1]]).sum(1); return np.mean([((s > t) + .5 * (s == t)).mean() for k in range(10) for t in [(h * U[neg[:, k]]).sum(1)]]) - .5
def show(n, U, arm="cos", e=None, K=1.25): print(n, "corpus", round(float(corp(U)), 4), "rep", reads(U if e is None else e, arm, K, X, ok, hold, 2), flush=True)
def pca(Y, k=48): m = Y - Y[ok].mean(0); u, s, vt = np.linalg.svd(m[ok], full_matrices=False); return (m @ vt[:k].T) * ok[:, None]
for n in ("gnews", "v3", "sgns300", "gnews+v3", "gnews+sgns300", "gnews+v3+sgns300"): Y, o, _ = teacher(n); show(n, Y); show(n + " PCA48", pca(Y))
R = Path("runs")
for f, arm in (("w2v_D48_K1.0_J1.0_st0.1_p4792320_s012.npz", "w2v"), ("own_D48_K1.25_J1.0_st0.2_p4792320_s012.npz", "own"), ("reads_D48_K1.25_J1.0_st-14.0_p4792320_s0.npz", "own")):
    e = np.load(R / f)["emb"][0].astype(np.float32) * (2. ** -14 if "reads" in f else 1); g = e[0] - e[0].mean(0) + e[1] - e[1].mean(0); show("scratch " + f[:16], g, arm, e)
