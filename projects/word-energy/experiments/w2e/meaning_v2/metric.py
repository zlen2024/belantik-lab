"""Spearman after removing word frequency, with a bootstrap over WORDS. usage: every pair of the 5,000 words; men / simlex / wordsim: human ratings."""
import zipfile, numpy as np
from pathlib import Path
from scipy.stats import rankdata
H = Path(__file__).resolve().parent; E = H.parents[1]; Z = np.load(H / "runs/reference.npz"); WORDS = Z["words"].tolist(); IDX = {w: i for i, w in enumerate(WORDS)}; REF = Z["sim"]; LF = np.log(Z["count"].astype(float)); V = len(WORDS)

def human(kind):
    if kind == "men": L = [l.split() for l in (E / "gaussian_benchmark/data/MEN.txt").read_text(encoding="utf8").splitlines()]; L = [(a, b, y) for a, b, y in L]
    if kind == "simlex": L = [l.split("\t") for l in zipfile.ZipFile(E / "gaussian_benchmark/data/SimLex-999.zip").read("SimLex-999/SimLex-999.txt").decode().splitlines()]; k = L[0].index("SimLex999"); L = [(l[0], l[1], l[k]) for l in L[1:] if len(l) > k]
    if kind == "wordsim": L = [l.split("\t")[:3] for l in (E / "wordsim353_source.tsv").read_text(encoding="utf8").splitlines() if l.strip() and l[0] != "#"]; L = [l for l in L if l[2].replace(".", "").isdigit()]
    R = {}
    for a, b, y in L:
        a, b = IDX.get(a.lower()), IDX.get(b.lower())
        if a is not None and b is not None and a != b: R[min(a, b), max(a, b)] = float(y)
    i, j = np.array(sorted(R)).T; return i, j, np.array([R[k] for k in sorted(R)])

class Metric:
    def __init__(self, kind, partial=1, seed=11):
        self.full = kind == "usage"; self.i, self.j, y = (*np.triu_indices(V, 1), None) if self.full else human(kind); self.i, self.j = self.i.astype(np.int32), self.j.astype(np.int32); y = REF[self.i, self.j] if y is None else y; B = 1000 if self.full else 4000
        a, b = LF[self.i], LF[self.j]; X = np.stack([rankdata(a + b), rankdata(abs(a - b))], 1) if partial else np.zeros((len(a), 0)); X = (X - X.mean(0)) / np.maximum(X.std(0), 1e-9) if partial else X; self.X = X.astype(np.float32); self.G = np.linalg.pinv((X.T @ X) / len(a)) if partial else None; del a, b, X
        self.y = self.res(y); self.W = np.random.default_rng(seed).multinomial(V, np.ones(V) / V, B).astype(np.float32); self.P = None if self.full else self.W[:, self.i] * self.W[:, self.j]; self.n = self.q(np.ones(len(self.i), np.float32)); self.sy = self.q(self.y); self.yy = self.q(self.y ** 2)
    def res(self, v):
        r = rankdata(v); r = ((r - r.mean()) / r.std()).astype(np.float32); return r if self.G is None else (r - self.X @ (self.G @ (self.X.T.astype(np.float64) @ r / len(r))).astype(np.float32))
    def q(self, v):
        if not self.full: return (self.P @ v).astype(float)
        m = np.zeros((V, V), np.float32); m[self.i, self.j] = v; return np.einsum("bi,bi->b", self.W @ m, self.W, dtype=np.float64)
    def __call__(self, sim):
        x, y, n = self.res(sim[self.i, self.j]), self.y, self.n; sx, xx, xy = self.q(x), self.q(x * x), self.q(x * y)
        return float(np.corrcoef(x, y)[0, 1]), (xy / n - sx * self.sy / n ** 2) / np.sqrt((xx / n - (sx / n) ** 2) * (self.yy / n - (self.sy / n) ** 2))
