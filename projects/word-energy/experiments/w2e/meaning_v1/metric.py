"""Spearman between two word-by-word similarity matrices, raw and after removing word frequency, with a bootstrap over WORDS."""
import numpy as np
from scipy.stats import rankdata
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
Z = np.load(Path(__file__).resolve().parent / "runs/reference.npz"); WORDS = [str(w) for w in Z["words"]]; IDX = {w: i for i, w in enumerate(WORDS)}; REF = Z["sim"]; LF = np.log(Z["count"].astype(float)); V = 1000


def pairs(kind):
    if kind == "usage": i, j = np.triu_indices(V, 1); return i, j, REF[i, j]
    R = {}
    for l in (ROOT / "experiments/gaussian_benchmark/data/MEN.txt").read_text(encoding="utf8").splitlines():
        a, b, y = l.split(); a, b = IDX.get(a), IDX.get(b)
        if a is not None and b is not None and a != b: R[min(a, b), max(a, b)] = float(y)
    i, j = np.array(sorted(R)).T; return i, j, np.array([R[k] for k in sorted(R)])


class Metric:
    def __init__(self, kind, partial, B=2000, seed=11):
        self.i, self.j, y = pairs(kind); a, b = LF[self.i], LF[self.j]; self.X = np.stack([np.ones(len(a)), rankdata(a + b), rankdata(abs(a - b))], 1) if partial else np.ones((len(a), 1))
        self.y = self.res(y); self.W = np.random.default_rng(seed).multinomial(V, np.ones(V) / V, B).astype(np.float32)

    def res(self, v): r = rankdata(v); r = (r - r.mean()) / r.std(); return r - self.X @ np.linalg.lstsq(self.X, r, rcond=None)[0]

    def q(self, v): m = np.zeros((V, V), np.float32); m[self.i, self.j] = v; return ((self.W @ m) * self.W).sum(1).astype(float)

    def __call__(self, sim):
        """point estimate and bootstrap draws for one similarity matrix"""
        x, y = self.res(sim[self.i, self.j]), self.y; n, sx, sy, xx, yy, xy = [self.q(v) for v in (np.ones_like(x), x, y, x * x, y * y, x * y)]
        return float((x * y).mean() / (x.std() * y.std())), (xy / n - sx * sy / n ** 2) / np.sqrt((xx / n - (sx / n) ** 2) * (yy / n - (sy / n) ** 2))
