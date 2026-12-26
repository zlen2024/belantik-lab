"""Memory-light pairs for any V <= 65,534: a subsampled token stream (uint16) with row separators; pairs are drawn by rejection, uniform over the same set of directed window-5 pairs that data.py lists explicitly."""
import json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent / "runs/data"; OOV, EOR, WIN, T_SUB = 65535, 65534, 5, 1e-3


class Pairs:
    def __init__(self, V, articles=None, part="train"):
        """articles: number of TRAIN articles in hash order (None = all). Counts (hence noise and subsampling) always come from all tokenised TRAIN articles."""
        self.V = V; c = np.load(HERE / "vocab.npz")["count"][:V].astype(float); f = c / c.sum(); self.count = c; self.keep = np.minimum(1, np.sqrt(T_SUB / f) + T_SUB / f)
        q = c ** .75; self.noise = q / q.sum(); self.cdf = np.cumsum(self.noise); self.cdf[-1] = 1.
        t = np.memmap(HERE / f"tok_{part}.bin", np.uint16, "r"); art = np.load(HERE / f"art_{part}.npy"); n = articles or len(art) - 1; end = art[n]; rng = np.random.default_rng([20261226, V, dict(train=0, dev=1, test=2)[part]])
        cache = HERE / f"stream_{part}_V{V}_n{n}.npy"
        if not cache.exists():
            kp = np.zeros(65536, np.float32); kp[:V] = self.keep; kp[EOR] = 2; out = []
            for a in range(0, end, 4_000_000):
                x = np.asarray(t[a:min(a + 4_000_000, end)]); x = x[rng.random(len(x), np.float32) < kp[x]]
                out.append(np.repeat(x, np.where(x == EOR, WIN, 1)))      # five separators: a window of 5 can never cross a row
            np.save(cache, np.concatenate(out))
        self.s = np.load(cache, mmap_mode="r"); self.n = n
        if part != "train":                                                 # article of every stream position, for the bootstrap
            kp = np.zeros(65536, np.float32); kp[:V] = self.keep; kp[EOR] = 2; rng = np.random.default_rng([20261226, V, dict(train=0, dev=1, test=2)[part]]); x = np.asarray(t[:end]); k = rng.random(len(x), np.float32) < kp[x]
            d = np.repeat(np.searchsorted(art, np.arange(end), "right")[k] - 1, np.where(x[k] == EOR, WIN, 1)); assert len(d) == len(self.s); self.doc = d

    def draw(self, rng, n, pos=False):
        got, m = [], 0
        while m < n:
            k = int((n - m) * 1.5) + 100; i = rng.integers(0, len(self.s) - WIN, k); o = rng.integers(1, WIN + 1, k); a, b = self.s[i], self.s[i + o]; ok = (a < self.V) & (b < self.V) & (a != b); sw = rng.random(k) < .5
            p = np.stack([np.where(sw, b, a), np.where(sw, a, b)] + ([i] if pos else []), 1)[ok].astype(np.int32); got.append(p); m += len(p)
        return np.concatenate(got)[:n]

    def negatives(self, rng, shape): return np.searchsorted(self.cdf, rng.random(shape), "right").clip(0, self.V - 1).astype(np.int32)

    def pair_mass(self):
        """number of directed pairs available, exactly"""
        t = 0
        for o in range(1, WIN + 1):
            for a in range(0, len(self.s) - o, 4_000_000):
                e = min(a + 4_000_000, len(self.s) - o); x, y = self.s[a:e], self.s[a + o:e + o]; t += int(((x < self.V) & (y < self.V) & (x != y)).sum())
        return 2 * t


def dev_set(V, n=60_000, n_neg=10, part="dev"):
    P = Pairs(V, part=part); rng = np.random.default_rng([7, V] + [1] * (part == "test")); p = P.draw(rng, n, True); neg = P.draw(rng, n * n_neg)[:, 1].reshape(n, n_neg)
    return p[:, :2], neg, P.doc[p[:, 2]]
