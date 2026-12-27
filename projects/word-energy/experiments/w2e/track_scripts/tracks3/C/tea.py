"""Teacher helpers. V=5000 words, Google News (300D), centred, unit rows; words without a teacher row are never used."""
import sys; from pathlib import Path
C = Path(__file__).resolve().parent; ROOT = C.parents[2]; W = ROOT / "experiments/w2e"; sys.path[:0] = [str(W / p) for p in ("sgns_vocab5k_v1", "spin_read_v1", "sgns_count_v1", "sgns_scale_v1")]
import numpy as np
V = 5000
def load(k="gnews"):
    z = np.load(W / "sgns_distill_v1/runs/teacher.npz"); ok = z[k + "_ok"][:V]; t = z[k][:V].astype(np.float32); t = t - t[ok].mean(0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9); t[~ok] = 0; return t, ok
def pca(t, ok, D=48, seed=0):
    """top-D PCA rows, then a fixed random rotation so that every wheel gets a similar share of the variance"""
    e, u = np.linalg.eigh(t[ok].T @ t[ok]); p = t @ u[:, ::-1][:, :D]; q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(D, D))); return (p @ q).astype(np.float32)
def noise():
    c = np.load(W / "sgns_vocab5k_v1/runs/data/vocab.npz")["count"][:V].astype(float) ** .75; return c / c.sum()
def held(w, v):
    """10% of unordered word pairs are never trained on"""
    a, b = np.minimum(w, v).astype(np.uint64), np.maximum(w, v).astype(np.uint64); x = (a * np.uint64(5003) + b + np.uint64(17)) * np.uint64(0x9E3779B97F4A7C15); return (x >> np.uint64(40)) % np.uint64(10) == 0
def nb(t, ok, tau, train=True):
    """P_T(v|w) = softmax(cos/tau) over allowed v (train: held-out pairs removed), float32 (V,V)"""
    s = t @ t.T / tau; s[:, ~ok] = -np.inf; np.fill_diagonal(s, -np.inf); i = np.arange(V)
    for a in range(0, V, 500): h = held(i[a:a + 500, None], i[None]); s[a:a + 500][h if train else ~h] = -np.inf
    s -= s.max(1, keepdims=True); np.exp(s, out=s); s /= s.sum(1, keepdims=True); return s
