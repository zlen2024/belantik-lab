"""Two-stage neighbour search: every word gets a short count, the best `keep` get a long count, the host only sorts integers."""
from readout import *
def search(key, U, qs, s1=256, keep=100, s2=8192):
    V = len(U); Q = len(qs); a = np.repeat(qs, V); b = np.tile(np.arange(V), Q); c1 = sampled(key, U, U, a, b, s1).reshape(Q, V); c1[np.arange(Q), qs] = -10 ** 9
    top = np.argsort(-c1, 1, kind="stable")[:, :keep]; n = Q * keep; c2 = sampled(jax.random.fold_in(key, 999), U, U, np.repeat(qs, keep), top.ravel(), s2, B=min(4096, n + n % 2)).reshape(Q, keep)
    return c1, top, np.take_along_axis(top, np.argsort(-c2, 1, kind="stable"), 1)
def recall(U, qs, order, k=10):
    u = U / np.linalg.norm(U, axis=1, keepdims=True); c = u[qs] @ u.T; c[np.arange(len(qs)), qs] = -9; t = np.argsort(-c, 1)[:, :k]; return float(np.mean([len(set(x) & set(y[:k])) / k for x, y in zip(t, order)])), t
