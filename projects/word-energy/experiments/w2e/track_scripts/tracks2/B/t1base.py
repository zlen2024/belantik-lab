from lib import *
class PS:
    def __init__(self, z, zs, B=16):
        a = abs(z); self.q = np.quantile(a, np.linspace(0, 1, B + 1)[1:-1]); b = np.searchsorted(self.q, a); self.as_ = np.array([np.sign(z[b == k]).mean() for k in range(B)]); self.b = np.searchsorted(self.q, abs(zs)); self.sg = np.sign(zs); self.B = B; self.ex = np.sign(z).mean() / 2
    def __call__(self, x):
        k = x.shape[-1] // 2; A = np.sign(x[..., :k] - x[..., k:]) * self.sg / 2; A = A.mean(tuple(range(A.ndim - 1))) if A.ndim > 1 else A
        v = [A[self.b == j] for j in range(self.B)]; return sum(self.as_[j] * v[j].mean() for j in range(self.B)) / self.B, np.sqrt(sum(self.as_[j] ** 2 * v[j].var() / len(v[j]) for j in range(self.B))) / self.B
class Setup:
    def __init__(self, D, s, N):
        self.D, self.N = D, N; self.e = e = emb(D, s); self.d, self.n = dev(); self.h = e[0][self.d[:, 0]]; r = np.random.default_rng(5); ii = r.choice(len(self.d), N, replace=False); jj = r.integers(0, 20, N)
        self.HS = np.concatenate([e[0][self.d[ii, 0]]] * 2); self.GS = np.concatenate([e[1][self.d[ii, 1]], e[1][self.n[ii, jj]]]); M = D // c; f = rw.field_f(M, 1.)
        self.ref = np.sign(self.full(jax.jit(lambda h, x: rw.marginals(ev(h, x) + f, 1.).mean(-1)))).mean() / 2
    def full(self, F_):
        a = np.asarray(F_(self.h, self.e[1][self.d[:, 1]])); return np.concatenate([a - np.asarray(F_(self.h, self.e[1][self.n[:, k]])) for k in range(8)])
