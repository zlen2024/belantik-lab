"""argv: D seed N T K:m[:q] ...   THRML hub counts on N (pos,neg) OLD v1 DEV pairs; post-stratified gain as a fraction of the exact standard readout."""
from lib import *
import lib
D, s, N, T = map(int, sys.argv[1:5]); M = D // c; e = emb(D, s); d, n = dev(); win = 64
h = e[0][d[:, 0]]; r = np.random.default_rng(5); ii = r.choice(len(d), N, replace=False); jj = r.integers(0, 20, N)
HS = np.concatenate([e[0][d[ii, 0]]] * 2); GS = np.concatenate([e[1][d[ii, 1]], e[1][n[ii, jj]]])
_g = lib.graph
def zgraph(q):
    def g(M, K, f, h, g_, sign=None):
        E, w, col, fl = _g(M, K, f, h, g_, sign); z = len(col); D = M * c
        return np.r_[E, [(5 * D + b, z) for b in range(M)]], np.r_[w, np.full(M, q)].astype(np.float32), np.r_[col, 1 - col[5 * D]], np.c_[fl, np.zeros(len(fl), fl.dtype)]
    return g
def exact(K, f, q):
    @jax.jit
    def F_(h, x):
        u = ev(h, x) + f
        if q:
            lz = lambda u: rw.logZ(u, K); z = jax.nn.sigmoid(lz(u + 2 * q) - lz(u - 2 * q) - 2 * q * M); return jnp.stack([z], -1)
        p = rw.marginals(u, K); return jnp.stack([p.mean(-1), p[:, 0], p[:, M // 2]], -1)
    return F_
def gain_full(F_):
    a = np.asarray(F_(h, e[1][d[:, 1]])); return np.concatenate([a - np.asarray(F_(h, e[1][n[:, k]])) for k in range(8)])
class PS:
    def __init__(self, z, zs, B=16):
        self.z = z; a = abs(z); self.q = np.quantile(a, np.linspace(0, 1, B + 1)[1:-1]); b = np.searchsorted(self.q, a); self.as_ = np.array([np.sign(z[b == k]).mean() for k in range(B)]); self.b = np.searchsorted(self.q, abs(zs)); self.sg = np.sign(zs); self.B = B; self.ex = np.sign(z).mean() / 2
    def __call__(self, x):
        k = x.shape[-1] // 2; A = np.sign(x[..., :k] - x[..., k:]) * self.sg / 2; A = A.mean(tuple(range(A.ndim - 1))) if A.ndim > 1 else A
        v = [A[self.b == j] for j in range(self.B)]; return sum(self.as_[j] * v[j].mean() for j in range(self.B)) / self.B, np.sqrt(sum(self.as_[j] ** 2 * v[j].var() / len(v[j]) for j in range(self.B))) / self.B
ref = np.sign(gain_full(exact(1., rw.field_f(M, 1.), 0))[:, 0]).mean() / 2; print(f"D={D} seed={s} N={N} T={T} exact standard gain {ref:.4f}", flush=True)
R = {"ref": ref}
SS = [x for x in (64, 128, 256, 512, 1024, 2048, 4096, 8192) if x <= T]
for a in sys.argv[5:]:
    v = [eval(x) for x in a.split(":")]; K, m, q = float(v[0]), v[1], (v[2] if len(v) > 2 else 0); t = time.time(); f = base(M, K, m); F_ = exact(K, f, q); z = gain_full(F_); xs = np.asarray(F_(HS, GS)); zs = xs[:N] - xs[N:]
    if q:
        lib.graph = zgraph(q); names = rw.graph(c, L, M, K)[0]; Y = lib.hubs(jax.random.key(7 + s), M, K, f, HS, GS, T, win); 
    else: lib.graph = _g; Y = lib.hubs(jax.random.key(7 + s), M, K, f, HS, GS, T, win)
    Y = np.asarray(Y).astype(np.float32) / win       # (blocks, M, 2N)
    P = np.asarray(jax.jit(lambda h, x: rw.marginals(ev(h, x) + f, K))(HS, GS)).T
    reads = dict(all=(Y.mean(1), 0), end=(Y[:, 0], 1), mid=(Y[:, M // 2], 2))
    if q: reads = dict(hubs_with_z=(Y.mean(1), 0))
    b2 = max(1, 256 // win); half = Y[b2:]
    if not q: print(a, "P slope %.3f bias %.4f" % (np.polyfit(P.ravel(), half.mean(0).ravel(), 1)[0], (half.mean(0) - P).mean()), "%.0fs" % (time.time() - t))
    for k, (y, i) in reads.items():
        ps = PS(z[:, i], zs[:, i]); nb = len(y); p = y[b2:].mean(0)
        # tau from batch means of 2048 sweeps
        w = 2048 // win; bm = y[b2:]; g = len(bm) // w; tau = float("nan")
        if g >= 3: bm = bm[:g * w].reshape(g, w, -1).mean(1); tau = 2048 * bm.var(0, ddof=1).mean() / (xs[:, i] * (1 - xs[:, i])).mean()
        out = []
        for warm in (0, 256):
            row = []
            for S in SS:
                w0, l = warm // win, S // win
                if w0 + l > nb: continue
                segs = [y[w0:w0 + l].mean(0)]
                if warm: segs = [y[x:x + l].mean(0) for x in range(w0, nb - l + 1, l)][:8]
                g_, se = ps(np.stack(segs)); row.append((S, g_ / ref, se / ref)); R[f"{a}|{k}|{warm}|{S}"] = (g_ / ref, se / ref)
            out.append(f"w{warm}: " + " ".join(f"{S}:{x:.2f}" for S, x, _ in row) + f" (se {row[-1][2]:.3f})")
        print(f"  {k:5s} exact/ref {ps.ex / ref:.3f} tau {tau:.0f} | " + " | ".join(out), flush=True); R[f"{a}|{k}|exact"] = ps.ex / ref; R[f"{a}|{k}|tau"] = tau
if len(sys.argv) > 5:   # control: agreement count of independent spins, J=0
    pr = (1 + np.tanh(HS) * np.tanh(GS)) / 2; F_ = jax.jit(lambda h, x: (jnp.tanh(h) * jnp.tanh(x)).sum(-1)[:, None]); ps = PS(gain_full(F_)[:, 0], (lambda x: x[:N, 0] - x[N:, 0])(np.asarray(F_(HS, GS))))
    o = [(S, ps(r.binomial(S, pr).sum(1).astype(float))[0] / ref) for S in (1, 4, 16, 64, 128, 256, 1024)]; print("  XNOR J=0 control exact/ref %.3f" % (ps.ex / ref), " ".join(f"{a}:{b:.2f}" for a, b in o)); R["xnor"] = o
p = OUT / f"t1_D{D}_s{s}_{'_'.join(x.replace('/', 'o').replace(':', '-') for x in sys.argv[5:])}.json"; p.write_text(json.dumps(R, default=float))
