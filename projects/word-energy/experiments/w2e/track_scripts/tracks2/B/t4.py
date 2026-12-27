"""argv: cmp D seed N T   signed comparator (2M hubs, wheels alternate + pos / - neg, f=0)."""
import t1base as B
from lib import *
D, s, N, T = map(int, sys.argv[1:5]); X = B.Setup(D, s, N); M = 2 * (D // c); sg = np.tile([1., -1.], M // 2); win = 64; R = dict(ref=X.ref)
def inter(a, b): n = len(a); return np.stack([a.reshape(n, -1, c), b.reshape(n, -1, c)], 2).reshape(n, 2 * D)
HP, GP = inter(X.HS[:N], X.HS[:N]), inter(X.GS[:N], X.GS[N:])
for K in (.5, 1.):
    F_ = jax.jit(lambda h, g: rw.marginals(ev(h, g, sg), K).mean(-1) - .5)
    z = np.concatenate([np.concatenate([np.asarray(F_(inter(X.h[i:i + 25000], X.h[i:i + 25000]), inter(X.e[1][X.d[i:i + 25000, 1]], X.e[1][X.n[i:i + 25000, k]]))) for i in range(0, len(X.d), 25000)]) for k in range(4)])
    xs = np.asarray(F_(HP, GP)); ps = B.PS(z, xs); t = time.time(); Y = np.asarray(hubs(jax.random.key(31 + s), M, K, 0., HP, GP, T, win, sign=sg)).astype(np.float32) / win; y = Y.mean(1); m = y[4:].mean(0) - .5; row = []
    P = np.asarray(jax.jit(lambda h, g: rw.marginals(ev(h, g, sg), K))(HP, GP)).T
    for S in (64, 128, 256, 512, 1024, 2048, 4096, 8192):
        l = S // win; q = np.stack([y[x:x + l].mean(0) - .5 for x in range(4, len(y) - l + 1, l)][:8]); v, se = ps(np.concatenate([q, -q], -1)); row.append((S, v / X.ref, se / X.ref))
    R[f"cmp K={K}"] = dict(exact=ps.ex / X.ref, rows=row); print(f"D={D} s={s} comparator {M} hubs K={K} exact/ref {ps.ex / X.ref:.3f} slope {np.polyfit(P.ravel(), Y[4:].mean(0).ravel(), 1)[0]:.3f} bias {(Y[4:].mean(0) - P).mean():.4f}", " ".join(f"{a}:{b:.2f}" for a, b, _ in row), f"(se {row[-1][2]:.3f}) {time.time() - t:.0f}s", flush=True)
(OUT / f"t4_D{D}_s{s}.json").write_text(json.dumps(R, default=float))
