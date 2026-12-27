"""Auxiliary-spin readout: hub edges off (hub/relay idle), score = sum_d count(b_d) - count(a_d), SAME sites and edges s-a,s-b,t-a,t-b,s-c,t-c. argv: D seed N T al:a0:comp ..."""
import t1base as B
from lib import *
D, s, N, T = map(int, sys.argv[1:5]); X = B.Setup(D, s, N)
def exact(al, a0, e):
    lc = lambda x: jnp.logaddexp(x, -x)
    @jax.jit
    def F_(h, g):
        w = jnp.stack([s_ * h + t_ * g + lc(al * (s_ + t_) + a0) + lc(al * (s_ + t_) - a0) + lc(e * (s_ - t_)) for s_, t_ in ((1, 1), (-1, -1), (1, -1), (-1, 1))]); p = jax.nn.softmax(w, 0)
        v = jnp.array([np.tanh(al * k - a0) - np.tanh(al * k + a0) for k in (2, -2, 0, 0)]); return (p * v[:, None, None]).sum(0).sum(-1)[:, None]
    return F_
def program(al, a0, e, h, g):
    names, E, _, col, _ = rw.graph(c, L, D // c, 1.); w = np.zeros(len(E), np.float32)
    for i, (a, b) in enumerate(E):
        k = {names[a][0], names[b][0]}
        if k & {"y", "r"}: continue
        z = (k & {"a", "b", "c"}).pop(); o = (k - {z}).pop(); w[i] = al if z in "ab" else e if o == "s" else -e
    keep = w != 0; n = 5 * D; f = np.zeros((n, len(h)), np.float32); f[:D] = h.T; f[D:2 * D] = g.T; f[2 * D::3] = a0; f[2 * D + 1::3] = -a0
    return E[keep], w[keep], col[:n], f
def counts(key, al, a0, e, h, g, T, win):
    E, w, col, f = program(al, a0, e, h, g); n = 5 * D; want = {i for i in range(2 * D, n) if (i - 2 * D) % 3 < 2}; sg = np.array([(-1 if (i - 2 * D) % 3 == 0 else 1) for i in range(n)])
    prog, blocks = F.build(jax.random.fold_in(key, 1), E.tolist(), w, col.tolist(), jnp.asarray(f), want, 32, "xoshiro"); k = jax.random.split(key, len(blocks) + 1)
    init = [jax.random.bernoulli(k[j], jax.nn.sigmoid(2 * jnp.asarray(f)[np.array(b)])) for j, b in enumerate(blocks)]; kp = [j for j, b in enumerate(blocks) if b[0] in want]; assert sum(len(blocks[j]) for j in kp) == 2 * D
    class O(AbstractObserver):
        def init(s_): return (jnp.zeros((), jnp.int32), jnp.zeros((T // win, f.shape[1]), jnp.int32))
        def __call__(s_, p, sf, sc, carry, it):
            m, a = carry; return (m + 1, a.at[m // win].add(sum((sf[j] * jnp.asarray(sg[blocks[j]])[:, None]).sum(0) for j in kp))), None
    o = O(); (_, a), _ = sample_with_observation(k[-1], prog, SamplingSchedule(0, T, 1), init, [], o.init(), o); return np.asarray(a).astype(np.float32)
if __name__ == "__main__":
    R = dict(ref=X.ref); win = 4; print(f"D={D} seed={s} ref {X.ref:.4f}")
    for a in sys.argv[5:]:
        al, a0, comp = map(float, a.split(":")); e = comp * .5 * float(np.arccosh(np.cosh(2 * al + a0) * np.cosh(2 * al - a0) / np.cosh(a0) ** 2)); F_ = exact(al, a0, e); z = X.full(F_)[:, 0]; xs = np.asarray(F_(X.HS, X.GS))[:, 0]
        t = time.time(); y = counts(jax.random.key(17 + s), al, a0, e, X.HS, X.GS, T, win) / win; ps = B.PS(z, xs[:N] - xs[N:]); w0 = 16 // win; m = 2 * y[w0:].mean(0); g = 64 // win; bm = 2 * y[w0:]; bm = bm[:len(bm) // g * g].reshape(-1, g, 2 * N).mean(1)
        row = []
        for S in (4, 8, 16, 32, 64, 128, 256, 512, 1024):
            l = S // win
            if w0 + l > len(y): break
            v, se = ps(np.stack([y[x:x + l].mean(0) for x in range(w0, len(y) - l + 1, l)][:8])); row.append((S, v / X.ref, se / X.ref))
        v0 = ps(y[:4].mean(0))[0] / X.ref
        R[a] = dict(e=e, exact=ps.ex / X.ref, rows=row, slope=np.polyfit(xs, m, 1)[0], bias=(m - xs).mean(), sd_sweep=np.sqrt(64 * bm.var(0, ddof=1).mean()), sd_signal=xs.std())
        r = R[a]; print(f"{a} e={e:.2f} exact/ref {r['exact']:.3f} slope {r['slope']:.3f} bias {r['bias']:.3f} signal sd {r['sd_signal']:.2f} noise sd per sqrt(sweep) {r['sd_sweep']:.1f} | w16 " + " ".join(f"{S}:{v:.2f}" for S, v, _ in row) + f" (se {row[-1][2]:.3f}) w0 16:{v0:.2f} {time.time() - t:.0f}s", flush=True)
    (OUT / f"t2_D{D}_s{s}_{len(sys.argv)}.json").write_text(json.dumps(R, default=float))
