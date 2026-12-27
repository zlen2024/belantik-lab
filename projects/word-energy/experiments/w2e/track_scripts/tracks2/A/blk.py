"""THRML: block-gated rule. n hub snapshots of one free chain; snapshot j gates clamped block j. Only counts and one-bit gates."""
from lib import *
def snaps(key, h, g, n, gap, warm):
    N, D = h.shape; M = D//c; _, E, w, col, _ = rw.graph(c, L, M, K); f = rw.node_fields(c, L, M, K, h, g).T; want = set(range(5*D, 5*D+M))
    prog, bl = F.build(jax.random.fold_in(key, 1), E.tolist(), w, col.tolist(), f, want, 32, "xoshiro"); keep = [j for j, b in enumerate(bl) if b[0] in want]; ks = jax.random.split(key, len(bl)+1)
    class S2(AbstractObserver):
        def init(self): return 0
        def __call__(self, p, sf, sc, q, it): return q, jnp.concatenate([sf[j] for j in keep])
    _, y = sample_with_observation(ks[-1], prog, SamplingSchedule(warm, n, gap), [jax.random.bernoulli(ks[j], jax.nn.sigmoid(2*f[np.array(b)])) for j, b in enumerate(bl)], [], 0, S2())
    return y[:, np.argsort(np.concatenate([bl[j] for j in keep]))].transpose(0, 2, 1)          # (n, N, M)
for D, kind in ((24, "trained"), (24, "early"), (48, "trained"), (48, "early")):
    h, g, lab = pairs(kind, D, 256); M = D//c; ex = np.concatenate(rw.own_grad(K, c)(None, h, g, lab), 1)
    for n, gap, Son, Soff, wf in ((8, 64, 128, 64, 256), (4, 64, 128, 64, 256), (8, 64, 64, 64, 256)):
        def f(k):
            k = jax.random.split(k, 2*n+1); y = snaps(k[0], h, g, n, gap, wf); e = y.astype(jnp.float32)-lab[None, :, None]
            return sum(jnp.tile(jnp.repeat(e[j], c, 1), (1, 2))*(F.clamped_moments(k[1+2*j], h, g, True, 32, Son)-F.clamped_moments(k[2+2*j], h, g, False, 0, Soff)) for j in range(n))/n
        fj = jax.jit(f); q = np.stack([np.asarray(fj(jax.random.key(a))) for a in range(10)]); s = (q*ex).sum((1, 2))/(ex**2).sum()
        print(f"D={D} {kind} n={n} gap {gap} block {Son}/{Soff} warm {wf} sweeps {wf+n*gap+32+n*(Son+Soff)}: slope {s.mean():.3f}±{s.std(ddof=1)/10**.5:.3f} N/S {(((q-ex)**2).mean()/(ex**2).mean())**.5:.3f} noise rms {((q-ex)**2).mean()**.5:.4f}", flush=True)
