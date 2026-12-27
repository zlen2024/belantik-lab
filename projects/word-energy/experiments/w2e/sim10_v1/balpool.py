"""Balanced gate from REAL THRML counts (K = 0, host lookup). increment = -(LUT[count] - 32 y) * (count_on - count_off), integers only.
Free phase: 32 hubs x 32 reads. Clamped phases: the placed s-a and t-b edges carry +J (hub +1) or -J (hub -1), as in rw_fast.clamped_moments."""
import bal, pool, numpy as np, jax, jax.numpy as jnp; from sim import rw, c; from big import F
M, J = 32, 1.; READS, WARM, GAP = 32, 8, 8
def program(key, h, g):
    N, E, w0, col, _ = rw.graph(c, 2, M, 0.); E = E[w0 != 0]; q, W = bal.gate(J), bal.weights(J); D = M * c; B = h.shape[0]
    w = np.array([W[N[u][0]][N[v][0]] if N[u][0] in "abc" else W[N[v][0]][N[u][0]] for u, v in E], np.float32)
    aux = jnp.tile(jnp.array([q["a0"], -q["a0"], 0.], h.dtype), (B, D)); f = jnp.concatenate([h, g, aux, jnp.full((B, M), bal.lut.f0 / 2 + c * q["yb"], h.dtype), jnp.zeros((B, len(N) - 5 * D - M), h.dtype)], 1).T
    hubs = set(range(5 * D, 5 * D + M)); prog, bl = F.build(jax.random.fold_in(key, 1), E.tolist(), w, col.tolist(), f, hubs, 32, "xoshiro"); k = jax.random.split(key, len(bl) + 1)
    st = [jax.random.bernoulli(z, jax.nn.sigmoid(2 * f[np.array(b)])) for z, b in zip(k, bl)]; keep = tuple(j for j, b in enumerate(bl) if b[0] in hubs)
    return k[-1], prog, st, keep, np.argsort(np.concatenate([bl[j] for j in keep])), [len(bl[j]) for j in keep]
def hub_counts(key, h, g, reads=READS, warm=WARM, gap=GAP):
    k, prog, st, keep, inv, n = program(key, h, g); obs = F.Count(keep, tuple((m, h.shape[0]) for m in n))
    return jnp.concatenate(F.sample_with_observation(k, prog, F.SamplingSchedule(warm, reads, gap), st, [], obs.init(), obs)[0])[inv].T.astype(jnp.int32)
def count_diff(k_on, k_off, h, g, S):
    old = rw.J; rw.J = J; on = F.clamped_moments(k_on, h, g, True, 32, S); rw.J = -J; off = F.clamped_moments(k_off, h, g, True, 32, S); rw.J = old; return jnp.round((on - off) * S).astype(jnp.int32)
def table(gain=1., reads=READS):
    n = M * reads; p = np.clip(np.arange(n + 1) / n, .5 / n, 1 - .5 / n); return np.round(8 * M * np.interp(gain * (np.log(p) - np.log1p(-p) - bal.lut.f0), bal.lut.x, bal.lut.gx)).astype(np.int32)
def make(gain):
    L = table(gain)
    def sampled(key, h, g, y, K, S): k = jax.random.split(key, 3); n = hub_counts(k[2], h, g).sum(1); return -(jnp.asarray(L)[n] - M * y.astype(jnp.int32))[:, None] * count_diff(k[0], k[1], h, g, S)
    return sampled
g05, g1, g2 = make(.5), make(1.), make(2.)
