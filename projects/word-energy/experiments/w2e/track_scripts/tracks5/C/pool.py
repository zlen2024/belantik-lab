"""Pooled integer rule from THRML samples only; drop-in for distill.sampled (same arguments and shape).
increment = -(sum over hubs of (reads of y_b=+1 - target)) * (count_on - count_off). Integers only, no formula moment.
The error and the two clamped counts come from three separate chains with separate keys. lsb = 2^-13 / 32 = 2^-18 at D = 96.
reads 4 or 2: the count is shifted left (x2, x4), so targets stay 0..8 and the lsb is unchanged."""
import functools, big, jax, jax.numpy as jnp, numpy as np
from big import rw, F, c
from thrml.observers import AbstractObserver
SET = {0.: dict(reads=8, warm=8, gap=8), 1.25: dict(reads=8, warm=512, gap=128)}

class Trace(AbstractObserver):
    """records [y_b = +1] of every hub at every read"""
    which: tuple
    def __call__(self, program, free, clamped, carry, it): return None, jnp.concatenate([free[j] for j in self.which])

def program(key, M, K, h, g):
    """same program, fields, J = 0 control and start as big.hub_reads"""
    _, E, w, col, _ = rw.graph(c, 2, M, K); D = M * c; f = rw.node_fields(c, 2, M, K, h, g)
    if rw.J == 0: w = np.where((E >= 5 * D).all(1), w, 0).astype(np.float32); f = f.at[:, 5 * D:5 * D + M].set(rw.field_f(M, K) / 2)
    hubs = set(range(5 * D, 5 * D + M)); f = f.T; prog, bl = F.build(jax.random.fold_in(key, 1), E.tolist(), w, col.tolist(), f, hubs, 32, "xoshiro"); k = jax.random.split(key, len(bl) + 1)
    st = [jax.random.bernoulli(q, jax.nn.sigmoid(2 * f[np.array(b)])) for q, b in zip(k, bl)]; keep = tuple(j for j, b in enumerate(bl) if b[0] in hubs)
    return k[-1], prog, st, keep, np.argsort(np.concatenate([bl[j] for j in keep])), [len(bl[j]) for j in keep]

def hub_counts(key, h, g, K, reads, warm, gap):
    """(N, M) integers 0..reads"""
    k, prog, st, keep, inv, n = program(key, h.shape[1] // c, K, h, g); obs = F.Count(keep, tuple((m, h.shape[0]) for m in n))
    return jnp.concatenate(F.sample_with_observation(k, prog, F.SamplingSchedule(warm, reads, gap), st, [], obs.init(), obs)[0])[inv].T.astype(jnp.int32)

def hub_trace(key, h, g, K, reads, warm, gap):
    """(reads, M, N) bool, for checks"""
    k, prog, st, keep, inv, _ = program(key, h.shape[1] // c, K, h, g)
    return F.sample_with_observation(k, prog, F.SamplingSchedule(warm, reads, gap), st, [], None, Trace(keep))[1][:, inv]

def count_diff(k_on, k_off, h, g, S):
    """integer count_on - count_off over the two replicas, (N, 2D)"""
    return jnp.round((F.clamped_moments(k_on, h, g, True, 32, S) - F.clamped_moments(k_off, h, g, False, 0, S)) * S).astype(jnp.int32)

def parts(key, h, g, y, K, S, reads=None, warm=None, gap=None):
    s = SET[K]; reads, warm, gap = reads or s["reads"], warm or s["warm"], gap or s["gap"]; assert 8 % reads == 0
    k = jax.random.split(key, 3); n = hub_counts(k[2], h, g, K, reads, warm, gap) * (8 // reads)
    return (n - y[:, None].astype(jnp.int32)).sum(1, keepdims=True), count_diff(k[0], k[1], h, g, S), n

def sampled(key, h, g, y, K, S, **kw):
    r, d, _ = parts(key, h, g, y, K, S, **kw); return -r * d
