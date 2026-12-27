"""Agreement rule from THRML counts only. Two coupled phases on the placed s-a and t-b edges: +J (hub clamped +1) and -J (hub clamped -1).
Replica 1 = (s, a), replica 2 = (t, b), each a coupled copy of the two words. Counts: spin up per node, and s = a per pair of nodes.
Score of one replica: n = agreements(+J) + agreements(-J) over D pairs and SW sweeps -> one fixed integer table -> P. Error of replica 1 multiplies the
count difference of replica 2 and the reverse, so error and moment come from independent chains. The host only adds, looks up and multiplies integers."""
import numpy as np, jax, jax.numpy as jnp; from sim import rw, c; from big import F
from thrml.observers import AbstractObserver; import equinox as eqx
J, G, LR, SW, WARM, LSB = .5, .5, .5, 256, 16, -21; F0 = -float(np.log(5))      # rw.J (config J) scales the coupling: 1 normal, 0 = coupling off control
class Obs(AbstractObserver):
    D: int = eqx.field(static=True)
    def init(s, N): return jnp.zeros((4 * s.D, N), jnp.uint16), jnp.zeros((2, N), jnp.int32)
    def __call__(s, program, sf, sc, carry, it):
        x = jnp.concatenate(sf); e = (x[:2 * s.D] == x[2 * s.D:]).reshape(2, s.D, -1); return (carry[0] + x.astype(jnp.uint16), carry[1] + e.sum(1, dtype=jnp.int32)), None
def phase(key, h, g, j, sw):
    N, D = h.shape; f = jnp.concatenate([h, g, g, h], 1).T; E = [(i, 2 * D + i) for i in range(2 * D)]                 # order s, t | a, b
    prog, bl = F.build(jax.random.fold_in(key, 1), E, np.full(2 * D, j), [0] * 2 * D + [1] * 2 * D, f, set(range(4 * D)), 32, "xoshiro"); assert [i for b in bl for i in b] == list(range(4 * D))
    k = jax.random.split(key, len(bl) + 1); st = [jax.random.bernoulli(q, jax.nn.sigmoid(2 * f[np.array(b)])) for q, b in zip(k, bl)]; o = Obs(D); return F.sample_with_observation(k[-1], prog, F.SamplingSchedule(WARM, sw, 1), st, [], o.init(N), o)[0]
def counts(key, h, g, sw=None):
    """integers: agreements (2, N) and count differences (2 replicas, N, 2D) in the order (word 1, word 2)"""
    sw = sw or SW; D = h.shape[1]; a, b = jax.random.split(key); (u, e), (v, w) = phase(a, h, g, J * rw.J, sw), phase(b, h, g, -J * rw.J, sw); d = u.astype(jnp.int32) - v.astype(jnp.int32); s, t, aa, bb = (d[i * D:(i + 1) * D] for i in range(4)); return e + w, jnp.stack([jnp.concatenate([s, aa]).T, jnp.concatenate([bb, t]).T])
def table(D, sw, A):
    """agreement count 0..2 D sw -> integer 0..A. mean agreement gives sum of tanh h tanh g/(1 - (tJ ..)^2) times (1 - tJ^2)"""
    n = np.arange(2 * D * sw + 1); x = (2 * n / sw - 2 * D) / 2 / (1 - np.tanh(J) ** 2); return np.round(A / (1 + np.exp(-(G * x + F0)))).astype(np.int32)
def sampled(key, h, g, y, K, S):
    A = int(round(LR * S / 512 * 2 ** -LSB / SW / 8)) * 8; L = jnp.asarray(table(h.shape[1], SW, A)); n, d = counts(key, h, g); r = L[n] - A // 8 * y.astype(jnp.int32); return -(r[0][:, None] * d[1] + r[1][:, None] * d[0])
