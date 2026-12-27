"""Track A clamped phase: two replicas of the word pair on the physical edges s-a and t-b of the SAME placed cell (direct coupling J), c and hub idle.
Replica 1: centre field h on site s, context field g on site a. Replica 2: g on site t, h on site b. Edges s-b, t-a set to 0."""
from functools import lru_cache
import jax, jax.numpy as jnp, numpy as np, rw
from thrml import Block, SamplingSchedule, SpinNode, sample_states
from thrml.models import IsingEBM, IsingSamplingProgram

@lru_cache(None)
def nodes(n):
    s, t, a, b = ([SpinNode() for _ in range(n)] for _ in range(4)); return s, t, a, b, list(zip(s + t, a + b))

def run(key, fs, fa, J, warm, samples):
    """fs, fa: flat fields (2n) on colour-0 sites (s, t) and colour-1 sites (a, b). Returns mean spins, same shapes."""
    n = fs.shape[0] // 2; s, t, a, b, E = nodes(n); f = jnp.concatenate([fs, fa])
    m = IsingEBM(s + t + a + b, E, f, jnp.full(2 * n, J, f.dtype), jnp.array(1., f.dtype)); k = jax.random.split(key, 3)
    p = IsingSamplingProgram(m, [Block(s + t), Block(a + b)], [])
    init = [jax.random.bernoulli(k[0], jax.nn.sigmoid(2 * fs)), jax.random.bernoulli(k[1], jax.nn.sigmoid(2 * fa))]
    o = sample_states(k[2], p, SamplingSchedule(warm, samples, 1), init, [], [Block(s + t + a + b)])[0]
    return 2 * o.mean(0, dtype=f.dtype) - 1

def moments(key, h, g, J, warm, sweeps):
    N, D = h.shape; n = N * D; H, G = h.ravel(), g.ravel()
    m = run(key, jnp.concatenate([H, G]), jnp.concatenate([G, H]), J, warm, sweeps)
    return ((m[:n] + m[3 * n:]) / 2).reshape(N, D), ((m[n:2 * n] + m[2 * n:3 * n]) / 2).reshape(N, D)

def sampled_grad(K, c, L, on=(512, 128), off=(256, 256), free=128, share=True, warm_on=16, warm_free=64, KN=5):
    """on/off = sweeps for (positive, negative) pairs; every sweep gives 2 samples of each word spin. Label layout: pair 0 of each group of KN+1 is the positive.
    share: the centre word's off samples are drawn once and used by its KN+1 pairs."""
    def f(key, h, g, label):
        N, D = h.shape; M = D // c; Gp = N // (KN + 1); k = jax.random.split(key, 5); r = lambda x: x.reshape(Gp, KN + 1, D)
        hp, gp, hn, gn = r(h)[:, 0], r(g)[:, 0], r(h)[:, 1:].reshape(-1, D), r(g)[:, 1:].reshape(-1, D); J = rw.J
        join = lambda p, n: jnp.concatenate([p[:, None], n.reshape(Gp, KN, D)], 1).reshape(N, D)
        a, b = moments(k[0], hp, gp, J, warm_on, on[0]), moments(k[1], hn, gn, J, warm_on, on[1]); sp, tp = join(a[0], b[0]), join(a[1], b[1])
        a, b = moments(k[2], hp, gp, 0., 1, off[0]), moments(k[3], hn, gn, 0., 1, off[1]); so, to = join(a[0], b[0]), join(a[1], b[1])
        if share: so = jnp.repeat(a[0], KN + 1, 0)          # hn off samples are then not needed (a chip would not draw them)
        P = rw.draw(k[4], c, L, M, K, h, g, None, warm_free, free)[:, :, 5 * D:5 * D + M].mean((0, 2), dtype=h.dtype)
        e = (P - label)[:, None]; return e * (sp - so), e * (tp - to)
    return f
