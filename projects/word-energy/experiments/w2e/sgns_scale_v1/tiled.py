"""All blocks of a batch tiled into ONE THRML program (disjoint copies, two colour classes), as on a chip."""
from functools import lru_cache
import jax, jax.numpy as jnp, numpy as np
from thrml import Block, SamplingSchedule, SpinNode, sample_states
from thrml.models import IsingEBM, IsingSamplingProgram
import blocks as B


@lru_cache(None)
def layout(c, nb):
    nodes = [SpinNode() for _ in range(nb * 2 * c)]; E = B.edges(c)
    edges = [(nodes[b * 2 * c + u], nodes[b * 2 * c + v]) for b in range(nb) for u, v in E]
    colour = np.array([(i % c + (i >= c)) % 2 for i in range(2 * c)] * nb)
    free = [Block([n for n, k in zip(nodes, colour) if k == p]) for p in (0, 1)]
    return nodes, edges, free, colour


def draw(key, c, field, rim, on, warmup, samples):
    """field, rim: (nb, 2c). One chain per block. Returns (samples, nb, 2c) bool."""
    nb = field.shape[0]; nodes, edges, free, colour = layout(c, nb)
    w = jnp.full((nb, c), B.J if on else 0., field.dtype)
    if c > 1:
        w = jnp.concatenate([w, rim], 1)
    model = IsingEBM(nodes, edges, field.ravel(), w.ravel(), jnp.array(1., field.dtype))
    prog = IsingSamplingProgram(model, free, [])
    k0, k1, k2 = jax.random.split(key, 3)
    init = [jax.random.bernoulli(k, jax.nn.sigmoid(2 * field.ravel()[np.flatnonzero(colour == p)])) for p, k in enumerate((k0, k1))]
    return sample_states(k2, prog, SamplingSchedule(warmup, samples, 1), init, [], [Block(nodes)])[0].reshape(samples, nb, 2 * c)


def sampled_grad(c, warmup=8, samples=32, offset=B.OFFSET):
    """Same estimator as blocks.sampled_grad, on the tiled program."""
    def f(key, h, g, label):
        N = h.shape[0]; D = h.shape[1] if c == 1 else h.shape[1] // 2; nb = D // c
        cut = lambda x: x.reshape(N, nb, c)
        field = jnp.concatenate([cut(h[:, :D]), cut(g[:, :D])], 2).reshape(N * nb, 2 * c)
        rim = field * 0 if c == 1 else jnp.concatenate([cut(h[:, D:]), cut(g[:, D:])], 2).reshape(N * nb, 2 * c)
        spin = lambda x: 2. * x.astype(field.dtype) - 1
        run = lambda k, on: spin(draw(k, c, field, rim, on, warmup, samples))
        ks = jax.random.split(key, 4)
        a, b, x_on, x_off = (run(k, on) for k, on in zip(ks, (True, False, True, False)))
        S = lambda x: (x[..., :c] * x[..., c:]).sum(-1)
        sc = jnp.log(jax.nn.sigmoid(B.J * S(x_off)).mean(0)) - jnp.log(jax.nn.sigmoid(-B.J * S(x_on)).mean(0)) - c * np.log(np.cosh(B.J))
        res = label - jax.nn.sigmoid(sc.reshape(N, nb).sum(1) + offset)
        pair = lambda x: (x * jnp.roll(x.reshape(samples, N * nb, 2, c), -1, 3).reshape(x.shape)).mean(0)
        dm = (b.mean(0) - a.mean(0)).reshape(N, nb, 2 * c) * res[:, None, None]
        dr = (pair(b) - pair(a)).reshape(N, nb, 2 * c) * res[:, None, None]
        def side(k):
            x = dm[:, :, k * c:(k + 1) * c].reshape(N, D)
            return x if c == 1 else jnp.concatenate([x, dr[:, :, k * c:(k + 1) * c].reshape(N, D)], 1)
        return side(0), side(1)
    return f
