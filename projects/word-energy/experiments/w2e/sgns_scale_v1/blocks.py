"""Block SGNS: score = sum over blocks of log Z_on/Z_off - c log cosh J + offset.

Parameters per word: [field (D)] for c=1 (matching), [field (D), rim coupling (D)] for the prism block (c>=4, ring of c).
The match coupling J on each rung is switched on or off by clamping; there is no y spin. The host adds block scores."""
import itertools
from functools import partial
import jax, jax.numpy as jnp, numpy as np
from thrml import Block, SamplingSchedule, SpinNode, sample_states
from thrml.models import IsingEBM, IsingSamplingProgram

J = .5; OFFSET = -float(np.log(5))


def edges(c):
    """rungs first, then the s rim, then the t rim; node i<c is s_i, node c+i is t_i."""
    rung = [(i, c + i) for i in range(c)]
    return rung + ([] if c == 1 else [(i, (i + 1) % c) for i in range(c)] + [(c + i, c + (i + 1) % c) for i in range(c)])


# ---------- exact (reference, evaluation and the exact-gradient arms) ----------
def block_score(h, g, c):
    """h, g: (..., D or 2D) parameter rows -> (...) score without offset."""
    D = h.shape[-1] if c == 1 else h.shape[-1] // 2
    if c == 1:
        return jnp.log1p(np.tanh(J) * jnp.tanh(h) * jnp.tanh(g)).sum(-1)
    S = jnp.array(list(itertools.product((-1., 1.), repeat=c)), h.dtype)         # (2^c, c)
    R = S * jnp.roll(S, -1, 1)
    def logp(x):                                                                  # normalised log p of one rim ring
        f, k = x[..., :D].reshape(*x.shape[:-1], D // c, c), x[..., D:].reshape(*x.shape[:-1], D // c, c)
        e = f @ S.T + k @ R.T
        return e - jax.scipy.special.logsumexp(e, -1, keepdims=True)
    ps, pt = logp(h), logp(g)
    M = J * (S @ S.T)                                                             # (2^c, 2^c)
    inner = jax.scipy.special.logsumexp(M + pt[..., None, :], -1)
    return (jax.scipy.special.logsumexp(ps + inner, -1) - c * np.log(np.cosh(J))).sum(-1)


def exact_grad(c, offset=OFFSET):
    loss = lambda h, g, l: jax.nn.softplus(-jnp.where(l, 1., -1.) * (block_score(h, g, c) + offset)).sum()
    g = jax.grad(loss, (0, 1))
    return lambda key, h, gg, l: g(h, gg, l)


def w2v_grad(offset=OFFSET):
    def f(key, h, g, l):
        r = (jax.nn.sigmoid((h * g).sum(-1) + offset) - l)[:, None]
        return r * g, r * h
    return f


# ---------- THRML sampling ----------
class BlockSampler:
    def __init__(self, c):
        self.c = c; self.nodes = [SpinNode() for _ in range(2 * c)]; self.E = edges(c)
        side = lambda i: (i % c + (i >= c)) % 2
        self.free = [Block([n for i, n in enumerate(self.nodes) if side(i) == k]) for k in (0, 1)]
        self.order = [i for k in (0, 1) for i in range(2 * c) if side(i) == k]
        self.inv = np.argsort(self.order)

    def draw(self, key, field, rim, on, warmup, samples):
        """One chain on one block: (samples, 2c) spins as bool in node order. field (2c,), rim (2c,) (unused if c=1)."""
        c = self.c
        w = jnp.concatenate([jnp.full(c, J if on else 0., field.dtype)] + ([] if c == 1 else [rim]))
        model = IsingEBM(self.nodes, [(self.nodes[u], self.nodes[v]) for u, v in self.E], field, w, jnp.array(1., field.dtype))
        prog = IsingSamplingProgram(model, self.free, [])
        k0, k1, k2 = jax.random.split(key, 3)
        init = [jax.random.bernoulli(k, jax.nn.sigmoid(2 * field[jnp.array([i for i in self.order if (i % c + (i >= c)) % 2 == p])])) for p, k in enumerate((k0, k1))]
        out = sample_states(k2, prog, SamplingSchedule(warmup, samples, 1), init, [], [Block(self.nodes)])
        return out[0]


def sampled_grad(c, warmup=8, samples=32, offset=OFFSET):
    """Gradient of the batch loss from THRML spins only.

    Four independent chains per (pair, block): on/off used for the moments, on/off used for the score, so the residual
    sigma(score)-label is independent of the moment difference. Score per block is the two-sided (bridge) estimate
    log Z_on/Z_off = log mean_off sigma(J S) - log mean_on sigma(-J S), S = sum_i s_i t_i."""
    smp = BlockSampler(c); E = smp.E

    def one_block(key, field, rim):
        ks = jax.random.split(key, 4)
        a, b, c_, d = (smp.draw(k, field, rim, on, warmup, samples) for k, on in zip(ks, (True, False, True, False)))
        spin = lambda x: 2. * x.astype(field.dtype) - 1
        def moments(x):
            x = spin(x); m = x.mean(0)
            return m, (x * jnp.roll(x.reshape(-1, 2, c), -1, 2).reshape(x.shape)).mean(0)
        on_m, off_m = moments(a), moments(b)
        S = lambda x: (spin(x)[:, :c] * spin(x)[:, c:]).sum(1)
        sc = jnp.log(jax.nn.sigmoid(J * S(d)).mean()) - jnp.log(jax.nn.sigmoid(-J * S(c_)).mean()) - c * np.log(np.cosh(J))
        return off_m[0] - on_m[0], off_m[1] - on_m[1], sc

    def f(key, h, g, label):
        B = h.shape[0]; D = h.shape[1] if c == 1 else h.shape[1] // 2; nb = D // c
        cut = lambda x: x.reshape(B, nb, c)
        field = jnp.concatenate([cut(h[:, :D]), cut(g[:, :D])], 2).reshape(B * nb, 2 * c)
        rim = field * 0 if c == 1 else jnp.concatenate([cut(h[:, D:]), cut(g[:, D:])], 2).reshape(B * nb, 2 * c)
        dm, dr, sc = jax.vmap(one_block)(jax.random.split(key, B * nb), field, rim)
        res = label - jax.nn.sigmoid(sc.reshape(B, nb).sum(1) + offset)              # label - P
        def side(k):
            x = (res[:, None, None] * dm.reshape(B, nb, 2 * c)[:, :, k * c:(k + 1) * c]).reshape(B, D)
            if c == 1:
                return x
            return jnp.concatenate([x, (res[:, None, None] * dr.reshape(B, nb, 2 * c)[:, :, k * c:(k + 1) * c]).reshape(B, D)], 1)
        return side(0), side(1)

    return f
