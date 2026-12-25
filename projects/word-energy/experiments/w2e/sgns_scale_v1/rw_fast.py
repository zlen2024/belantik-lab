"""Faster drop-in for rw.sampled_grad. Same spins, couplings, fields, update order and schedule as rw.py.

Sampling is still THRML's block Gibbs program (BlockGibbsSpec / BlockSamplingProgram / sample_with_observation). What changes:
 1. one THRML node holds a VECTOR of N chains (node shape (N,)), so neighbours are gathered as whole rows, not spin by spin;
 2. an observer adds up spin counts instead of storing every sample;
 3. blocks of one colour are split by degree into a THRML superblock, so low-degree nodes are not padded to the hub's degree;
 4. a custom THRML conditional sampler `OddsGibbs`: P(+1) = 1/(1 + prod_k exp(-2 w_k s_k) exp(-2 f)); draws U*(1+q) < 1, no exp per sweep.
    This is the same conditional as thrml's SpinGibbsConditional (U < sigmoid(2 gamma)), see check.py;
 5. random bits: rng="xoshiro" (default) keeps one xoshiro128++ lane per spin and chain in THRML's sampler_state, seeded by JAX;
    rng="keep" uses JAX's threefry as rw.py does; rng="rbg" uses an rbg key (slower on this CPU).  bits=16 (with "keep"/"rbg")
    uses 16-bit uniforms, so flip probabilities are rounded by up to 2^-16: an approximation, off by default;
 6. clamped phases: no mediator. The existing edges s-a and t-b carry J directly (two replicas); hub -1 uses J = 0."""
from functools import lru_cache
import equinox as eqx, jax, jax.numpy as jnp, numpy as np
from thrml import AbstractNode, Block, BlockGibbsSpec, BlockSamplingProgram, SamplingSchedule
from thrml.block_sampling import sample_with_observation
from thrml.conditional_samplers import AbstractConditionalSampler
from thrml.interaction import InteractionGroup
from thrml.observers import AbstractObserver
import rw


class VecSpin(AbstractNode):
    """N independent copies of one spin (one per pair of the batch)."""


class Odds(eqx.Module):
    """exp(-2 f): (heads, N)."""
    q: jax.Array


class Coupling(eqx.Module):
    """up = exp(-2 w), dn = exp(+2 w): (heads,)."""
    up: jax.Array
    dn: jax.Array


def _rotl(x, k):
    return (x << k) | (x >> (32 - k))


def xoshiro(s):
    """One step of xoshiro128++ (Blackman & Vigna) on every lane. s: 4 uint32 arrays. Returns (32 random bits, new s)."""
    a, b, c, d = s; out = _rotl(a + d, 7) + a; t = b << 9
    c = c ^ a; d = d ^ b; b = b ^ c; a = a ^ d; c = c ^ t; d = _rotl(d, 11)
    return out, (a, b, c, d)


class OddsGibbs(AbstractConditionalSampler):
    bits: int = eqx.field(static=True, default=32)
    seed: tuple | None = None                       # xoshiro lanes, one per spin and chain, seeded by JAX's threefry

    def init(self):
        return self.seed

    def odds(self, interactions, active, states):
        q = None
        for it, act, st in zip(interactions, active, states):
            if isinstance(it, Odds):
                q = it.q[:, 0]
            else:                                   # it.up: (n, k); st[0]: (n, k, N) bool
                for k in range(it.up.shape[1]):
                    q = q * jnp.where(st[0][:, k], it.up[:, k, None], it.dn[:, k, None])   # blocks have uniform degree: no padding
        return q

    def sample(self, key, interactions, active_flags, states, sampler_state, output_sd):
        q = self.odds(interactions, active_flags, states)
        if self.seed is not None:
            b, sampler_state = xoshiro(sampler_state); u = (b >> 8).astype(q.dtype) * 2. ** -24
        elif self.bits == 16:
            u = (jax.random.bits(key, q.shape, jnp.uint16).astype(q.dtype) + .5) * 2. ** -16
        else:
            u = jax.random.uniform(key, q.shape, q.dtype)
        return u * (1 + q) < 1, sampler_state


class Count(AbstractObserver):
    """Running number of +1 for whole free blocks; nothing is stored per sample."""
    which: tuple = eqx.field(static=True)
    shapes: tuple = eqx.field(static=True)

    def init(self):
        return [jnp.zeros(s, jnp.int32) for s in self.shapes]

    def __call__(self, program, state_free, state_clamped, carry, iteration):
        return [c + state_free[i] for c, i in zip(carry, self.which)], None


@lru_cache(None)
def topology(E, colour):
    """E: ((u, v), ...), colour: tuple. Superblocks per colour, each split into blocks of equal degree."""
    n = len(colour); deg = np.bincount(np.array(E, int).ravel(), minlength=n) if E else np.zeros(n, int); order = []
    for c in sorted(set(colour)):
        ids = [i for i in range(n) if colour[i] == c]
        order.append([[i for i in ids if deg[i] == d] for d in sorted({deg[i] for i in ids})])
    return [VecSpin() for _ in range(n)], order


def build(key, E, w, colour, f, want, bits, rng):
    """THRML program for N copies of one graph. f: (n, N) fields. Returns program and the node ids of each free block."""
    n, N = f.shape; nodes, order = topology(tuple(map(tuple, E)), tuple(colour))
    # observed nodes get their own block (inside the same superblock), so the observer needs no gather
    split = lambda b: [x for x in ([i for i in b if i in want], [i for i in b if i not in want]) if x]
    order = [[x for b in sb for x in split(b)] for sb in order]; blocks = [b for sb in order for b in sb]
    spec = BlockGibbsSpec([tuple(Block([nodes[i] for i in b]) for b in sb) for sb in order], [], {VecSpin: jax.ShapeDtypeStruct((N,), jnp.bool_)})
    groups = [InteractionGroup(Odds(jnp.exp(-2 * f)), Block(nodes), [])]
    if len(E):
        E = np.asarray(E); w2 = jnp.asarray(np.r_[w, w], f.dtype); at = lambda x: Block([nodes[i] for i in x])
        groups.append(InteractionGroup(Coupling(jnp.exp(-2 * w2), jnp.exp(2 * w2)), at(np.r_[E[:, 0], E[:, 1]]), [at(np.r_[E[:, 1], E[:, 0]])]))
    seeds = [None] * len(blocks)
    if rng == "xoshiro":
        ks = jax.random.split(key, len(blocks)); seeds = [tuple(jax.random.bits(q, (4, len(b), N), jnp.uint32)) for q, b in zip(ks, blocks)]
    return BlockSamplingProgram(spec, [OddsGibbs(bits, x) for x in seeds], groups), blocks


def run(key, E, w, colour, f, warmup, samples, want, bits, rng):
    """Init as in rw.py: Bernoulli(sigmoid(2 f)). want: ids of the counted nodes. Returns counts of +1, (len(want), N)."""
    prog, blocks = build(jax.random.fold_in(key, 1), E, w, colour, f, want, bits, rng); k = jax.random.split(key, len(blocks) + 1)
    init = [jax.random.bernoulli(k[j], jax.nn.sigmoid(2 * f[np.array(b)])) for j, b in enumerate(blocks)]
    keep = tuple(j for j, b in enumerate(blocks) if b[0] in want); obs = Count(keep, tuple((len(blocks[j]), f.shape[1]) for j in keep))
    out, _ = sample_with_observation(k[-1], prog, SamplingSchedule(warmup, samples, 1), init, [], obs.init(), obs)
    got = np.concatenate([blocks[j] for j in keep]); inv = np.argsort(got); assert (got[inv] == np.array(sorted(want))).all()
    return jnp.concatenate(out)[inv]


def _rng(key, rng):
    return jax.random.wrap_key_data(jnp.tile(jax.random.key_data(key), 2)[:4], impl=rng) if rng == "rbg" else key


def clamped_moments(key, h, g, on, warmup, samples, bits=32, rng="xoshiro"):
    """E[s], E[t] with every hub +1 (on) or -1. The hub is known, so the switch is not needed and the SAME placed sites are
    reprogrammed (track A): s=h and a=g joined by the existing edge s-a with coupling J; t=g and b=h joined by t-b with J. Two
    independent replicas of the coupled pair, averaged. hub -1: the same program with J = 0. c, hub, relays idle. (N, 2D)."""
    N, D = h.shape; f = jnp.concatenate([h, g, g, h], 1).T                 # node order s, t, a, b
    E = [(i, 2 * D + i) for i in range(2 * D)] if on else []
    n = run(key, E, np.full(len(E), rw.J), [1] * 2 * D + [0] * 2 * D, f, warmup, samples, set(range(4 * D)), bits, rng)
    m = 2 * n.astype(h.dtype) / samples - 1; s, t, a, b = m[:D], m[D:2 * D], m[2 * D:3 * D], m[3 * D:]
    return jnp.concatenate([(s + b) / 2, (t + a) / 2]).T


def free_hub_mean(key, c, L, M, K, h, g, warmup, samples, bits=32, rng="xoshiro"):
    """Mean over wheels and samples of [y_b = +1] in the free chain. (N,). rw.J = 0 (control): every edge that is not between
    hubs and relays is switched off, and each hub keeps only its base-rate field."""
    _, E, w, colour, _ = rw.graph(c, L, M, K); D = M * c; f = rw.node_fields(c, L, M, K, h, g)
    if rw.J == 0:
        w = np.where((E >= 5 * D).all(1), w, 0).astype(np.float32); f = f.at[:, 5 * D:5 * D + M].set(rw.field_f(M, K) / 2)
    n = run(key, E.tolist(), w, colour.tolist(), f.T, warmup, samples, set(range(5 * D, 5 * D + M)), bits, rng)
    return n.astype(h.dtype).mean(0) / samples


def sampled_grad(K, c, L, S_on=1024, S_off=512, S_free=128, warm_on=32, warm_free=64, rng="xoshiro", bits=32, spins=None):
    """Drop-in for rw.sampled_grad. spins: run the batch in independent parts of at most `spins` word spins (pairs x 2D), one after
    another, so that the state stays in the CPU cache. None = whole batch at once (use that on a GPU). Same distribution."""
    def part(key, h, g, label):
        D = h.shape[1]; k = [_rng(x, rng) for x in jax.random.split(key, 3)]
        d = clamped_moments(k[0], h, g, True, warm_on, S_on, bits, rng) - clamped_moments(k[1], h, g, False, 0, S_off, bits, rng)
        P = free_hub_mean(k[2], c, L, D // c, K, h, g, warm_free, S_free, bits, rng)
        d = (P - label)[:, None] * d
        return d[:, :D], d[:, D:]

    def f(key, h, g, label):
        N, D = h.shape; G = 1
        while spins and N * 2 * D / G > spins and N % (2 * G) == 0:
            G *= 2
        if G == 1:
            return part(key, h, g, label)
        cut = lambda x: x.reshape(G, N // G, *x.shape[1:])
        out = jax.lax.map(lambda a: part(*a), (jax.random.split(key, G), cut(h), cut(g), cut(label)))
        return tuple(x.reshape(N, D) for x in out)
    return f
