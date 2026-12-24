"""SGNS trained by coupled spins: exact formulas, the pairwise spin graph, and the THRML sampler.

Energy (beta = 1, spins in {-1,+1}); w = centre word, c = context word:
    E(s,t,y) = -h_w.s - g_c.t - b*y - sum_i J*(1+y)/2 * s_i*t_i,     b = -(D/2) log cosh J  (fixed, not trained)
Then P(y=+1 | w,c) = sigmoid(score),  score = sum_i log(1 + tanh J * tanh h_i * tanh g_i).
Loss of one pair with label l is -log P(y=l), and
    d loss / d h = E[s | y free] - E[s | y=l]      (same for g with t).

`y*s*t` is a three-spin term. The pairwise graph replaces it exactly with three auxiliary spins per dimension:
    a1: al*s, al*t, +ay*y, field +a0     a2: al*s, al*t, -ay*y, field -a0     a3: e*s, -e*t, field 0
"""
from __future__ import annotations

import itertools
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

from thrml import Block, SamplingSchedule, SpinNode, sample_states
from thrml.block_sampling import BlockGibbsSpec
from thrml.factor import FactorSamplingProgram
from thrml.models import IsingEBM, IsingSamplingProgram
from thrml.models.discrete_ebm import SpinEBMFactor, SpinGibbsConditional

ALPHA, C_PLUS = 0.85, 0.75        # auxiliary-spin design; chosen on synthetic pairs for gradient noise, not for any task score


# ---------- exact formulas (reference and evaluation; never used by the sampled arm's update) ----------
def score(h, g, J):
    return jnp.log1p(jnp.tanh(J) * jnp.tanh(h) * jnp.tanh(g)).sum(-1)


def bias_y(D, J):
    return -0.5 * D * float(np.log(np.cosh(J)))


# ---------- auxiliary-spin gadget ----------
def _lc(x):
    return np.logaddexp(x, -x) - np.log(2)


def _K(c, a):
    return (_lc(c + 2 * a) + _lc(c - 2 * a) - 2 * _lc(c)) / 2


def _C(c, a):
    return (_lc(c + 2 * a) + _lc(c - 2 * a) + 2 * _lc(c)) / 2


@lru_cache(None)
def gadget(J, al=ALPHA, cp=C_PLUS):
    """Couplings that make the marginal over a1,a2,a3 equal exp(J(1+y)/2 s t) up to a constant."""
    if J == 0:                     # match coupling off: remove every wire's strength
        return dict(al=0.0, ay=0.0, a0=0.0, e=0.0, yb=0.0)
    d = _K(cp, al) - J
    if d <= 0:
        raise ValueError("al too small for this J")
    cm = brentq(lambda c: _K(c, al) - d, cp, 60, xtol=1e-14)
    return dict(al=al, ay=(cp - cm) / 2, a0=(cp + cm) / 2, e=0.5 * float(np.arccosh(np.exp(2 * d))),
                yb=-(_C(cp, al) - _C(cm, al)) / 2)


class PairGraph:
    """One word pair as a spin graph. Node order: y, s_1..s_D, t_1..t_D, then a1_i, a2_i, a3_i (pairwise only)."""

    def __init__(self, D, J, pairwise=True, al=ALPHA, cp=C_PLUS):
        self.D, self.J, self.pairwise = D, float(J), pairwise
        self.names = ["y"] + [f"s{i}" for i in range(D)] + [f"t{i}" for i in range(D)]
        self.roles = ["match"] + ["centre"] * D + ["context"] * D
        self.edges, self.weights, self.edge_types = [], [], []
        if pairwise:
            q = self.q = gadget(self.J, al, cp)
            for i in range(D):
                base = len(self.names)
                self.names += [f"a1_{i}", f"a2_{i}", f"a3_{i}"]
                self.roles += ["aux"] * 3
                s, t = 1 + i, 1 + D + i
                for u, v, w, k in ((base, s, q["al"], "word-aux"), (base, t, q["al"], "word-aux"), (base, 0, q["ay"], "match-aux"),
                                   (base + 1, s, q["al"], "word-aux"), (base + 1, t, q["al"], "word-aux"), (base + 1, 0, -q["ay"], "match-aux"),
                                   (base + 2, s, q["e"], "cancel-aux"), (base + 2, t, -q["e"], "cancel-aux")):
                    self.edges.append((u, v)); self.weights.append(w); self.edge_types.append(k)
        self.n = len(self.names)
        self.nodes = [SpinNode() for _ in range(self.n)]
        self.y, self.word, self.aux = self.nodes[:1], self.nodes[1:1 + 2 * D], self.nodes[1 + 2 * D:]

    def fields(self, h, g):
        """Per-node field vector for one pair; h and g are looked up, everything else is constant."""
        b = bias_y(self.D, self.J)
        if not self.pairwise:
            return jnp.concatenate([jnp.array([b], h.dtype), h, g])
        q = self.q
        aux = jnp.tile(jnp.array([q["a0"], -q["a0"], 0.0], h.dtype), self.D)
        return jnp.concatenate([jnp.array([b + self.D * q["yb"]], h.dtype), h, g, aux])

    def degrees(self):
        d = np.zeros(self.n, int)
        for u, v in self.edges:
            d[u] += 1; d[v] += 1
        return d

    def _program(self, h, g, clamp):
        f = self.fields(h, g)
        cl = [Block(self.y)] if clamp else []
        if self.pairwise:
            model = IsingEBM(self.nodes, [(self.nodes[u], self.nodes[v]) for u, v in self.edges], f,
                             jnp.array(self.weights, h.dtype), jnp.array(1.0, h.dtype))
            free = [Block(self.aux), Block(self.word if clamp else self.y + self.word)]
            return IsingSamplingProgram(model, free, cl), free
        D = self.D; s, t, y = self.word[:D], self.word[D:], self.y * D
        half = jnp.full((D,), self.J / 2, h.dtype)
        factors = [SpinEBMFactor([Block(self.nodes)], f), SpinEBMFactor([Block(s), Block(t)], half),
                   SpinEBMFactor([Block(y), Block(s), Block(t)], half)]
        free = [Block(s), Block(t)] + ([] if clamp else [Block(self.y)])
        spec = BlockGibbsSpec(free, cl, {SpinNode: jax.ShapeDtypeStruct((), jnp.bool_)})
        return FactorSamplingProgram(spec, [SpinGibbsConditional() for _ in free], factors, []), free

    def draw(self, key, h, g, label, warmup, samples, clamp, want_y=False):
        """Spins of one chain for one pair, shape (samples, 2D [+1]) as bool.

        Start: word spins drawn from their own field (as THRML's hinton_init, i.e. the graph with all wires off),
        y and the auxiliaries from fair coins. In the pairwise graph the auxiliaries are resampled first."""
        prog, free = self._program(h, g, clamp)
        ks = jax.random.split(key, len(free) + 1)
        p1 = dict(zip(self.word, 2 * jnp.concatenate([h, g])))
        logit = [jnp.stack([p1.get(n, jnp.zeros((), h.dtype)) for n in b.nodes]) for b in free]
        init = [jax.random.bernoulli(k, jax.nn.sigmoid(x)) for k, x in zip(ks, logit)]
        read = [Block(self.word)] + ([Block(self.y)] if want_y else [])
        out = sample_states(ks[-1], prog, SamplingSchedule(warmup, samples, 1), init,
                            [label[None]] if clamp else [], read)
        return jnp.concatenate(out, -1)


def sampled_pair_grad(graph, w_clamp, s_clamp, w_free, s_free, estimator="split"):
    """-> f(key, h, g, label): d loss/d(h,g) for a batch of pairs. Every number is an average of THRML spins.

    "two_phase": mean(free) - mean(y clamped to label).
    "split":     frac(free y != label) * [mean(y clamped to not-label) - mean(y clamped to label)],
                 the same expectation, because E_free = P(l) E_l + P(not l) E_not_l and the three runs are independent.
    """
    D = graph.D
    mean = lambda x, dt: x.mean(0, dtype=dt)

    def one(key, h, g, label):
        k1, k2, k3 = jax.random.split(key, 3); dt = h.dtype
        agree = mean(graph.draw(k1, h, g, label, w_clamp, s_clamp, True), dt)
        free = graph.draw(k2, h, g, label, w_free, s_free, False, want_y=True)
        if estimator == "two_phase":
            d = 2.0 * (mean(free[:, :-1], dt) - agree)
        else:
            other = mean(graph.draw(k3, h, g, ~label, w_clamp, s_clamp, True), dt)
            d = 2.0 * mean(free[:, -1] != label, dt) * (other - agree)
        return d[:D], d[D:]

    return lambda key, h, g, label: jax.vmap(one)(jax.random.split(key, h.shape[0]), h, g, label)


def exact_pair_grad(J):
    def loss(h, g, label):
        return jax.nn.softplus(-jnp.where(label, 1.0, -1.0) * score(h, g, J)).sum()
    return lambda key, h, g, label: jax.grad(loss, (0, 1))(h, g, label)


def w2v_pair_grad():
    def f(key, h, g, label):
        r = (jax.nn.sigmoid((h * g).sum(-1)) - label)[:, None]
        return r * g, r * h
    return f


# ---------- brute-force reference for tests: independent of score() and of THRML ----------
def enumerate_pairwise(graph, h, g):
    f = np.asarray(graph.fields(jnp.asarray(h), jnp.asarray(g)), float)
    st = np.array(list(itertools.product((-1, 1), repeat=graph.n)), np.int8)
    e = st @ f
    for (u, v), w in zip(graph.edges, graph.weights):
        e = e + w * st[:, u] * st[:, v]
    p = np.exp(e - e.max()); return st, p / p.sum()


def enumerate_threebody(h, g, J):
    D = len(h); st = np.array(list(itertools.product((-1, 1), repeat=1 + 2 * D)), np.int8)
    y, s, t = st[:, 0], st[:, 1:1 + D], st[:, 1 + D:]
    e = bias_y(D, J) * y + s @ h + t @ g + J * (1 + y) / 2 * (s * t).sum(1)
    p = np.exp(e - e.max()); return st, p / p.sum()
