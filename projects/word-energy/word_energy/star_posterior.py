"""Exact star posterior for the sense-mechanism gate (SENSE_MECHANISM_GATE_PROTOCOL.md §3).

Model: q_w(s) ∝ exp(L_w(s)), L_w(s) = b_scale tanh(b_w)·s + j_scale tanh(J_w)·(s_i s_j)_{i<j}.
A window with target t and k cues has posterior
    p(s|ctx) ∝ q_t(s) Π_c m_c(s),  m_c(s) = Σ_u q_c(u) exp(Σ_i (g_i/k) s_i u_i).
Spins are {-1,+1}, beta=1 is absorbed, higher score = lower energy. Unlike the
historical evaluator there is no lambda==0 shortcut: g=0 goes through the kernel.
"""
from itertools import combinations
import hashlib
import numpy as np
from scipy.special import logsumexp

ALLOWED_K = (2, 3, 4)


def states(d):
    """State n has spin i equal to 2*bit_i(n)-1 (same order as the historical evaluator)."""
    n = np.arange(1 << d)
    return (2*((n[:, None] >> np.arange(d)) & 1) - 1).astype(np.float64)


def pair_products(d):
    s = states(d)
    return np.stack([s[:, i]*s[:, j] for i, j in combinations(range(d), 2)], axis=1)


def unary_logits(biases, internal, b_scale=2.5, j_scale=2.0):
    biases = np.asarray(biases, np.float64); internal = np.asarray(internal, np.float64)
    d = biases.shape[1]
    if internal.shape[1] != d*(d-1)//2:
        raise ValueError('internal must have d(d-1)/2 columns')
    return (b_scale*np.tanh(biases))@states(d).T + (j_scale*np.tanh(internal))@pair_products(d).T


class StarPosterior:
    """Exact posterior with a cache keyed by (checkpoint id, g bytes, k)."""

    _cache = {}

    def __init__(self, logits, g, checkpoint_id):
        self.logits = np.asarray(logits, np.float64)
        self.g = np.asarray(g, np.float64)
        self.d = self.g.shape[0]
        if self.logits.shape[1] != 1 << self.d:
            raise ValueError('logits must have 2**d columns')
        if not checkpoint_id:
            raise ValueError('checkpoint_id required for the cache key')
        # The key also hashes the logits, so reusing an id with other parameters cannot hit a stale cache.
        self.checkpoint_id = (str(checkpoint_id), hashlib.sha256(self.logits.tobytes()).hexdigest())
        self.logq = self.logits - logsumexp(self.logits, axis=1, keepdims=True)
        self.q = np.exp(self.logq)
        self.S = states(self.d)

    def log_messages(self, k):
        if k not in ALLOWED_K:
            raise ValueError(f'window has {k} cues; only {ALLOWED_K} are allowed')
        key = (self.checkpoint_id, self.g.tobytes(), k)
        if key not in self._cache:
            kernel = (self.S*(self.g/k))@self.S.T            # [s, u] = Σ_i (g_i/k) s_i u_i
            self._cache[key] = logsumexp(self.logq[:, None, :] + kernel[None, :, :], axis=2)  # [w, s]
        return self._cache[key]

    def log_posterior(self, target, cues):
        cues = [int(c) for c in cues]
        lp = self.logq[int(target)] + self.log_messages(len(cues))[cues].sum(axis=0)
        return lp - logsumexp(lp)

    def posterior(self, target, cues):
        return np.exp(self.log_posterior(target, cues))

    def batch(self, targets, cue_lists):
        return np.stack([self.posterior(t, c) for t, c in zip(targets, cue_lists)])


class UntiedStarPosterior(StarPosterior):
    """Pindaan 7 arm Du: center prior from q^ctr (center_logits), messages from q^cue (cue_logits)."""

    def __init__(self, center_logits, cue_logits, g, checkpoint_id):
        super().__init__(cue_logits, g, f'{checkpoint_id}-cue')
        c = np.asarray(center_logits, np.float64)
        if c.shape != self.logits.shape:
            raise ValueError('center and cue logits must have the same shape')
        self.center_logq = c - logsumexp(c, axis=1, keepdims=True)

    def log_posterior(self, target, cues):
        cues = [int(c) for c in cues]
        lp = self.center_logq[int(target)] + self.log_messages(len(cues))[cues].sum(axis=0)
        return lp - logsumexp(lp)


def displaceable(logits, g):
    """G1 necessary condition: some s' has unary gap below B(s*, s') = Σ_{i∈D} 2|g_i|."""
    logits = np.asarray(logits, np.float64); d = len(g); S = states(d)
    diff = (S[:, None, :] != S[None, :, :]).astype(np.float64)
    top = logits.argmax(1); rows = np.arange(len(logits))
    cap = 2*diff[top]@np.abs(np.asarray(g, np.float64))
    gap = logits[rows, top][:, None] - logits; gap[rows, top] = np.inf
    return np.any(gap < cap, axis=1)


def total_variation(p, q):
    return .5*np.abs(np.asarray(p)-np.asarray(q)).sum(axis=-1)


def between_window_tv(posteriors, rng, n_pairs=200):
    """Median TV over random distinct window pairs of one target (G2)."""
    n = len(posteriors)
    if n < 2:
        raise ValueError('need at least two windows')
    a = rng.integers(n, size=n_pairs); b = (a + rng.integers(1, n, size=n_pairs)) % n
    return float(np.median(total_variation(posteriors[a], posteriors[b])))


def cue_mean_spins(q, cue_lists, d):
    """Readout control: Σ_c E_{q_c}[u]/k per window (6-d for d=6)."""
    m = np.asarray(q)@states(d)
    return np.stack([m[list(c)].mean(axis=0) for c in cue_lists])


def local_mode_count(q, d, floor=.02):
    S = states(d); diff = (S[:, None, :] != S[None, :, :]).sum(2) == 1
    nb = np.array([np.flatnonzero(diff[s]) for s in range(1 << d)])
    return np.sum((q[:, :, None] > q[:, nb]).all(2) & (q > floor), axis=1)
