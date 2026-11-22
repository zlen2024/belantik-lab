"""Stage 1 training objectives for SENSE_MECHANISM_GATE_PROTOCOL.md §5.2 (Pindaan 2 fixes constants).

Score of center w for a context: score(w|ctx) = prior_w + log Σ_s q_w(s) Π_c m_c(s), with
m_c(s) = Σ_u q_c(u) exp(Σ_i h_i s_i u_i), h = g/k for windows (arms A-D) and h = g for
single-cue pairs (arm H, historical convention). g = λ_max sigmoid(a) softmax(r).
O0: softplus(1 - score(pos) + score(neg)) over 5 sampled negative centers.
O1: exact normalised -log p(w|ctx) over all centers.
"""
import numpy as np

from word_energy.ising.exact_training import _imports
from word_energy.spin_capacity_lexical import initial

D = 6
ARMS = {'H': ('pairs', 'O0', 1.5), 'A': ('windows', 'O0', 1.5), 'B': ('windows', 'O1', 1.5),
        'C': ('windows', 'O0', 6.0), 'D': ('windows', 'O1', 6.0)}
SEEDS = (17, 29, 43)
LAMBDA0 = .8
PRIOR_SCALE = .25
UPDATES = 600
BATCH = 128
LR = .01
CLIP = 5.
N_NEG = 5


def init_params(seed, vocab_size, lam_max, lam0=LAMBDA0):
    """Same biases/internal for every arm of a seed; r=0; a chosen so that λ starts at lam0 (0.8; 5.5 in Pindaan 5)."""
    _, jnp, _ = _imports()
    p = dict(initial('ising6', seed, vocab_size))
    p['interaction'] = jnp.zeros((D,), dtype=jnp.float64)
    if not 0 < lam0 < lam_max:
        raise ValueError('initial lambda must lie inside the cap')
    p['strength'] = jnp.asarray(np.log(lam0/(lam_max-lam0)), dtype=jnp.float64)
    return p


def center_prior(centers, n_centers):
    counts = np.bincount(centers, minlength=n_centers).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError('every center must occur in training')
    return PRIOR_SCALE*np.log(counts)


def batches(n_rows, seed, updates=UPDATES):
    """Deterministic stream of `updates` index batches built from successive permutations.
    A longer stream has the shorter one as its prefix (Pindaan 4 reproduction rung)."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7])); stream = []
    while sum(map(len, stream)) < updates*BATCH:
        stream.append(rng.permutation(n_rows))
    return np.concatenate(stream)[:updates*BATCH].reshape(updates, BATCH)


def negatives(centers_by_batch, n_centers, seed):
    """Uniform negative centers different from the true one, shape (UPDATES, BATCH, N_NEG)."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 8]))
    offset = rng.integers(1, n_centers, size=centers_by_batch.shape + (N_NEG,))
    return (centers_by_batch[..., None] + offset) % n_centers


def as_pair_windows(pairs):
    """Arm H pairs as padded cue rows with k=1."""
    cues = np.full((len(pairs), 4), -1, dtype=np.int64); cues[:, 0] = pairs[:, 1]
    return pairs[:, 0].astype(np.int64), cues, np.ones(len(pairs), dtype=np.int64)


def make_functions(lam_max, n_centers, prior, normalise, untied=False):
    """untied=True (Pindaan 7 arm Du): messages use cue_biases/cue_internal; center prior uses biases/internal."""
    jax, jnp, _ = _imports()
    n = jnp.arange(1 << D)
    S = (2*((n[:, None] >> jnp.arange(D)) & 1) - 1).astype(jnp.float64)
    iu = np.triu_indices(D, 1); P = S[:, iu[0]]*S[:, iu[1]]
    prior = jnp.asarray(prior)

    def logq(p, prefix=''):
        L = (2.5*jnp.tanh(p[prefix+'biases']))@S.T + (2*jnp.tanh(p[prefix+'internal']))@P.T
        return L - jax.scipy.special.logsumexp(L, axis=1, keepdims=True)

    def coupling(p):
        return lam_max*jax.nn.sigmoid(p['strength'])*jax.nn.softmax(p['interaction'])

    def context(p, cues, k):
        lq = logq(p); g = coupling(p)
        h = g[None, :]/k[:, None] if normalise else jnp.broadcast_to(g[None, :], (cues.shape[0], D))
        kernel = jnp.einsum('bi,si,ui->bsu', h, S, S)
        lqc = (logq(p, 'cue_') if untied else lq)[jnp.maximum(cues, 0)]
        lm = jax.scipy.special.logsumexp(lqc[:, :, None, :] + kernel[:, None, :, :], axis=-1)
        return jnp.sum(lm*(cues >= 0)[..., None], axis=1), lq

    def center_scores(p, cues, k):
        ctx, lq = context(p, cues, k)
        return prior[None, :] + jax.scipy.special.logsumexp(lq[:n_centers][None] + ctx[:, None, :], axis=-1)

    def loss_o0(p, center, cues, k, neg):
        sc = center_scores(p, cues, k); b = jnp.arange(sc.shape[0])
        return jnp.mean(jax.nn.softplus(1 - sc[b, center][:, None] + sc[b[:, None], neg]))

    def loss_o1(p, center, cues, k, neg):
        sc = center_scores(p, cues, k); b = jnp.arange(sc.shape[0])
        return jnp.mean(jax.scipy.special.logsumexp(sc, axis=1) - sc[b, center])

    def center_posterior(p, center, cues, k):
        ctx, lq = context(p, cues, k)
        return jax.nn.softmax(lq[center] + ctx, axis=1)

    return {'logq': logq, 'coupling': coupling, 'center_scores': center_scores, 'O0': loss_o0, 'O1': loss_o1,
            'center_posterior': center_posterior}
