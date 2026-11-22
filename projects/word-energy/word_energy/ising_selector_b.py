"""Pindaan 10 model IB: selector spin h in {+1,-1} with Ising6 cue codes (classical exact reference).

Component index z = 0 <-> h = +1, z = 1 <-> h = -1.
  rho_w(h)     = sigmoid(h pi_w)                       (log prior logits [pi_w, 0])
  L~_c(u)      = log q_c(u), q_c = softmax_u(unary_logits(biases_c, internal_c))   (Ising6, 64 states, as Du)
  t_{w,h}      = a_w + h kappa_w                       (pairwise selector-leaf coupling kappa)
  score(c|w,h) = b_c + logsumexp_u [ L~_c(u) + t_{w,h}.u ]
  p(c|w,h)     = softmax_c score                       (classical normalisation over all cues)
  E_j(h,u)     = -(a_w + h kappa_w).u - L_c(u)         (energy of one clamped cue's leaf block; lower = more compatible)
Loss / posterior exactly as model B (leave-one-out held-out cue CE; r(h|w, all cues)).
Arms: IB2 (full), IB1 (kappa = 0 and pi = 0 fixed: a single component).
"""
import numpy as np

from word_energy.ising.exact_training import _imports
from word_energy.spin_capacity_lexical import initial
from word_energy.star_posterior import pair_products, states

D = 6
ARMS_IB = ('IB2', 'IB1')


def init_params(seed, n_centers, n_cues, arm):
    """Cue codes from initial('ising6', seed, V) as Du; b_c = 0 (initial() has no cue bias); a = .1 N, kappa = .01 N, pi = 0."""
    _, jnp, _ = _imports(); c = initial('ising6', seed, n_cues); rng = np.random.default_rng(np.random.SeedSequence([seed, 10]))
    p = {'biases': jnp.asarray(c['biases']), 'internal': jnp.asarray(c['internal']), 'b': jnp.zeros(n_cues, dtype=jnp.float64),
         'a': jnp.asarray(.1*rng.normal(size=(n_centers, D)))}
    kap = .01*rng.normal(size=(n_centers, D))
    if arm == 'IB2':
        p['kappa'] = jnp.asarray(kap); p['pi'] = jnp.zeros(n_centers, dtype=jnp.float64)
    elif arm != 'IB1':
        raise ValueError(arm)
    return p


def make_functions():
    jax, jnp, _ = _imports()
    S = jnp.asarray(states(D), dtype=jnp.float64); P = jnp.asarray(pair_products(D), dtype=jnp.float64)

    def cue_code(p):
        L = (2.5*jnp.tanh(p['biases']))@S.T + (2*jnp.tanh(p['internal']))@P.T
        return L - jax.scipy.special.logsumexp(L, axis=1, keepdims=True)           # (V, 64)

    def comp_t(p, center):
        a = p['a'][center]
        if 'kappa' not in p:
            return a[:, None, :]                                                   # (B, 1, 6)
        k = p['kappa'][center]; return jnp.stack([a + k, a - k], axis=1)          # h = +1, -1

    def log_prior(p, center):
        if 'pi' not in p:
            return jnp.zeros((center.shape[0], 1))
        pi = p['pi'][center]; return jax.nn.log_softmax(jnp.stack([pi, jnp.zeros_like(pi)], -1), axis=-1)

    def scores(p, center):
        """score[b, z, c] via exp-matmul with per-row max shifts (exact; ranges far from underflow)."""
        lq = cue_code(p); TS = jnp.einsum('bzd,ud->bzu', comp_t(p, center), S)
        mq = lq.max(1, keepdims=True); mt = TS.max(-1, keepdims=True)
        prod = jnp.einsum('vu,bzu->bzv', jnp.exp(lq - mq), jnp.exp(TS - mt))
        return jnp.log(prod) + mq[:, 0][None, None, :] + mt + p['b'][None, None, :]

    def cue_logp(p, center, cues):
        sc = scores(p, center); lp = sc - jax.scipy.special.logsumexp(sc, axis=-1, keepdims=True); mask = cues >= 0
        l = jnp.take_along_axis(lp, jnp.maximum(cues, 0)[:, None, :].repeat(lp.shape[1], 1), axis=-1)
        return l*mask[:, None, :], mask

    def per_position_loss(p, center, cues):
        l, mask = cue_logp(p, center, cues); lr = log_prior(p, center); Ssum = l.sum(-1)
        full = jax.scipy.special.logsumexp(lr + Ssum, axis=-1)
        loo = jax.scipy.special.logsumexp((lr + Ssum)[:, :, None] - l, axis=1)
        return (loo - full[:, None])*mask, mask

    def loss(p, center, cues):
        lj, mask = per_position_loss(p, center, cues); return jnp.mean(lj.sum(-1)/mask.sum(-1))

    def posterior(p, center, cues):
        l, _ = cue_logp(p, center, cues); return jax.nn.softmax(log_prior(p, center) + l.sum(-1), axis=-1)

    def selector_off_ce(p, center, cues):
        l, mask = cue_logp(p, center, cues); lr = log_prior(p, center)
        off = -jax.scipy.special.logsumexp(lr[:, :, None] + l, axis=1)*mask; return off.sum(-1)/mask.sum(-1)

    return {'cue_code': cue_code, 'comp_t': comp_t, 'log_prior': log_prior, 'scores': scores, 'cue_logp': cue_logp,
            'per_position_loss': per_position_loss, 'loss': loss, 'posterior': posterior, 'selector_off_ce': selector_off_ce}
