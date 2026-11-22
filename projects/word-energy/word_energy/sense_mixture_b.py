"""Pindaan 9 model B: explicit sense -> cue mixture (classical reference, exact over K components).

For center w and component z in {0..K-1}:
  rho_w(z)   = softmax(pi_w)_z
  p(c|w,z)   = softmax_c(e_c . t_{w,z} + b_c)                     (exact over all V cues)
  r(z|w,X)  ∝ rho_w(z) prod_{c in X} p(c|w,z)
Training loss per window (k cues): mean_j -log sum_z r(z|w, X_{-j}) p(c_j|w,z)
  = mean_j [ logsumexp_z(log rho + S - l_j) - logsumexp_z(log rho + S) ],  S = sum_j l_j,  l_j = log p(c_j|w,z).
Sense readout: r(z|w, all cues) = softmax_z(log rho + S).
"""
import numpy as np

from word_energy.ising.exact_training import _imports

ARMS_B = {'B2': (2, 21), 'B1': (1, 21), 'B1w': (1, 32)}   # arm -> (K, d)


def init_params(seed, n_centers, n_cues, K, d):
    """Normal(0, .1) e, b, t; pi = 0; for K = 2, t_{w,1} = t_{w,0} + .01 eps (Pindaan 9 §9.2)."""
    _, jnp, _ = _imports(); rng = np.random.default_rng(np.random.SeedSequence([seed, 9]))
    t0 = .1*rng.normal(size=(n_centers, 1, d)); t = t0 if K == 1 else np.concatenate([t0, t0 + .01*rng.normal(size=(n_centers, K - 1, d))], 1)
    return {'e': jnp.asarray(.1*rng.normal(size=(n_cues, d))), 'b': jnp.asarray(.1*rng.normal(size=n_cues)),
            't': jnp.asarray(t), 'pi': jnp.zeros((n_centers, K), dtype=jnp.float64)}


def make_functions():
    jax, jnp, _ = _imports()

    def cue_logp(p, center, cues):
        """l[b, z, j] = log p(c_j | w_b, z), zero at padded positions; mask (B, 4)."""
        logits = jnp.einsum('bzd,vd->bzv', p['t'][center], p['e']) + p['b'][None, None, :]
        lp = jax.nn.log_softmax(logits, axis=-1); mask = cues >= 0
        l = jnp.take_along_axis(lp, jnp.maximum(cues, 0)[:, None, :].repeat(lp.shape[1], 1), axis=-1)
        return l*mask[:, None, :], mask

    def log_prior(p, center):
        return jax.nn.log_softmax(p['pi'][center], axis=-1)

    def per_position_loss(p, center, cues):
        l, mask = cue_logp(p, center, cues); lr = log_prior(p, center); S = l.sum(-1)
        full = jax.scipy.special.logsumexp(lr + S, axis=-1)
        loo = jax.scipy.special.logsumexp((lr + S)[:, :, None] - l, axis=1)      # (B, 4)
        return (loo - full[:, None])*mask, mask

    def loss(p, center, cues):
        lj, mask = per_position_loss(p, center, cues)
        return jnp.mean(lj.sum(-1)/mask.sum(-1))

    def posterior(p, center, cues):
        l, _ = cue_logp(p, center, cues)
        return jax.nn.softmax(log_prior(p, center) + l.sum(-1), axis=-1)

    return {'cue_logp': cue_logp, 'per_position_loss': per_position_loss, 'loss': loss, 'posterior': posterior}
