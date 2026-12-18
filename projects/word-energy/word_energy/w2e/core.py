"""Word2Energy exact core (plan B): one Ising landscape per word, shared by both roles.

Conventions (frozen, see notes/W2E_PREREG_PHASE_AB.md):
  * spins s in {-1,+1}^K, dimensionless; L_w(s) = h.s + sum_i J_i s_i s_{i+1}; q_w = exp(L_w)/Z_w,
    U_w = -log q_w (a beta*E quantity, not joules).
  * pair interaction T(s,t) = exp(sum_i lam_i s_i t_i), lam_i >= 0 (diagonal, global).
  * pair score S(w,v) = log Z_pair - log Z_w - log Z_v  (= log sum_s q_w(s) M_v(s)).
  * context score S(w,v|C) = log Z(center,C,v) - log Z(center,C) - log Z_v; star graph, centre = leaf 0.
Everything is float64 JAX (autodiff) except `brute_*`, which is an independent numpy oracle.
"""
from __future__ import annotations

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

jax.config.update("jax_enable_x64", True)

SPIN = jnp.array([-1.0, 1.0])


# ---------------------------------------------------------------- transfer (exact, O(K L 2^L))
def _col_log_factor(h_col, lam_i):
    """log pointwise factor of one column; h_col shape [L]; returns array of shape (2,)*L."""
    L = h_col.shape[0]
    total = jnp.zeros((2,) * L)
    for l in range(L):
        shape = [1] * L
        shape[l] = 2
        total = total + h_col[l] * SPIN.reshape(shape)
    if L > 1:
        centre = SPIN.reshape([2] + [1] * (L - 1))
        for l in range(1, L):
            shape = [1] * L
            shape[l] = 2
            total = total + lam_i * centre * SPIN.reshape(shape)
    return total


def _apply_kernel(alpha, j_col):
    """alpha'[..s'_l..] = sum_{s_l} alpha[..s_l..] exp(J_l s_l s'_l) for every axis l (probability space)."""
    L = alpha.ndim
    for l in range(L):
        kern = jnp.exp(j_col[l] * SPIN[:, None] * SPIN[None, :])
        alpha = jnp.moveaxis(jnp.tensordot(kern, alpha, axes=([0], [l])), 0, l)
    return alpha


def log_z_star(H, Jm, lam):
    """log partition of L paths of length K; leaf 0 (centre) couples to leaves 1..L-1 at equal coordinate.

    H: [L,K] fields, Jm: [L,K-1] path couplings, lam: [K] interaction (ignored when L==1).
    """
    L, K = H.shape
    lf0 = _col_log_factor(H[:, 0], lam[0])
    shift0 = jnp.max(lf0)
    alpha = jnp.exp(lf0 - shift0)

    def body(carry, xs):
        a, acc = carry
        h_col, j_col, lam_i = xs
        a = _apply_kernel(a, j_col)
        lf = _col_log_factor(h_col, lam_i)
        m = jnp.max(lf)
        a = a * jnp.exp(lf - m)
        s = jnp.sum(a)
        return (a / s, acc + jnp.log(s) + m), None

    if K > 1:
        xs = (H[:, 1:].T, Jm.T, lam[1:])
        (alpha, acc), _ = lax.scan(body, (alpha / jnp.sum(alpha), shift0 + jnp.log(jnp.sum(alpha))), xs)
    else:
        acc = shift0 + jnp.log(jnp.sum(alpha))
        alpha = alpha / jnp.sum(alpha)
    return acc + jnp.log(jnp.sum(alpha))


def log_z_word(h, J):
    return log_z_star(h[None, :], J[None, :], jnp.zeros(h.shape[0]))


def pair_score(h_w, J_w, h_v, J_v, lam):
    H = jnp.stack([h_w, h_v])
    Jm = jnp.stack([J_w, J_v])
    return log_z_star(H, Jm, lam) - log_z_word(h_w, J_w) - log_z_word(h_v, J_v)


def context_score(h_w, J_w, h_cues, J_cues, h_v, J_v, lam):
    """S(w,v|C); h_cues [m,K], J_cues [m,K-1]; m may be 0 (reduces to pair_score)."""
    Hc = jnp.concatenate([h_w[None], h_cues], axis=0)
    Jc = jnp.concatenate([J_w[None], J_cues], axis=0)
    Hv = jnp.concatenate([Hc, h_v[None]], axis=0)
    Jv = jnp.concatenate([Jc, J_v[None]], axis=0)
    return log_z_star(Hv, Jv, lam) - log_z_star(Hc, Jc, lam) - log_z_word(h_v, J_v)


# ---------------------------------------------------------------- enumeration (K small, cached eval)
def spin_states(K):
    return jnp.asarray(np.array(list(product((-1.0, 1.0), repeat=K))))


def log_q_table(h, J):
    """Normalised log q_w(s) for all words: h [V,K], J [V,K-1] -> [V,2^K], logZ [V]."""
    K = h.shape[1]
    S = spin_states(K)
    Lw = h @ S.T
    if K > 1:
        Lw = Lw + J @ (S[:, :-1] * S[:, 1:]).T
    lz = jax.scipy.special.logsumexp(Lw, axis=1)
    return Lw - lz[:, None], lz


def interaction_kernel(lam):
    K = lam.shape[0]
    S = spin_states(K)
    return jnp.exp((S * lam[None, :]) @ S.T)


def message_table(logq, lam):
    """M_v(s) = sum_t exp(lam.s*t) q_v(t) -> [V,2^K]."""
    return jnp.exp(logq) @ interaction_kernel(lam)


def score_matrix(logq_rows, M):
    """S[a,b] = log sum_s q_a(s) M_b(s); rows = centres, columns = candidates."""
    mx = jnp.max(logq_rows, axis=1, keepdims=True)
    return jnp.log(jnp.exp(logq_rows - mx) @ M.T) + mx


# ---------------------------------------------------------------- independent brute-force oracle (numpy)
def brute_log_z_star(H, Jm, lam):
    """Enumerate all 2^(L*K) joint states; no transfer-matrix code is shared with log_z_star."""
    H = np.asarray(H, float)
    Jm = np.asarray(Jm, float)
    lam = np.asarray(lam, float)
    L, K = H.shape
    n = L * K
    states = np.array(list(product((-1.0, 1.0), repeat=n))).reshape(-1, L, K)
    e = (states * H[None]).sum((1, 2))
    if K > 1:
        e += (states[:, :, :-1] * states[:, :, 1:] * Jm[None]).sum((1, 2))
    if L > 1:
        e += (states[:, 0:1, :] * states[:, 1:, :] * lam[None, None, :]).sum((1, 2))
    mx = e.max()
    return float(mx + np.log(np.exp(e - mx).sum()))


def brute_pair_score(h_w, J_w, h_v, J_v, lam):
    zp = brute_log_z_star(np.stack([h_w, h_v]), np.stack([J_w, J_v]), lam)
    return zp - brute_log_z_star(np.asarray(h_w)[None], np.asarray(J_w)[None], np.zeros(len(h_w))) \
        - brute_log_z_star(np.asarray(h_v)[None], np.asarray(J_v)[None], np.zeros(len(h_v)))


def brute_context_score(h_w, J_w, h_cues, J_cues, h_v, J_v, lam):
    Hc = np.concatenate([np.asarray(h_w)[None], np.asarray(h_cues).reshape(-1, len(h_w))])
    Jc = np.concatenate([np.asarray(J_w)[None], np.asarray(J_cues).reshape(np.asarray(h_cues).reshape(-1, len(h_w)).shape[0], len(h_w) - 1)])
    Hv = np.concatenate([Hc, np.asarray(h_v)[None]])
    Jv = np.concatenate([Jc, np.asarray(J_v)[None]])
    return brute_log_z_star(Hv, Jv, lam) - brute_log_z_star(Hc, Jc, lam) \
        - brute_log_z_star(np.asarray(h_v)[None], np.asarray(J_v)[None], np.zeros(len(h_w)))


def brute_posterior_centre(h_w, J_w, h_cues, J_cues, lam):
    """Marginal law of the centre spin state given m frozen cue identities (enumerated, for oracle tests)."""
    Hc = np.concatenate([np.asarray(h_w)[None], np.asarray(h_cues).reshape(-1, len(h_w))])
    Jc = np.concatenate([np.asarray(J_w)[None], np.asarray(J_cues).reshape(np.asarray(h_cues).reshape(-1, len(h_w)).shape[0], len(h_w) - 1)])
    L, K = Hc.shape
    states = np.array(list(product((-1.0, 1.0), repeat=L * K))).reshape(-1, L, K)
    e = (states * Hc[None]).sum((1, 2))
    if K > 1:
        e += (states[:, :, :-1] * states[:, :, 1:] * Jc[None]).sum((1, 2))
    if L > 1:
        e += (states[:, 0:1, :] * states[:, 1:, :] * np.asarray(lam)[None, None, :]).sum((1, 2))
    p = np.exp(e - e.max())
    p /= p.sum()
    centre = states[:, 0, :]
    keys, inv = np.unique(centre, axis=0, return_inverse=True)
    return keys, np.bincount(inv.ravel(), weights=p)


def graph_summary(K: int, m: int, with_target: bool, edges_path: bool = True):
    """Spin count and maximum centre degree of the star graph (m cues, optional candidate), built explicitly."""
    L = 1 + m + (1 if with_target else 0)
    n = L * K
    adj = {i: set() for i in range(n)}
    node = lambda l, i: l * K + i
    for l in range(L):
        for i in range(K - 1):
            adj[node(l, i)].add(node(l, i + 1))
            adj[node(l, i + 1)].add(node(l, i))
    for l in range(1, L):
        for i in range(K):
            adj[node(0, i)].add(node(l, i))
            adj[node(l, i)].add(node(0, i))
    return {"n_spins": n, "max_centre_degree": max(len(adj[node(0, i)]) for i in range(K)),
            "max_leaf_degree": max((len(adj[node(l, i)]) for l in range(1, L) for i in range(K)), default=0)}
