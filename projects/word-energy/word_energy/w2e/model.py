"""Arms for the Word2Energy lexical comparison. All pair scores g(w,v); logit x = g + b + log(f_pair/nu)."""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from word_energy.w2e import core

ISING_ARMS = ("B", "J0", "sharedJ", "J0K11")


@dataclass(frozen=True)
class ArmSpec:
    name: str
    kind: str  # ising | sgns_untied | sgns_tied
    K: int = 6
    d: int = 0
    learn_J: bool = False
    shared_J: bool = False
    signed: bool = False

    def n_word_params(self) -> int:
        if self.kind == "ising":
            return self.K + ((self.K - 1) if self.learn_J else 0)
        return self.d * (2 if self.kind == "sgns_untied" else 1)


ARMS = {
    "B": ArmSpec("B", "ising", K=6, learn_J=True),
    "J0": ArmSpec("J0", "ising", K=6),
    "sharedJ": ArmSpec("sharedJ", "ising", K=6, shared_J=True),
    "J0K11": ArmSpec("J0K11", "ising", K=11),
    "sgns_u6": ArmSpec("sgns_u6", "sgns_untied", d=6),
    "sgns_u5": ArmSpec("sgns_u5", "sgns_untied", d=5),
    "sgns_t11": ArmSpec("sgns_t11", "sgns_tied", d=11),
    "sgns_u50": ArmSpec("sgns_u50", "sgns_untied", d=50),  # corpus-scale dimension control (notes/W2E_CORPUS_SCALE_PREREG sec 8)
    "sgns_u100": ArmSpec("sgns_u100", "sgns_untied", d=100),
    # A/B-2 controls (frozen in notes/W2E_PREREG_PHASE_AB2.md)
    "B_signed": ArmSpec("B_signed", "ising", K=6, learn_J=True, signed=True),
    "sgns_sb11": ArmSpec("sgns_sb11", "sgns_signed", d=11),
}

SIGMA_B_SIGNED = (1.0, 1.0, 1.0, -1.0, -1.0, -1.0)
SIGMA_SB11 = (1.0,) * 6 + (-1.0,) * 5
AB2_ARMS = ("B_signed", "sgns_sb11")


def softplus_inv(x):
    return float(np.log(np.expm1(x)))


LAM_INIT, GAMMA_INIT = 0.7, 1.0


def init_params(arm: str, V: int, seed: int):
    spec = ARMS[arm]
    rng = np.random.default_rng([seed, 31337, hash_arm(arm)])
    p = {"b": jnp.zeros(()), "raw_gamma": jnp.asarray(softplus_inv(GAMMA_INIT))}
    if spec.kind == "ising":
        p["h"] = jnp.asarray(rng.normal(0, 0.1, size=(V, spec.K)))
        if spec.learn_J:
            p["J"] = jnp.asarray(rng.normal(0, 0.05, size=(V, spec.K - 1)))
        if spec.shared_J:
            p["Jshared"] = jnp.asarray(rng.normal(0, 0.05, size=(spec.K - 1,)))
        p["raw_lam"] = jnp.asarray(softplus_inv(LAM_INIT))
    else:
        p["U"] = jnp.asarray(rng.normal(0, 0.1, size=(V, spec.d)))
        if spec.kind == "sgns_untied":
            p["C"] = jnp.asarray(rng.normal(0, 0.1, size=(V, spec.d)))
    return p


def hash_arm(arm: str) -> int:
    return sum((i + 1) * ord(c) for i, c in enumerate(arm))


def lam_vec(p, K, spec=None):
    lam = jnp.full((K,), jax.nn.softplus(p["raw_lam"]))
    if spec is not None and spec.signed:
        lam = lam * jnp.asarray(SIGMA_B_SIGNED)
    return lam


def gamma(p):
    return jax.nn.softplus(p["raw_gamma"])


def word_J(spec: ArmSpec, p, idx):
    if spec.learn_J:
        return p["J"][idx]
    if spec.shared_J:
        return jnp.broadcast_to(p["Jshared"], idx.shape + (spec.K - 1,))
    return jnp.zeros(idx.shape + (spec.K - 1,))


def pair_g(arm: str, p, w, v):
    """g(w,v) for index arrays w, v of equal shape (training path: exact transfer for Ising arms)."""
    spec = ARMS[arm]
    if spec.kind == "ising":
        lam = lam_vec(p, spec.K, spec)
        hw, hv = p["h"][w], p["h"][v]
        Jw, Jv = word_J(spec, p, w), word_J(spec, p, v)
        flat = lambda a: a.reshape((-1,) + a.shape[w.ndim:])
        s = jax.vmap(lambda a, b, c, d: core.pair_score(a, b, c, d, lam))(flat(hw), flat(Jw), flat(hv), flat(Jv))
        return gamma(p) * s.reshape(w.shape)
    if spec.kind == "sgns_untied":
        return jnp.sum(p["U"][w] * p["C"][v], axis=-1)
    if spec.kind == "sgns_signed":
        return jnp.sum(jnp.asarray(SIGMA_SB11) * p["U"][w] * p["U"][v], axis=-1)
    return jnp.sum(p["U"][w] * p["U"][v], axis=-1)


def g_matrix(arm: str, p) -> jnp.ndarray:
    """Full [V,V] g(w,v) for evaluation (enumeration for Ising arms; checked against transfer in tests)."""
    spec = ARMS[arm]
    if spec.kind == "ising":
        V = p["h"].shape[0]
        J = word_J(spec, p, jnp.arange(V))
        logq, _ = core.log_q_table(p["h"], J)
        M = core.message_table(logq, lam_vec(p, spec.K, spec))
        return gamma(p) * core.score_matrix(logq, M)
    if spec.kind == "sgns_untied":
        return p["U"] @ p["C"].T
    if spec.kind == "sgns_signed":
        return (p["U"] * jnp.asarray(SIGMA_SB11)) @ p["U"].T
    return p["U"] @ p["U"].T


def n_active_params(arm: str, p) -> int:
    V = (p["h"] if "h" in p else p["U"]).shape[0]
    spec = ARMS[arm]
    glob = 2 + (1 if spec.kind == "ising" else 0) + (spec.K - 1 if spec.shared_J else 0)
    return V * spec.n_word_params() + glob


def product_of_marginals_params(p):
    """Replace q_w by prod_i q_w(s_i) keeping each spin mean: h' = artanh(E_q s_i), J' = 0 (B arm only)."""
    V, K = p["h"].shape
    means = jax.vmap(jax.grad(lambda h, J: core.log_z_word(h, J), argnums=0))(p["h"], p["J"])
    q = dict(p)
    q["h"] = jnp.arctanh(jnp.clip(means, -1 + 1e-12, 1 - 1e-12))
    q["J"] = jnp.zeros_like(p["J"])
    return q
