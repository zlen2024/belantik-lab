"""Phase A: exact oracle, known-answer fixtures, invariances, gates. Plain asserts (pytest-compatible)."""
from fractions import Fraction
from itertools import product
import math
import tempfile
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from word_energy.w2e import core as c, gate, model as M, train as T, evaluate as E

TOL = dict(atol=1e-10, rtol=1e-10)


def rnd(rng, L, K, scale=1.2):
    return rng.normal(size=(L, K)) * scale, rng.normal(size=(L, max(K - 1, 0))) * scale, np.abs(rng.normal(size=K))


def test_transfer_matches_bruteforce_logz():
    rng = np.random.default_rng(1)
    for K in (1, 2, 3, 4):
        for m in (0, 1, 2):
            L = m + 2
            if L * K > 12:
                continue
            H, J, lam = rnd(rng, L, K)
            a = float(c.log_z_star(jnp.array(H), jnp.array(J.reshape(L, K - 1)), jnp.array(lam)))
            b = c.brute_log_z_star(H, J.reshape(L, K - 1), lam)
            np.testing.assert_allclose(a, b, **TOL)


def test_pair_and_context_scores_match_bruteforce():
    rng = np.random.default_rng(2)
    for K in (1, 2, 3):
        for m in (0, 1, 2):
            H, J, lam = rnd(rng, m + 2, K)
            J = J.reshape(m + 2, K - 1)
            hw, Jw, hv, Jv = H[0], J[0], H[-1], J[-1]
            hc, Jc = H[1:-1], J[1:-1]
            a = float(c.context_score(*(jnp.array(x) for x in (hw, Jw, hc.reshape(m, K), Jc.reshape(m, K - 1), hv, Jv, lam))))
            b = c.brute_context_score(hw, Jw, hc, Jc, hv, Jv, lam)
            np.testing.assert_allclose(a, b, **TOL)
    H, J, lam = rnd(rng, 2, 3)
    J = J.reshape(2, 2)
    p = float(c.pair_score(*(jnp.array(x) for x in (H[0], J[0], H[1], J[1], lam))))
    np.testing.assert_allclose(p, c.brute_pair_score(H[0], J[0], H[1], J[1], lam), **TOL)


def test_empty_context_equals_pair_and_lambda_zero_is_zero():
    rng = np.random.default_rng(3)
    H, J, lam = rnd(rng, 2, 3)
    J = J.reshape(2, 2)
    args = [jnp.array(x) for x in (H[0], J[0], H[1], J[1])]
    pair = float(c.pair_score(*args, jnp.array(lam)))
    ctx = float(c.context_score(args[0], args[1], jnp.zeros((0, 3)), jnp.zeros((0, 2)), args[2], args[3], jnp.array(lam)))
    np.testing.assert_allclose(pair, ctx, **TOL)
    assert abs(float(c.pair_score(*args, jnp.zeros(3)))) < 1e-12
    H3, J3, _ = rnd(rng, 3, 3)
    J3 = J3.reshape(3, 2)
    z = float(c.context_score(jnp.array(H3[0]), jnp.array(J3[0]), jnp.array(H3[1:2]), jnp.array(J3[1:2]), jnp.array(H3[2]), jnp.array(J3[2]), jnp.zeros(3)))
    assert abs(z) < 1e-12


def test_symmetry_and_spin_flip_gauge():
    rng = np.random.default_rng(4)
    H, J, lam = rnd(rng, 2, 4)
    J = J.reshape(2, 3)
    a = float(c.pair_score(*(jnp.array(x) for x in (H[0], J[0], H[1], J[1], lam))))
    b = float(c.pair_score(*(jnp.array(x) for x in (H[1], J[1], H[0], J[0], lam))))
    np.testing.assert_allclose(a, b, **TOL)
    i = 2  # flip spin coordinate i in every word: h_i -> -h_i, adjacent J sign flipped; lambda unchanged
    H2, J2 = H.copy(), J.copy()
    H2[:, i] *= -1
    J2[:, i - 1] *= -1
    if i < J2.shape[1]:
        J2[:, i] *= -1
    c2 = float(c.pair_score(*(jnp.array(x) for x in (H2[0], J2[0], H2[1], J2[1], lam))))
    np.testing.assert_allclose(a, c2, **TOL)


def test_repeated_token_gets_its_own_state():
    rng = np.random.default_rng(5)
    H, J, lam = rnd(rng, 2, 2)
    J = J.reshape(2, 1)
    # S(w,w): two independent copies with identical parameters, checked against enumeration over both copies
    s = float(c.pair_score(jnp.array(H[0]), jnp.array(J[0]), jnp.array(H[0]), jnp.array(J[0]), jnp.array(lam)))
    np.testing.assert_allclose(s, c.brute_pair_score(H[0], J[0], H[0], J[0], lam), **TOL)
    # a context with the same cue twice: two cue copies, each with its own state
    hc = np.stack([H[1], H[1]])
    Jc = np.stack([J[1], J[1]])
    a = float(c.context_score(jnp.array(H[0]), jnp.array(J[0]), jnp.array(hc), jnp.array(Jc), jnp.array(H[0]), jnp.array(J[0]), jnp.array(lam)))
    np.testing.assert_allclose(a, c.brute_context_score(H[0], J[0], hc, Jc, H[0], J[0], lam), **TOL)


def test_energy_shift_invariance_and_normalisation():
    rng = np.random.default_rng(6)
    h = rng.normal(size=(5, 3))
    J = rng.normal(size=(5, 2))
    logq, lz = c.log_q_table(jnp.array(h), jnp.array(J))
    np.testing.assert_allclose(np.exp(np.asarray(logq)).sum(1), 1.0, atol=1e-12)
    # adding a constant to L_w shifts log Z by that constant and leaves q (hence all scores) unchanged
    S = np.asarray(c.spin_states(3))
    Lw = h @ S.T + J @ (S[:, :-1] * S[:, 1:]).T
    q1 = np.exp(Lw - Lw.max(1, keepdims=True))
    q1 /= q1.sum(1, keepdims=True)
    q2 = np.exp((Lw + 7.3) - (Lw + 7.3).max(1, keepdims=True))
    q2 /= q2.sum(1, keepdims=True)
    np.testing.assert_allclose(q1, q2, atol=1e-14)
    big = c.log_q_table(jnp.array(h * 400), jnp.array(J * 400))[0]  # stable logsumexp
    assert np.all(np.isfinite(np.asarray(big)))


def test_enumeration_matrix_matches_transfer():
    rng = np.random.default_rng(7)
    V, K = 6, 4
    h = jnp.array(rng.normal(size=(V, K)))
    J = jnp.array(rng.normal(size=(V, K - 1)))
    lam = jnp.array(np.abs(rng.normal(size=K)))
    logq, _ = c.log_q_table(h, J)
    G = np.asarray(c.score_matrix(logq, c.message_table(logq, lam)))
    for a, b in product(range(V), repeat=2):
        np.testing.assert_allclose(G[a, b], float(c.pair_score(h[a], J[a], h[b], J[b], lam)), **TOL)


def test_posterior_and_partition_ratio_vs_bruteforce():
    rng = np.random.default_rng(8)
    K, m = 2, 2
    H, J, lam = rnd(rng, m + 1, K)
    J = J.reshape(m + 1, 1)
    keys, post = c.brute_posterior_centre(H[0], J[0], H[1:], J[1:], lam)
    logq, lz = c.log_q_table(jnp.array(H), jnp.array(J))
    Mm = np.asarray(c.message_table(logq, jnp.array(lam)))
    S = np.asarray(c.spin_states(K))
    q0 = np.exp(np.asarray(logq)[0])
    prod_msg = q0 * Mm[1] * Mm[2]
    prod_msg /= prod_msg.sum()
    for k, p in zip(keys, post):
        idx = int(np.argmin(np.abs(S - k).sum(1)))
        np.testing.assert_allclose(prod_msg[idx], p, atol=1e-12)
    # log Z(centre,C) - sum_c log Z_c - log Z_w = log sum_s q_w prod M_c
    lhs = float(c.log_z_star(jnp.array(H), jnp.array(J), jnp.array(lam))) - float(lz[1] + lz[2] + lz[0])
    rhs = float(np.log((q0 * Mm[1] * Mm[2]).sum()))
    np.testing.assert_allclose(lhs, rhs, **TOL)


def test_two_spin_known_answer_fixtures():
    tau, cw = 0.25, 0.5
    lam = np.arctanh(tau)
    lamv = jnp.array([lam, lam])
    z, Jc = jnp.zeros(2), jnp.array([np.arctanh(cw)])
    S = float(c.pair_score(z, Jc, z, Jc, lamv))
    np.testing.assert_allclose(math.exp(S) / math.cosh(lam) ** 2, float(Fraction(65, 64)), rtol=1e-12)
    ctx = float(c.context_score(z, Jc, z[None], Jc[None], z, Jc, lamv))
    np.testing.assert_allclose(math.exp(ctx) / math.cosh(lam) ** 2, float(Fraction(1057, 1040)), rtol=1e-12)
    hp = jnp.array([np.arctanh(np.sqrt(tau) * cw), 0.0])  # J=0 witness with identical pair scores
    Jz = jnp.zeros(1)
    Sp = float(c.pair_score(hp, Jz, hp, Jz, lamv))
    ctxp = float(c.context_score(hp, Jz, hp[None], Jz[None], hp, Jz, lamv))
    np.testing.assert_allclose(Sp, S, rtol=1e-12)
    np.testing.assert_allclose(math.exp(ctxp) / math.cosh(lam) ** 2, float(Fraction(1060, 1040)), rtol=1e-12)
    assert abs(ctxp - ctx) > 1e-3  # context (>=3 occurrences) separates what pairs cannot


def test_correlation_identity_and_self_pair_heterophily():
    # K=2, h=0: S - sum log cosh = log[1 + tanh Jw tanh Jv tanh l1 tanh l2]
    Jw, Jv, l1, l2 = 0.9, -0.4, 0.7, 0.3
    z = jnp.zeros(2)
    S = float(c.pair_score(z, jnp.array([Jw]), z, jnp.array([Jv]), jnp.array([l1, l2])))
    expect = math.log(1 + math.tanh(Jw) * math.tanh(Jv) * math.tanh(l1) * math.tanh(l2)) + math.log(math.cosh(l1) * math.cosh(l2))
    np.testing.assert_allclose(S, expect, **TOL)
    # heterophily: with J of opposite sign the cross score is below both self scores (Cauchy-Schwarz direction)
    s_aa = float(c.pair_score(z, jnp.array([Jw]), z, jnp.array([Jw]), jnp.array([l1, l2])))
    s_bb = float(c.pair_score(z, jnp.array([-Jw]), z, jnp.array([-Jw]), jnp.array([l1, l2])))
    s_ab = float(c.pair_score(z, jnp.array([Jw]), z, jnp.array([-Jw]), jnp.array([l1, l2])))
    assert s_aa + s_bb >= 2 * s_ab - 1e-12 and s_ab < min(s_aa, s_bb)


def test_two_leaf_nonadditivity_K1():
    rng = np.random.default_rng(9)
    ha, hb = jnp.array([0.8]), jnp.array([-0.6])
    z, lam = jnp.zeros(1), jnp.array([0.9])
    e = jnp.zeros((0,))
    both = float(c.log_z_star(jnp.stack([z, ha, hb]), jnp.zeros((3, 0)), lam))
    only_a = float(c.log_z_star(jnp.stack([z, ha]), jnp.zeros((2, 0)), lam))
    only_b = float(c.log_z_star(jnp.stack([z, hb]), jnp.zeros((2, 0)), lam))
    za = float(c.log_z_word(ha, e))
    zb = float(c.log_z_word(hb, e))
    zc = float(c.log_z_word(z, e))
    # centre uniform: log Z(star) - sum leaves Z = log E_s[M_a(s) M_b(s)] vs sum of pair terms
    star = both - za - zb - zc
    pairs = (only_a - za - zc) + (only_b - zb - zc)
    brute = c.brute_log_z_star(np.array([[0.0], [0.8], [-0.6]]), np.zeros((3, 0)), np.array([0.9]))
    np.testing.assert_allclose(both, brute, **TOL)
    assert abs(star - pairs) > 1e-3


def test_graph_summary_counts_before_after_target():
    for K, m in ((6, 0), (6, 1), (6, 2), (4, 2)):
        a, b = c.graph_summary(K, m, False), c.graph_summary(K, m, True)
        assert a["n_spins"] == (m + 1) * K and b["n_spins"] == (m + 2) * K
        assert a["max_centre_degree"] == (2 if K > 2 else 1) + m or K <= 2
        assert b["max_centre_degree"] == a["max_centre_degree"] + 1
        if m == 0:
            assert a["max_leaf_degree"] == 0 and b["max_leaf_degree"] == (2 if K > 2 else 1) + 1


def test_product_of_marginals_preserves_means_and_removes_correlation():
    rng = np.random.default_rng(10)
    p = {"h": jnp.array(rng.normal(size=(4, 3))), "J": jnp.array(rng.normal(size=(4, 2)))}
    q = M.product_of_marginals_params(p)
    lq0, _ = c.log_q_table(p["h"], p["J"])
    lq1, _ = c.log_q_table(q["h"], q["J"])
    S = np.asarray(c.spin_states(3))
    np.testing.assert_allclose(np.exp(np.asarray(lq0)) @ S, np.exp(np.asarray(lq1)) @ S, atol=1e-10)
    assert np.abs(np.exp(np.asarray(lq0)) - np.exp(np.asarray(lq1))).max() > 1e-4


def test_gate_boundaries_and_missing_inputs():
    ci = lambda lo, hi: {"L95": lo, "U95": hi}
    # H1 CE component: example CI [.003,.006] vs margin .02 -> not a STOP, GO needs U95<=margin
    assert gate.h1_ce_component(ci(-.1, -.05), ci(-.1, -.04), ci(.003, .006)) == gate.GO
    assert gate.h1_ce_component(ci(-.1, -.05), ci(-.1, -.04), ci(.0, .02)) == gate.GO  # boundary U95==.02
    assert gate.h1_ce_component(ci(-.1, -.05), ci(-.1, -.04), ci(.0, .0200001)) == gate.INCONCLUSIVE
    assert gate.h1_ce_component(ci(-.1, -.05), ci(-.1, -.04), ci(.0200001, .03)) == gate.STOP
    assert gate.h1_ce_component(ci(-.1, -.05), ci(0.0, .01), ci(-.1, -.05)) == gate.STOP  # L95(B-uni)>=0
    assert gate.h1_ce_component(ci(-.1, 0.0), ci(-.1, -.04), ci(-.1, 0.0)) == gate.INCONCLUSIVE  # U95 sgns==0 not <0
    assert gate.h1_ce_component(ci(-.1, float("nan")), ci(-.1, -.04), ci(0, .01)) == gate.INCONCLUSIVE
    assert gate.h1_ce_component(None, ci(-.1, -.04), ci(0, .01)) == gate.INCONCLUSIVE
    good = (ci(-.1, -.05), ci(-.1, -.04), ci(.003, .006))
    assert gate.h1_decision(*good, ci(-.03, .02), True, True) == gate.GO  # boundary L95(rho)==-.03
    assert gate.h1_decision(*good, ci(-.0301, .02), True, True) == gate.INCONCLUSIVE
    assert gate.h1_decision(*good, ci(-.2, -.0301), True, True) == gate.STOP
    assert gate.h1_decision(*good, None, True, True) == gate.INCONCLUSIVE  # no licensed similarity set
    assert gate.h1_decision(*good, ci(-.03, .02), False, True) == gate.INCONCLUSIVE  # coverage gate
    assert gate.h1_decision(*good, ci(-.03, .02), True, False) == gate.INCONCLUSIVE  # power gate
    names = ["J0_matched_K", "shared_J", "J0_matched_params", "product_of_marginals"]
    mk = lambda lo, hi: {n: ci(lo, hi) for n in names}
    assert gate.h2_decision(mk(.01, .05)) == gate.GO  # boundary L95==.01
    assert gate.h2_decision(mk(.0099999, .05)) == gate.INCONCLUSIVE
    g = mk(.02, .05)
    g["shared_J"] = ci(-.01, .0099)
    assert gate.h2_decision(g) == gate.STOP
    g["shared_J"] = ci(-.01, float("nan"))
    assert gate.h2_decision(g) == gate.INCONCLUSIVE
    assert gate.h2_decision({k: v for k, v in mk(.02, .05).items() if k != "shared_J"}) == gate.INCONCLUSIVE
    assert gate.correlation_dependence_note(ci(.001, .005)) and not gate.correlation_dependence_note(ci(.001, .02))


def _tiny_arrays(V=40, n=2048, seed=0):
    rng = np.random.default_rng(seed)
    f = rng.random(V) + .1
    f /= f.sum()
    nu = rng.random(V) + .1
    nu /= nu.sum()
    a = rng.integers(0, V, n)
    return {"train_pairs": np.stack([a, (a + 1 + rng.integers(0, 3, n)) % V], 1).astype(np.int32), "f_pair": f, "nu": nu,
            "dev_pairs": np.stack([a[:300], (a[:300] + 1) % V], 1).astype(np.int32), "dev_doc": (np.arange(300) % 5).astype(np.int32)}


def test_checkpoint_resume_equals_uninterrupted_and_reload_scores():
    arr = _tiny_arrays()
    with tempfile.TemporaryDirectory() as d:
        quiet = lambda *_: None
        p_full, h_full, _ = T.train("B", arr, 17, 3, 0.01, ckpt=Path(d) / "a.npz", log=quiet)
        T.train("B", arr, 17, 3, 0.01, ckpt=Path(d) / "b.npz", stop_after_epoch=1, log=quiet)
        p_res, h_res, _ = T.train("B", arr, 17, 3, 0.01, ckpt=Path(d) / "b.npz", log=quiet)
        assert [x["epoch"] for x in h_res] == [1, 2, 3]  # no duplicated step
        for k in p_full:
            np.testing.assert_array_equal(np.asarray(p_full[k]), np.asarray(p_res[k]))
        p_re, _, ep, _ = T.load_ckpt(Path(d) / "a.npz", M.init_params("B", 40, 17), __import__("optax").adam(.01).init(M.init_params("B", 40, 17)))
        assert ep == 3
    # training-path (transfer) scores equal evaluation-path (enumeration) scores
    G = np.asarray(M.g_matrix("B", p_full))
    w, v = np.array([1, 5, 7]), np.array([2, 5, 30])
    np.testing.assert_allclose(np.asarray(M.pair_g("B", p_full, jnp.array(w), jnp.array(v))), G[w, v], **TOL)
    r = E.evaluate_arm("B", p_full, arr)
    assert np.all(np.isfinite(r["ce_doc_T"])) and r["T"] > 0


def test_zero_init_gradient_is_zero_but_small_init_is_not():
    import jax
    arr = _tiny_arrays()
    lf = T.make_loss("B", T.offset_from(arr))
    p0 = {k: jnp.zeros_like(v) for k, v in M.init_params("B", 40, 1).items()}
    p0["raw_lam"] = jnp.asarray(M.softplus_inv(0.7))
    w, v, neg = jnp.array([1, 2]), jnp.array([3, 4]), jnp.array([[5, 6, 7, 8, 9]] * 2)
    g0 = jax.grad(lf)(p0, w, v, neg)
    assert float(jnp.abs(g0["h"]).max()) < 1e-12 and float(jnp.abs(g0["J"]).max()) < 1e-12
    g1 = jax.grad(lf)(M.init_params("B", 40, 1), w, v, neg)
    assert float(jnp.abs(g1["h"]).max()) > 1e-8


def test_autodiff_gradient_vs_bruteforce_central_difference():
    import jax
    rng = np.random.default_rng(11)
    K, m = 3, 1
    H, J, lam = rnd(rng, m + 2, K, scale=.6)
    J = J.reshape(m + 2, K - 1)
    lam = lam * .5

    def f(Hf, Jf):
        return c.context_score(Hf[0], Jf[0], Hf[1:2], Jf[1:2], Hf[2], Jf[2], jnp.array(lam))

    gH, gJ = jax.grad(f, argnums=(0, 1))(jnp.array(H), jnp.array(J))
    bf = lambda Hn, Jn: c.brute_context_score(Hn[0], Jn[0], Hn[1:2], Jn[1:2], Hn[2], Jn[2], lam)
    eps = 1e-5
    for idx in np.ndindex(*H.shape):
        d = np.zeros_like(H)
        d[idx] = eps
        num = (bf(H + d, J) - bf(H - d, J)) / (2 * eps)
        np.testing.assert_allclose(float(gH[idx]), num, atol=1e-6, rtol=1e-6)
    for idx in np.ndindex(*J.shape):
        d = np.zeros_like(J)
        d[idx] = eps
        num = (bf(H, J + d) - bf(H, J - d)) / (2 * eps)
        np.testing.assert_allclose(float(gJ[idx]), num, atol=1e-6, rtol=1e-6)
