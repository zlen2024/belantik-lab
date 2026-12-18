"""A/B-2 controls: signed lambda transfer correctness and frozen-arm invariance."""
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from word_energy.w2e import core as c, model as M, experiment as X, data as wd

ROOT = Path(__file__).resolve().parents[1]
TOL = dict(atol=1e-10, rtol=1e-10)


def test_signed_lambda_transfer_matches_bruteforce_pair_context_and_enumeration():
    rng = np.random.default_rng(21)
    for K, m in ((2, 0), (3, 1), (2, 2), (4, 0)):
        L = m + 2
        H, J = rng.normal(size=(L, K)), rng.normal(size=(L, K - 1))
        lam = np.abs(rng.normal(size=K)) + 0.1
        lam[::2] *= -1  # mixed signs forced
        assert (lam < 0).any() and (lam > 0).any()
        a = float(c.log_z_star(jnp.array(H), jnp.array(J), jnp.array(lam)))
        np.testing.assert_allclose(a, c.brute_log_z_star(H, J, lam), **TOL)
        s = float(c.context_score(jnp.array(H[0]), jnp.array(J[0]), jnp.array(H[1:-1]).reshape(m, K), jnp.array(J[1:-1]).reshape(m, K - 1), jnp.array(H[-1]), jnp.array(J[-1]), jnp.array(lam)))
        np.testing.assert_allclose(s, c.brute_context_score(H[0], J[0], H[1:-1], J[1:-1], H[-1], J[-1], lam), **TOL)
    V, K = 5, 4
    h, J, lam = jnp.array(rng.normal(size=(V, K))), jnp.array(rng.normal(size=(V, K - 1))), jnp.array(rng.normal(size=K))
    lq, _ = c.log_q_table(h, J)
    G = np.asarray(c.score_matrix(lq, c.message_table(lq, lam)))
    np.testing.assert_allclose(G, G.T, **TOL)  # symmetric
    for a, b in ((0, 1), (2, 4)):
        np.testing.assert_allclose(G[a, b], float(c.pair_score(h[a], J[a], h[b], J[b], lam)), **TOL)


def test_signed_kernel_is_not_psd_heterophily_possible():
    # K=1, lam<0: words with means +a and -a: S(a,a)+S(b,b) < 2 S(a,b) can hold.
    h = jnp.array([[1.5], [-1.5]])
    J = jnp.zeros((2, 0))
    lam = jnp.array([-1.0])
    lq, _ = c.log_q_table(h, J)
    G = np.asarray(c.score_matrix(lq, c.message_table(lq, lam)))
    assert G[0, 0] + G[1, 1] < 2 * G[0, 1] - 1e-6 or G[0, 0] + G[1, 1] < G[0, 1] * 2
    lam_p = jnp.array([1.0])
    Gp = np.asarray(c.score_matrix(lq, c.message_table(lq, lam_p)))
    assert Gp[0, 0] + Gp[1, 1] >= 2 * Gp[0, 1] - 1e-12  # PSD case respects Cauchy-Schwarz


def test_ab2_arms_train_path_equals_eval_path_and_gradient():
    import jax
    rng = np.random.default_rng(22)
    for arm in M.AB2_ARMS:
        p = M.init_params(arm, 12, 3)
        p = {k: v + 0.3 * jnp.array(rng.normal(size=np.shape(v))) if k in ("h", "J", "U") else v for k, v in p.items()}
        G = np.asarray(M.g_matrix(arm, p))
        w, v = jnp.array([0, 3, 7, 7]), jnp.array([1, 3, 2, 7])
        np.testing.assert_allclose(np.asarray(M.pair_g(arm, p, w, v)), G[np.asarray(w), np.asarray(v)], **TOL)
        np.testing.assert_allclose(G, G.T, **TOL)
        g = jax.grad(lambda q: M.pair_g(arm, q, w, v).sum())(p)
        assert all(np.all(np.isfinite(np.asarray(x))) for x in g.values())
    p = M.init_params("B_signed", 3, 1)
    assert float(M.lam_vec(p, 6, M.ARMS["B_signed"])[0]) > 0 > float(M.lam_vec(p, 6, M.ARMS["B_signed"])[5])


def test_frozen_arms_unchanged_bitwise():
    out = ROOT / "experiments/w2e/dev"
    sel = json.loads((out / "lr_selection.json").read_text())
    arrays, manifest, vocab = wd.load(ROOT / "experiments/w2e/data")
    for arm in ("B", "sgns_u6", "sgns_t11"):
        d = X.run_dir(out, arm, 17, sel[arm]["lr"])
        done = json.loads((d / "done.json").read_text())
        p, _ = X.load_params(d / "params.npz")
        from word_energy.w2e import evaluate as E
        r = E.evaluate_arm(arm, p, arrays, T=done["T"])
        assert float(r["ce_doc_T"].mean()) == done["ce_T"], arm
    assert json.loads((out / "B_s17_lr0.03/done.json").read_text())["ce_T"] == 5.8634856200561805
