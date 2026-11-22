"""Independent checks of word_energy.star_posterior (SENSE_MECHANISM_GATE_PROTOCOL.md §3).

References enumerate the full joint over target and every leaf state; they never
use the per-cue message factorisation that the implementation relies on.
"""
from itertools import product
from pathlib import Path
import json
import unittest
import numpy as np

from word_energy.star_posterior import (StarPosterior, between_window_tv, displaceable, states,
                                        total_variation, unary_logits)

TOL = 1e-12


def random_model(rng, vocab, d, lam):
    logits = unary_logits(rng.normal(0, .8, (vocab, d)), rng.normal(0, .5, (vocab, d*(d-1)//2)))
    g = lam*rng.dirichlet(np.ones(d))
    return logits, g


def joint_reference(logits, g, target, cues):
    """Brute-force marginal of the center over the full (s, u_1..u_k) joint."""
    d = len(g); S = states(d); k = len(cues)
    q = np.exp(logits - logits.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
    K = np.exp((S*(g/k))@S.T)                                     # [s, u]
    joint = q[target].reshape((-1,) + (1,)*k)
    for pos, c in enumerate(cues):
        shape = [1]*(k+1); shape[pos+1] = -1
        joint = joint*q[c].reshape(shape)*K.reshape([K.shape[0]] + shape[1:])
    m = joint.sum(axis=tuple(range(1, k+1)))
    return m/m.sum()


class StarPosteriorTest(unittest.TestCase):
    def setUp(self):
        StarPosterior._cache.clear()

    def test_six_spin_two_and_three_cues_match_full_joint(self):
        rng = np.random.default_rng(1)
        logits, g = random_model(rng, 12, 6, 2.5)
        model = StarPosterior(logits, g, 'fixture-d6')
        for k in (2, 3):
            for _ in range(3 if k == 2 else 1):
                t, *cues = (int(x) for x in rng.integers(12, size=k+1))
                np.testing.assert_allclose(model.posterior(t, cues), joint_reference(logits, g, t, cues), atol=TOL, rtol=0)

    def test_four_cues_match_full_joint_on_three_spins(self):
        rng = np.random.default_rng(2)
        logits, g = random_model(rng, 9, 3, 4.0)
        model = StarPosterior(logits, g, 'fixture-d3')
        for _ in range(5):
            t, *cues = (int(x) for x in rng.integers(9, size=5))
            np.testing.assert_allclose(model.posterior(t, cues), joint_reference(logits, g, t, cues), atol=TOL, rtol=0)

    def test_zero_coupling_goes_through_kernel_and_gives_prior(self):
        rng = np.random.default_rng(3)
        logits, _ = random_model(rng, 10, 6, 1.0)
        model = StarPosterior(logits, np.zeros(6), 'fixture-zero')
        posts = np.stack([model.posterior(0, rng.integers(10, size=k)) for k in (2, 3, 4) for _ in range(4)])
        self.assertEqual(len(StarPosterior._cache), 3)          # kernel path was used for every k
        np.testing.assert_allclose(posts, np.broadcast_to(model.q[0], posts.shape), atol=TOL, rtol=0)
        self.assertLess(between_window_tv(posts, np.random.default_rng(0), 50), TOL)
        self.assertFalse(displaceable(logits, np.zeros(6)).any())

    def test_window_size_outside_allowed_set_is_rejected(self):
        model = StarPosterior(np.zeros((4, 64)), np.full(6, .1), 'fixture-k')
        for cues in ([1], [1, 2, 3, 1, 2]):
            with self.assertRaises(ValueError):
                model.posterior(0, cues)

    def test_cache_does_not_leak_between_checkpoints_with_same_id(self):
        rng = np.random.default_rng(4)
        a, g = random_model(rng, 6, 6, 2.0); b, _ = random_model(rng, 6, 6, 2.0)
        pa = StarPosterior(a, g, 'same-id').posterior(0, [1, 2])
        pb = StarPosterior(b, g, 'same-id').posterior(0, [1, 2])
        np.testing.assert_allclose(pb, joint_reference(b, g, 0, [1, 2]), atol=TOL, rtol=0)
        self.assertGreater(total_variation(pa, pb), 1e-3)

    def test_g1_bound_holds_on_random_contexts(self):
        rng = np.random.default_rng(5)
        S = states(6); diff = (S[:, None, :] != S[None, :, :]).astype(float)
        for lam in (.8, 6.0):
            logits, g = random_model(rng, 20, 6, lam)
            model = StarPosterior(logits, g, f'bound-{lam}')
            bound = 2*diff@np.abs(g)
            for _ in range(30):
                t = int(rng.integers(20)); cues = rng.integers(20, size=int(rng.integers(2, 5)))
                lp = model.log_posterior(t, cues)
                change = (lp[:, None]-lp[None, :]) - (logits[t][:, None]-logits[t][None, :])
                self.assertLessEqual(float((change-bound).max()), 1e-10)

    @unittest.skipUnless((Path(__file__).resolve().parents[1]/'mlruns/35/d410f28ca0984d16ac71c4914600974d/artifacts/results/checkpoint.npz').exists(),
                         'historical checkpoint not available locally')
    def test_matches_historical_evaluator_on_learned_checkpoint(self):
        from scipy.special import expit, softmax
        import scripts.evaluate_learnable_w_semcor as hist
        root = Path(__file__).resolve().parents[1]/'mlruns/35/d410f28ca0984d16ac71c4914600974d/artifacts'
        with np.load(root/'results/checkpoint.npz', allow_pickle=False) as z:
            p = {k: z[k] for k in z.files}
        r = softmax(p['interaction']); lam = float(1.5*expit(p['strength']))
        model = StarPosterior(unary_logits(p['biases'], p['internal']), lam*r, 'd410f28c')
        q = hist.q_unary(p); rng = np.random.default_rng(6)
        for k in (2, 3, 4):
            ex = [{'cues': rng.integers(len(q), size=k).tolist()} for _ in range(20)]
            t = int(rng.integers(len(q)))
            old = hist.posterior(q, r, lam, t, ex, {}); old /= old.sum(1, keepdims=True)
            new = model.batch([t]*20, [e['cues'] for e in ex])
            np.testing.assert_allclose(new, old, atol=1e-12, rtol=0)


if __name__ == '__main__':
    unittest.main()
