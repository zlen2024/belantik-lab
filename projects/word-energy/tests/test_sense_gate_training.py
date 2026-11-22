"""Pre-training checks of the Stage 1 trainer (no MLflow, no full training)."""
import unittest
import numpy as np

from scripts.train_sense_gate import preflight, training_arrays
from word_energy.ising.exact_training import _imports
from word_energy.planted_polysemy import make_corpus
from word_energy.sense_gate_training import (ARMS, UPDATES, BATCH, batches, center_prior, init_params, make_functions,
                                             negatives)


class SenseGateTrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jax, cls.jnp, _ = _imports(); cls.corpus = make_corpus()

    def setup_arm(self, arm, seed=17):
        data, objective, lam_max = ARMS[arm]; normalise = data == 'windows'; C = self.corpus['n_centers']
        center, cues, k = training_arrays(self.corpus, data)
        prior = center_prior(center, C); order = batches(len(center), seed); neg = negatives(center[order], C, seed)
        other = 6.0 if lam_max == 1.5 else 1.5
        fns = make_functions(lam_max, C, prior, normalise); fns['alt'] = make_functions(other, C, prior, normalise)
        fns['window_posterior'] = make_functions(lam_max, C, prior, True)['center_posterior']
        V = self.corpus['config']['vocab_size']
        p, alt = init_params(seed, V, lam_max), init_params(seed, V, other)
        first = tuple(self.jnp.asarray(x) for x in (center[order[0]], cues[order[0]], k[order[0]], neg[0]))
        return fns, fns[objective], p, alt, first, order, neg, center

    def test_preflight_passes_for_every_arm(self):
        for arm in ARMS:
            fns, loss, p, alt, first, *_ = self.setup_arm(arm)
            out = preflight(self.jax, self.jnp, fns, p, alt, loss, first, self.corpus, ARMS[arm][0] == 'windows')
            self.assertTrue(np.isfinite(out['initial_loss'])); self.assertLess(out['posterior_parity_max_abs'], 1e-10)

    def test_initial_lambda_is_point_eight_for_both_caps(self):
        for arm in ('A', 'C'):
            fns, _, p, *_ = self.setup_arm(arm)
            self.assertAlmostEqual(float(self.jnp.sum(fns['coupling'](p))), .8, places=12)

    def test_o1_is_a_normalised_distribution_and_negatives_differ_from_target(self):
        fns, _, p, _, first, order, neg, center = self.setup_arm('B')
        sc = np.asarray(fns['center_scores'](p, first[1], first[2]))
        logp = sc - np.log(np.exp(sc - sc.max(1, keepdims=True)).sum(1, keepdims=True)) - sc.max(1, keepdims=True)
        np.testing.assert_allclose(np.exp(logp).sum(1), 1, atol=1e-12)
        self.assertEqual(order.shape, (UPDATES, BATCH))
        self.assertFalse(np.any(neg == center[order][..., None]))

    def test_same_seed_shares_order_between_window_arms(self):
        a = self.setup_arm('A'); d = self.setup_arm('D')
        np.testing.assert_array_equal(a[5], d[5]); np.testing.assert_array_equal(a[6], d[6])


if __name__ == '__main__':
    unittest.main()
