"""Pindaan 15 fixtures: exp-matmul emissions, marginal targets, arm inits, decision table."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_ising_b_r4 as R
from scripts.run_ising_b_distill import ib_emission_logp, teacher_targets
from word_energy import ising_selector_b as IBm, sense_mixture_b as Bm
from word_energy.ising.exact_training import _imports


class R4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jax, cls.jnp, _ = _imports(); rng = np.random.default_rng(2); cls.n_c, cls.n_q = 4, 30
        cls.b2 = {k: np.asarray(v) + .5*rng.normal(size=np.shape(v)) for k, v in Bm.init_params(17, cls.n_c, cls.n_q, 2, 21).items()}
        cls.fitp = {'biases': .3*rng.normal(size=(cls.n_q, 6)), 'internal': .3*rng.normal(size=(cls.n_q, 15)), 'b': .2*rng.normal(size=cls.n_q),
                    't': 2*rng.normal(size=(cls.n_c, 2, 6))}

    def test_emission_mm_equals_direct(self):
        P = {k: self.jnp.asarray(v) for k, v in self.fitp.items()}
        np.testing.assert_allclose(np.asarray(R.emission_logp_mm(P)), np.asarray(ib_emission_logp(P)), atol=1e-10)

    def test_marginal_targets(self):
        lt, w = teacher_targets(self.b2); lm, wm = R.marginal_targets(self.b2)
        np.testing.assert_allclose(np.exp(lm[:, 0]), (w[:, :, None]*np.exp(lt)).sum(1), atol=1e-12)
        np.testing.assert_allclose(np.exp(lm).sum(-1), 1, atol=1e-12); np.testing.assert_array_equal(wm, 1.0)

    def test_arm_targets_and_init(self):
        self.assertEqual(R.arm_targets('M0', self.b2, 17)[0].shape[1], 1); self.assertEqual(R.arm_targets('R0', self.b2, 17)[0].shape[1], 2)
        self.assertFalse(np.allclose(R.arm_targets('R0', self.b2, 17)[0], R.arm_targets('IB2d0', self.b2, 17)[0]))
        with self.assertRaises(ValueError):
            R.arm_targets('IB2d', self.b2, 17)
        p = R.init_from_fit(self.fitp, 29, self.n_c, self.n_q)
        np.testing.assert_allclose(np.asarray(p['a']), self.fitp['t'].mean(1), atol=0)
        np.testing.assert_array_equal(np.asarray(p['kappa']), np.asarray(IBm.init_params(29, self.n_c, self.n_q, 'IB2')['kappa']))
        np.testing.assert_array_equal(np.asarray(p['pi']), 0.0)
        one = dict(self.fitp, t=self.fitp['t'][:, :1]); np.testing.assert_array_equal(np.asarray(R.init_from_fit(one, 29, self.n_c, self.n_q)['a']), self.fitp['t'][:, 0])

    def test_fit_descends(self):
        lt, w = teacher_targets(self.b2)
        _, o1 = R.fit(lt, w, 17, steps=1); _, o2 = R.fit(lt, w, 17, steps=200); self.assertLess(o2, o1)

    def test_decide(self):
        P = lambda pooled, seeds: {'pass': pooled and seeds >= 2, 'any': pooled or seeds >= 2}
        self.assertEqual(R.decide(P(False, 3), P(True, 3), 0, P(False, 0)), 'teacher_not_valid')
        self.assertEqual(R.decide(P(True, 3), P(True, 3), -.02, P(False, 1)), 'ib_transfers_teacher_senses')
        self.assertEqual(R.decide(P(True, 3), P(True, 2), -.02, P(True, 2)), 'transfer_not_specific')
        self.assertEqual(R.decide(P(True, 3), P(True, 3), -.05, P(False, 0)), 'ib_partial_transfer')
        self.assertEqual(R.decide(P(True, 3), P(True, 1), 0, P(False, 0)), 'ambiguous')
        self.assertEqual(R.decide(P(True, 3), P(False, 1), 0, P(False, 0)), 'ib_transfer_fails')
        self.assertEqual(R.decide(P(True, 3), P(True, 3), -.03, P(False, 0)), 'ib_partial_transfer')          # strict > -.03


if __name__ == '__main__':
    unittest.main()
