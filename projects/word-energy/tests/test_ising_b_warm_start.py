"""Pindaan 11 fixtures: warm start copies IB1 exactly, kappa draws as frozen, restart selection reads TRAIN losses only."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_ising_b as R
from word_energy import ising_selector_b as IBm
from word_energy.ising.exact_training import _imports


class WarmStart(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jax, cls.jnp, _ = _imports(); cls.f = IBm.make_functions(); cls.n_c, cls.n_q = 5, 40
        rng = np.random.default_rng(3); cls.ib1 = {k: np.asarray(v) + .3*rng.normal(size=np.shape(v))
                                                   for k, v in IBm.init_params(17, cls.n_c, cls.n_q, 'IB1').items()}
        cls.center = cls.jnp.asarray(rng.integers(cls.n_c, size=30))
        cu = rng.integers(cls.n_q, size=(30, 4)); cu[:10, 3] = -1; cls.cues = cls.jnp.asarray(cu)

    def test_copies_ib1_exactly(self):
        for arm in R.ARMS11:
            p = R.warm_params(self.ib1, 17, self.n_c, self.n_q, arm)
            for k in self.ib1:
                np.testing.assert_array_equal(np.asarray(p[k]), self.ib1[k])
            np.testing.assert_array_equal(np.asarray(p['pi']), 0.0)

    def test_kappa_draws(self):
        ws = R.warm_params(self.ib1, 29, self.n_c, self.n_q, 'IB2ws')
        np.testing.assert_array_equal(np.asarray(ws['kappa']), np.asarray(IBm.init_params(29, self.n_c, self.n_q, 'IB2')['kappa']))
        ks = [np.asarray(R.warm_params(self.ib1, 29, self.n_c, self.n_q, 'IB2wsk', r)['kappa']) for r in range(R.WSK_RESTARTS)]
        exp0 = .5*np.random.default_rng(np.random.SeedSequence([29, 11, 0])).normal(size=(self.n_c, 6))
        np.testing.assert_array_equal(ks[0], exp0)
        self.assertTrue(all(not np.array_equal(ks[i], ks[j]) for i in range(4) for j in range(i)))

    def test_zero_kappa_equals_ib1(self):
        p = R.warm_params(self.ib1, 17, self.n_c, self.n_q, 'IB2ws'); p = dict(p, kappa=self.jnp.zeros_like(p['kappa']))
        q = {k: self.jnp.asarray(v) for k, v in self.ib1.items()}
        self.assertAlmostEqual(float(self.f['loss'](p, self.center, self.cues)), float(self.f['loss'](q, self.center, self.cues)), places=12)

    def test_rejects_non_ib1(self):
        with self.assertRaises(ValueError):
            R.warm_params(dict(self.ib1, kappa=np.zeros((5, 6))), 17, self.n_c, self.n_q, 'IB2ws')

    def test_select_restart(self):
        self.assertEqual(R.select_restart([4.3, 4.1, 4.2, 4.1]), 1)
        self.assertEqual(R.select_restart([4.0]), 0)
        with self.assertRaises(ValueError):
            R.select_restart([4.0, np.nan])


if __name__ == '__main__':
    unittest.main()
