"""Pindaan 12 fixtures: teacher targets, z <-> h mapping, control arm, fit descent, verdict table."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_ising_b_distill as D
from word_energy import ising_selector_b as IBm, sense_mixture_b as Bm
from word_energy.ising.exact_training import _imports


class Distill(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jax, cls.jnp, _ = _imports(); cls.n_c, cls.n_q = 4, 30; rng = np.random.default_rng(5)
        b2 = Bm.init_params(17, cls.n_c, cls.n_q, 2, 21); cls.b2 = {k: np.asarray(v) + .5*rng.normal(size=np.shape(v)) for k, v in b2.items()}
        cls.fit = {'biases': .3*rng.normal(size=(cls.n_q, 6)), 'internal': .3*rng.normal(size=(cls.n_q, 15)), 'b': .2*rng.normal(size=cls.n_q),
                   't': rng.normal(size=(cls.n_c, 2, 6))}

    def test_teacher_targets_match_b2(self):
        lt, w = D.teacher_targets(self.b2); np.testing.assert_allclose(np.exp(lt).sum(-1), 1, atol=1e-12); np.testing.assert_allclose(w.sum(-1), 1, atol=1e-12)
        f = Bm.make_functions(); P = {k: self.jnp.asarray(v) for k, v in self.b2.items()}; c = self.jnp.arange(self.n_c)
        cues = self.jnp.asarray(np.tile(np.arange(self.n_q), (self.n_c, 1))[:, :4])
        l, _ = f['cue_logp'](P, c, cues); np.testing.assert_allclose(np.asarray(l), lt[:, :, :4], atol=1e-12)
        np.testing.assert_allclose(np.asarray(f['posterior'](P, c, self.jnp.full((self.n_c, 4), -1))), w, atol=1e-12)   # no cues -> prior

    def test_mapping_reproduces_fit_emissions(self):
        p = D.distilled_params(self.fit, self.b2, 17, self.n_c, self.n_q, 'IB2d'); f = IBm.make_functions(); c = self.jnp.arange(self.n_c)
        sc = np.asarray(f['scores'](p, c)); lp = sc - np.log(np.exp(sc - sc.max(-1, keepdims=True)).sum(-1, keepdims=True)) - sc.max(-1, keepdims=True)
        ref = np.asarray(D.ib_emission_logp({k: self.jnp.asarray(v) for k, v in self.fit.items()}))
        np.testing.assert_allclose(lp, ref, atol=1e-10)                                   # h = +1 <-> z = 0, h = -1 <-> z = 1
        prior = np.exp(np.asarray(f['log_prior'](p, c))); _, w = D.teacher_targets(self.b2); np.testing.assert_allclose(prior, w, atol=1e-12)

    def test_control_arm(self):
        p = D.distilled_params(self.fit, self.b2, 29, self.n_c, self.n_q, 'IB2d0'); q = D.distilled_params(self.fit, self.b2, 29, self.n_c, self.n_q, 'IB2d')
        np.testing.assert_array_equal(np.asarray(p['kappa']), np.asarray(IBm.init_params(29, self.n_c, self.n_q, 'IB2')['kappa']))
        np.testing.assert_array_equal(np.asarray(p['pi']), 0.0)
        for k in ('biases', 'internal', 'b', 'a'):
            np.testing.assert_array_equal(np.asarray(p[k]), np.asarray(q[k]))
        with self.assertRaises(ValueError):
            D.distilled_params(self.fit, self.b2, 29, self.n_c, self.n_q, 'IB2')

    def test_fit_descends_and_is_deterministic(self):
        lt, w = D.teacher_targets(self.b2)
        p1, objs1, pick1 = D.fit_distill(lt, w, 17, steps=300, restarts=2); p2, objs2, _ = D.fit_distill(lt, w, 17, steps=300, restarts=2)
        self.assertEqual(objs1, objs2); self.assertEqual(pick1, int(np.argmin(objs1)))
        _, objs0, _ = D.fit_distill(lt, w, 17, steps=1, restarts=2); self.assertLess(max(objs1), min(objs0))

    def test_verdict_table(self):
        g = lambda a, b: {'IB2d': {'R3_pass': a}, 'IB2d0': {'R3_pass': b}}
        self.assertEqual(D.verdict(g(True, True)), 'ib_codes_recover_senses'); self.assertEqual(D.verdict(g(False, True)), 'ib_codes_recover_senses')
        self.assertEqual(D.verdict(g(True, False)), 'ib_needs_teacher_selector'); self.assertEqual(D.verdict(g(False, False)), 'ib_distill_fails')


if __name__ == '__main__':
    unittest.main()
