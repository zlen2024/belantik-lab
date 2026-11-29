"""Pindaan 21 fixtures: scheduled mask (warm == pi0 before the switch, pi moves after), free arm == optimise_portable,
clipping rate, new generators differ from P17 but keep the structure, decision table."""
import sys, time, unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_ising_b_warm as W, run_ising_b_purity as P
from word_energy import shared_topics_training as T, ising_selector_b as IBm


class Schedule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        D = W.P.generate17(W.GENS[0], 'mixed'); cls.c, cls.u = D['train_center'], D['train_cues']; cls.f = IBm.make_functions()

    def run_(self, frozen_until, updates):
        p0 = IBm.init_params(17, P.N_C, P.N_Q, 'IB2')
        return W.optimise_sched(self.f, p0, self.c, self.u, 17, time.monotonic(), frozen_until, updates=updates)

    def test_warm_equals_pi0_before_switch_then_moves(self):
        pw, hw = self.run_(10, 25); pz, hz = self.run_(25, 25)
        np.testing.assert_array_equal(np.array(hw[:10]), np.array(hz[:10]))
        self.assertEqual(float(np.abs(np.asarray(pz['pi'])).max()), 0.0); self.assertGreater(float(np.abs(np.asarray(pw['pi'])).max()), 0.0)

    def test_free_arm_equals_portable(self):
        p0 = IBm.init_params(17, P.N_C, P.N_Q, 'IB2'); p1, h1 = T.optimise_portable(self.f, p0, self.c, self.u, 17, time.monotonic(), updates=20)
        p2, h2 = self.run_(0, 20); np.testing.assert_array_equal(np.array(h1), np.array(h2))
        for k in p1:
            np.testing.assert_array_equal(np.asarray(p1[k]), np.asarray(p2[k]))

    def test_clip_rates(self):
        hist = [(0., 6.)]*1000 + [(0., 1.)]*2000 + [(0., 10.)]*1500 + [(0., 2.)]*1500
        self.assertEqual(W.clip_rates(hist), {'clip_frac_1_3000': 1/3, 'clip_frac_3001_6000': .5})


class Generators(unittest.TestCase):
    def test_new_seeds_differ_same_structure(self):
        self.assertFalse(set(W.GENS) & set(P.GENS))
        a, b = P.generate17(W.GENS[0], 'mixed'), P.generate17(P.GENS[0], 'mixed')
        self.assertEqual(a['train_center'].shape, b['train_center'].shape); np.testing.assert_array_equal(np.bincount(a['train_center']), np.bincount(b['train_center']))
        self.assertFalse(np.array_equal(a['train_cues'], b['train_cues']))


class Decision(unittest.TestCase):
    def cells(self, warm_m, warm_p=.99, pi0_m=.85, loo_m=.575, cost=0., oracle=.99):
        return {(g, c): {'oracle': oracle, 'loo': {'pure': .99, 'mixed': loo_m}[c], 'loo_pi0': {'pure': .99, 'mixed': pi0_m}[c],
                         'loo_warm': {'pure': warm_p, 'mixed': warm_m}[c], 'loo_90': .85, 'loo_warm_90': .85 + cost} for g in W.GENS for c in W.CONDS}

    def test_table(self):
        R = W.decide_rule
        self.assertEqual(R(self.cells(.85, oracle=.89))[0], 'generator_invalid')
        self.assertEqual(R(self.cells(.85, pi0_m=.6))[0], 'p20_not_replicated')
        self.assertEqual(R(self.cells(.85, loo_m=.9))[0], 'p20_not_replicated')
        self.assertEqual(R(self.cells(.85, warm_p=.6))[0], 'warm_breaks_pure')
        self.assertEqual(R(self.cells(.85))[0], 'nonoracle_prior_works')
        self.assertEqual(R(self.cells(.85, cost=-.10))[0], 'nonoracle_works_with_cost')
        self.assertEqual(R(self.cells(.64))[0], 'nonoracle_partial')
        self.assertEqual(R(self.cells(.58))[0], 'nonoracle_no_effect')
        self.assertEqual(R(self.cells(.53))[0], 'nonoracle_ambiguous')
        self.assertAlmostEqual(R(self.cells(.7125))[1]['fraction_of_oracle_benefit'], .5)


if __name__ == '__main__':
    unittest.main()
