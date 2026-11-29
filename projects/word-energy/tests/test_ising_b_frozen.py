"""Pindaan 18 fixtures: masked optimiser equals the frozen recipe with an empty mask; frozen rows stay 0; init; decision table."""
import sys, time, unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_ising_b_frozen as F, run_ising_b_purity as P
from word_energy import shared_topics_training as T, ising_selector_b as IBm


class Optimiser(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        D = P.generate17(P.GENS[0], 'mixed'); cls.c, cls.u = D['train_center'], D['train_cues']; cls.f = IBm.make_functions()

    def test_empty_mask_equals_portable(self):
        p0 = IBm.init_params(17, P.N_C, P.N_Q, 'IB2')
        p1, h1 = T.optimise_portable(self.f, p0, self.c, self.u, 17, time.monotonic(), updates=30)
        p2, h2 = F.optimise_masked(self.f, p0, self.c, self.u, 17, time.monotonic(), F.grad_mask(p0, None), updates=30)
        np.testing.assert_array_equal(np.array(h1), np.array(h2))
        for k in p1:
            np.testing.assert_array_equal(np.asarray(p1[k]), np.asarray(p2[k]))

    def test_frozen_rows_stay_zero_and_others_move(self):
        p0 = F.init_fx(17); p, _ = F.optimise_masked(self.f, p0, self.c, self.u, 17, time.monotonic(), F.grad_mask(p0), updates=30)
        self.assertEqual(float(np.abs(np.asarray(p['kappa'])[30:]).max()), 0.0); self.assertEqual(float(np.abs(np.asarray(p['pi'])[30:]).max()), 0.0)
        self.assertGreater(float(np.abs(np.asarray(p['kappa'])[:30] - np.asarray(p0['kappa'])[:30]).max()), 0)
        self.assertGreater(float(np.abs(np.asarray(p['a'])[30:] - np.asarray(p0['a'])[30:]).max()), 0)

    def test_init_rows_0_29_match_p17(self):
        a, b = IBm.init_params(29, P.N_C, P.N_Q, 'IB2'), F.init_fx(29)
        for k in a:
            if k in ('kappa', 'pi'):
                np.testing.assert_array_equal(np.asarray(a[k])[:30], np.asarray(b[k])[:30]); self.assertEqual(float(np.abs(np.asarray(b[k])[30:]).max()), 0.0)
            else:
                np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]))


class Decision(unittest.TestCase):
    def cells(self, pure, mixed, oracle=.99):
        return {(g, c): {'oracle': oracle, 'ib': {'pure': pure, 'mixed': mixed, 'p75': mixed}[c][i]} for i, g in enumerate(P.GENS) for c in P.CONDS}

    def test_table(self):
        hi, lo = [.95]*5, [.62]*5
        self.assertEqual(F.decide_rule(self.cells(hi, lo))[0], 'gap_persists_frozen')
        self.assertEqual(F.decide_rule(self.cells(hi, lo, oracle=.89))[0], 'generator_invalid')
        self.assertEqual(F.decide_rule(self.cells([.95]*3 + [.6]*2, lo))[0], 'frozen_breaks_pure')
        self.assertEqual(F.decide_rule(self.cells(hi, [.93]*5))[0], 'gap_vanishes_frozen')
        self.assertEqual(F.decide_rule(self.cells(hi, [.88]*5))[0], 'gap_reduced_frozen')
        self.assertEqual(F.decide_rule(self.cells(hi, [.70]*3 + [.95]*2))[0], 'frozen_ambiguous')


if __name__ == '__main__':
    unittest.main()
