"""Pindaan 20 fixtures: pi stays exactly 0 and other parameters move (both arms); init equals P17; decision table and secondary reading."""
import sys, time, unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_ising_b_pi0 as Z, run_ising_b_purity as P, run_ising_b_frozen as F
from word_energy import ising_selector_b as IBm


class Training(unittest.TestCase):
    def test_pi_frozen_others_move(self):
        D = P.generate17(P.GENS[0], 'mixed')
        for arm in Z.ARMS:
            p0 = IBm.init_params(17, P.N_C, P.N_Q, 'IB2')
            p, h = F.optimise_masked(Z.functions(arm), p0, D['train_center'], D['train_cues'], 17, time.monotonic(), Z.pi_mask(p0), updates=30)
            self.assertEqual(float(np.abs(np.asarray(p['pi'])).max()), 0.0)
            for k in ('kappa', 'a', 'biases'):
                self.assertGreater(float(np.abs(np.asarray(p[k]) - np.asarray(p0[k])).max()), 0)
            self.assertTrue(np.isfinite(np.array(h)).all())

    def test_init_is_p17(self):
        a = IBm.init_params(29, P.N_C, P.N_Q, 'IB2'); self.assertEqual(float(np.abs(np.asarray(a['pi'])).max()), 0.0)
        m = Z.pi_mask(a); self.assertEqual(float(np.asarray(m['pi']).max()), 0.0); self.assertEqual(float(np.asarray(m['kappa']).min()), 1.0)


class Decision(unittest.TestCase):
    def cells(self, loo0_p, loo0_m, loo_m=.575, hard0_p=None, hard0_m=None, oracle=.99):
        hp = loo0_p if hard0_p is None else hard0_p; hm = loo0_m if hard0_m is None else hard0_m
        return {(g, c): {'oracle': oracle, 'loo': {'pure': .99, 'mixed': loo_m}[c], 'loo0': {'pure': loo0_p, 'mixed': loo0_m}[c],
                         'hard0': {'pure': hp, 'mixed': hm}[c]} for g in P.GENS for c in Z.CONDS}

    def test_table(self):
        R = Z.decide_rule
        self.assertEqual(R(self.cells(.99, .95, oracle=.89))[0], 'generator_invalid')
        self.assertEqual(R(self.cells(.60, .95))[0], 'pi0_breaks_pure')
        self.assertEqual(R(self.cells(.99, .95))[0], 'prior_runaway_supported')
        self.assertEqual(R(self.cells(.99, .65))[0], 'prior_partial')
        self.assertEqual(R(self.cells(.99, .58))[0], 'prior_not_cause')
        self.assertEqual(R(self.cells(.99, .54))[0], 'prior_ambiguous')

    def test_secondary(self):
        R = Z.decide_rule
        self.assertEqual(R(self.cells(.99, .80, hard0_m=.90))[1]['secondary_reading'], 'kredit hard membantu di bawah prior terkawal')
        self.assertEqual(R(self.cells(.99, .80, hard0_m=.70))[1]['secondary_reading'], 'kredit hard merugikan di bawah prior terkawal')
        self.assertEqual(R(self.cells(.99, .80, hard0_m=.81))[1]['secondary_reading'], 'tiada kesan kredit hard yang jelas')
        self.assertEqual(R(self.cells(.99, .80, hard0_p=.90, hard0_m=.90))[1]['secondary_reading'], 'tiada kesan kredit hard yang jelas')


if __name__ == '__main__':
    unittest.main()
