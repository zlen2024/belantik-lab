"""G4-0 (Pindaan 50): repaired z* rule, Markov chain generator, decision table (fail-closed)."""
import math, sys, unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_g4_0 as G


def margins(ok=True):
    return {f'{s}_{t}': {'delta': 1., 'eps': 1e-4} for s in G.SEEDS for t in G.CHECKS}


class Rule(unittest.TestCase):
    def test_degenerate_k0_and_kn_use_exact_binomial(self):
        z = np.zeros((32, 100)); a = G.zstar_test(z, 2e-4)                  # all zero, oracle .0002: lambda ~ .64 -> exact binomial
        self.assertEqual(a['mode'], 'binomial'); self.assertTrue(a['degenerate']); self.assertTrue(a['mix_ok']); self.assertGreater(a['p'], .4)
        b = G.zstar_test(np.ones((32, 100)), 1 - 2e-4); self.assertEqual(b['mode'], 'binomial'); self.assertGreater(b['p'], .4)
        c = G.zstar_test(np.zeros((32, 100)), .5); self.assertLess(c['p'], G.ALPHA_STAR)                    # clearly wrong oracle is rejected
        self.assertEqual(G.zstar_test(np.zeros((32, 100)), 0.)['p'], 1.); self.assertEqual(G.zstar_test(np.ones((32, 100)), 0.)['p'], 0.)

    def test_normal_branch_and_calibration_direction(self):
        rng = np.random.default_rng(1); x = (rng.random((32, 100)) < .3).astype(float); a = G.zstar_test(x, .3)
        self.assertEqual(a['mode'], 'normal'); self.assertGreater(a['p'], 1e-3)
        self.assertLess(G.zstar_test(x, .6)['p'], 1e-6)

    def test_boundary_lambda_20(self):
        n_eff = 3200.; r = 20./n_eff
        x = np.zeros((32, 100)); x[0, :2] = 1
        a = G.zstar_test(x, r*1.001); self.assertIn(a['mode'], ('normal', 'binomial'))

    def test_nonfinite_inputs_rejected(self):
        with self.assertRaises(ValueError):
            G.zstar_test(np.full((32, 100), np.nan), .5)
        with self.assertRaises(ValueError):
            G.zstar_test(np.zeros((32, 100)), float('nan'))
        with self.assertRaises(ValueError):
            G.zstar_test(np.zeros((32, 100)), 1.5)


class Generator(unittest.TestCase):
    def test_markov_marginal_and_autocorrelation(self):
        rng = np.random.default_rng(3); r = np.full(4000, .3); rho = np.full(4000, .6); x = G.markov_chains(rng, r, rho)
        self.assertAlmostEqual(float(x.mean()), .3, delta=.01)
        a = x[:, :, :-1].astype(float); b = x[:, :, 1:].astype(float); c = float(((a - .3)*(b - .3)).mean()/(.3*.7)); self.assertAlmostEqual(c, .6, delta=.02)


class Decision(unittest.TestCase):
    def test_table(self):
        self.assertEqual(G.decide_g4_0(True, G.N_NULL, 10, margins()), 'g4_0_pass')
        self.assertEqual(G.decide_g4_0(True, G.N_NULL, 20, margins()), 'g4_0_pass')
        self.assertEqual(G.decide_g4_0(True, G.N_NULL, 21, margins()), 'g4_0_rule_fail')
        self.assertEqual(G.decide_g4_0(False, G.N_NULL, 0, margins()), 'g4_0_invalid')
        self.assertEqual(G.decide_g4_0(True, G.N_NULL - 1, 0, margins()), 'g4_0_invalid')
        self.assertEqual(G.decide_g4_0(True, G.N_NULL, None, margins()), 'g4_0_invalid')
        m = margins(); m.pop('17_100'); self.assertEqual(G.decide_g4_0(True, G.N_NULL, 0, m), 'g4_0_invalid')
        m = margins(); m['29_200']['eps'] = float('nan'); self.assertEqual(G.decide_g4_0(True, G.N_NULL, 0, m), 'g4_0_invalid')
        m = margins(); m['43_300']['delta'] = 0.; self.assertEqual(G.decide_g4_0(True, G.N_NULL, 0, m), 'g4_0_invalid')

    def test_union_bound_arithmetic(self):
        self.assertAlmostEqual(72000*G.ALPHA_STAR, .0072); self.assertAlmostEqual(72000*2*G.ALPHA_STAR, .0144)


if __name__ == '__main__':
    unittest.main()
