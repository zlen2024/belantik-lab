"""R5f fixtures: probability-scale interval mapped to log-odds (finite, infinite endpoints, monotone), threshold value,
verdict on the new interval (incl. empty and NaN), new seed tag."""
import math, sys, unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5f as F, run_r5e as E


class Interval(unittest.TestCase):
    def test_mapping(self):
        r = .025; rh = r + .0005*np.random.default_rng(0).normal(size=20); lo, hi, mu, se = F.prob_interval(rh, r)
        self.assertTrue(lo < 0 < hi and hi - lo < .2)
        lo2, hi2, _, _ = F.prob_interval(np.full(20, 0.) + 1e-4*np.random.default_rng(1).normal(size=20), r); self.assertEqual(lo2, -math.inf)

    def test_threshold(self):
        self.assertAlmostEqual(F.THRESH, .0646, places=4)


class Verdict(unittest.TestCase):
    def rows(self, r_hat=.025):
        out = []
        for arm, M in (('normal', E.M_NORMAL), ('long', E.M_LONG)):
            for m in range(M):
                out.append({'arm': arm, 'm': m, 'seed_key': [28, E.ARMS.index(arm), m], 'exact': .025664378,
                            'r_hat': float(r_hat + 2e-4*np.random.default_rng(m).normal()), 'degenerate': False, 'rhat': 1.0, 'complete_excursions': 100})
        return out

    def test_verdict(self):
        V = lambda rows, c=True, b=True: F.verdict(rows, c, b)[0]
        self.assertEqual(V(self.rows(.0256)), 'no_minority_bias_detected'); self.assertEqual(V(self.rows(.020)), 'minority_bias_within_margin')
        self.assertEqual(V(self.rows(.010)), 'minority_bias_outside_margin'); self.assertEqual(V([]), 'invalid_run')
        rows = self.rows(); rows[0]['r_hat'] = float('nan'); self.assertEqual(V(rows), 'invalid_run')
        self.assertEqual(V(self.rows(), c=False), 'measurement_not_calibrated')


if __name__ == '__main__':
    unittest.main()
