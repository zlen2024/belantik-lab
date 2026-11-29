"""R5g fixtures: subset selector reproduces the frozen 9 windows from pre-run features, Clopper-Pearson, verdict table
(empty, NaN, duplicate, inf R-hat allowed), seed uniqueness."""
import math, sys, unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5g as G, run_r5c as X, run_r5_thrml as R


class Selector(unittest.TestCase):
    def test_frozen_subset(self):
        grid, ck = X.build_grid(); feats = []
        for gi, g in enumerate(grid):
            p = ck[g['ckpt']]['params']; f, P, _, _ = R.classical(p)
            feats.append((gi, R.exact_posterior(f, P, g['center'], g['cues']), float(np.abs(p['kappa'][g['center']]).sum())))
        s = G.select(feats); self.assertEqual(s['near'] + s['hard'] + s['easy'], G.EXPECTED)


class Stats(unittest.TestCase):
    def test_cp(self):
        lo, hi = G.clopper_pearson(90, 90); self.assertEqual(hi, 1.); self.assertAlmostEqual(lo, .9598, places=3)
        lo, hi = G.clopper_pearson(0, 10); self.assertEqual(lo, 0.)

    def rows(self, covered=True, rhat=1.0):
        return [{'grid_index': g, 'run': m, 'seed_key': [29, g, m], 'exact': .3, 'r_hat': .3, 'chain_means': [.3]*32, 'interval': [.29, .31],
                 'covered': covered if not callable(covered) else covered(g, m), 'rhat': rhat} for g in (1, 2, 3) for m in range(G.RUNS)]

    def test_verdict(self):
        V = lambda rows, w=(1, 2, 3): G.verdict(rows, list(w))[0]
        self.assertEqual(V(self.rows()), 'r5d_intervals_reliable_on_subset'); self.assertEqual(V(self.rows(False)), 'r5d_intervals_anticonservative')
        self.assertEqual(V(self.rows(lambda g, m: not (g == 1 and m < 3))), 'r5d_intervals_partially_reliable')   # 27/30 = .90, worst window 7/10
        self.assertEqual(V([]), 'invalid_run'); rows = self.rows(); rows[0]['r_hat'] = float('nan'); self.assertEqual(V(rows), 'invalid_run')
        self.assertEqual(V(self.rows() + self.rows()[:1]), 'invalid_run'); rows = self.rows(); rows[1]['seed_key'] = rows[0]['seed_key']; self.assertEqual(V(rows), 'invalid_run')
        rows = self.rows(rhat=float('inf')); self.assertEqual(V(rows), 'r5d_intervals_reliable_on_subset')
        rows = self.rows(); rows[0]['interval'] = [-math.inf, .4]; self.assertEqual(V(rows), 'r5d_intervals_reliable_on_subset')


if __name__ == '__main__':
    unittest.main()
