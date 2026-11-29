"""R5c fixtures: rule-based window picking, dispersed starts, sweep budgets, fail-closed grid/finite/z-count (incl. Terra's
empty-list and NaN counterexamples), decision table, tiny profiled PT and baseline runs."""
import math, sys, unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5c as X, run_r5_thrml as R, run_r5b_pt as B


class Grid(unittest.TestCase):
    def test_pick_windows_rule(self):
        ec = np.array([0, 0, 0, 10, 10, 20, 20, 10, 0, 20]); eu = -np.ones((10, 4), int)
        for i, k in enumerate([3, 2, 4, 4, 2, 2, 4, 2, 2, 4]):
            eu[i, :k] = np.arange(k) + i
        out = X.pick_windows(ec, eu)
        self.assertEqual([(c, k, i) for c, k, i, _ in out], [(0, 2, 1), (0, 4, 2), (10, 2, 4), (10, 4, 3), (20, 2, 5), (20, 4, 6)])
        self.assertEqual(out[0][3], [1, 2])

    def test_budgets(self):
        self.assertEqual(X.sweeps('pt'), 25000); self.assertEqual(X.sweeps('basew'), 25000); self.assertEqual(X.sweeps('baset'), 125000)

    def test_disperse(self):
        out = X.disperse([np.zeros((32, 1), bool), np.ones((32, 3), bool)])
        self.assertTrue(out[0][:16, 0].all() and not out[0][16:, 0].any()); self.assertTrue(out[1].all())


class FailClosed(unittest.TestCase):
    def row(self, gid, arm, **kw):
        r = {'gid': gid, 'arm': arm, 'degenerate': False, 'rhat': 1.0, 'ess': 1000., 'se': .01, 'z': 0.5, 'mean': .5}; r.update(kw); return r

    def full(self, gids, **pt):
        return [self.row(g, a, **(pt if a == 'pt' else {})) for g in gids for a in X.ARMS]

    def test_table(self):
        g = ['a', 'b']; D = X.decide_rule
        self.assertEqual(D(False, self.full(g), g), 'pt_mapping_error')
        self.assertEqual(D(True, self.full(g), g), 'pt_transfers_realistic')
        self.assertEqual(D(True, [], g), 'invalid_run')                                          # Terra: empty list
        self.assertEqual(D(True, self.full(g, se=float('nan')), g), 'invalid_run')                # Terra: NaN
        self.assertEqual(D(True, self.full(g)[:-1], g), 'invalid_run')                            # incomplete grid
        self.assertEqual(D(True, self.full(g) + [self.row('a', 'pt')], g), 'invalid_run')         # duplicate
        self.assertEqual(D(True, self.full(g, ess=100.), g), 'pt_not_converged_realistic')
        self.assertEqual(D(True, self.full(g, degenerate=True), g), 'pt_not_converged_realistic')
        self.assertEqual(D(True, self.full(g, z=5.), g), 'pt_mismatch_realistic')
        rows = self.full(g); rows[1]['rhat'] = float('inf'); self.assertEqual(D(True, rows, g), 'pt_transfers_realistic')   # baseline may be inf


class Tiny(unittest.TestCase):
    def test_profiled_runs(self):
        import jax
        p, wins = R.toy(); w, cues = wins[0]
        x, ex, prof = X.pt_profiled(B.ladder(p, w, cues), jax.random.key(0), np.random.default_rng(0), warm=2, n=4)
        self.assertEqual(x.shape, (32, 4)); self.assertTrue({'thrml_compile_s', 'thrml_s', 'host_swap_s'} <= set(prof))
        _, _, _, logZ = R.classical(p); b, e, J = R.mapping(p, logZ, w, cues)
        y, pb = X.base_profiled(b, e, J, jax.random.key(1), (4, 6, 2)); self.assertEqual(y.shape, (32, 6))


if __name__ == '__main__':
    unittest.main()
