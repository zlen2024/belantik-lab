"""D23 fixtures: variance split on a table with known components, exact sign test, concentration, readings, logged-artifacts-only source."""
import sys, unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import audit_r4_d23 as A


class Stats(unittest.TestCase):
    def test_variance_split_known(self):
        t = np.array([-.1, 0., .1]); s = np.array([-.02, .02])
        T = .5 + t[:, None] + s[None, :]                       # purely additive: residual 0
        v = A.variance_split(T)
        self.assertAlmostEqual(v['ss_target'], 2*(t**2).sum(), places=12); self.assertAlmostEqual(v['ss_scorer'], 3*(s**2).sum(), places=12)
        self.assertAlmostEqual(v['ss_residual'], 0., places=12); self.assertAlmostEqual(v['scorer_over_target'], (3*.0008)/(2*.02), places=12)

    def test_sign_test(self):
        self.assertEqual(A.sign_test([1, 1, 1, 1, 1])['p_two_sided'], 2/32)
        self.assertEqual(A.sign_test([1, -1, 0])['p_two_sided'], 1.0)
        r = A.sign_test([1]*9 + [-1]); self.assertAlmostEqual(r['p_two_sided'], 2*11/1024)

    def test_concentration(self):
        c = A.concentration([.9, .5, .6, .4, .55], k=2)
        self.assertAlmostEqual(c['top_share'], (.4 + .1)/(.4 + .1 + .05)); self.assertEqual(c['n_gt_.6'], 1); self.assertEqual(c['top_idx'], [0, 2])

    def test_readings(self):
        self.assertEqual(A.readings(.8, .05, 2, .5), ['isyarat sebahagian besarnya dikongsi'])
        self.assertEqual(A.readings(.5, .5, 6, .05), ['perbezaan khusus model wujud'])
        self.assertEqual(A.readings(.8, .05, 6, .05), ['isyarat sebahagian besarnya dikongsi', 'perbezaan khusus model wujud'])
        self.assertEqual(A.readings(.6, .05, 2, .5), ['bercampur atau tidak tentu'])


class Source(unittest.TestCase):
    def test_reads_logged_json_only(self):
        import ast
        tree = ast.parse((ROOT/'scripts/audit_r4_d23.py').read_text()); tree.body = tree.body[1:]          # drop module docstring
        code = ast.unparse(tree)
        for bad in ('.npz', 'np.load', 'load_v3b', "'eval_", "'gate_"):
            self.assertNotIn(bad, code)
        files = [n.args[1].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, 'id', None) == 'rd']
        self.assertEqual(sorted(files), ['fixture.json', 'results.json', 'results.json'])


if __name__ == '__main__':
    unittest.main()
