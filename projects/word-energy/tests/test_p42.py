"""P42 decision table and z-score helper (fail-closed)."""
import math, sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_p42 as A


class Rules(unittest.TestCase):
    def test_decide(self):
        ok = [{'target': i, 'stage': 'S1', 'rung': 0, 'stat': 'h', 'z': 1.} for i in range(A.N_TESTS)]
        def w(stage, z): return ok[:-1] + [{'target': -1, 'stage': stage, 'rung': 0, 'stat': 'h', 'z': z}]
        self.assertEqual(A.decide(True, ok), 'p42_invariant')
        self.assertEqual(A.decide(False, ok), 'p42_invalid')
        self.assertEqual(A.decide(True, w('S1', float('nan'))), 'p42_invalid')
        self.assertEqual(A.decide(True, w('S0', 4.1)), 'p42_init_fail')
        self.assertEqual(A.decide(True, w('S2', -4.1)), 'p42_drift')
        self.assertEqual(A.decide(True, w('A10', 4.1)), 'p42_drift')
        self.assertEqual(A.decide(True, w('S3', 4.0)), 'p42_invariant')
        self.assertEqual(A.decide(True, ok[:-1]), 'p42_invalid')                      # Pindaan 45 E6
        self.assertEqual(A.decide(True, ok[:-1] + [ok[0]]), 'p42_invalid')

    def test_z(self):
        self.assertAlmostEqual(A.zscore(.51, .5, 10000), .01/math.sqrt(.25/10000))
        self.assertEqual(A.zscore(0., 0., 10), 0.); self.assertEqual(A.zscore(.1, 0., 10), float('inf'))


if __name__ == '__main__':
    unittest.main()
