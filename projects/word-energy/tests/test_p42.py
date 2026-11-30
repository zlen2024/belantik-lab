"""P42 decision table and z-score helper (fail-closed)."""
import math, sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_p42 as A


class Rules(unittest.TestCase):
    def test_decide(self):
        ok = [{'stage': s, 'z': 1.} for s in ('S0', 'S1', 'S2', 'S3', 'A1', 'A10')]
        self.assertEqual(A.decide(True, ok), 'p42_invariant')
        self.assertEqual(A.decide(False, ok), 'p42_invalid')
        self.assertEqual(A.decide(True, ok + [{'stage': 'S1', 'z': float('nan')}]), 'p42_invalid')
        self.assertEqual(A.decide(True, ok + [{'stage': 'S0', 'z': 4.1}]), 'p42_init_fail')
        self.assertEqual(A.decide(True, ok + [{'stage': 'S2', 'z': -4.1}]), 'p42_drift')
        self.assertEqual(A.decide(True, ok + [{'stage': 'A10', 'z': 4.1}]), 'p42_drift')
        self.assertEqual(A.decide(True, ok + [{'stage': 'S3', 'z': 4.0}]), 'p42_invariant')

    def test_z(self):
        self.assertAlmostEqual(A.zscore(.51, .5, 10000), .01/math.sqrt(.25/10000))
        self.assertEqual(A.zscore(0., 0., 10), 0.); self.assertEqual(A.zscore(.1, 0., 10), float('inf'))


if __name__ == '__main__':
    unittest.main()
