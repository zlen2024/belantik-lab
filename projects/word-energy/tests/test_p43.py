"""P43 decision table (fail-closed)."""
import sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_p43 as A


def rows(zcf=None, conv=True):
    zcf = zcf or {}; out = []
    for tg in (0, 1, 2, 3):
        for k in range(A.KEYS):
            out.append({'target': tg, 'k': k, 'arm': 'OLD', 'z': 5., 'converged': False})
            out.append({'target': tg, 'k': k, 'arm': 'CF', 'z': zcf.get(tg, [0.]*A.KEYS)[k], 'converged': conv})
    return out


class Rules(unittest.TestCase):
    def test_decide(self):
        inv = [{'z': 1.}]; n = 4*2*A.KEYS
        self.assertEqual(A.decide(True, inv, rows(), n)[0], 'p43_calibrated')
        self.assertEqual(A.decide(False, inv, rows(), n)[0], 'p43_invalid')
        self.assertEqual(A.decide(True, inv, rows()[:-1], n)[0], 'p43_invalid')
        self.assertEqual(A.decide(True, [{'z': 3.9}], rows(), n)[0], 'p43_not_invariant')
        self.assertEqual(A.decide(True, inv, rows({1: [1.]*A.KEYS}), n)[0], 'p43_still_biased')        # zbar 1 > .67
        self.assertEqual(A.decide(True, inv, rows({2: [3.9] + [0.]*(A.KEYS - 1)}), n)[0], 'p43_still_biased')
        self.assertEqual(A.decide(True, inv, rows(conv=False), n)[0], 'p43_still_biased')


if __name__ == '__main__':
    unittest.main()
