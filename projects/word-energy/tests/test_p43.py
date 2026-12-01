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


def INV(z_last=1.):
    out = [{'target': tg, 'stage': st, 'rung': r, 'stat': x, 'z': 1.} for tg in (1, 2, 3) for st in ('before', 'after') for r in range(5) for x in ('h', 'B', 'hA')]
    out[-1]['z'] = z_last; return out


class Rules(unittest.TestCase):
    def test_decide(self):
        inv = INV(); n = 4*2*A.KEYS
        self.assertEqual(A.decide(True, inv, rows(), n)[0], 'p43_calibrated')
        self.assertEqual(A.decide(False, inv, rows(), n)[0], 'p43_invalid')
        self.assertEqual(A.decide(True, inv, rows()[:-1], n)[0], 'p43_invalid')
        self.assertEqual(A.decide(True, INV(3.9), rows(), n)[0], 'p43_not_invariant')
        self.assertEqual(A.decide(True, inv, rows({1: [1.]*A.KEYS}), n)[0], 'p43_still_biased')        # zbar 1 > .67
        self.assertEqual(A.decide(True, inv, rows({2: [3.9] + [0.]*(A.KEYS - 1)}), n)[0], 'p43_still_biased')
        self.assertEqual(A.decide(True, inv, rows(conv=False), n)[0], 'p43_still_biased')

    def test_fail_closed(self):                   # Pindaan 45 E4
        n = 4*2*A.KEYS
        self.assertEqual(len(INV()), A.N_INV_TESTS)
        self.assertEqual(A.decide(True, INV(4.0), [], n)[0], 'p43_not_invariant')
        self.assertEqual(A.decide(True, INV()[:-1], rows(), n)[0], 'p43_invalid')
        self.assertEqual(A.decide(True, INV()[:-1] + [INV()[0]], rows(), n)[0], 'p43_invalid')
        r = rows(); self.assertEqual(A.decide(True, INV(), r[:-1] + [r[0]], n)[0], 'p43_invalid')


if __name__ == '__main__':
    unittest.main()
