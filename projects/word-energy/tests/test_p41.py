"""P41 decision table (fail-closed)."""
import sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_p41 as A


def rows(zD=None, zE=None):
    zD = zD or {}; zE = zE or {}; out = []
    for tg in (0, 1, 2, 3):
        for k in range(A.KEYS):
            out.append({'target': tg, 'k': k, 'arm': 'D', 'z': zD.get(tg, [0.]*5)[k]}); out.append({'target': tg, 'k': k, 'arm': 'E', 'z': zE.get(tg, [0.]*5)[k]})
    return out


class Rules(unittest.TestCase):
    def v(self, **kw):
        r = rows(**kw); return A.decide(True, r, A.summarize(r))

    def test_table(self):
        self.assertAlmostEqual(A.ZBAR, 1.3416, places=3)
        self.assertEqual(self.v(zD={1: [5., 6, 7, 4, 5]}), 'p41_transient')
        self.assertEqual(self.v(), 'p41_inconclusive')                                     # D not biased on T1
        self.assertEqual(self.v(zD={1: [5.]*5}, zE={2: [2.]*5}), 'p41_kernel_or_se')         # E mean 2 > 1.34
        self.assertEqual(self.v(zD={1: [5.]*5}, zE={3: [4.5, -4.5, 0, 0, 0]}), 'p41_kernel_or_se')
        self.assertEqual(self.v(zD={1: [5.]*5}, zE={0: [3.]*5}), 'p41_inconclusive')         # fails on easy control only
        r = rows(zD={1: [5.]*5}); self.assertEqual(A.decide(False, r, A.summarize(r)), 'p41_invalid')
        self.assertEqual(A.decide(True, r[:-1], A.summarize(r)), 'p41_invalid')


if __name__ == '__main__':
    unittest.main()
