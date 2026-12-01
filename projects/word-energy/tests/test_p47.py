"""P47 decision table (fail-closed) and per-structure cache separation."""
import sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_p47 as A, fast_pt as F


def rows(eq=True):
    return [{'setting': s, 'set': st, 'id': i, 'equal': eq, 't_old': 2., 't_new': 1.} for s in A.SETTINGS for st, n in (('H', 4), ('S', 54)) for i in range(n)]


class Rules(unittest.TestCase):
    def test_decide(self):
        r = rows(); self.assertEqual(len(r), A.N_CMP)
        self.assertEqual(A.decide(r, 2.0), 'p47_faster')
        self.assertEqual(A.decide(r, 1.99), 'p47_no_gain')
        self.assertEqual(A.decide(r[:-1], 3.), 'p47_invalid')
        self.assertEqual(A.decide(r[:-1] + [r[0]], 3.), 'p47_invalid')
        self.assertEqual(A.decide(r, float('nan')), 'p47_invalid')
        self.assertEqual(A.decide(r[:-1] + [dict(r[-1], equal=False)], 3.), 'p47_not_bitwise')
        self.assertEqual(A.decide(r[:-1] + [dict(r[-1], t_new=float('inf'))], 3.), 'p47_invalid')

    def test_cache_separates_structures(self):
        F._CACHE.clear()
        F._structure(1, [(0, 1)], 2, [[0], [1]]); F._structure(2, [(0, 1)], 2, [[0], [1]]); F._structure(1, [(0, 1)], 2, [[0], [1]])
        self.assertEqual(len(F.cache_keys()), 2); F._CACHE.clear()


if __name__ == '__main__':
    unittest.main()
