"""The memoised classical() must give bit-identical ladders."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gpu_port.src.batch_harness import cached_classical, inputs_for
from scripts import run_r5_thrml


def same(a, b):
    for ra, rb in zip(a, b):
        for name in ('logical', 'gadget'):
            for x, y in zip(ra[name], rb[name]):
                x, y = np.asarray(x), np.asarray(y)
                if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
                    return False
    return len(a) == len(b)


class LadderCache(unittest.TestCase):
    def test_bitwise_equal_and_actually_cached(self):
        params, windows = run_r5_thrml.toy()
        plain = [inputs_for(params, c, cu[:k], (1, 2, 3))['lad'] for c, cu in windows[:2] for k in (1, 2)]
        with cached_classical() as memo:
            cached = [inputs_for(params, c, cu[:k], (1, 2, 3))['lad'] for c, cu in windows[:2] for k in (1, 2)]
            n_after_first = len(memo)
            again = [inputs_for(params, c, cu[:k], (1, 2, 3))['lad'] for c, cu in windows[:2] for k in (1, 2)]
            self.assertEqual(len(memo), n_after_first)          # no new entries: the second pass is served from the cache
        self.assertTrue(all(same(a, b) for a, b in zip(plain, cached)))
        self.assertTrue(all(same(a, b) for a, b in zip(plain, again)))
        self.assertEqual(n_after_first, 5)                      # 5 kappa-scaled rungs for one parameter set
        self.assertIs(run_r5_thrml.classical.__name__, 'classical')   # the original is restored after the context


if __name__ == '__main__':
    unittest.main()
