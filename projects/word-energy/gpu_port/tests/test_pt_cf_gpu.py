"""Small synthetic checks; these do not replace the required 116-case gate."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gpu_port.src.pt_cf_gpu import pt_cf_gpu
from scripts import fast_pt, run_r5_thrml, run_z1gpt


def compare(k, seed, cf=True, w=0, alias=False):
    jax, _, _ = run_r5_thrml._imports()
    params, windows = run_r5_thrml.toy()
    center, cues = windows[w]
    ladder = run_z1gpt.gadget_ladder(params, center, cues[:k])
    def go(fn):
        key = jax.random.key(seed)
        swap = np.random.default_rng(np.random.SeedSequence([seed, 10]))
        cfr = (swap if alias else np.random.default_rng(np.random.SeedSequence([seed, 20]))) if cf else None
        result = fn(ladder, k, key, swap, 2, 5, cfr)
        return result, swap.random(), None if cfr is None else cfr.random()
    expected, es, ec = go(fast_pt.pt_cf_cached)
    observed, os, oc = go(pt_cf_gpu)
    from gpu_port.src.tier_a import identical          # byte-level comparison (dtype, shape, signed zero), as in the Tier A gate
    return bool(identical(expected, observed) and es == os and ec == oc)


class SyntheticParity(unittest.TestCase):
    def test_interleaved_structures_and_cf_disabled(self):
        for k, seed, cf, window in [(1, 11, True, 0), (2, 12, True, 0),
                                     (1, 13, True, 1), (1, 11, True, 0),
                                     (2, 14, False, 0)]:
            with self.subTest(k=k, seed=seed, cf=cf, window=window):
                self.assertTrue(compare(k, seed, cf, window))

    def test_nonfinite_model_fails_closed(self):
        rung = {'logical': ([float('nan')], [], []), 'gadget': ([0.0], [], [])}
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            pt_cf_gpu([rung], 1, None, np.random.default_rng(1), 1, 1)

    def test_aliased_generators(self):
        self.assertTrue(compare(1, 15, alias=True))


if __name__ == '__main__':
    unittest.main()
