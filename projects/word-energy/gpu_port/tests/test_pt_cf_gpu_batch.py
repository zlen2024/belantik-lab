"""A4 (batched) against the official sampler on toy ladders: every item of a padded batch must match byte-for-byte, including generator states."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gpu_port.src.pt_cf_gpu_batch import pt_cf_gpu_batch
from gpu_port.src.tier_a import identical
from scripts import fast_pt, run_r5_thrml, run_z1gpt


def make(k, seed, window, alias=False, cf=True):
    jax, _, _ = run_r5_thrml._imports()
    params, windows = run_r5_thrml.toy()
    center, cues = windows[window]
    lad = run_z1gpt.gadget_ladder(params, center, cues[:k])
    swap = np.random.default_rng(np.random.SeedSequence([seed, 10]))
    cfr = (swap if alias else np.random.default_rng(np.random.SeedSequence([seed, 20]))) if cf else None
    return {'lad': lad, 'key': jax.random.key(seed), 'rng': swap, 'cf_rng': cfr}


class BatchParity(unittest.TestCase):
    def test_padded_batch_matches_reference_for_k1_and_k2(self):
        for k, specs in ((1, [(11, 0, False, True), (12, 1, False, True), (13, 0, True, True)]), (2, [(21, 0, False, True), (22, 1, False, True)]), (2, [(23, 0, False, False)])):  # last: CF disabled (own structure)
            with self.subTest(k=k, n=len(specs)):
                ref_in = [make(k, s, w, a, c) for s, w, a, c in specs]; got_in = [make(k, s, w, a, c) for s, w, a, c in specs]
                ref = [fast_pt.pt_cf_cached(it['lad'], k, it['key'], it['rng'], 2, 5, it['cf_rng']) for it in ref_in]
                got = pt_cf_gpu_batch(got_in, k, 2, 5, chunk=4)                 # 3 or 2 real items padded to 4
                self.assertEqual(len(got), len(specs))
                for a, b, ia, ib in zip(ref, got, ref_in, got_in):
                    self.assertTrue(identical(a, b))
                    self.assertEqual(ia['rng'].random(), ib['rng'].random())    # generator states left identical
                    if ia['cf_rng'] is not None:
                        self.assertEqual(ia['cf_rng'].random(), ib['cf_rng'].random())

    def test_mixed_structures_rejected(self):
        a = make(1, 31, 0); b = make(2, 32, 0)
        with self.assertRaisesRegex(ValueError, 'do not share one compiled structure'):
            pt_cf_gpu_batch([a, b], 1, 1, 2)


if __name__ == '__main__':
    unittest.main()
