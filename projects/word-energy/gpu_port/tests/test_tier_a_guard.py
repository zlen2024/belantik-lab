"""Fail-closed checks without running a sampler."""
import unittest
import json
import numpy as np
from gpu_port.src.tier_a import identical, mismatch_detail, output_hashes


class Compare(unittest.TestCase):
    def test_nan_dtype_and_signed_zero_rejected(self):
        a = (np.array([0.0]), np.array([1], dtype=np.int8), [0.5], 0.5)
        self.assertTrue(identical(a, a))
        self.assertFalse(identical(a, (np.array([-0.0]), a[1], a[2], a[3])))
        self.assertFalse(identical(a, (a[0].astype(np.float32), a[1], a[2], a[3])))
        z = (np.array([np.nan]), a[1], a[2], a[3])
        self.assertFalse(identical(z, z))
        self.assertFalse(identical(a, (a[0], a[1], [float('nan')], a[3])))

    def test_mismatch_location(self):
        a = (np.array([[0.0, 1.0]]), np.array([1], dtype=np.int8), [0.5], 0.5)
        b = (np.array([[0.0, 2.0]]), a[1], a[2], a[3])
        self.assertEqual(mismatch_detail(a, b)['element_index'], [0, 1])
        self.assertEqual(mismatch_detail(a, b)['output'], 'cold_h')
        self.assertIn('element_index', json.loads(json.dumps(mismatch_detail(a, b))))
        self.assertNotEqual(output_hashes(a)['cold_h'], output_hashes(b)['cold_h'])
        self.assertEqual(output_hashes(a)['logical_spins'], output_hashes(b)['logical_spins'])


if __name__ == '__main__':
    unittest.main()
