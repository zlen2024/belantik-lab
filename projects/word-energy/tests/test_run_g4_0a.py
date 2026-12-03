"""Cheap checks of the stage driver: arm table, power grid, RNG determinism, trace packing. No MLflow, Modal or full trajectories."""
import unittest

import numpy as np

from scripts import run_g4_0a as L


class Driver(unittest.TestCase):
    def test_arms(self):
        arms = L.arm_list(17)
        self.assertEqual(len(arms), 69)
        self.assertEqual(len({a[0] for a in arms}), 69)
        self.assertEqual([sum(a[1] == x for a in arms) for x in ('exact', 'env', 'cal', 'bias')], [1, 20, 20, 28])

    def test_namespaces_differ_and_repeat(self):
        arms = {a[0]: a[3] for a in L.arm_list(17)}
        r = np.full(48, .3)
        np.testing.assert_array_equal(arms['env00'](r, 5), arms['env00'](r, 5))
        self.assertFalse(np.array_equal(arms['env00'](r, 5), arms['cal00'](r, 5)))
        self.assertFalse(np.array_equal(arms['env00'](r, 5), arms['env01'](r, 5)))

    def test_power(self):
        self.assertEqual(len(L.power_cells()), 80)
        self.assertEqual(len(set(L.power_cells())), 80)
        big = L.power_cell(0, .5, .8, 0., n=200, batch=100)
        self.assertGreater(big['power'], .95)

    def test_kernel_hashes_match_frozen(self):
        for path, want in L.KERNEL_SHA.items():
            self.assertEqual(L.sha(path), want, path)

    def test_trace_roundtrip(self):
        from scripts import modal_g4_0a as M
        x = np.random.default_rng(0).random((32, 100)) < .3
        got = M.unpack([{'trace': np.packbits(x, axis=1).tobytes()}])[0]
        np.testing.assert_array_equal(got, x.astype(float))


if __name__ == '__main__':
    unittest.main()
