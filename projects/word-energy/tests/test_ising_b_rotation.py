"""Pindaan 14 fixtures: rotation geometry, frozen grid and decision rule."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_ising_b_rotation as R


class Rotation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1)
        cls.b2 = {'t': rng.normal(size=(5, 2, 21)), 'e': rng.normal(size=(30, 21)), 'b': rng.normal(size=30), 'pi': rng.normal(size=(5, 2))}

    def test_grid_frozen(self):
        self.assertEqual(R.THETAS, (45, 55, 65, 75)); self.assertEqual((R.LO, R.HI, R.MARGIN, R.MIN_POINTS), (.60, .80, .03, 3))

    def test_geometry(self):
        t = self.b2['t']; m = t.mean(1); D = (t[:, 0] - t[:, 1])/2; u = D/np.linalg.norm(D, axis=1, keepdims=True)
        for th in (0, 45, 90):
            q = R.rotate_teacher(self.b2, th, 17); qt = q['t']; Dq = (qt[:, 0] - qt[:, 1])/2
            np.testing.assert_allclose(qt.mean(1), m, atol=1e-12)                                         # midpoint kept
            np.testing.assert_allclose(np.linalg.norm(Dq, axis=1), np.linalg.norm(D, axis=1), atol=1e-12)  # magnitude kept
            np.testing.assert_allclose((Dq/np.linalg.norm(Dq, axis=1, keepdims=True)*u).sum(1), np.cos(np.deg2rad(th)), atol=1e-12)
            for k in ('e', 'b', 'pi'):
                np.testing.assert_array_equal(q[k], self.b2[k])
        np.testing.assert_allclose(R.rotate_teacher(self.b2, 0, 17)['t'], t, atol=1e-12)
        np.testing.assert_array_equal(R.rotate_teacher(self.b2, 55, 29)['t'], R.rotate_teacher(self.b2, 55, 29)['t'])

    def test_decide(self):
        out = [(.85, .86, .62), (.55, .60, .62)]
        self.assertEqual(R.decide(out + [(.7, .8, .6), (.65, .7, .6)])[0], 'teacher_range_insufficient')
        self.assertEqual(R.decide([(.7, .76, .62), (.65, .70, .62), (.62, .67, .62)])[0], 'ib_adds_beyond_teacher')
        self.assertEqual(R.decide([(.7, .76, .74), (.65, .70, .74), (.62, .67, .74)])[0], 'ib_tracks_teacher')     # beats teacher, not scratch IB
        self.assertEqual(R.decide([(.7, .65, .6), (.65, .62, .6), (.62, .59, .6)])[0], 'ib_below_teacher')
        self.assertEqual(R.decide([(.7, .71, .6), (.65, .66, .6), (.62, .61, .6)])[0], 'ib_tracks_teacher')
        self.assertEqual(len(R.decide([(.60, .6, .5), (.80, .8, .5), (.801, .8, .5), (.599, .6, .5)])[1]), 2)   # inclusive bounds


if __name__ == '__main__':
    unittest.main()
