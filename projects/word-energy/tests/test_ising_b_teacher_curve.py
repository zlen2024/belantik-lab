"""Pindaan 13 fixtures: frozen decision rule, teacher prefix equivalence, frozen grid."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_ising_b_teacher_curve as T


class Curve(unittest.TestCase):
    def test_grid_frozen(self):
        self.assertEqual(T.LEVELS, (100, 200, 400, 800, 1600)); self.assertEqual((T.WEAK, T.MARGIN, T.FULL), (.75, .03, 6000))

    def test_decide(self):
        strong = [(.82, .83), (.80, .79)]
        self.assertEqual(T.decide(strong + [(.6, .7), (.7, .65)])[0], 'teacher_range_insufficient')
        self.assertEqual(T.decide(strong + [(.55, .62), (.60, .66), (.70, .69)])[0], 'ib_adds_beyond_teacher')      # mean +.04, 2/3 positive
        self.assertEqual(T.decide([(.55, .50), (.60, .56), (.70, .66)])[0], 'ib_below_teacher')
        self.assertEqual(T.decide([(.55, .56), (.60, .59), (.70, .72)])[0], 'ib_tracks_teacher')
        self.assertEqual(T.decide([(.55, .65), (.60, .58), (.70, .68)])[0], 'ib_tracks_teacher')                   # mean +.02
        self.assertEqual(T.decide([(.55, .70), (.60, .57), (.70, .68)])[0], 'ib_tracks_teacher')                   # mean +.033, only 1/3 positive
        self.assertEqual(len(T.decide(strong + [(.749, .7), (.5, .5), (.6, .6)])[1]), 3)                           # .749 counts as weak

    def test_teacher_prefix(self):
        rng = np.random.default_rng(0); n_c, n_q = 3, 20; center = rng.integers(n_c, size=400); cues = rng.integers(n_q, size=(400, 4))
        a = T.train_teacher(17, 6, center, cues, n_c, n_q); b = T.train_teacher(17, 6, center, cues, n_c, n_q)
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])
        from word_energy.sense_gate_training import batches
        np.testing.assert_array_equal(batches(400, 17, 3), batches(400, 17, 6)[:3])


if __name__ == '__main__':
    unittest.main()
