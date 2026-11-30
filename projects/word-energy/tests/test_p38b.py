"""P38b analysis fixtures: paired contrasts, support rule, verdict table (fail-closed)."""
import sys, unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_p38b as A


def seed_dl(reset=.004, batch=.003, noise=1e-4, rng=None):
    rng = rng or np.random.default_rng(0); base = rng.normal(0, 1e-3, 4)
    return {'fresh16': base + reset + batch + rng.normal(0, noise, 4), 'fresh128': base + reset + rng.normal(0, noise, 4),
            'restored16': base + batch + rng.normal(0, noise, 4), 'restored128': base + rng.normal(0, noise, 4)}


class Analysis(unittest.TestCase):
    def test_effects_exact(self):
        dl = {'fresh16': [3., 3, 3, 3], 'fresh128': [2., 2, 2, 2], 'restored16': [1., 1, 1, 1], 'restored128': [0., 0, 0, 0]}
        e = A.effects(dl); self.assertEqual(e['reset']['mean'], 2.); self.assertEqual(e['batch']['mean'], 1.); self.assertEqual(e['interaction']['mean'], 0.)
        self.assertEqual(e['reset']['se'], 0.)

    def test_verdicts(self):
        rng = np.random.default_rng(1); both = {s: A.effects(seed_dl(rng=rng)) for s in (17, 29, 43)}
        self.assertEqual(A.decide(True, True, True, both), 'p38b_explained')
        one = {s: A.effects(seed_dl(batch=0., rng=rng)) for s in (17, 29, 43)}
        self.assertEqual(A.decide(True, True, True, one), 'p38b_partial')
        none = {s: A.effects(seed_dl(0., 0., rng=rng)) for s in (17, 29, 43)}
        self.assertIn(A.decide(True, True, True, none), ('p38b_unexplained', 'p38b_partial'))
        neg = {s: A.effects(seed_dl(-.004, -.003, rng=rng)) for s in (17, 29, 43)}
        self.assertEqual(A.decide(True, True, True, neg), 'p38b_unexplained')
        for a in ((False, True, True), (True, False, True), (True, True, False)):
            self.assertEqual(A.decide(*a, both), 'p38b_invalid')

    def test_stream_batch(self):
        b = A.stream_batch(1000, 17, 0, 3); self.assertEqual(len(set(b.tolist())), 128); np.testing.assert_array_equal(b, A.stream_batch(1000, 17, 0, 3))
        self.assertFalse(np.array_equal(b, A.stream_batch(1000, 17, 1, 3)))


if __name__ == '__main__':
    unittest.main()
