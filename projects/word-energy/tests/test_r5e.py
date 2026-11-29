"""R5e fixtures: W* exact vs brute force, conditional starts on W* vs P(u|h), seed uniqueness, interval classification,
verdict order (empty, NaN, duplicates), two-state stationarity at r_true."""
import math, sys, unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5e as E, run_r5d as D, run_r5_thrml as R, run_r5b_pt as B


class Window(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, _ = E.load_window(); f, P, _, logZ = R.classical(cls.p); cls.exact = R.exact_posterior(f, P, E.CENTER, E.CUES)
        cls.b, cls.e, cls.J = R.mapping(cls.p, logZ, E.CENTER, E.CUES)

    def test_exact_and_brute(self):
        self.assertAlmostEqual(self.exact, .025664378, places=6); self.assertLess(abs(R.brute_posterior(self.b, self.e, self.J) - self.exact), 1e-10)

    def test_conditional_leaves(self):
        from scipy.stats import chisquare
        for h in (1., -1.):
            f, Jint = D.leaf_fields(self.b, self.J, 2, h)[0]; lw = D.S6@f + D.P6@Jint; p = np.exp(lw - lw.max()); p /= p.sum()
            x = D.draw_leaves(f, Jint, np.random.default_rng(5), 100000); idx = ((x > 0)*(1 << np.arange(6))).sum(1); obs = np.bincount(idx, minlength=64)
            keep = p*100000 >= 5; self.assertGreater(chisquare(obs[keep], p[keep]*obs[keep].sum()/p[keep].sum())[1], 1e-3)


class Decision(unittest.TestCase):
    def test_classify(self):
        C = E.classify_interval; d = math.log(2)
        self.assertEqual(C(-.2, .1), 'no_minority_bias_detected'); self.assertEqual(C(-.5, -.1), 'minority_bias_within_margin')
        self.assertEqual(C(-1.2, -.8), 'minority_bias_outside_margin'); self.assertEqual(C(-.9, -.2), 'minority_inconclusive')
        self.assertEqual(C(-math.inf, 0.), 'minority_inconclusive')

    def rows(self, e=-.1):
        out = []
        for arm, M in (('normal', E.M_NORMAL), ('long', E.M_LONG)):
            for m in range(M):
                out.append({'arm': arm, 'm': m, 'seed_key': [27, E.ARMS.index(arm), m], 'e': e + .01*np.random.default_rng(m).normal(), 'r_hat': .02,
                            'degenerate': False, 'rhat': 1.0, 'complete_excursions': 100})
        return out

    def test_verdict(self):
        V = lambda rows, c=True, b=True: E.verdict(rows, c, b)[0]
        self.assertEqual(V(self.rows(-.1)), 'minority_bias_within_margin'); self.assertEqual(V(self.rows(0.)), 'no_minority_bias_detected')
        self.assertEqual(V(self.rows(-1.)), 'minority_bias_outside_margin')
        self.assertEqual(V([]), 'invalid_run'); rows = self.rows(); rows[0]['e'] = float('nan'); self.assertEqual(V(rows), 'invalid_run')
        rows = self.rows(); rows[1]['seed_key'] = rows[0]['seed_key']; self.assertEqual(V(rows), 'invalid_run')
        self.assertEqual(V(self.rows(), b=False), 'invalid_run'); self.assertEqual(V(self.rows(), c=False), 'measurement_not_calibrated')
        rows = self.rows()
        for r in rows[:5]:
            r['rhat'] = 1.2
        self.assertEqual(V(rows), 'inconclusive_mixing')

    def test_two_state(self):
        x = D.two_state(.0128, 6, 40, np.random.default_rng(0)); self.assertAlmostEqual(float(x.mean()), .0128, delta=.002)


if __name__ == '__main__':
    unittest.main()
