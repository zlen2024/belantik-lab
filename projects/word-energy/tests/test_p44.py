"""P44 decision table, key set and thresholds (fail-closed)."""
import math, sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_p44 as A


def rows(z=0., conv=True):
    return [{'seed': s, 't': t, 'post': pi, 'z': z, 'mean': .5, 'se': .01, 'rhat': 1., 'ess': 900., 'converged': conv} for (s, t, pi) in A.expected_keys()]


AUD = [{'seed': s, 't': t, 'z_d': [0.]*6, 'g_norm': 1., 'cos': .99} for s in A.SEEDS for t in range(A.T)]


def aud(**kw):
    return AUD[:-1] + [dict(AUD[-1], **kw)]


class Rules(unittest.TestCase):
    def test_thresholds(self):
        from scipy.stats import norm
        self.assertAlmostEqual(A.Z_POST, norm.isf(.005/(3*8*48)), places=2)
        self.assertAlmostEqual(A.Z_DIR, norm.isf(.005/(3*8*6)), places=2)
        self.assertEqual(len(A.expected_keys()), 1152)

    def test_decide(self):
        r = rows()
        self.assertTrue(A.rows_ok(r)); self.assertFalse(A.rows_ok(r[:-1]))
        self.assertEqual(A.decide(True, True, True, r, AUD, True), 'p44_pass')
        self.assertEqual(A.decide(False, True, True, r, AUD, True), 'p44_invalid')
        self.assertEqual(A.decide(True, True, False, r, AUD, True), 'p44_invalid')
        self.assertEqual(A.decide(True, True, True, rows(conv=False), AUD, True), 'p44_mixing_fail')
        self.assertEqual(A.decide(True, True, True, rows(4.5), AUD, True), 'p44_bias')
        self.assertEqual(A.decide(True, True, True, rows(4.4), AUD, True), 'p44_pass')
        self.assertEqual(A.decide(True, True, True, r, aud(z_d=[4.0] + [0.]*5), True), 'p44_bias')
        self.assertEqual(A.decide(True, True, True, r, aud(z_d=[math.nan]*6), True), 'p44_invalid')
        self.assertEqual(A.decide(True, True, True, r, AUD, False), 'p44_fidelity_fail')
        self.assertEqual(A.decide(True, True, True, r, aud(cos=.8), True), 'p44_noisy')

    def test_audits_fail_closed(self):            # Pindaan 45 E5
        r = rows()
        for bad in ([], AUD + [AUD[0]], AUD[:-1] + [dict(AUD[0])], aud(z_d=[0.]*5), aud(g_norm=math.nan), aud(cos=math.nan)):
            self.assertEqual(A.decide(True, True, True, r, bad, True), 'p44_invalid')

    def test_minibatches_match_p40(self):
        from scripts import run_p40 as P40
        import numpy as np
        for s in A.SEEDS:
            for t in range(A.T):
                self.assertTrue(np.array_equal(A.minibatch(190_000, s, t), P40.minibatch(190_000, s, t)))


if __name__ == '__main__':
    unittest.main()
