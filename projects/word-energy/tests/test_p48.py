"""P48 decision table (fail-closed), thresholds, checkpoint fidelity."""
import math, sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_p48 as A


def rows(z=0., conv=True):
    return [{'seed': s, 't': t, 'post': pi, 'z': z, 'mean': .5, 'se': .01, 'rhat': 1., 'ess': 900., 'converged': conv} for (s, t, pi) in A.expected_keys()]


AUD = [{'seed': s, 't': t, 'z_d': [0.]*6, 'g_norm': 1., 'cos': .99} for s in A.SEEDS for t in range(A.T)]


def aud(**kw):
    return AUD[:-1] + [dict(AUD[-1], **kw)]


class Rules(unittest.TestCase):
    def test_thresholds(self):
        from scipy.stats import norm
        self.assertAlmostEqual(A.Z_POST, norm.isf(.005/(3*100*48)), places=2); self.assertAlmostEqual(A.Z_DIR, norm.isf(.005/(3*100*6)), places=2)
        self.assertEqual(len(A.expected_keys()), 14400); self.assertEqual(A.CHECKS[-1], A.T)

    def test_decide(self):
        r = rows()
        self.assertEqual(A.decide(True, True, True, r, AUD, True), 'p48_pass')
        self.assertEqual(A.decide(False, True, True, r, AUD, True), 'p48_invalid')
        self.assertEqual(A.decide(True, True, True, r, AUD[:-1], True), 'p48_invalid')
        self.assertEqual(A.decide(True, True, True, r, aud(g_norm=math.nan), True), 'p48_invalid')
        self.assertEqual(A.decide(True, True, True, rows(conv=False), AUD, True), 'p48_mixing_fail')
        self.assertEqual(A.decide(True, True, True, rows(5.0), AUD, True), 'p48_bias')
        self.assertEqual(A.decide(True, True, True, rows(4.9), AUD, True), 'p48_pass')
        self.assertEqual(A.decide(True, True, True, r, aud(z_d=[4.6] + [0.]*5), True), 'p48_bias')
        self.assertEqual(A.decide(True, True, True, r, AUD, False), 'p48_fidelity_fail')
        self.assertEqual(A.decide(True, True, True, r, aud(cos=.8), True), 'p48_noisy')
        self.assertTrue(A.rows_ok(r)); self.assertFalse(A.rows_ok(r[:-1]))

    def test_fidelity_checkpoints(self):
        iid = {c: {s: [1.]*10 for s in A.SEEDS} for c in A.CHECKS}
        ok = {c: {s: 3. for s in A.SEEDS} for c in A.CHECKS}
        self.assertTrue(A.fidelity_ok(ok, iid)[0])
        bad = {c: dict(v) for c, v in ok.items()}; bad[50][29] = 3.01; self.assertFalse(A.fidelity_ok(bad, iid)[0])
        miss = {c: v for c, v in ok.items() if c != 75}; self.assertFalse(A.fidelity_ok(miss, iid)[0])


if __name__ == '__main__':
    unittest.main()
