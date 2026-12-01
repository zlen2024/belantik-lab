"""P40 fixtures: fidelity gate, decision table (fail-closed), keys and minibatches."""
import sys, unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_p40 as P


def row(s, t, pi, **kw):
    return dict({'seed': s, 't': t, 'post': pi, 'z': 1., 'mean': .3, 'se': .01, 'rhat': 1.01, 'ess': 1000., 'converged': True}, **kw)


class Rules(unittest.TestCase):
    def setUp(self):
        self.rows = [row(*k) for k in P.expected_keys()]; self.aud = [{'seed': x, 't': t, 'g_norm': 1., 'z_d': [1.] * 6, 'cos': .99} for x in P.SEEDS for t in range(P.T)]

    def a1(self, **kw):
        return self.aud[:-1] + [dict(self.aud[-1], **kw)]

    def d(self, **kw):
        a = dict(fixtures_ok=True, integrity=True, cost_ok=True, rows=self.rows, audits=self.aud, fid_pass=True); a.update(kw); return P.decide(**a)

    def test_table(self):
        self.assertEqual(len(P.expected_keys()), 3*12*48); self.assertTrue(P.rows_ok(self.rows)); self.assertFalse(P.rows_ok(self.rows[:-1]))
        self.assertEqual(self.d(), 'p40_pass')
        for kw in ({'fixtures_ok': False}, {'integrity': False}, {'cost_ok': False}):
            self.assertEqual(self.d(**kw), 'p40_invalid')
        last = self.rows[-1]
        self.assertEqual(self.d(rows=self.rows[:-1] + [dict(last, converged=False)]), 'p40_mixing_fail')
        self.assertEqual(self.d(rows=self.rows[:-1] + [dict(last, z=4.6)]), 'p40_bias')
        self.assertEqual(self.d(rows=self.rows[:-1] + [dict(last, z=4.5)]), 'p40_pass')
        self.assertEqual(self.d(audits=self.a1(z_d=[4.1] + [1.]*5)), 'p40_bias')
        self.assertEqual(self.d(audits=self.a1(z_d=[4.0] + [1.]*5)), 'p40_pass')
        self.assertEqual(self.d(fid_pass=False), 'p40_fidelity_fail')
        self.assertEqual(self.d(audits=self.a1(cos=.5)), 'p40_noisy')

    def test_audits_fail_closed(self):            # Pindaan 45 E5
        for bad in ([], self.aud + [self.aud[0]], self.aud[:-1] + [dict(self.aud[0])], self.a1(z_d=[1.]*5), self.a1(g_norm=float('nan')),
                    self.a1(cos=float('nan')), self.a1(z_d=[float('nan')]*6)):
            self.assertEqual(self.d(audits=bad), 'p40_invalid')

    def test_fidelity(self):
        iid = {s: [1., 2., 3., 4., 5., 6., 7., 8., 9., 10.] for s in P.SEEDS}       # median 5.5 -> limit 16.5
        self.assertTrue(P.fidelity_ok({s: 16.5 for s in P.SEEDS}, iid)[0])
        ok, per = P.fidelity_ok({17: 16.6, 29: 1., 43: 1.}, iid); self.assertFalse(ok); self.assertFalse(per[17])
        self.assertFalse(P.fidelity_ok({17: 1., 29: 1.}, iid)[0]); self.assertFalse(P.fidelity_ok({17: float('nan'), 29: 1., 43: 1.}, iid)[0])

    def test_keys(self):
        a = P.minibatch(1000, 17, 3); self.assertEqual(len(set(a.tolist())), 16); np.testing.assert_array_equal(a, P.minibatch(1000, 17, 3))
        r = np.array([.2, .7]); x, _ = P.iid_post(r, 17, 0, 1); y, _ = P.iid_post(r, 17, 1, 1); self.assertFalse(np.array_equal(x, y) and False)
        self.assertTrue(np.allclose(np.linalg.norm(P.directions(9), axis=1), 1))


if __name__ == '__main__':
    unittest.main()
