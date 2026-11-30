"""P38 fixtures: key guard (F1), pw2 construction, decision table and learning gate (fail-closed) (F5)."""
import sys, unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_p38 as Q


def row(s, t, pi, **kw):
    return dict({'seed': s, 't': t, 'post': pi, 'z': 1., 'mean': .3, 'se': .01, 'rhat': 1.01, 'ess': 1000., 'converged': True}, **kw)


class Data(unittest.TestCase):
    def test_key_guard(self):
        g = Q.KeyGuard({'pw4_center': np.arange(3), 'eval_center': np.arange(3)})
        g['pw4_center']; self.assertEqual(g.read, ['pw4_center'])
        with self.assertRaises(PermissionError):
            g['eval_center']

    def test_pw2(self):
        rng = np.random.default_rng(0); n = 10_500
        D = {'pw4_center': rng.integers(0, 50, n), 'pw4_cues': np.concatenate([rng.integers(0, 50, (n, 2)), np.where(rng.random((n, 2)) < .5, -1, 7)], 1)}
        d, h = Q.make_pw2(D); self.assertEqual(len(d['dev_center']), Q.N_DEV); self.assertEqual(len(d['train_center']), n - Q.N_DEV)
        self.assertTrue((d['train_cues'][:, 2:] == -1).all() and (d['train_cues'][:, :2] >= 0).all())
        self.assertEqual(Q.make_pw2(D)[1], h)
        self.assertEqual(Q.subsets([4, 9]), [[4, 9], [9], [4]])
        np.testing.assert_allclose(Q.coef(2), [-.5, .25, .25, -.5, .25, .25])


class Rules(unittest.TestCase):
    def setUp(self):
        self.rows = [row(*k) for k in Q.expected_keys()]; self.aud = [{'g_norm': 1., 'z_d': [1., -1.], 'cos': .99}]
        self.ex = {s: -.1 for s in Q.SEEDS}

    def d(self, **kw):
        a = dict(fixtures_ok=True, integrity=True, cost_ok=True, dL_ex=self.ex, rows=self.rows, audits=self.aud, learn_pass=True); a.update(kw)
        return Q.decide(**a)

    def test_table(self):
        self.assertTrue(Q.rows_ok(self.rows)); self.assertFalse(Q.rows_ok(self.rows[:-1])); self.assertFalse(Q.rows_ok(self.rows + self.rows[:1]))
        self.assertFalse(Q.rows_ok(self.rows[:-1] + [dict(self.rows[-1], se=0.)]))
        self.assertEqual(self.d(), 'p38_pass')
        for kw in ({'fixtures_ok': False}, {'integrity': False}, {'cost_ok': False}, {'dL_ex': {**self.ex, 17: 0.}}):
            self.assertEqual(self.d(**kw), 'p38_invalid')
        last = self.rows[-1]
        self.assertEqual(self.d(rows=self.rows[:-1] + [dict(last, converged=False)]), 'p38_mixing_fail')
        self.assertEqual(self.d(rows=self.rows[:-1] + [dict(last, z=4.7)]), 'p38_bias')
        self.assertEqual(self.d(rows=self.rows[:-1] + [dict(last, z=4.5)]), 'p38_pass')
        self.assertEqual(self.d(audits=[{'g_norm': 1., 'z_d': [4.2], 'cos': .99}]), 'p38_bias')
        self.assertEqual(self.d(audits=[{'g_norm': 1., 'z_d': [float('nan')], 'cos': .99}]), 'p38_bias')
        self.assertEqual(self.d(learn_pass=False), 'p38_learning_fail')
        self.assertEqual(self.d(audits=[{'g_norm': 1., 'z_d': [1.], 'cos': .5}]), 'p38_noisy')
        self.assertEqual(self.d(audits=[{'g_norm': 1e-4, 'z_d': [1.], 'cos': .5}]), 'p38_pass')

    def test_learning(self):
        ex = {17: -.1, 29: -.2, 43: -.15}; iid = {17: -.101, 29: -.199, 43: -.15}
        ok, per, tol = Q.learning_ok(ex, {17: -.105, 29: -.19, 43: -.15}, iid); self.assertTrue(ok)
        self.assertAlmostEqual(tol[17], .01 + 3*float(np.std([-.001, .001, 0.], ddof=1)))
        ok, per, _ = Q.learning_ok(ex, {17: -.05, 29: -.2, 43: -.15}, iid); self.assertFalse(ok); self.assertFalse(per[17])
        ok, _, _ = Q.learning_ok(ex, {17: -.1, 29: -.2}, iid); self.assertFalse(ok)

    def test_iid_and_dirs(self):
        r = np.array([.2, .7]); a, se = Q.iid_post(r, 17, 3); b, _ = Q.iid_post(r, 17, 3); np.testing.assert_array_equal(a, b)
        self.assertTrue(np.allclose(se, np.sqrt(r*(1 - r)/Q.M_IID))); D = Q.directions(7); self.assertTrue(np.allclose(np.linalg.norm(D, axis=1), 1))


if __name__ == '__main__':
    unittest.main()
