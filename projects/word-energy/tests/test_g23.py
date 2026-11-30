"""G2/G3 fixtures: decision tables (fail-closed), gradient assembly linearity, MCSE propagation."""
import math, sys, unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_g2 as G2, run_g3 as G3, g23_common as C


def prow(pi, **kw):
    return dict({'post': pi, 'z': 1., 'mean': .3, 'se': .01, 'rhat': 1.01, 'ess': 1000., 'converged': True}, **kw)


class G2Rules(unittest.TestCase):
    def test_pilot(self):
        rows = [prow(i) for i in range(48)]
        self.assertTrue(G2.pilot_ok(rows, 48))
        self.assertFalse(G2.pilot_ok(rows[:-1], 48))
        self.assertFalse(G2.pilot_ok(rows[:-1] + rows[:1], 48))
        self.assertFalse(G2.pilot_ok(rows[:-1] + [prow(47, z=float('nan'))], 48))
        self.assertFalse(G2.pilot_ok(rows[:-1] + [prow(47, se=0.)], 48))
        self.assertFalse(G2.pilot_ok(rows[:-1] + [prow(47, z=4.5)], 48))
        self.assertFalse(G2.pilot_ok(rows[:-1] + [prow(47, converged=False)], 48))
        self.assertEqual(G2.decide({'a': True, 'b': False}), ('g2_fail', ['b']))
        self.assertEqual(G2.decide({'a': True}), ('g2_pass', []))


def fake_gs(B=2, dim=4, seed=0):
    rng = np.random.default_rng(seed); return [[rng.normal(size=(2, dim)) for _ in range(3)] for _ in range(B)]


class G3Math(unittest.TestCase):
    def test_linearity_and_mcse(self):
        Gs = fake_gs(); r = np.full(6, .4); rh = r + np.array([.01, -.02, .03, 0., .05, -.01])
        err = G3.assemble(Gs, rh) - G3.assemble(Gs, r); c = G3.coef(2)
        lin = sum(c[j]*(rh[3*i + j] - r[3*i + j])*(Gs[i][j][0] - Gs[i][j][1]) for i in range(2) for j in range(3))
        self.assertTrue(np.allclose(err, lin, atol=1e-15))
        d = np.eye(4)[0]; se = np.full(6, .1)
        ref = math.sqrt(sum((c[j]*.1*(Gs[i][j][0] - Gs[i][j][1])[0])**2 for i in range(2) for j in range(3)))
        self.assertAlmostEqual(G3.mcse_dir(Gs, se, d), ref, places=14)

    def test_iid_unbiased(self):
        Gs = fake_gs(B=1, dim=3, seed=1); r = np.array([.2, .6, .9]); g = G3.assemble(Gs, r); d = np.ones(3)/math.sqrt(3); zs = []
        for s in range(200):
            rh, se = G3.iid_post(r, s, 1, 0); zs.append(float((G3.assemble(Gs, rh) - g)@d)/G3.mcse_dir(Gs, se, d))
        self.assertLess(abs(np.mean(zs)), 4/math.sqrt(200)); self.assertLess(abs(np.std(zs) - 1), .2)


def grow(phase, seed, t, pi, **kw):
    return dict(prow(pi), phase=phase, seed=seed, t=t, **kw)


class G3Rules(unittest.TestCase):
    def setUp(self):
        self.rows = [grow(*k) for k in G3.expected_keys()]; self.aud = [{'g_norm': 1., 'z_d': [1., -1.], 'cos': .99}]

    def d(self, **kw):
        a = dict(g2_pass=True, lean_ok=True, integrity=True, dL_exact=-1., cost_ok=True, rows=self.rows, audits=self.aud, learn_pass=True); a.update(kw)
        return G3.decide(**a)

    def test_table(self):
        self.assertTrue(G3.rows_ok(self.rows, G3.expected_keys()))
        self.assertFalse(G3.rows_ok(self.rows[:-1], G3.expected_keys()))
        self.assertFalse(G3.rows_ok(self.rows + self.rows[:1], G3.expected_keys()))
        self.assertFalse(G3.rows_ok(self.rows[:-1] + [dict(self.rows[-1], se=0.)], G3.expected_keys()))
        self.assertEqual(self.d(), 'g3_pass')
        for kw in ({'g2_pass': False}, {'lean_ok': False}, {'integrity': False}, {'cost_ok': False}, {'dL_exact': 0.}):
            self.assertEqual(self.d(**kw), 'g3_invalid')
        self.assertEqual(self.d(rows=self.rows[:-1] + [dict(self.rows[-1], converged=False)]), 'g3_mixing_fail')
        self.assertEqual(self.d(rows=self.rows[:-1] + [dict(self.rows[-1], z=-4.2)]), 'g3_bias')
        self.assertEqual(self.d(audits=[{'g_norm': 1., 'z_d': [4.5], 'cos': .99}]), 'g3_bias')
        self.assertEqual(self.d(audits=[{'g_norm': 1., 'z_d': [float('nan')], 'cos': .99}]), 'g3_bias')
        self.assertEqual(self.d(learn_pass=False), 'g3_learning_fail')
        self.assertEqual(self.d(audits=[{'g_norm': 1., 'z_d': [1.], 'cos': .5}]), 'g3_noisy')
        self.assertEqual(self.d(audits=[{'g_norm': 1e-4, 'z_d': [1.], 'cos': .5}]), 'g3_pass')

    def test_learning(self):
        ok, per, tol = G3.learning_ok(4., -1., {1: -.95, 2: -1.05, 3: -1.}, [-1., -1.01, -.99])
        self.assertTrue(ok); self.assertAlmostEqual(tol, .1 + 3*.01)
        ok, per, _ = G3.learning_ok(4., -1., {1: -.5, 2: -1., 3: -1.}, [-1., -1.01, -.99]); self.assertFalse(ok); self.assertFalse(per[1])
        ok, _, _ = G3.learning_ok(4., -1., {1: .01, 2: -1., 3: -1.}, [-1., -1.01, -.99]); self.assertFalse(ok)


if __name__ == '__main__':
    unittest.main()
