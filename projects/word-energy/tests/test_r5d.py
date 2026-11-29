"""R5d fixtures: exact conditional leaf starts (chi-square vs P(u|h)), h and leaves before the first free step, one-sweep h
groups differ, measurability, interval/decision branches, excursion counting, two-state stationarity, verdict order
(empty, NaN, duplicate, seed uniqueness)."""
import math, sys, unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5d as D, run_r5_thrml as R, run_r5b_pt as B


class Starts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.wins = R.toy(); _, _, _, logZ = R.classical(cls.p); w, cues = cls.wins[3]; cls.k = len(cues)
        cls.b, cls.e, cls.J = R.mapping(cls.p, logZ, w, cues)

    def test_leaf_draw_matches_exact_conditional(self):
        from scipy.stats import chisquare
        f, Jint = D.leaf_fields(self.b, self.J, self.k, 1.)[1]; lw = D.S6@f + D.P6@Jint; p = np.exp(lw - lw.max()); p /= p.sum()
        x = D.draw_leaves(f, Jint, np.random.default_rng(0), 200000); idx = ((x > 0)*(1 << np.arange(6))).sum(1)
        obs = np.bincount(idx, minlength=64); keep = p*200000 >= 5
        self.assertGreater(chisquare(obs[keep], p[keep]*200000*obs[keep].sum()/(p[keep]*200000).sum())[1], 1e-3)

    def test_init_structure(self):
        init = D.conditional_init(self.b, self.J, self.k, np.random.default_rng(1))
        self.assertEqual(len(init), 7); self.assertTrue(init[0][:16, 0].all() and not init[0][16:, 0].any())
        self.assertEqual(init[1].shape, (32, self.k))

    def test_one_sweep_groups_differ(self):
        import jax
        x, _ = D.base_run(self.b, self.e, self.J, self.k, jax.random.key(3), np.random.default_rng(3), (1, 1, 1))
        self.assertGreater(abs(x[:16, 0].mean() - x[16:, 0].mean()), .3)   # R5c overwrite gave .867 vs .852


class Measurement(unittest.TestCase):
    def test_measurable(self):
        self.assertTrue(D.measurable(50/64000)); self.assertFalse(D.measurable(49/64000)); self.assertTrue(D.measurable(1 - 51/64000))

    def test_minority_stats(self):
        x = np.zeros((32, 10)); x[0, 2:4] = 1; x[0, 6] = 1; x[1, 8:] = 1
        s = D.minority_stats(x, .1); self.assertEqual((s['minority_readouts'], s['ensembles_with_minority'], s['complete_excursions']), (5, 2, 2))

    def test_decisions(self):
        mstat = {'complete_excursions': 100, 'ensembles_with_minority': 32}
        cm = np.full(32, .3) + np.random.default_rng(0).normal(0, .002, 32)
        self.assertEqual(D.window_decision(cm, .3, .001, 1.0, mstat)['decision'], 'pass_equivalent')
        self.assertEqual(D.window_decision(np.full(32, .6) + np.random.default_rng(1).normal(0, .002, 32), .3, .001, 1.0, mstat)['decision'], 'fail_outside')
        self.assertEqual(D.window_decision(cm, .3, .001, 1.2, mstat)['decision'], 'inconclusive')
        self.assertEqual(D.window_decision(cm, .3, .001, 1.0, {'complete_excursions': 5, 'ensembles_with_minority': 32})['decision'], 'inconclusive')
        self.assertEqual(D.window_decision(np.random.default_rng(2).uniform(0, 1, 32), .3, .001, 1.0, mstat)['decision'], 'inconclusive')

    def test_zero_interval_is_inconclusive(self):
        mstat = {'complete_excursions': 100, 'ensembles_with_minority': 32}
        self.assertEqual(D.window_decision(np.zeros(32), .01, .001, 1.0, mstat)['decision'], 'inconclusive')
        self.assertEqual(D.window_decision(np.ones(32), .99, .001, 1.0, mstat)['decision'], 'inconclusive')

    def test_two_state_stationary(self):
        x = D.two_state(.1, 10, 20, np.random.default_rng(0)); self.assertAlmostEqual(float(x.mean()), .1, delta=.01)


class Verdict(unittest.TestCase):
    def rows(self, n=2, **kw):
        out = []
        for g in range(n):
            for a in D.ARMS:
                r = {'grid_index': g, 'arm': a, 'seed_key': [26, g, D.ARMS.index(a), 0], 'exact': .3, 'chain_means': list(np.full(32, .3) + np.random.default_rng(g).normal(0, .002, 32)),
                     'rhat': 1.0, 'complete_excursions': 100, 'ensembles_with_minority': 32}; r.update(kw); out.append(r)
        return out

    def test_order(self):
        V = lambda rows, k1=True, k2=True, m=True: D.verdict(m, rows, 2, k1, k2, .001)[0]
        self.assertEqual(V(self.rows()), 'pt_equivalent_realistic')
        self.assertEqual(V([]), 'invalid_run')
        self.assertEqual(V(self.rows(exact=float('nan'))), 'invalid_run')
        self.assertEqual(V(self.rows() + self.rows()[:1]), 'invalid_run')
        rows = self.rows(); rows[1]['seed_key'] = rows[0]['seed_key']; self.assertEqual(V(rows), 'invalid_run')
        self.assertEqual(V(self.rows(), m=False), 'invalid_run')
        self.assertEqual(V(self.rows(), k1=False), 'measurement_not_calibrated')
        self.assertEqual(V(self.rows(exact=.15)), 'pt_bias_detected')
        self.assertEqual(V(self.rows(rhat=1.2)), 'pt_inconclusive_realistic')


if __name__ == '__main__':
    unittest.main()
