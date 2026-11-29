"""D19b fixtures: thirds disjoint/cover, three-way r identity, within-article permutation, injection removal, no eval_* access, gate table."""
import sys, unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import measure_anchor_contrast3 as M3


class Thirds(unittest.TestCase):
    def test_disjoint_and_cover(self):
        docs = np.arange(270).repeat(2); sp = M3.thirds(docs)
        self.assertEqual(len(sp), 20)
        for a, b, c in sp:
            self.assertFalse(a & b or a & c or b & c); self.assertEqual(len(a | b | c), 270); self.assertEqual((len(a), len(b), len(c)), (90, 90, 90))
        self.assertEqual(M3.thirds(docs)[5], sp[5])


class Identity(unittest.TestCase):
    def test_three_way_r(self):
        rng = np.random.default_rng(0); P0, P1 = rng.dirichlet(np.ones(40)), rng.dirichlet(np.ones(40))
        Pc = np.stack([P0, P1] + [p*P0 + (1 - p)*P1 for p in (.75, .5, .25)] + [rng.dirichlet(np.ones(40))])
        D = (P0 + .3*rng.dirichlet(np.ones(40)), P1)                # direction third differs from E but stays correlated
        r = M3.direction(Pc, Pc, (P0, P1), D, (P0, P1))
        np.testing.assert_allclose(r['rE'][:5], [1, -1, .5, 0, -.5], atol=1e-12)
        self.assertEqual((r['c0'], r['c1']), (0, 1)); self.assertAlmostEqual(r['R'], 1., places=12); self.assertTrue(r['valid'])

    def test_invalid_when_direction_orthogonal(self):
        e = np.eye(4); r = M3.direction(e, e, (e[0], e[1]), (e[2], e[3]), (e[0], e[1])); self.assertFalse(r['valid'])


class Null(unittest.TestCase):
    def test_within_article_keeps_counts(self):
        rng = np.random.default_rng(1); wd = rng.integers(0, 15, 400); wo = rng.integers(0, 2, 400)
        p = M3.within_article_perm(wo, wd, np.random.default_rng(2))
        for d in np.unique(wd):
            self.assertEqual(int(wo[wd == d].sum()), int(p[wd == d].sum()))
        self.assertFalse(np.array_equal(p, wo))

    def test_mixed_fraction_and_clustered_labels(self):
        wd = np.array([0, 0, 1, 1, 2]); wo = np.array([0, 1, 0, 0, 1]); self.assertAlmostEqual(M3.mixed_fraction(wo, wd), .4)
        lab = M3.article_clustered_labels(np.arange(50).repeat(4), .5, np.random.default_rng(0))
        self.assertTrue(all(len(np.unique(lab[k*4:(k + 1)*4])) == 1 for k in range(50))); self.assertAlmostEqual(M3.mixed_fraction(lab, np.arange(50).repeat(4)), 0.)


class Injection(unittest.TestCase):
    def test_injection_removed_from_all_thirds(self):
        rng = np.random.default_rng(3); V = 30; n = 3000; wd = rng.integers(0, 270, n); wo = rng.integers(0, 2, n)
        wq = np.where(wo[:, None] == 0, rng.integers(0, 15, (n, 4)), rng.integers(15, 30, (n, 4)))
        center = rng.integers(0, 40, 20000); cues = rng.integers(0, V, (20000, 4)); doc = rng.integers(0, 270, 20000)
        splits, Mt, cand = M3.prepare(center, cues, doc, [], 40, V); splits, Mt, cand = splits[:2], Mt[:2], cand[:2]
        calls = []; orig = M3.M.counts
        M3.M.counts = lambda c, V_: (calls.append(len(c)), orig(c, V_))[1]
        try:
            out = M3.score_target(Mt, cand, wq, wo, wd, splits, V, np.random.default_rng(0), 'pure')
        finally:
            M3.M.counts = orig
        self.assertEqual(calls.count(M3.N_INJ), 2*3*2)                       # 2 injected centers x 3 thirds x 2 splits, 40 windows each
        self.assertGreater(out['inj_scale'], .7)                              # separable toy: pure injection reads near 1

    def test_no_eval_keys_accessed(self):
        src = (ROOT/'scripts/measure_anchor_contrast3.py').read_text()
        self.assertNotIn("'eval_", src); self.assertNotIn('"eval_', src)


class Gate(unittest.TestCase):
    def setUp(self):
        self.ok = {'n_eligible': 12, 'inj': {'pure': 1., 'p75': .5, 'mixed': 0.}, 'sel_gap_pure': .05}
        self.ctrl = {'plain': [{'informative': True, 'detected_article': False}]*9, 'clustered': [{'informative': False, 'detected_article': False}]*9}

    def run_(self, syn=(1., 0.), strata=None, ctrl=None):
        return M3.gate_rule({'pure': syn[0], 'mixed': syn[1]}, strata or {s: dict(self.ok) for s in ('a', 'b', 'c')}, ctrl or self.ctrl)[0]

    def test_table(self):
        self.assertEqual(self.run_(syn=(.5, 0.)), 'alat_tidak_sah_sintetik')
        bad = {'plain': [{'informative': True, 'detected_article': True}]*3 + [{'informative': True, 'detected_article': False}]*6, 'clustered': self.ctrl['clustered']}
        self.assertEqual(self.run_(ctrl=bad), 'alat_tidak_sah_kawalan')
        unc = {s: {**self.ok, 'inj': {'pure': .4, 'p75': .5, 'mixed': 0.}} for s in 'abc'}; self.assertEqual(self.run_(strata=unc), 'alat_tidak_terkalibrasi')
        bia = {s: {**self.ok, 'sel_gap_pure': .4} for s in 'abc'}; self.assertEqual(self.run_(strata=bia), 'alat_masih_bias_pemilihan')
        low = {s: {**self.ok, 'n_eligible': 8} for s in 'abc'}; self.assertEqual(self.run_(strata=low), 'liputan_rendah')
        self.assertEqual(self.run_(), 'alat_sah')


if __name__ == '__main__':
    unittest.main()
