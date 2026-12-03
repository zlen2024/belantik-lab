import unittest

import numpy as np

from scripts import g4_dp_bound as D


class DPBound(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(D.M_TESTS, 86400)
        self.assertAlmostEqual(D.U_EFF, 1.157e-7, delta=1e-10)
        self.assertEqual(len(D.RHO_GRID), 9)

    def test_grid_has_mandatory_points(self):
        rs = D.r_grid()
        self.assertGreaterEqual(len(rs), 3000)
        for s in (.025, 1 - (D.ALPHA/2)**(1/32), 5/3200, D.R_LO, .5):
            self.assertIn(s, rs)
        self.assertIn(np.nextafter(.025, 0), rs)
        self.assertGreaterEqual(rs.min(), D.R_LO)

    def test_pmf_rho0_is_binomial(self):
        from scipy.stats import binom
        got = D.total_pmf(.03, 0.)
        want = binom.pmf(np.arange(D.N + 1), D.N, .03)
        np.testing.assert_allclose(got[50:150], want[50:150], rtol=1e-9)
        self.assertAlmostEqual(got.sum(), 1., places=9)

    def test_known_sup_matches_recorded_certificate(self):
        # Frozen section 0 / critic v4: margin about 5.4x at rho = .4 for r >= 1e-3, i.e. sup near 2.13e-8.
        rs = D.r_grid(200)
        Lm, Hm, mono, contig = D.interval_thresholds(rs)
        self.assertEqual((mono, contig), (0, 0))
        sup = D.certify_rho(rs, .4, Lm, Hm)['sup']
        self.assertLess(sup, D.U_EFF)
        self.assertGreater(sup, 5e-9)

    def test_interval_bound_dominates_points(self):
        rs = np.array([.0099, .01, .0101])
        Lm, Hm, _, _ = D.interval_thresholds(rs)
        sup = D.certify_rho(rs, .4, Lm, Hm)['sup']
        for r in np.linspace(.0099, .0101, 7):
            self.assertLessEqual(D.total_pmf(r, .4)[D.reject_mask(r)].sum(), sup)

    def test_fallback(self):
        ok = [{'rho': r, 'sup': 1e-8} for r in D.RHO_GRID]
        self.assertEqual(D.decide_rho_dom(ok), .4)
        bad = [dict(x, sup=1e-6 if x['rho'] == .4 else x['sup']) for x in ok]
        self.assertEqual(D.decide_rho_dom(bad), .35)
        self.assertIsNone(D.decide_rho_dom([dict(x, sup=float('nan')) for x in ok]))
        self.assertIsNone(D.decide_rho_dom([dict(x, sup=-1.) for x in ok]))
        self.assertIsNone(D.decide_rho_dom(ok[1:]))

    def test_parity_sample_points(self):
        rs = np.array([D.R_LO, 5/3200, np.nextafter(.025, 0), .025, .3957, .4, .5])
        res = D.run_parity(rs)
        self.assertTrue(res['ok'], res)

    def test_rule_is_not_mirror_symmetric_and_high_side_is_certified(self):
        self.assertFalse(np.array_equal(D.reject_mask(.02), D.reject_mask(.98)[::-1]))
        hi = D.mirror_grid(D.r_grid(200))          # coarser grids give a loose interval bound on both sides
        self.assertGreaterEqual(hi.min(), .5)
        self.assertLessEqual(hi.max(), 1 - D.R_LO)
        Lm, Hm, mono, contig = D.interval_thresholds(hi)
        self.assertEqual((mono, contig), (0, 0))
        self.assertLess(D.certify_rho(hi, .4, Lm, Hm)['sup'], D.U_EFF)
        self.assertTrue(D.run_parity(np.array([.98, 1 - .025, 1 - D.R_LO]))['ok'])

    def test_counts_cover_every_K(self):
        cnt = D.counts_for_K()
        np.testing.assert_array_equal(cnt.sum((1, 2)), np.arange(D.N + 1))
        self.assertLessEqual(cnt.max(), 50)
        np.testing.assert_array_equal(D.traces_from_counts(cnt[1234:1235]).sum(), 1234)


if __name__ == '__main__':
    unittest.main()
