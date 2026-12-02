"""The vectorised null kernel must agree with the per-trace reference code (chain_stats/stats_fc, scipy.binomtest)."""
import math, sys, unittest
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import g4_vec as V, run_r5b_pt as B


def scalar_rule_A(x, r):
    """Reference implementation of candidate rule A on one trace (loops, stats_fc, scipy.binomtest)."""
    st = B.stats_fc(x); N = x.size; m = st['mean']; minority = min(round(m*N), N - round(m*N)); lam = N*min(r, 1 - r)
    if st['degenerate']:
        p_dir = (1 - r)**V.C_CH if m == 0 else r**V.C_CH; p_deg = min(1., 2*p_dir)
        return (2, None) if (lam > 7 and p_deg >= V.ALPHA_STAR) else (1, p_deg)
    if minority < 5:
        return 2, None
    tau = max(1., N/st['ess'])
    if tau > V.TAU_MAX:
        return 3, None
    n_a = N/V.TAU_MAX
    if n_a*min(r, 1 - r) >= 20:
        z = (m - r)/math.sqrt(r*(1 - r)*V.TAU_MAX/N); return 0, math.erfc(abs(z)/math.sqrt(2))
    n = int(round(n_a)); K = int(round(m*N)); return 0, float(binomtest(min(n, max(0, (K + 2)//4)), n, r).pvalue)


class Kernel(unittest.TestCase):
    def test_chain_stats_and_rule_agree_with_reference(self):
        rng = np.random.default_rng(11); b = 1500
        r = np.concatenate([rng.choice([1e-4, 3e-4, .003, .01, .1, .5, .9, .999], b - 100), np.full(100, .002)]); rho = rng.choice([0., .2, .4, .55, .8], b)
        x = V.markov_batch(rng, r, rho); st = V.chain_stats_batch(x); out = V.rule_A(x, r)
        for i in range(b):
            ref = B.stats_fc(x[i])
            for k in ('mean', 'se', 'ess'):
                self.assertAlmostEqual(float(st[k][i]), ref[k], places=12)
            self.assertAlmostEqual(float(st['rhat'][i]), ref['rhat'], places=12) if np.isfinite(ref['rhat']) else self.assertTrue(np.isinf(st['rhat'][i]))
            self.assertEqual(bool(st['degenerate'][i]), ref['degenerate'])
            cls, p = scalar_rule_A(x[i], float(r[i])); self.assertEqual(int(out['cls'][i]), cls)
            if p is not None:
                self.assertAlmostEqual(float(out['p'][i]), p, delta=1e-9*max(1., abs(p)) + 1e-12*0 + 1e-12) if p > 1e-12 else self.assertLess(float(out['p'][i]), 1e-11)
        self.assertGreater(int((out['cls'] == 1).sum()), 0)       # degenerate traces were exercised
        self.assertGreater(int((out['cls'] == 3).sum()), 0)       # out-of-domain too

    def test_binomial_two_sided_matches_scipy(self):
        rng = np.random.default_rng(5); r = rng.choice([1e-4, 3e-4, .003, .01, .02, .024], 400); k = rng.integers(0, 40, 400)
        p = V.binom_two_sided_p(k, 800, r)
        for i in range(400):
            ref = float(binomtest(int(k[i]), 800, float(r[i])).pvalue)
            self.assertAlmostEqual(float(p[i]), ref, delta=1e-9*max(ref, 1e-300) + 1e-15)

    def test_terra_iid_counterexample_not_rejected(self):
        # 63 ones, r = .01, 32 chains: R2's estimated-tau normal test gives p = 3.6e-8; rule A (tau_max = 4) must not reject at alpha*
        x = np.zeros((1, 32, 100)); idx = np.random.default_rng(1).choice(3200, 63, replace=False); x.reshape(1, -1)[0, idx] = 1
        o = V.rule_A(x, np.array([.01])); self.assertEqual(int(o['cls'][0]), 0); self.assertGreater(float(o['p'][0]), 1e-3)


if __name__ == '__main__':
    unittest.main()
