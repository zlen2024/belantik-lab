"""JAX counts-based kernel must agree with the NumPy kernel (itself checked against the per-trace reference) on identical traces."""
import sys, unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import g4_vec as V, g4_vec_jax as J
import jax.numpy as jnp


def to_counts(x):
    return np.stack([x[:, :, :50].sum(2), x[:, :, 50:].sum(2)], axis=2).astype(np.int32)


class Agree(unittest.TestCase):
    def test_stats_and_rule_on_identical_traces(self):
        rng = np.random.default_rng(21); b = 3000
        r = np.concatenate([rng.choice([1e-4, 3e-4, .003, .01, .02, .1, .5, .9, .999], b - 200), np.full(200, .002)]); rho = rng.choice([0., .2, .4, .55, .8], b)
        x = V.markov_batch(rng, r, rho); cnt = to_counts(x); st_np = V.chain_stats_batch(x); st_j = {k: np.asarray(v) for k, v in J.stats_from_counts(jnp.asarray(cnt)).items()}
        for k in ('mean', 'se', 'ess'):
            np.testing.assert_allclose(st_j[k], st_np[k], rtol=1e-11, atol=1e-14)
        fin = np.isfinite(st_np['rhat']); np.testing.assert_allclose(st_j['rhat'][fin], st_np['rhat'][fin], rtol=1e-11); self.assertTrue(np.array_equal(np.isinf(st_j['rhat']), np.isinf(st_np['rhat'])))
        self.assertTrue(np.array_equal(st_j['degenerate'], st_np['degenerate']))
        o = V.rule_A(x, r); cls, p = J.rule_A_from_counts(jnp.asarray(cnt), jnp.asarray(r))
        self.assertTrue(np.array_equal(cls, o['cls'])); both = ~np.isnan(o['p']); self.assertTrue(np.array_equal(both, ~np.isnan(p)))
        np.testing.assert_allclose(p[both], o['p'][both], rtol=1e-8, atol=1e-14)
        self.assertGreater(int((cls == 1).sum()), 0); self.assertGreater(int((cls == 3).sum()), 0); self.assertGreater(int((cls == 2).sum()), 0)

    def test_simulator_matches_numpy_distribution(self):
        import jax
        b = 40000; r = np.full(b, .1); rho = np.full(b, .4); cnt = np.asarray(J._sim(jax.random.key(3), jnp.asarray(r), jnp.asarray(rho)))
        x = V.markov_batch(np.random.default_rng(3), r[:20000], rho[:20000]); cn = to_counts(x)
        self.assertAlmostEqual(cnt.mean()/50., cn.mean()/50., delta=.02)            # same per-half count mean (about 5 ones)
        self.assertAlmostEqual(cnt.sum(2).std()/cn.sum(2).std(), 1., delta=.03)     # same per-chain dispersion (autocorrelation)
        self.assertAlmostEqual(float((cnt.sum((1, 2)) == 0).mean()), float((cn.sum((1, 2)) == 0).mean()), delta=.002)


if __name__ == '__main__':
    unittest.main()
