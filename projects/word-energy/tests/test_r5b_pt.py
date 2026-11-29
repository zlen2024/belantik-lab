"""R5b fixtures: s=1 equals the R5 graph; scaled brute == scaled formula (k=1,2); swap acceptance formula; swap preserves the
product distribution (exact 2 replicas x 2 spins); degeneracy and constant-observable flags; round-trip counting;
decision table; a tiny PT run executes and records the cold slot."""
import itertools, sys, unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5b_pt as B, run_r5_thrml as R


class Ladder(unittest.TestCase):
    def test_s1_equals_r5_and_scaled_brute(self):
        p, _ = R.toy(); _, _, _, logZ = R.classical(p)
        for cues in ([3], [1, 7]):
            m = B.ladder(p, 1, cues); b, e, J = R.mapping(p, logZ, 1, cues)
            self.assertTrue(np.array_equal(m[0][0], b) and m[0][1] == e and np.array_equal(m[0][2], J))
            for s, (bs, es, Js, _) in zip(B.LADDER, m):
                q = B.scaled(p, s); f, P, _, _ = R.classical(q)
                self.assertAlmostEqual(R.brute_posterior(bs, es, Js), R.exact_posterior(f, P, 1, cues), places=12)
        self.assertNotEqual(B.ladder(p, 1, [3])[1][0][0], B.ladder(p, 1, [3])[0][0][0])        # Delta recomputed per replica


class Swap(unittest.TestCase):
    def test_accept_formula(self):
        self.assertAlmostEqual(float(B.accept_prob(1., 2., 3., .5)), float(np.exp(1 + 2 - 3 - .5)))
        self.assertEqual(float(B.accept_prob(3., 2., 1., .5)), 1.0)

    def test_swap_preserves_product_distribution(self):
        rng = np.random.default_rng(0); b = [rng.normal(size=2) for _ in range(2)]; J = [rng.normal(), rng.normal()]
        sts = [np.array(s, float) for s in itertools.product([-1, 1], repeat=2)]
        E = lambda r, s: -(b[r]@s + J[r]*s[0]*s[1]); Z = [sum(np.exp(-E(r, s)) for s in sts) for r in range(2)]
        pi = {(a, c): np.exp(-E(0, sts[a]))*np.exp(-E(1, sts[c]))/(Z[0]*Z[1]) for a in range(4) for c in range(4)}
        new = {k: 0. for k in pi}
        for (a, c), pr in pi.items():
            acc = float(B.accept_prob(E(0, sts[a]), E(1, sts[c]), E(0, sts[c]), E(1, sts[a])))
            new[(c, a)] += pr*acc; new[(a, c)] += pr*(1 - acc)
        for k in pi:
            self.assertAlmostEqual(new[k], pi[k], places=14)


class Diagnostics(unittest.TestCase):
    def test_degenerate_and_constant(self):
        st = B.stats_fc(np.zeros((32, 100))); self.assertTrue(st['degenerate'])
        r = {'kind': 'o1pt', **st, 'constant_observable': False}; self.assertEqual(B.classify(r), 'inconclusive_degenerate')
        x = np.random.default_rng(1).integers(0, 2, (32, 2000)).astype(float); st = B.stats_fc(x); self.assertFalse(st['degenerate'])
        self.assertEqual(B.classify({'kind': 'o2pt', **st, 'constant_observable': True}), 'constant_observable')

    def test_round_trips(self):
        rt = B.RoundTrips(1, 3)
        for lab in ([0, 1, 2], [1, 0, 2], [2, 1, 0], [0, 2, 1], [1, 2, 0], [0, 1, 2]):
            rt.update(np.array([lab]))
        # completed bottom->top->bottom cycles: id0 (t1->t3->t4), id1 (t2->t4->t5), id0 again (t4->t5->t6); id2 starts at top: no cycle
        self.assertEqual(int(rt.count[0]), 3)

    def test_decision(self):
        good = {'kind': 'o1pt', 'degenerate': False, 'rhat': 1.0, 'ess': 1000, 'constant_observable': False, 'value': .5, 'exact': .5, 'se_value': .01}
        self.assertEqual(B.decide_rule(False, [good]), 'pt_mapping_error')
        self.assertEqual(B.decide_rule(True, [good]), 'pt_matches_exact')
        self.assertEqual(B.decide_rule(True, [dict(good, ess=100)]), 'pt_not_converged')
        self.assertEqual(B.decide_rule(True, [dict(good, degenerate=True)]), 'pt_not_converged')
        self.assertEqual(B.decide_rule(True, [dict(good, value=.6)]), 'pt_mismatch')
        self.assertEqual(B.decide_rule(True, [good, dict(good, kind='o1base', ess=1)]), 'pt_matches_exact')


class TinyRun(unittest.TestCase):
    def test_pt_runs(self):
        import jax
        p, wins = R.toy(); w, cues = wins[0]
        x, ex = B.pt_run(B.ladder(p, w, cues), jax.random.key(0), np.random.default_rng(0), warm=3, n=5)
        self.assertEqual(x.shape, (B.C, 5)); self.assertEqual(len(ex['acceptance_per_edge']), 4); self.assertTrue(set(np.unique(x)) <= {0., 1.})


if __name__ == '__main__':
    unittest.main()
