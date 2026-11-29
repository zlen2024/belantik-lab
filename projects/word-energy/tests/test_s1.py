"""S1 fixtures: selection rule (exclusions, prevalence 40-60%, tertiles, no word reuse, hardest first), difficulty, paired delta,
decision table (incl. NaN and below-minimum eligibility)."""
import math, sys, unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_s1 as S


class Selection(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0); self.V = 200; self.counts = rng.integers(150, 600, self.V)
        v = rng.normal(size=(self.V, 8)); self.vecs = v/np.linalg.norm(v, axis=1, keepdims=True)

    def test_rules(self):
        excl = {40, 41, 42}
        pairs, ctrls, meta = S.select_v4(self.counts, self.vecs, excl, np.random.default_rng(1), per_tertile=5, n_controls=4)
        words = [w for p in pairs for w in (p['a'], p['b'])] + [c['a'] for c in ctrls]
        self.assertEqual(len(words), len(set(words))); self.assertFalse(set(words) & excl); self.assertTrue(all(w >= 30 and self.counts[w] >= 200 for w in words))
        for p in pairs:
            self.assertTrue(.40 <= p['r_train'] <= .60 and self.counts[p['a']] >= self.counts[p['b']])
            self.assertAlmostEqual(p['difficulty_d'], 1 - self.vecs[p['a']]@self.vecs[p['b']])
        q1, q2 = meta['tertile_cuts']
        for p in pairs:
            self.assertEqual(p['tertile'], 'sukar' if p['difficulty_d'] <= q1 else 'sederhana' if p['difficulty_d'] <= q2 else 'mudah')
        self.assertEqual([sum(p['tertile'] == t for p in pairs) for t in ('sukar', 'sederhana', 'mudah')], [5, 5, 5]); self.assertEqual(len(ctrls), 4)

    def test_valid_pairs_prevalence(self):
        c = np.zeros(10, int); c[[1, 2, 3]] = [100, 140, 300]
        vp = S.valid_pairs(c, [1, 2, 3]); self.assertEqual([(a, b) for a, b, _ in vp], [(2, 1)])     # 140/240=.583 ok; 300/400 and 300/440 out


class Decision(unittest.TestCase):
    def test_delta(self):
        rows = [{'auc_IB2_bal': .6 + .001*i, 'auc_B2_bal': .58} for i in range(30)]; m, ci = S.paired_delta(rows)
        self.assertAlmostEqual(m, .02 + .001*14.5); self.assertTrue(ci[0] > 0)

    def test_table(self):
        ok, no = {'pass': True}, {'pass': False}; D = S.decide_rule
        self.assertEqual(D(False, 36, ok, ok, .0, [-.01, .01]), 'benchmark_invalid'); self.assertEqual(D(True, 23, ok, ok, .0, [-.01, .01]), 'benchmark_invalid')
        self.assertEqual(D(True, 36, ok, ok, float('nan'), [-.01, .01]), 'benchmark_invalid')
        self.assertEqual(D(True, 36, no, ok, .0, [-.01, .01]), 'models_not_above_null')
        self.assertEqual(D(True, 36, ok, ok, .03, [.01, .05]), 'ib_advantage'); self.assertEqual(D(True, 36, ok, ok, -.03, [-.05, -.01]), 'b2_advantage')
        self.assertEqual(D(True, 36, ok, ok, .0, [-.015, .015]), 'ib_b2_equivalent'); self.assertEqual(D(True, 36, ok, ok, .01, [-.01, .03]), 'ib_b2_inconclusive')
        self.assertEqual(D(True, 36, ok, ok, .015, [.005, .025]), 'ib_b2_inconclusive')   # LB > 0 but mean < margin and CI not within margin


if __name__ == '__main__':
    unittest.main()
