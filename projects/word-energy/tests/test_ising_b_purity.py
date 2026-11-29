"""Pindaan 17 fixtures: matched generator (only extra train_center differs), purity counts, frozen decision table."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_ising_b_purity as P, run_ising_b_shared as H, build_sense_b_synthetic as S
from word_energy.sense_gate_training import batches


class Generator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = P.GENS[0]; cls.D = {c: P.generate17(cls.g, c) for c in P.CONDS}; cls.base = S.generate(cls.g)

    def test_base_identical_to_r3(self):
        for D in self.D.values():
            for split in ('train', 'eval'):
                n = len(self.base[f'{split}_center'])
                for k in ('center', 'cues', 'k', 'sense', 'doc'):
                    np.testing.assert_array_equal(D[f'{split}_{k}'][:n], self.base[f'{split}_{k}'])
            np.testing.assert_array_equal(D['true_dist'][:30], self.base['true_dist'])

    def test_only_extra_train_center_differs(self):
        a = self.D['pure']; n0 = len(self.base['train_center'])
        for c in ('p75', 'mixed'):
            b = self.D[c]
            for k in ('train_cues', 'train_k', 'train_sense', 'train_doc'):
                np.testing.assert_array_equal(a[k], b[k])
            np.testing.assert_array_equal(a['train_center'][:n0], b['train_center'][:n0])
            self.assertFalse(np.array_equal(a['train_center'], b['train_center']))
            self.assertEqual(P.train_sha(a['train_center'], a['train_cues']) == P.train_sha(b['train_center'], b['train_cues']), False)

    def test_counts_and_purity(self):
        n0 = len(self.base['train_center'])
        for c, D in self.D.items():
            np.testing.assert_array_equal(np.bincount(D['train_center'], minlength=P.N_C), 600)
            m = P.PURITY[c]; ce, se = D['train_center'][n0:], D['train_sense'][n0:]
            for i in range(10):
                for r in range(4):
                    major = 0 if r < 2 else 1; s = se[ce == 30 + 4*i + r]
                    self.assertEqual(int((s == major).sum()), m); self.assertEqual(len(s), 600)
                # exposure per sense of word 10+i: 300 own + 1200 extra
                for sense in (0, 1):
                    own = int(((D['train_center'][:n0] == 10 + i) & (D['train_sense'][:n0] == sense)).sum())
                    ext = int(((ce >= 30 + 4*i) & (ce < 34 + 4*i) & (se == sense)).sum())
                    self.assertEqual(ext, 1200); self.assertGreater(own, 0)

    def test_extra_windows_follow_sense_distribution(self):
        D = self.D['pure']; n0 = len(self.base['train_center'])
        ce, cu = D['train_center'][n0:], D['train_cues'][n0:]
        for c in (30, 32):
            w, s = 10, (0 if c == 30 else 1); cues = cu[ce == c]; cues = cues[cues >= 0]
            emp = np.bincount(cues, minlength=S.N_CUES)/len(cues)
            self.assertLess(.5*np.abs(emp - self.base['true_dist'][w, s]).sum(), .2)
            self.assertGreater(.5*np.abs(emp - self.base['true_dist'][w, 1 - s]).sum(), .5)
        np.testing.assert_array_equal(D['true_dist'][30, 0], self.base['true_dist'][10, 0]); np.testing.assert_array_equal(D['true_dist'][32, 0], self.base['true_dist'][10, 1])

    def test_batches_and_pairs_identical(self):
        lens = {len(D['train_center']) for D in self.D.values()}; self.assertEqual(len(lens), 1)
        np.testing.assert_array_equal(batches(lens.pop(), 17, 50), batches(len(self.D['mixed']['train_center']), 17, 50))
        a = H.make_pairs(self.D['pure'])
        self.assertEqual(sorted(a), list(range(10, 30)))
        for c in ('p75', 'mixed'):
            b = H.make_pairs(self.D[c])
            for w in a:
                np.testing.assert_array_equal(a[w][0], b[w][0]); np.testing.assert_array_equal(a[w][1][0], b[w][1][0])
        self.assertTrue(np.all(self.D['pure']['group'][30:] == 3)); self.assertTrue(np.all(self.D['mixed']['group'][30:] == 4))

    def test_deterministic_and_hash(self):
        self.assertEqual(P.data_hash(self.D['mixed']), P.data_hash(P.generate17(self.g, 'mixed')))
        self.assertEqual(len({P.data_hash(D) for D in self.D.values()}), 3)


class Decision(unittest.TestCase):
    def cells(self, pure, mixed, oracle=.99):
        return {(g, c): {'oracle': oracle, 'ib': {'pure': pure, 'mixed': mixed, 'p75': mixed}[c][i]} for i, g in enumerate(P.GENS) for c in P.CONDS}

    def test_table(self):
        thr = .5 + .5*(.99 - .5)
        hi, lo = [.95]*5, [.62]*5
        self.assertEqual(P.decide_rule(self.cells(hi, lo))[0], 'purity_needed')
        self.assertEqual(P.decide_rule(self.cells(hi, lo, oracle=.89))[0], 'generator_invalid')
        self.assertEqual(P.decide_rule(self.cells([.95]*3 + [.6]*2, lo))[0], 'anchor_not_replicated')
        self.assertEqual(P.decide_rule(self.cells(hi, [.93]*5))[0], 'purity_not_needed')
        self.assertEqual(P.decide_rule(self.cells(hi, [.88]*5))[0], 'purity_helps_partially')          # mixed passes, delta .07
        self.assertEqual(P.decide_rule(self.cells(hi, [.62]*4 + [.97]))[0], 'purity_helps_partially')  # one negative delta
        self.assertEqual(P.decide_rule(self.cells(hi, [.97]*5))[0], 'purity_not_needed')                # |delta| .02
        self.assertEqual(P.decide_rule(self.cells([thr]*5, [.60]*5))[0], 'purity_needed')              # gate is >=
        self.assertEqual(P.decide_rule(self.cells(hi, [.70]*3 + [.95]*2))[0], 'purity_ambiguous')        # only 3/5 positive deltas


if __name__ == '__main__':
    unittest.main()
