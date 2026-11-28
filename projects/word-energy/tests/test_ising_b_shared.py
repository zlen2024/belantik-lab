"""Pindaan 16 fixtures: matched generator, portable optimiser equality, frozen decision table."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_ising_b_shared as H, run_ising_b as RB, build_sense_b_synthetic as S
from word_energy import shared_topics_training as T
from word_energy import ising_selector_b as IBm


class Generator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = H.GENS[0]; cls.ind = H.generate16(cls.g, 'independent'); cls.sh = H.generate16(cls.g, 'shared'); cls.base = S.generate(cls.g)

    def test_base_centers_identical_to_frozen_r3_generator(self):
        for D in (self.ind, self.sh):
            for split in ('train', 'eval'):
                n = len(self.base[f'{split}_center'])
                for k in ('center', 'cues', 'k', 'sense', 'doc'):
                    np.testing.assert_array_equal(D[f'{split}_{k}'][:n], self.base[f'{split}_{k}'])
            np.testing.assert_array_equal(D['true_dist'][:30], self.base['true_dist'])

    def test_sizes_matched(self):
        for D in (self.ind, self.sh):
            self.assertEqual(len(D['group']), 70); self.assertEqual(len(D['train_center']), 70*600); self.assertEqual(len(D['eval_center']), 70*300)
            for s in ('train', 'eval'):
                self.assertEqual(len(np.unique(D[f'{s}_doc'])), len(D[f'{s}_doc']))
            np.testing.assert_array_equal(np.bincount(D['train_center']), 600)
        for k in ('train_k', 'eval_k', 'group', 'true_prev', 'train_center', 'eval_center'):
            np.testing.assert_array_equal(self.ind[k], self.sh[k])          # only cue content of extra centers differs

    def test_sharing_mapping(self):
        for j in range(40):
            np.testing.assert_array_equal(self.sh['true_dist'][30 + j, 0], self.base['true_dist'][10 + j//2, j % 2])
            self.assertFalse(np.allclose(self.ind['true_dist'][30 + j, 0], self.base['true_dist'][10 + j//2, j % 2]))
        self.assertTrue(np.all(self.sh['group'][30:] == 3)); np.testing.assert_allclose(self.sh['true_dist'].sum(-1), 1)

    def test_pairs_identical_across_conditions(self):
        a, b = H.make_pairs(self.ind), H.make_pairs(self.sh)
        self.assertEqual(sorted(a), list(range(10, 30)))
        for w in a:
            np.testing.assert_array_equal(a[w][0], b[w][0]); np.testing.assert_array_equal(a[w][1][0], b[w][1][0])

    def test_deterministic_and_hash(self):
        self.assertEqual(H.data_hash(self.ind), H.data_hash(H.generate16(self.g, 'independent'))); self.assertNotEqual(H.data_hash(self.ind), H.data_hash(self.sh))


class Optimiser(unittest.TestCase):
    def test_portable_equals_frozen_optimise(self):
        D = S.generate(20261130); c, u = D['train_center'][:3000], D['train_cues'][:3000]
        f = IBm.make_functions(); p0 = IBm.init_params(17, 30, 300, 'IB2'); old = RB.UPDATES
        try:
            RB.UPDATES = 30; p1, h1 = RB.optimise(f, p0, c, u, 17, __import__('time').monotonic())
        finally:
            RB.UPDATES = old
        p2, h2 = T.optimise_portable(f, p0, c, u, 17, __import__('time').monotonic(), updates=30)
        np.testing.assert_array_equal(np.array(h1), np.array(h2))
        for k in p1:
            np.testing.assert_array_equal(np.asarray(p1[k]), np.asarray(p2[k]))
        self.assertEqual(T.UPDATES, 6000); self.assertGreater(T.peak_rss(), 0)


class Decision(unittest.TestCase):
    def cells(self, ind, sh, oracle=.99):
        return {(g, c): {'oracle': oracle, 'ib': (ind if c == 'independent' else sh)[i]} for i, g in enumerate(H.GENS) for c in H.CONDS}

    def test_table(self):
        thr = .5 + .5*(.99 - .5)                                   # .745
        lo, hi = [.62]*5, [.95]*5
        self.assertEqual(H.decide_rule(self.cells(lo, hi))[0], 'h_shared_supported')
        self.assertEqual(H.decide_rule(self.cells(lo, hi, oracle=.89))[0], 'generator_invalid')
        self.assertEqual(H.decide_rule(self.cells([.8]*3 + [.6]*2, hi))[0], 'independent_also_passes')
        self.assertEqual(H.decide_rule(self.cells(lo, [.70]*5))[0], 'sharing_helps_partially')   # +.08, gate not passed
        self.assertEqual(H.decide_rule(self.cells(lo, [.95]*4 + [.60]))[0], 'sharing_helps_partially')   # one negative delta
        self.assertEqual(H.decide_rule(self.cells(lo, [.64]*5))[0], 'h_shared_not_supported')
        self.assertEqual(H.decide_rule(self.cells(lo, [thr]*5))[0], 'h_shared_supported')       # gate is >=


if __name__ == '__main__':
    unittest.main()
