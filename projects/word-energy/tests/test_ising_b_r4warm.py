"""Pindaan 22 fixtures (with erratum P22.5): decision table; training path uses optimise_sched with WARM=3000; loaders decompress only the
named keys (no gate_*), identity check is fail-closed (missing group, NaN, mismatch), no unpinned checkpoint loading. No real split is read."""
import ast, sys, tempfile, unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_ising_b_r4warm as R
from word_energy import prior_schedule as PS
from word_energy.text8_development import sha_array

SRC = (ROOT/'scripts/run_ising_b_r4warm.py').read_text()


class Decision(unittest.TestCase):
    def test_table(self):
        ok, no = {'pass': True}, {'pass': False}
        self.assertEqual(R.decide_rule(False, ok, .01, .05, .03), 'evaluator_mismatch')
        self.assertEqual(R.decide_rule(True, no, .01, .05, .03), 'warm_breaks_r4')
        self.assertEqual(R.decide_rule(True, ok, .005, .05, .025), 'warm_helps_r4')
        self.assertEqual(R.decide_rule(True, ok, .005, .03, .015), 'warm_r4_inconclusive')   # L > 0 but m < .02 and U >= .03
        self.assertEqual(R.decide_rule(True, ok, -.05, -.001, -.02), 'warm_hurts_r4')
        self.assertEqual(R.decide_rule(True, ok, -.02, .02, 0.), 'warm_equivalent_r4')
        self.assertEqual(R.decide_rule(True, ok, -.04, .05, 0.), 'warm_r4_inconclusive')


class Path_(unittest.TestCase):
    def test_uses_scheduled_optimiser_with_warm_3000_and_900s(self):
        self.assertEqual(PS.WARM, 3000); self.assertEqual(R.TIME_LIMIT, 900); self.assertEqual(R.TOTAL_LIMIT, 1800)
        tree = ast.parse(SRC); calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, 'id', None) == 'optimise_sched']
        self.assertEqual(len(calls), 1); self.assertEqual(ast.unparse(calls[0].args[6]), 'WARM')

    def test_no_unpinned_or_full_archive_loaders(self):
        for bad in ('latest_checkpoint', 'load_v3b', 'run_sense_b import load', "'gate_", '"gate_'):
            self.assertNotIn(bad, SRC)
        self.assertEqual(R.EVAL_KEYS, ('eval_target', 'eval_origin', 'eval_doc', 'eval_center', 'eval_cues'))


class Loader(unittest.TestCase):
    def test_read_keys_decompresses_only_named_members(self):
        arr = {'train_center': np.arange(5), 'train_cues': np.ones((5, 4), np.int64), 'gate_center': np.arange(3)}
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)/'w.npz'; np.savez_compressed(p, **arr); seen = []
            orig = np.lib.npyio.NpzFile.__getitem__
            np.lib.npyio.NpzFile.__getitem__ = lambda self, k: (seen.append(k), orig(self, k))[1]
            try:
                out = R.read_keys(p, ('train_center', 'train_cues'), {k: sha_array(v) for k, v in arr.items()})
            finally:
                np.lib.npyio.NpzFile.__getitem__ = orig
            self.assertEqual(sorted(seen), ['train_center', 'train_cues']); self.assertEqual(set(out), {'train_center', 'train_cues'})
            with self.assertRaises(ValueError):
                R.read_keys(p, ('train_center',), {'train_center': 'x'})


class Identity(unittest.TestCase):
    def summ(self, v=.6):
        blk = lambda: {'macro_auc': v, 'null_mean': .5, 'minus_null_ci95': [.01, .2], 'null_q975': .55}
        return {'random:50:50': {f'{a}{s}_{ty}': blk() for a in ('B2', 'IB2s') for s in ('', *[f':{x}' for x in R.SEEDS]) for ty in R.TYPES}}

    def test_fail_closed(self):
        a = self.summ(); self.assertEqual(R.identity_check(a, self.summ()), [])
        self.assertTrue(R.identity_check(a, self.summ(.6 + 1e-9)))
        b = self.summ(); b['random:50:50']['B2_bal']['macro_auc'] = float('nan'); self.assertTrue(R.identity_check(b, self.summ()))
        c = self.summ(); c['control:p=0.5'] = c['random:50:50']; self.assertTrue(R.identity_check(a, c))
        d = self.summ(); del d['random:50:50']['IB2s:29_bb']; self.assertTrue(R.identity_check(d, self.summ()))


if __name__ == '__main__':
    unittest.main()
