"""D19 fixtures: r identity (copies -> +-1, mixture p -> 2p-1), disjoint article splits, injection removes windows, no eval_* access."""
import ast, sys, unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import measure_anchor_contrast as M


class Identity(unittest.TestCase):
    def test_r_identity(self):
        rng = np.random.default_rng(0); P0, P1 = rng.dirichlet(np.ones(50)), rng.dirichlet(np.ones(50)); d = P0 - P1
        for p in (1., .75, .5, .25, 0.):
            r, _ = M.r_scores((p*P0 + (1 - p)*P1)[None], P0, P1, d); self.assertAlmostEqual(float(r[0]), 2*p - 1, places=12)
        r, _ = M.r_scores(P0[None], P0, P1, rng.normal(size=50)); self.assertAlmostEqual(float(r[0]), 1., places=12)   # any direction

    def test_selection_on_a_evaluation_on_b(self):
        rng = np.random.default_rng(1); P0, P1 = rng.dirichlet(np.ones(30)), rng.dirichlet(np.ones(30))
        Pc = np.stack([P0, P1, .5*(P0 + P1), rng.dirichlet(np.ones(30))])
        out = M.one_direction(Pc, Pc, P0, P1, P0, P1); self.assertEqual((out['c0'], out['c1']), (0, 1)); self.assertAlmostEqual(out['R'], 1., places=12)


class Splits(unittest.TestCase):
    def test_disjoint_and_cover(self):
        docs = np.arange(270).repeat(3); sp = M.article_splits(docs)
        self.assertEqual(len(sp), 20)
        for a, b in sp:
            self.assertFalse(a & b); self.assertEqual(len(a | b), 270); self.assertEqual(len(a), 135)
        self.assertEqual(M.article_splits(docs)[3], sp[3])


class Injection(unittest.TestCase):
    def test_injection_windows_removed_from_target_profile(self):
        from scripts import run_ising_b_purity as P
        D = P.generate17(P.GENS[0], 'mixed'); ce, cu, se, dc = D['train_center'], D['train_cues'], D['train_sense'], D['train_doc']
        splits, Mh, cand = M.prepare(ce, cu, dc, list(range(10, 20)), P.N_C, P.N_Q); splits, Mh, cand = splits[:2], Mh[:2], cand[:2]
        i = np.flatnonzero(ce == 10); calls = []
        orig = M.counts
        def spy(c, V):
            calls.append(len(c)); return orig(c, V)
        M.counts = spy
        try:
            M.score_target(Mh, cand, cu[i], se[i], dc[i], splits, P.N_Q, np.random.default_rng(0), 'mixed')
        finally:
            M.counts = orig
        self.assertIn(M.N_INJ, calls)                                            # injected center built from exactly N_INJ windows
        sel = np.isin(dc[i], list(splits[0][0]))
        self.assertTrue(any(c < int((sel & (se[i] == 0)).sum()) for c in calls))  # target profile uses fewer windows than available

    def test_no_eval_keys_accessed(self):
        src = (ROOT/'scripts/measure_anchor_contrast.py').read_text()
        self.assertNotIn("'eval_", src.replace("eval_* never accessed", "")); self.assertNotIn('"eval_', src)


if __name__ == '__main__':
    unittest.main()
