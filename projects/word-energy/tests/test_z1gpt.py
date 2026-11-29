"""Z1G-PT fixtures 1-3 on toy windows and the decision table."""
import sys, unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_z1gpt as G, run_r5_thrml as R


class Fixtures(unittest.TestCase):
    def test_aux_invariance_and_swap_energy(self):
        p, wins = R.toy()
        for i in (0, 1, 2):
            w, cues = wins[i]; lad = G.gadget_ladder(p, w, list(cues))
            self.assertLessEqual(G.aux_invariance(lad, 2), G.TOL); self.assertLessEqual(G.swap_logical_vs_full(lad, 2), 1e-12)

    def test_state_label_bitwise(self):
        p, wins = R.toy(); w, cues = wins[0]; pl = {k: v.tolist() for k, v in p.items()}
        a = G.run_job(pl, w, cues, 0, 'pt_state', warm=5, n=40); b = G.run_job(pl, w, cues, 0, 'pt_label', warm=5, n=40)
        self.assertEqual(a['chain_means'], b['chain_means']); self.assertEqual(a['acceptance_per_edge'], b['acceptance_per_edge'])
        self.assertGreater(b['coupling_reprogrammings'], 0)


class Decision(unittest.TestCase):
    def test_table(self):
        ok = {'arm': 'pt_state', 'converged': True, 'z': 1.}
        self.assertEqual(G.decide_rule(False, [ok]), 'gadget_pt_not_valid')
        self.assertEqual(G.decide_rule(True, [dict(ok, z=5.)]), 'gadget_pt_mismatch')
        self.assertEqual(G.decide_rule(True, [ok]*6 + [dict(ok, arm='pt_label')]*6), 'gadget_pt_mixes')
        self.assertEqual(G.decide_rule(True, [ok]*11 + [dict(ok, converged=False, z=9.)]), 'gadget_pt_partial')
        self.assertEqual(G.decide_rule(True, [dict(ok, arm='pt_orig', z=9.)]), 'gadget_pt_partial')


if __name__ == '__main__':
    unittest.main()
