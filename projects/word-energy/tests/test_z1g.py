"""Z1G fixtures: offsets (16, symmetric, odd sum), gadget graph shape and bipartiteness, exact marginal on a toy window,
placement certificate for k=1 and k=2, decision table, tiny 2-colour THRML run."""
import math, sys, unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_z1g as Z, run_r5_thrml as R


class Topology(unittest.TestCase):
    def test_offsets(self):
        self.assertEqual(len(Z.OFF), 16); self.assertTrue(all((-x, -y) in Z.OFF for x, y in Z.OFF)); self.assertTrue(all((x + y) % 2 for x, y in Z.OFF))

    def test_placement_k1_k2(self):
        for k in (1, 2):
            c = Z.certificate(Z.place(k), k); self.assertTrue(c['ok'], c); self.assertEqual(c['n_sites'], 1 + 6*k + 15*k)


class Gadget(unittest.TestCase):
    def test_shape_bipartite_exact(self):
        p, wins = R.toy(); _, _, _, logZ = R.classical(p); w, cues = wins[0]; b, e, J = R.mapping(p, logZ, w, cues); k = len(cues)
        bg, eg, Jg, aux = Z.gadget(b, e, J, k); self.assertEqual((len(bg), len(eg)), (1 + 21*k, 36*k))
        blocks = Z.gadget_blocks(k, len(aux)); col = {i: c for c, blk in enumerate(blocks) for i in blk}
        self.assertTrue(all(col[u] != col[v] for u, v in eg)); self.assertEqual(sorted(col), list(range(len(bg))))
        r = Z.exact_compare(b, e, J, k); self.assertLess(r['tv_joint'], 1e-10); self.assertAlmostEqual(r['p_h_orig'], R.brute_posterior(b, e, J), places=10)

    def test_exact_window_toy(self):
        p, wins = R.toy(); w, cues = wins[1]; r, _ = Z.exact_window(p, w, list(cues)); self.assertTrue(r['ok'], r); self.assertEqual((r['n_spins'], r['n_edges']), (43, 72))

    def test_tiny_sampling(self):
        import jax
        p, wins = R.toy(); _, _, _, logZ = R.classical(p); w, cues = wins[0]; b, e, J = R.mapping(p, logZ, w, cues)
        bg, eg, Jg, aux = Z.gadget(b, e, J, 2); x = Z.sample_graph(bg, eg, Jg, Z.gadget_blocks(2, len(aux)), jax.random.key(0), sched=(5, 10, 1))
        self.assertEqual(x.shape, (32, 10))


class Decision(unittest.TestCase):
    def test_table(self):
        ok = {'degenerate': False, 'rhat': 1.0, 'ess': 1000, 'z': 1.}
        self.assertEqual(Z.decide_rule(False, True, [ok]), 'gadget_not_placeable'); self.assertEqual(Z.decide_rule(True, False, [ok]), 'gadget_not_exact')
        self.assertEqual(Z.decide_rule(True, True, [ok, dict(ok, z=5.)]), 'gadget_sampling_mismatch')
        self.assertEqual(Z.decide_rule(True, True, [ok]*6), 'gadget_exact_and_mixes')
        self.assertEqual(Z.decide_rule(True, True, [ok, dict(ok, rhat=3.)]), 'gadget_exact_mixing_limited')
        self.assertEqual(Z.decide_rule(True, True, []), 'gadget_exact_mixing_limited')


if __name__ == '__main__':
    unittest.main()
