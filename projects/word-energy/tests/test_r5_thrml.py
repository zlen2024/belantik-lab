"""R5 fixtures (ebm-training ladder rungs 1-3): reference energy vs IB2 formula at k=1 (128 states), valid colouring,
small THRML chain vs enumeration, Delta_w vs direct log Z, toy repeated cue, decision table, no forbidden data access."""
import ast, sys, unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5_thrml as R


class Mapping(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.wins = R.toy(); cls.f, cls.P, cls.sc, cls.logZ = R.classical(cls.p)

    def test_k1_brute_equals_formula(self):
        for w in range(3):
            for c in (0, 5, 11):
                b, e, J = R.mapping(self.p, self.logZ, w, [c]); self.assertEqual(len(b), 7)
                self.assertAlmostEqual(R.brute_posterior(b, e, J), R.exact_posterior(self.f, self.P, w, [c]), places=12)

    def test_delta_matches_direct_logZ(self):
        w = 1; direct = np.log(np.exp(self.sc[w]).sum(-1))
        np.testing.assert_allclose(self.logZ[w], direct, rtol=1e-12)
        b, _, _ = R.mapping(self.p, self.logZ, w, [3, 4, 5]); self.assertAlmostEqual(b[0], self.p['pi'][w]/2 - 1.5*(direct[0] - direct[1]), places=12)

    def test_coloring_valid(self):
        for k in (1, 2, 3, 4):
            _, e, _ = R.mapping(self.p, self.logZ, 0, list(range(k))); self.assertTrue(R.valid_coloring(R.coloring(k), e)); self.assertEqual(len(R.coloring(k)), 7)

    def test_toy_has_repeated_cue_and_informative_posteriors(self):
        self.assertEqual(self.wins[5][1][0], self.wins[5][1][1]); self.assertEqual([len(c) for _, c in self.wins], [2, 2, 2, 3, 3, 3])
        r = [R.exact_posterior(self.f, self.P, w, c) for w, c in self.wins]; self.assertTrue(any(abs(x - .5) > .1 for x in r))

    def test_thrml_energy_matches_reference(self):
        b, e, J = R.mapping(self.p, self.logZ, 0, [1, 2]); self.assertLess(R.thrml_energy_check(b, e, J, n=20), 1e-9)


class SmallChain(unittest.TestCase):
    def test_three_spin_thrml_vs_enumeration(self):
        import jax
        from word_energy.ising.exact_training import _imports
        _imports()
        b = np.array([.3, -.2, .5, .1, -.4, .2, 0.]); e = [(0, i) for i in range(1, 7)]; J = np.array([.4, -.3, .2, .1, -.2, .3])
        x = R.sample_h(b, e, J, jax.random.key(1)); st = R.chain_stats(x); exact = R.brute_posterior(b, e, J)
        self.assertLess(abs(st['mean'] - exact), 4*st['se'] + 1e-3); self.assertLess(st['rhat'], 1.05)


class Decision(unittest.TestCase):
    def test_table(self):
        self.assertEqual(R.decide_rule(False, True, [0.]), 'mapping_not_exact')
        self.assertEqual(R.decide_rule(True, False, [0.]), 'sampler_not_converged')
        self.assertEqual(R.decide_rule(True, True, [3.9, -2.]), 'thrml_matches_exact')
        self.assertEqual(R.decide_rule(True, True, [4.1]), 'thrml_mismatch')

    def test_chain_stats(self):
        x = np.tile(np.array([0., 1.]), (8, 50)); st = R.chain_stats(x); self.assertAlmostEqual(st['mean'], .5); self.assertAlmostEqual(st['se'], 0.)


class Source(unittest.TestCase):
    def test_no_forbidden_data(self):
        tree = ast.parse((ROOT/'scripts/run_r5_thrml.py').read_text()); tree.body = tree.body[1:]; code = ast.unparse(tree).replace("'semcor_read'", '')
        for bad in ('pseudoword', 'v3b', 'V3B', 'load_v3b', 'semcor_data', 'outer_reserved', "'gate_", "'eval_target", 'pw3b', '.npz', 'f65d6702', 'de1e0710'):
            self.assertNotIn(bad, code)


if __name__ == '__main__':
    unittest.main()
