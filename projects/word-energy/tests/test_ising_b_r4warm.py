"""Pindaan 22 fixtures: decision table; training path is optimise_sched with WARM=3000 (and frozen_until=0 equals optimise_portable, tested in P21)."""
import ast, sys, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_ising_b_r4warm as R
from word_energy import prior_schedule as PS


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
    def test_uses_scheduled_optimiser_with_warm_3000(self):
        self.assertEqual(PS.WARM, 3000)
        src = (ROOT/'scripts/run_ising_b_r4warm.py').read_text(); tree = ast.parse(src)
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, 'id', None) == 'optimise_sched']
        self.assertEqual(len(calls), 1); self.assertEqual(ast.unparse(calls[0].args[6]), 'WARM')
        self.assertNotIn('holdout', [n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)])


if __name__ == '__main__':
    unittest.main()
