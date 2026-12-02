import copy
import unittest
from unittest.mock import patch

from gpu_port.src.swap_guard import assert_cf_flip_residual_invariant, assert_swap_residual_shared
from gpu_port.src.guarded_sampler import guarded_pt_cf
from scripts import run_r5_thrml, run_z1gpt


class SwapGuard(unittest.TestCase):
    def test_real_ladders_and_perturbations(self):
        params, windows = run_r5_thrml.toy()
        center, cues = windows[0]
        for k in (1, 2):
            with self.subTest(k=k):
                ladder = run_z1gpt.gadget_ladder(params, center, cues[:k])
                self.assertTrue(assert_swap_residual_shared(ladder, k))
                altered = copy.deepcopy(ladder)
                logical_n = 1 + 6 * k
                edges = altered[1]['gadget'][1]
                auxiliary_index = next(i for i, edge in enumerate(edges) if max(edge) >= logical_n)
                altered[1]['gadget'][2][auxiliary_index] += 0.01
                with self.assertRaisesRegex(ValueError, 'swap residual differs'):
                    assert_swap_residual_shared(altered, k)

    def test_nonfinite_fails_closed(self):
        ladder = [{'logical': ([0.0] * 7, [], []),
                   'gadget': ([float('nan')] + [0.0] * 6, [], [])}]
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            assert_swap_residual_shared(ladder, 1)
        with patch('gpu_port.src.guarded_sampler.pt_cf_gpu') as sampler:
            with self.assertRaises(ValueError):
                guarded_pt_cf(ladder, 1, None, None, 0, 0)
            sampler.assert_not_called()

    def test_tiny_residual_difference_is_not_rounded_away(self):
        logical0 = [0.0] * 7
        logical1 = [2.0 ** -60] + [0.0] * 6
        gadget = [1.0] + [0.0] * 6
        ladder = [{'logical': (logical0, [], []), 'gadget': (gadget, [], [])},
                  {'logical': (logical1, [], []), 'gadget': (gadget, [], [])}]
        with self.assertRaisesRegex(ValueError, 'swap residual differs'):
            assert_swap_residual_shared(ladder, 1)


    def test_cf_flip_residual_guard(self):
        params, windows = run_r5_thrml.toy()
        center, cues = windows[0]
        for k in (1, 2):
            with self.subTest(k=k):
                ladder = run_z1gpt.gadget_ladder(params, center, cues[:k])
                self.assertTrue(assert_cf_flip_residual_invariant(ladder, k))
                nl = 1 + 6 * k
                bad_bias = copy.deepcopy(ladder)
                bad_bias[0]['gadget'][0][nl] += 0.01            # auxiliary bias would change under the flip
                with self.assertRaisesRegex(ValueError, 'CF residual not invariant'):
                    assert_cf_flip_residual_invariant(bad_bias, k)
                bad_leaf = copy.deepcopy(ladder)
                bad_leaf[0]['gadget'][0][1] += 0.01             # gadget bias on a leaf differs from the logical bias
                with self.assertRaisesRegex(ValueError, 'CF residual not invariant'):
                    assert_cf_flip_residual_invariant(bad_leaf, k)
                with patch('gpu_port.src.guarded_sampler.pt_cf_gpu') as sampler:
                    with self.assertRaises(ValueError):
                        guarded_pt_cf(bad_leaf, k, None, None, 0, 1)
                    sampler.assert_not_called()


if __name__ == '__main__':
    unittest.main()
