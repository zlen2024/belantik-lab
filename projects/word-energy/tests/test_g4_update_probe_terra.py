import unittest
from unittest.mock import patch
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import optax
from scripts.g4_update_probe_terra import update_precheck


class UpdateProbeTests(unittest.TestCase):
    def test_sparse_reversal_cannot_hide_in_global_norm(self):
        p = {'w': jnp.zeros(5000, dtype=jnp.float64)}
        optimizer = optax.chain(optax.clip_by_global_norm(5), optax.adam(.01))
        state = optimizer.init(p)
        exact = {'w': np.full(5000, .2, dtype=np.float64)}
        exact['w'][-1] = 1e-6
        candidate = {'w': exact['w'].copy()}
        candidate['w'][-1] = -1e-6
        result = update_precheck(p, state, optimizer, candidate, exact)
        self.assertEqual(result['decision'], 'update_fail')
        self.assertLess(result['update_error'], result['candidate_limit'])
        self.assertGreater(result['max_coordinate_ratio'], 1)
        self.assertIsNone(result['hypothetical_update'])

    def test_zero_update_floor_boundary_and_fail_closed(self):
        p = {'w': np.array([0.], dtype=np.float64)}
        def fake(value):
            return {'decision': 'candidate_step_pass', 'hypothetical_update': {
                'candidate_params': {'w': np.array([value])},
                'exact_params': p}}
        with patch('scripts.g4_update_probe_terra.adam_counterfactual', return_value=fake(5e-5)):
            self.assertEqual(update_precheck(p, None, None, None, None)['decision'], 'candidate_update_pass')
        with patch('scripts.g4_update_probe_terra.adam_counterfactual', return_value=fake(5.01e-5)):
            result = update_precheck(p, None, None, None, None)
            self.assertEqual(result['decision'], 'update_fail')
            self.assertIsNone(result['hypothetical_update'])

    def test_bad_and_failed_input_do_not_pass(self):
        p = {'w': np.array([0.], dtype=np.float64)}
        with patch('scripts.g4_update_probe_terra.adam_counterfactual', return_value={
                'decision': 'gradient_fail', 'hypothetical_update': None}):
            self.assertEqual(update_precheck(p, None, None, None, None)['decision'], 'gradient_fail')
        bad = {'decision': 'candidate_step_pass', 'hypothetical_update': {
            'candidate_params': {'w': np.array([np.inf])}, 'exact_params': p}}
        with patch('scripts.g4_update_probe_terra.adam_counterfactual', return_value=bad):
            self.assertEqual(update_precheck(p, None, None, None, None)['decision'], 'invalid')


if __name__ == '__main__':
    unittest.main()
