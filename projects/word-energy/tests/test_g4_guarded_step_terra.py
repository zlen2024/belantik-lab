import unittest
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import optax
from scripts.g4_guarded_step_terra import guarded_step


class GuardedStepTests(unittest.TestCase):
    def test_candidate_only_returned_if_both_checks_pass(self):
        p = {'w': jnp.array([1., 2.], dtype=jnp.float64)}
        opt = optax.chain(optax.clip_by_global_norm(5), optax.adam(.01))
        state = opt.init(p)
        before = [np.asarray(x).copy() for x in jax.tree_util.tree_leaves(state)]
        exact = {'w': np.array([.2, .1])}
        out = guarded_step(p, state, opt, exact, exact)
        self.assertEqual(out['decision'], 'candidate_update_pass')
        self.assertEqual(out['gradient']['absolute_error'], 0.)
        expected_delta, expected_state = opt.update(exact, state, p)
        expected = optax.apply_updates(p, expected_delta)
        np.testing.assert_array_equal(out['next_pair']['params']['w'], np.asarray(expected['w']))
        for actual, ref in zip(jax.tree_util.tree_leaves(out['next_pair']['optimizer_state']), jax.tree_util.tree_leaves(expected_state)):
            np.testing.assert_array_equal(actual, ref)
        for old, now in zip(before, jax.tree_util.tree_leaves(state)):
            np.testing.assert_array_equal(old, now)
        rejected = guarded_step(p, state, opt, {'w': np.array([2., 1.])}, exact)
        self.assertEqual(rejected['decision'], 'gradient_fail')
        self.assertGreater(rejected['gradient']['absolute_error'], 0.)
        self.assertIsNone(rejected['next_pair'])

    def test_update_failure_keeps_evidence_but_no_next_pair(self):
        p = {'w': jnp.zeros(5000, dtype=jnp.float64)}
        opt = optax.chain(optax.clip_by_global_norm(5), optax.adam(.01))
        state = opt.init(p)
        exact = {'w': np.full(5000, .2)}
        exact['w'][-1] = 1e-6
        candidate = {'w': exact['w'].copy()}
        candidate['w'][-1] *= -1
        result = guarded_step(p, state, opt, candidate, exact)
        self.assertEqual(result['decision'], 'update_fail')
        self.assertGreater(result['gradient']['absolute_error'], 0.)
        self.assertIsNone(result['next_pair'])
        for field in ('update_error', 'exact_update_norm', 'candidate_limit', 'max_coordinate_ratio'):
            self.assertTrue(np.isfinite(result[field]))


if __name__ == '__main__':
    unittest.main()
