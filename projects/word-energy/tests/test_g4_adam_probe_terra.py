import unittest
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import optax
from scripts.g4_adam_probe_terra import adam_counterfactual


class AdamProbeTests(unittest.TestCase):
    def test_two_updates_start_from_the_same_unchanged_adam_state(self):
        params = {'w': jnp.array([1., 2.], dtype=jnp.float64)}
        optimizer = optax.chain(optax.clip_by_global_norm(5), optax.adam(.01))
        state = optimizer.init(params)
        before = [np.asarray(x).copy() for x in jax.tree_util.tree_leaves(state)]
        estimated = {'w': np.array([.201, .1])}
        exact = {'w': np.array([.2, .1])}
        out = adam_counterfactual(params, state, optimizer, estimated, exact)
        self.assertEqual(out['decision'], 'candidate_step_pass')
        update, _ = optimizer.update({k: jnp.asarray(v) for k, v in exact.items()}, state, params)
        expected = optax.apply_updates(params, update)
        np.testing.assert_array_equal(out['hypothetical_update']['exact_params']['w'], np.asarray(expected['w']))
        for x, y in zip(before, jax.tree_util.tree_leaves(state)):
            np.testing.assert_array_equal(x, np.asarray(y))
        np.testing.assert_array_equal(np.asarray(params['w']), [1., 2.])

    def test_failed_or_invalid_gradient_never_calls_optimizer(self):
        class Never:
            def update(self, *args):
                raise AssertionError('optimizer called before passing precheck')
        params = {'w': np.array([1.])}
        self.assertEqual(adam_counterfactual(params, (), Never(), {'w': [2.]}, {'w': [1.]})['decision'], 'gradient_fail')
        self.assertEqual(adam_counterfactual(params, (), Never(), {'w': [float('nan')]}, {'w': [1.]})['decision'], 'invalid')
        self.assertEqual(adam_counterfactual(params, (), Never(), {'wrong': [1.]}, {'w': [1.]})['decision'], 'invalid')

    def test_nonfinite_state_broadcast_and_float32_are_rejected(self):
        params = {'w': jnp.array([1., 2.], dtype=jnp.float64)}
        opt = optax.adam(.01)
        state = opt.init(params)
        bad_adam = state[0]._replace(nu={'w': jnp.array([np.inf, np.inf], dtype=jnp.float64)})
        bad_state = (bad_adam,) + state[1:]
        grad = {'w': np.array([.2, .1], dtype=np.float64)}
        self.assertEqual(adam_counterfactual(params, bad_state, opt, grad, grad)['decision'], 'invalid')
        self.assertEqual(adam_counterfactual(params, state, None, grad, grad)['decision'], 'invalid')
        self.assertEqual(adam_counterfactual(params, None, opt, grad, grad)['decision'], 'invalid')
        negative = state[0]._replace(count=jnp.array(-2, dtype=jnp.int32), nu={'w': jnp.array([-1., -1.])})
        self.assertEqual(adam_counterfactual(params, (negative,) + state[1:], opt, grad, grad)['decision'], 'invalid')
        self.assertEqual(adam_counterfactual({'w': np.array([1., 2.], np.float32)}, state, opt, grad, grad)['decision'], 'invalid')
        class Broadcast:
            def update(self, grad, state, params):
                return {'w': jnp.ones((2, 1), dtype=jnp.float64)}, state
        self.assertEqual(adam_counterfactual(params, state, Broadcast(), grad, grad)['decision'], 'invalid')

    def test_warmed_adam_with_active_gradient_clipping(self):
        params = {'w': jnp.array([1., 2.], dtype=jnp.float64)}
        opt = optax.chain(optax.clip_by_global_norm(5), optax.adam(.01))
        state0 = opt.init(params)
        _, state = opt.update({'w': jnp.array([20., 0.], dtype=jnp.float64)}, state0, params)
        before = [np.asarray(x).copy() for x in jax.tree_util.tree_leaves(state)]
        got = {'w': np.array([20.1, .1], dtype=np.float64)}
        exact = {'w': np.array([20., 0.], dtype=np.float64)}
        out = adam_counterfactual(params, state, opt, got, exact)
        self.assertEqual(out['decision'], 'candidate_step_pass')
        update, _ = opt.update({'w': jnp.asarray(exact['w'])}, state, params)
        np.testing.assert_allclose(out['hypothetical_update']['exact_params']['w'], np.asarray(optax.apply_updates(params, update)['w']), rtol=0, atol=1e-15)
        update_got, _ = opt.update({'w': jnp.asarray(got['w'])}, state, params)
        np.testing.assert_allclose(out['hypothetical_update']['candidate_params']['w'], np.asarray(optax.apply_updates(params, update_got)['w']), rtol=0, atol=1e-15)
        self.assertGreater(out['hypothetical_update']['parameter_distance'], 0)
        for x, y in zip(before, jax.tree_util.tree_leaves(state)):
            np.testing.assert_array_equal(x, np.asarray(y))


if __name__ == '__main__':
    unittest.main()
