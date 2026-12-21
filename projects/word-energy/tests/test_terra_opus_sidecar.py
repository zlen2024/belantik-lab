import unittest
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import optax
from scripts.terra_opus_sidecar import measure_same_state
from scripts.g4_state_digest_terra import state_digest


class SidecarTests(unittest.TestCase):
    def test_detects_sparse_adam_reversal_without_mutating_state(self):
        p = {'w': jnp.zeros(5000, dtype=jnp.float64)}
        opt = optax.chain(optax.clip_by_global_norm(5), optax.adam(.01))
        state = opt.init(p); before = state_digest(p, state)
        exact = {'w': np.full(5000, .2)}; exact['w'][-1] = 1e-6
        sample = {'w': exact['w'].copy()}; sample['w'][-1] = -1e-6
        result = measure_same_state(p, state, opt, exact, sample)
        self.assertEqual(result['status'], 'measured')
        self.assertEqual(result['update_sign_reversals'], 1)
        self.assertGreater(result['update_max_coordinate_difference'], .019)
        self.assertEqual(result['state_before_sha256'], before)
        self.assertEqual(state_digest(p, state), before)
        self.assertNotIn('candidate_params', result)

    def test_identical_and_invalid_gradients(self):
        p = {'w': jnp.array([1., 2.], dtype=jnp.float64)}
        opt = optax.adam(.01); state = opt.init(p)
        g = {'w': np.array([.2, .1])}
        same = measure_same_state(p, state, opt, g, g)
        self.assertEqual(same['status'], 'measured')
        self.assertEqual(same['update_l2_difference'], 0.)
        self.assertEqual(measure_same_state(p, state, opt, g, {'w': np.array([np.nan, .1])})['status'], 'invalid')
        self.assertEqual(measure_same_state(p, state, opt, g, {'w': np.array([.2])})['status'], 'invalid')
        bad = (state[0]._replace(nu={'w': jnp.array([-1e-8, -1e-8])}),) + state[1:]
        self.assertEqual(measure_same_state(p, bad, opt, g, g)['status'], 'invalid')

    def test_reused_buffer_and_tiny_difference(self):
        class Reused:
            def __init__(self):
                self.output = {'w': np.zeros(1, dtype=np.float64)}
            def update(self, g, state, params):
                self.output['w'][:] = np.asarray(g['w'])
                return self.output, state
        p = {'w': np.array([0.])}; opt = Reused()
        result = measure_same_state(p, (), opt, {'w': np.array([1.])}, {'w': np.array([-1.])})
        self.assertEqual(result['status'], 'measured')
        self.assertEqual(result['update_l2_difference'], 2.)
        tiny = measure_same_state(p, (), opt, {'w': np.array([1e-200])}, {'w': np.array([-1e-200])})
        self.assertEqual(tiny['status'], 'measured')
        self.assertEqual(tiny['update_l2_difference'], 2e-200)

    def test_subnormal_cosine_and_strict_overflow_handling(self):
        p = {'w': np.array([0., 0.])}; opt = optax.adam(.01); state = opt.init(p)
        tiny = {'w': np.array([5e-324, 5e-324])}
        result = measure_same_state(p, state, opt, tiny, tiny)
        self.assertEqual(result['status'], 'measured')
        self.assertAlmostEqual(result['gradient']['cosine'], 1.)
        with np.errstate(over='raise', invalid='raise'):
            big = measure_same_state(p, state, opt, {'w': np.array([1e308, 1e308])}, {'w': np.array([-1e308, -1e308])})
        self.assertEqual(big['status'], 'invalid')


if __name__ == '__main__':
    unittest.main()
