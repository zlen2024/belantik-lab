import unittest
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import optax
from scripts.g4_adam_checkpoint_terra import verify_checkpoint
from scripts.g4_state_digest_terra import state_digest


class CheckpointTests(unittest.TestCase):
    def test_known_state_and_moments_are_bound_to_external_digest(self):
        params = {'a': jnp.array([1., 2.], dtype=jnp.float64)}
        optimizer = optax.chain(optax.clip_by_global_norm(5), optax.adam(.01))
        state = optimizer.init(params)
        digest = state_digest(params, state)
        self.assertTrue(verify_checkpoint(params, state, params, expected_count=0, trusted_digest=digest))
        self.assertFalse(verify_checkpoint(params, state, params, expected_count=500, trusted_digest=digest))
        self.assertFalse(verify_checkpoint(params, state, {'a': jnp.array([1., 3.])}, expected_count=0, trusted_digest=digest))
        self.assertFalse(verify_checkpoint(params, state, params, expected_count=0, trusted_digest='0'*64))
        inner = state[1][0]
        bad = (state[0], (inner._replace(nu={'a': jnp.array([.1, .1])}), state[1][1]))
        self.assertFalse(verify_checkpoint(params, bad, params, expected_count=0, trusted_digest=digest))
        self.assertFalse(verify_checkpoint(params, None, params, expected_count=0, trusted_digest=digest))
        wrong = {'unexpected': state[1][0]}
        self.assertFalse(verify_checkpoint(params, wrong, params, expected_count=0, trusted_digest=state_digest(params, wrong)))
        cyclic = []; cyclic.append(cyclic)
        self.assertFalse(verify_checkpoint(params, cyclic, params, expected_count=0, trusted_digest=digest))
        nested = (state[0], (inner._replace(mu={'a': cyclic}), state[1][1]))
        self.assertFalse(verify_checkpoint(params, nested, params, expected_count=0, trusted_digest=digest))
        class FakeCount:
            def __array__(self, dtype=None):
                import numpy as np
                return np.asarray(0, dtype=np.int32)
        bad_count = (state[0], (inner._replace(count=FakeCount()), state[1][1]))
        self.assertFalse(verify_checkpoint(params, bad_count, params, expected_count=0, trusted_digest=digest))


if __name__ == '__main__':
    unittest.main()
