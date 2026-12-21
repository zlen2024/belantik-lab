import unittest
from collections import namedtuple
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import optax
from scripts.g4_state_digest_terra import state_digest


class StateDigestTests(unittest.TestCase):
    def test_value_shape_dtype_tree_and_adam_state_are_bound(self):
        p = {'a': jnp.array([1., 2.]), 'b': jnp.array([3.])}
        opt = optax.adam(.01)
        state = opt.init(p)
        base = state_digest(p, state)
        self.assertEqual(base, state_digest({'b': p['b'], 'a': p['a']}, state))
        variants = [dict(p, a=jnp.array([1., 2.01])), dict(p, a=jnp.array([[1., 2.]])),
                    dict(p, a=jnp.array([1., 2.], dtype=jnp.float32)), dict(p, c=p['b'])]
        for variant in variants:
            self.assertNotEqual(base, state_digest(variant, state))
        adam = state[0]._replace(count=jnp.array(1, dtype=jnp.int32))
        self.assertNotEqual(base, state_digest(p, (adam,) + state[1:]))

    def test_canonical_endianness_and_invalid_values(self):
        self.assertEqual(state_digest({'a': np.array([1., 2.], dtype='<f8')}, ()),
                         state_digest({'a': np.array([1., 2.], dtype='>f8')}, ()))
        for bad in [np.array([np.nan]), np.array([np.inf]), np.array([1+1j]), np.array(['x'])]:
            with self.assertRaises(ValueError):
                state_digest({'a': bad}, ())
        with self.assertRaises(ValueError):
            state_digest({'a': np.array([1.], dtype=np.dtype('f8', metadata={'units': 'a'}))}, ())
        unknown = namedtuple('SameState', ['count'], module='first_component')
        with self.assertRaises(ValueError):
            state_digest({'a': np.array([1.])}, unknown(0))
        with self.assertRaises(ValueError):
            state_digest({'a': np.array([1.])}, None)
        class CustomScalar(np.float64):
            pass
        with self.assertRaises(ValueError):
            state_digest({'a': CustomScalar(1.)}, ())


if __name__ == '__main__':
    unittest.main()
