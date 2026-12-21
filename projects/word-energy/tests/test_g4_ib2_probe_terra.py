"""Synthetic IB2 software fixture: no corpus, model training, or cloud."""
import unittest
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import optax

from scripts.g4_adam_probe_terra import adam_counterfactual
from scripts.g4_update_probe_terra import update_precheck
from scripts.g4_ib2_step_terra import compare_ib2_step
from scripts.run_p38 import Host, posterior_rows, coef
from word_energy.ising_selector_b import init_params


class IB2ProbeTests(unittest.TestCase):
    def test_synthetic_ib2_exact_gradient_and_same_state_adam(self):
        host = Host()
        params = init_params(17, 4, 5, 'IB2')
        centers = np.array([0, 1], dtype=np.int64)
        cues = np.array([[1, 2, -1, -1], [2, 3, -1, -1]], dtype=np.int64)
        ws, us, _ = posterior_rows(centers, cues[:, :2])
        r = host.r_exact(params, ws, us)
        exact = host.grad(params, ws, us, r, coef(len(centers)))
        independent = host.autodiff(params, centers, cues)
        for key in exact:
            np.testing.assert_allclose(exact[key], independent[key], atol=1e-12, rtol=1e-10)
        candidate = host.grad(params, ws, us, np.clip(r + 1e-5, 0, 1), coef(len(centers)))
        optimizer = optax.chain(optax.clip_by_global_norm(5), optax.adam(.01))
        state = optimizer.init(params)
        step = compare_ib2_step(host, params, state, optimizer, ws, us, coef(len(centers)), r)
        self.assertEqual(step['decision'], 'candidate_update_pass')
        self.assertEqual(compare_ib2_step(None, params, state, optimizer, ws, us, coef(len(centers)), r)['decision'], 'invalid')
        self.assertEqual(compare_ib2_step(host, params, state, optimizer, ws, us[:, :0], coef(len(centers)), r)['decision'], 'invalid')
        self.assertEqual(compare_ib2_step(host, params, state, optimizer, ws, us, np.zeros(len(ws)), r)['decision'], 'invalid')
        truncated = dict(params); truncated['pi'] = params['pi'][:1]
        self.assertEqual(compare_ib2_step(host, truncated, state, optimizer, ws, us, coef(len(centers)), r)['decision'], 'invalid')
        class ComplexOracle:
            def r_exact(self, p, w, u):
                return np.full(len(w), .5+.1j)
        self.assertEqual(compare_ib2_step(ComplexOracle(), params, state, optimizer, ws, us, coef(len(centers)), r)['decision'], 'invalid')
        class ReusedOutput:
            def __init__(self):
                self.oracle = np.full(len(ws), .5)
                self.gradients = {k: np.zeros_like(np.asarray(v)) for k, v in params.items()}
                self.calls = 0
            def r_exact(self, p, w, u):
                return self.oracle
            def grad(self, p, w, u, r, c):
                self.calls += 1
                self.oracle[:] = .9
                if self.calls == 2:
                    self.gradients['a'][0, 0] = 1.
                return self.gradients
        reused = compare_ib2_step(ReusedOutput(), params, state, optimizer, ws, us, coef(len(centers)), r)
        self.assertEqual(reused['decision'], 'gradient_fail')
        np.testing.assert_array_equal(reused['oracle'], np.full(len(ws), .5))
        invalid_ws = ws.copy(); invalid_ws[0] = 999999
        self.assertEqual(compare_ib2_step(host, params, state, optimizer, invalid_ws, us, coef(len(centers)), r)['decision'], 'invalid')
        before = [np.asarray(x).copy() for x in jax.tree_util.tree_leaves(state)]
        result = adam_counterfactual(params, state, optimizer, candidate, exact)
        self.assertEqual(result['decision'], 'candidate_step_pass')
        shifted = 1 / (1 + np.exp(-(np.log(r / (1 - r)) + .4)))
        shifted_gradient = host.grad(params, ws, us, shifted, coef(len(centers)))
        stopped = adam_counterfactual(params, state, optimizer, shifted_gradient, exact)
        self.assertEqual(stopped['decision'], 'gradient_fail')
        self.assertIsNone(stopped['hypothetical_update'])
        self.assertEqual(compare_ib2_step(host, params, state, optimizer, ws, us, coef(len(centers)), shifted)['decision'], 'gradient_fail')
        # A swapped posterior evades the uncalibrated gradient precheck on this
        # particular fixture; record the sizable Adam effect, not a pass claim.
        swapped_gradient = host.grad(params, ws, us, 1-r, coef(len(centers)))
        swapped = adam_counterfactual(params, state, optimizer, swapped_gradient, exact)
        self.assertEqual(swapped['decision'], 'candidate_step_pass')
        self.assertGreater(swapped['hypothetical_update']['parameter_distance'], .04)
        update_gate = update_precheck(params, state, optimizer, swapped_gradient, exact)
        self.assertEqual(update_gate['decision'], 'update_fail')
        self.assertIsNone(update_gate['hypothetical_update'])
        matched = update_precheck(params, state, optimizer, exact, exact)
        self.assertEqual(matched['decision'], 'candidate_update_pass')
        self.assertEqual(matched['update_error'], 0)
        update, _ = optimizer.update(exact, state, params)
        expected = optax.apply_updates(params, update)
        for key in params:
            np.testing.assert_allclose(result['hypothetical_update']['exact_params'][key], expected[key], atol=1e-15, rtol=0)
        for old, current in zip(before, jax.tree_util.tree_leaves(state)):
            np.testing.assert_array_equal(old, np.asarray(current))


if __name__ == '__main__':
    unittest.main()
