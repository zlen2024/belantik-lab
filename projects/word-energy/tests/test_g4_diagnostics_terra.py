import json
import unittest
import numpy as np
from scripts.g4_diagnostics_terra import (posterior_diagnostics, gradient_error,
    serializable_diagnostics, experimental_gradient_precheck)


class DiagnosticTests(unittest.TestCase):
    def test_degenerate_trace_keeps_oracle_error_and_no_pass(self):
        x = np.zeros((1, 32, 100), dtype=np.int8)
        result = posterior_diagnostics(x, [.01])
        self.assertTrue(result['degenerate'][0])
        self.assertTrue(result['low_minority'][0])
        self.assertAlmostEqual(result['signed_error'][0], -.01)
        self.assertNotIn('pass', result)
        self.assertNotIn('p_value', result)
        record = serializable_diagnostics(result)
        self.assertEqual(record['issue_union'], [True])
        self.assertEqual(record['rhat_available'], [False])
        self.assertEqual(record['rhat'], [None])
        json.dumps(record, allow_nan=False)

    def test_binary_non_degenerate_error_is_signed(self):
        x = np.zeros((2, 32, 100), dtype=np.int8)
        x[0, :, :20] = 1
        x[1, :, :80] = 1
        result = posterior_diagnostics(x, [.4, .6])
        np.testing.assert_allclose(result['signed_error'], [-.2, .2])
        self.assertFalse(result['degenerate'].any())

    def test_invalid_shape_encoding_and_oracle_rejected(self):
        x = np.zeros((1, 32, 100))
        with self.assertRaises(ValueError): posterior_diagnostics(x[:, :, :-1], [.1])
        x[0, 0, 0] = .5
        with self.assertRaises(ValueError): posterior_diagnostics(x, [.1])
        x[0, 0, 0] = 0
        with self.assertRaises(ValueError): posterior_diagnostics(x, [float('nan')])
        with self.assertRaises(ValueError): posterior_diagnostics(x, [1.01])

    def test_gradient_exact_zero_and_nonfinite_cases(self):
        result = gradient_error([3., 4.], [0., 0.])
        self.assertEqual(result['absolute_error'], 5.)
        self.assertIsNone(result['cosine'])
        self.assertNotIn('pass', result)
        self.assertAlmostEqual(gradient_error([2., 0.], [1., 0.])['cosine'], 1.)
        with self.assertRaises(ValueError): gradient_error([1.], [1., 2.])
        with self.assertRaises(ValueError): gradient_error([float('nan')], [1.])

    def test_infinite_rhat_is_explicit_and_json_safe(self):
        x = np.zeros((1, 32, 100))
        x[0, 16:, :] = 1
        record = serializable_diagnostics(posterior_diagnostics(x, [.5]))
        self.assertEqual(record['rhat'], [None])
        self.assertEqual(record['rhat_available'], [False])
        self.assertEqual(record['issue_union'], [True])
        json.dumps(record, allow_nan=False)

    def test_unvalidated_gradient_precheck_is_fail_closed(self):
        self.assertEqual(experimental_gradient_precheck([1.], [1.])['decision'], 'candidate_step_pass')
        self.assertEqual(experimental_gradient_precheck([1.1], [1.])['decision'], 'gradient_fail')
        self.assertEqual(experimental_gradient_precheck([float('nan')], [1.])['decision'], 'invalid')
        self.assertEqual(experimental_gradient_precheck([1.], [1., 2.])['decision'], 'invalid')
        self.assertEqual(experimental_gradient_precheck([.00001], [0.])['decision'], 'candidate_step_pass')
        self.assertEqual(experimental_gradient_precheck([.0001], [0.])['decision'], 'gradient_fail')

    def test_complex_values_are_never_silently_cast(self):
        self.assertEqual(experimental_gradient_precheck(np.array([1+99j]), np.array([1+0j]))['decision'], 'invalid')
        self.assertEqual(experimental_gradient_precheck(1., 1.)['decision'], 'invalid')
        with self.assertRaises(ValueError):
            posterior_diagnostics(np.zeros((1,32,100)), np.array([.5+0j]))
        with self.assertRaises(ValueError):
            posterior_diagnostics(np.zeros((1,32,100), dtype=complex), [.5])


if __name__ == '__main__':
    unittest.main()
