import copy
import unittest
import numpy as np
from scripts.g4_fixture_terra import synthetic_trajectory, verify_fixture_replay

CODE, DATA = 'a'*64, 'b'*64


class FixtureTests(unittest.TestCase):
    def test_complete_fixture_and_state_tamper(self):
        seq = [([1., 0.], [1., 0.])] * 3
        result = synthetic_trajectory([1., 1.], seq, code_sha=CODE, data_sha=DATA)
        self.assertEqual(result['status'], 'fixture_complete')
        np.testing.assert_allclose(result['final_state'], [.7, 1.], rtol=0, atol=1e-15)
        self.assertTrue(verify_fixture_replay(result, [1., 1.], seq, code_sha=CODE, data_sha=DATA))
        bad = copy.deepcopy(result)
        bad['records'][1]['state_after_sha256'] = 'c'*64
        self.assertFalse(verify_fixture_replay(bad, [1., 1.], seq, code_sha=CODE, data_sha=DATA))
        bad = copy.deepcopy(result)
        bad['records'][0]['absolute_error'] = 9e99
        self.assertFalse(verify_fixture_replay(bad, [1., 1.], seq, code_sha=CODE, data_sha=DATA))

    def test_bad_gradient_stops_before_update(self):
        seq = [([1., 0.], [1., 0.]), ([2., 0.], [1., 0.]), ([1., 0.], [1., 0.])]
        result = synthetic_trajectory([1., 1.], seq, code_sha=CODE, data_sha=DATA)
        self.assertEqual(result['status'], 'gradient_fail')
        self.assertEqual(len(result['records']), 2)
        self.assertFalse(result['records'][-1]['did_update'])
        self.assertEqual(result['records'][-1]['state_before_sha256'], result['records'][-1]['state_after_sha256'])
        self.assertEqual(result['final_state'], [.9, 1.])
        self.assertTrue(verify_fixture_replay(result, [1., 1.], seq, code_sha=CODE, data_sha=DATA))

    def test_invalid_gradient_cannot_pass(self):
        result = synthetic_trajectory([1.], [([float('nan')], [1.])], code_sha=CODE, data_sha=DATA)
        self.assertEqual(result['status'], 'invalid')
        self.assertFalse(verify_fixture_replay(result, [1.], [([float('nan')], [1.])], code_sha=CODE, data_sha=DATA))

    def test_learning_rate_must_be_real_scalar(self):
        for invalid in (np.complex128(.1+.2j), np.array([.1]), [.1], True):
            with self.subTest(lr=invalid):
                with self.assertRaises(ValueError):
                    synthetic_trajectory([1.], [([1.], [1.])], code_sha=CODE, data_sha=DATA, lr=invalid)


if __name__ == '__main__':
    unittest.main()
