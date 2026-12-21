import copy
import unittest
import numpy as np
from unittest.mock import patch
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from scripts.g4_ib2_trajectory_fixture_terra import run_fixture, replay_fixture, verify_iid_receipts, replay_iid_arithmetic
from scripts.g4_ib2_step_terra import compare_ib2_step
from scripts.g4_rng_fixture_terra import replay_counts, synthetic_counts
from scripts.run_p38 import Host, posterior_rows
from word_energy.ising_selector_b import init_params


class TrajectoryFixtureTests(unittest.TestCase):
    def test_three_seeds_eight_steps_chain_and_replay(self):
        for seed in (17, 29, 43):
            result = run_fixture(seed)
            self.assertEqual(result['status'], 'fixture_complete')
            self.assertEqual(len(result['rows']), 8)
            for a, b in zip(result['rows'], result['rows'][1:]):
                self.assertEqual(a['candidate_after'], b['candidate_before'])
                self.assertEqual(a['reference_after'], b['reference_before'])
            self.assertTrue(replay_fixture(result, seed))
            self.assertFalse(replay_fixture(result, seed + 1))
            bad = copy.deepcopy(result)
            bad['rows'][3]['candidate_after'] = '0' * 64
            self.assertFalse(replay_fixture(bad, seed))

    def test_gradient_failure_is_terminal_and_does_not_update(self):
        calls = 0
        def inject(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                p, state, opt, ws, us, weights = args[1:7]
                r = args[0].r_exact(p, ws, us)
                shifted = 1 / (1 + np.exp(-(np.log(r / (1-r)) + .4)))
                return compare_ib2_step(args[0], p, state, opt, ws, us, weights, shifted)
            return compare_ib2_step(*args)
        with patch('scripts.g4_ib2_trajectory_fixture_terra.compare_ib2_step', side_effect=inject):
            result = run_fixture(17, steps=3)
        self.assertEqual(result['status'], 'fixture_stop')
        self.assertEqual(len(result['rows']), 2)
        self.assertFalse(result['rows'][-1]['did_update'])
        self.assertEqual(result['rows'][-1]['candidate_before'], result['rows'][-1]['candidate_after'])
        self.assertEqual(result['rows'][-1]['reference_before'], result['rows'][-1]['reference_after'])

    def test_update_failure_is_terminal_and_does_not_update(self):
        def inject(*args):
            p, state, opt, ws, us, weights = args[1:7]
            r = args[0].r_exact(p, ws, us)
            return compare_ib2_step(args[0], p, state, opt, ws, us, weights, 1-r)
        with patch('scripts.g4_ib2_trajectory_fixture_terra.compare_ib2_step', side_effect=inject):
            result = run_fixture(17, steps=3)
        self.assertEqual(result['candidate_decision'], 'update_fail')
        self.assertEqual(len(result['rows']), 1)
        self.assertFalse(result['rows'][0]['did_update'])
        self.assertEqual(result['rows'][0]['candidate_before'], result['rows'][0]['candidate_after'])

    def test_invalid_is_not_an_ordinary_stop(self):
        with patch('scripts.g4_ib2_trajectory_fixture_terra.compare_ib2_step', return_value={'decision': 'invalid', 'next_pair': None}):
            result = run_fixture(17, steps=3)
        self.assertEqual(result['status'], 'invalid')

    def test_b16_uses_all_48_synthetic_posteriors(self):
        result = run_fixture(17, steps=1, mode='iid', campaign=7, rep=1, batch_size=16)
        self.assertEqual(result['batch_size'], 16)
        self.assertEqual(len(result['rows'][0]['rng_receipt']['payload']['counts']), 48)
        self.assertTrue(replay_iid_arithmetic(result, 17, 7, expected_steps=1, rep=1, batch_size=16))
        self.assertFalse(replay_iid_arithmetic(result, 17, 7, expected_steps=1, rep=1, batch_size=2))

    def test_iid_receipt_is_used_and_replays_with_trusted_identity(self):
        result = run_fixture(17, steps=1, mode='iid', campaign=7)
        self.assertIn(result['status'], ('fixture_complete', 'fixture_stop'))
        row = result['rows'][0]
        self.assertTrue(replay_counts(row['rng_receipt'], 'iid', 17, 0, 0, row['oracle'], campaign=7))
        self.assertFalse(replay_counts(row['rng_receipt'], 'iid', 17, 0, 0, row['oracle'], campaign=8))
        self.assertTrue(replay_fixture(result, 17, steps=1, mode='iid', campaign=7))
        self.assertTrue(replay_iid_arithmetic(result, 17, 7, expected_steps=1))
        self.assertFalse(replay_iid_arithmetic(result, 17, 8, expected_steps=1))
        self.assertFalse(replay_iid_arithmetic(result, 17, 7, expected_steps=1, rep=1))
        host = Host()
        ws, us, _ = posterior_rows(np.array([0, 1]), np.array([[1, 2], [2, 3]]))
        trusted = [host.r_exact(init_params(17, 4, 5, 'IB2'), ws, us)]
        self.assertTrue(verify_iid_receipts(result, 17, 7, trusted))
        self.assertFalse(verify_iid_receipts(result, 17, 8, trusted))
        changed = copy.deepcopy(result); changed['rows'][0]['rng_receipt']['payload']['counts'][0] += 1
        self.assertFalse(verify_iid_receipts(changed, 17, 7, trusted))
        self.assertFalse(replay_iid_arithmetic(changed, 17, 7, expected_steps=1))
        changed = copy.deepcopy(result); changed['rows'][0]['evidence']['absolute_error'] += .1
        self.assertFalse(replay_iid_arithmetic(changed, 17, 7, expected_steps=1))
        for bad_flag in (None, 0, [], {}, ''):
            changed = copy.deepcopy(result); changed['rows'][0]['did_update'] = bad_flag
            self.assertFalse(replay_iid_arithmetic(changed, 17, 7, expected_steps=1))
        changed = copy.deepcopy(result)
        fake_oracle = np.full(len(trusted[0]), .75)
        changed['rows'][0]['oracle'] = fake_oracle.tolist()
        changed['rows'][0]['rng_receipt'] = synthetic_counts('iid', 17, 0, 0, fake_oracle, campaign=7)
        self.assertFalse(verify_iid_receipts(changed, 17, 7, trusted))
        changed = copy.deepcopy(result); changed['rows'][0]['step'] = False
        self.assertFalse(verify_iid_receipts(changed, 17, 7, trusted))
        self.assertEqual(result['status'], 'fixture_stop')
        self.assertEqual(result['candidate_decision'], 'update_fail')

    def test_arithmetic_complete_and_truncated_paths_with_controlled_counts(self):
        # A deterministic software fixture, not a valid RNG or calibration run.
        def initial(seed, centers, vocab, arm):
            p = init_params(seed, centers, vocab, arm)
            p['kappa'] = p['kappa'] * 0
            return p
        def controlled(stage, seed, rep, step, probabilities, **kwargs):
            return {'payload': {'counts': [1600]*len(probabilities)}}
        target = 'scripts.g4_ib2_trajectory_fixture_terra.'
        with patch(target+'init_params', side_effect=initial), patch(target+'synthetic_counts', side_effect=controlled), patch(target+'replay_counts', return_value=True):
            result = run_fixture(17, steps=2, mode='iid', campaign=7)
            self.assertEqual(result['status'], 'fixture_complete')
            self.assertTrue(replay_iid_arithmetic(result, 17, 7, expected_steps=2))
            partial = copy.deepcopy(result); partial['rows'].pop()
            self.assertFalse(replay_iid_arithmetic(partial, 17, 7, expected_steps=2))
            for field in ('exact_update_norm', 'candidate_limit', 'max_coordinate_ratio'):
                changed = copy.deepcopy(result); changed['rows'][0][field] += 1
                self.assertFalse(replay_iid_arithmetic(changed, 17, 7, expected_steps=2))
            changed = copy.deepcopy(result); changed['rows'][0]['gradient']['absolute_error'] += 1
            self.assertFalse(replay_iid_arithmetic(changed, 17, 7, expected_steps=2))

    def test_arithmetic_gradient_failure_with_controlled_counts(self):
        def extreme(stage, seed, rep, step, probabilities, **kwargs):
            return {'payload': {'counts': [3200]*len(probabilities)}}
        target = 'scripts.g4_ib2_trajectory_fixture_terra.'
        with patch(target+'synthetic_counts', side_effect=extreme), patch(target+'replay_counts', return_value=True):
            result = run_fixture(17, steps=2, mode='iid', campaign=7)
            self.assertEqual(result['candidate_decision'], 'gradient_fail')
            self.assertTrue(replay_iid_arithmetic(result, 17, 7, expected_steps=2))
            changed = copy.deepcopy(result); changed['rows'][0]['did_update'] = True
            self.assertFalse(replay_iid_arithmetic(changed, 17, 7, expected_steps=2))

    def test_arithmetic_trajectory_failure_with_injected_state(self):
        def initial(seed, centers, vocab, arm):
            p = init_params(seed, centers, vocab, arm); p['kappa'] = p['kappa'] * 0
            return p
        def controlled(stage, seed, rep, step, probabilities, **kwargs):
            return {'payload': {'counts': [1600]*len(probabilities)}}
        def inject(*args):
            result = compare_ib2_step(*args)
            result['next_pair']['params']['a'][0, 0] += 1.
            return result
        target = 'scripts.g4_ib2_trajectory_fixture_terra.'
        with patch(target+'init_params', side_effect=initial), patch(target+'synthetic_counts', side_effect=controlled), patch(target+'replay_counts', return_value=True), patch(target+'compare_ib2_step', side_effect=inject):
            result = run_fixture(17, steps=2, mode='iid', campaign=7)
            self.assertEqual(result['candidate_decision'], 'trajectory_fail')
            self.assertTrue(replay_iid_arithmetic(result, 17, 7, expected_steps=2))
            changed = copy.deepcopy(result); changed['rows'][0]['did_update'] = False
            self.assertFalse(replay_iid_arithmetic(changed, 17, 7, expected_steps=2))

    def test_completed_endpoint_uses_real_rng_receipts(self):
        # Endpoint r=1 has no Monte Carlo variation; this is not calibration.
        def initial(seed, centers, vocab, arm):
            p = init_params(seed, centers, vocab, arm)
            p['pi'] = jnp.full_like(p['pi'], 1000.)
            return p
        target = 'scripts.g4_ib2_trajectory_fixture_terra.'
        with patch(target+'init_params', side_effect=initial):
            result = run_fixture(17, steps=2, mode='iid', campaign=7)
            self.assertEqual(result['status'], 'fixture_complete')
            self.assertTrue(all(all(n == 3200 for n in row['rng_receipt']['payload']['counts']) for row in result['rows']))
            self.assertTrue(replay_iid_arithmetic(result, 17, 7, expected_steps=2))
            changed = copy.deepcopy(result); changed['rows'].pop()
            self.assertFalse(replay_iid_arithmetic(changed, 17, 7, expected_steps=2))
            changed = copy.deepcopy(result); changed['rows'][0]['candidate_limit'] += 1.
            self.assertFalse(replay_iid_arithmetic(changed, 17, 7, expected_steps=2))
            changed = copy.deepcopy(result); changed['rows'][0]['candidate_update_error'] = False
            self.assertFalse(replay_iid_arithmetic(changed, 17, 7, expected_steps=2))
            changed = copy.deepcopy(result); changed['candidate_decision'] = 'update_fail'
            self.assertFalse(replay_iid_arithmetic(changed, 17, 7, expected_steps=2))
            changed = copy.deepcopy(result); changed['rows'][0]['oracle'][0] = True
            self.assertFalse(replay_iid_arithmetic(changed, 17, 7, expected_steps=2))
            other = run_fixture(17, steps=2, mode='iid', campaign=7, rep=1)
            self.assertTrue(replay_iid_arithmetic(other, 17, 7, expected_steps=2, rep=1))
            changed = copy.deepcopy(other); changed['rows'][0]['rng_receipt'] = copy.deepcopy(result['rows'][0]['rng_receipt'])
            self.assertFalse(replay_iid_arithmetic(changed, 17, 7, expected_steps=2, rep=1))

    def test_trajectory_failure_is_terminal_after_one_update(self):
        def inject(*args):
            result = compare_ib2_step(*args)
            result['next_pair']['params']['a'][0, 0] += 1.
            return result
        with patch('scripts.g4_ib2_trajectory_fixture_terra.compare_ib2_step', side_effect=inject):
            result = run_fixture(17, steps=3)
        self.assertEqual(result['candidate_decision'], 'trajectory_fail')
        self.assertEqual(len(result['rows']), 1)
        self.assertTrue(result['rows'][0]['did_update'])
        self.assertNotEqual(result['rows'][0]['candidate_before'], result['rows'][0]['candidate_after'])


if __name__ == '__main__':
    unittest.main()
