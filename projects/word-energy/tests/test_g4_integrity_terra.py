import copy
import unittest
from scripts.g4_integrity_terra import validate_trajectory_records

CODE = 'a' * 64
DATA = 'b' * 64


def row(step, decision='candidate_step_pass', did_update=True):
    item = {'seed': 17, 'step': step, 'code_sha256': CODE, 'data_sha256': DATA,
            'decision': decision, 'did_update': did_update,
            'posterior_ids': list(range(48)), 'absolute_error': .0001}
    if decision == 'update_fail':
        item.update(update_error=.001, exact_update_norm=.001, candidate_limit=.00005,
                    max_coordinate_ratio=2., state_before_sha256='c'*64, state_after_sha256='c'*64)
    return item


def validate(rows):
    return validate_trajectory_records(rows, seed=17, code_sha=CODE, data_sha=DATA, max_steps=3)


class IntegrityTests(unittest.TestCase):
    def test_complete_and_legitimate_early_stops(self):
        self.assertEqual(validate([row(0), row(1), row(2)]), 'fixture_complete')
        self.assertEqual(validate([row(0), row(1, 'gradient_fail', False)]), 'gradient_fail')
        self.assertEqual(validate([row(0), row(1, 'update_fail', False)]), 'update_fail')
        self.assertEqual(validate([row(0), row(1, 'trajectory_fail', True)]), 'trajectory_fail')

    def test_missing_duplicate_stale_nonfinite_or_update_after_stop_invalid(self):
        base = [row(0), row(1), row(2)]
        variants = [base[:-1], [base[0], base[0], base[2]],
                    [row(0, 'gradient_fail', False), row(1)],
                    [row(0, 'update_fail', False), row(1)],
                    [row(0, 'update_fail', True)],
                    [row(0, 'gradient_fail', True)]]
        for field, value in [('code_sha256', 'c'*64), ('data_sha256', 'c'*64),
                             ('posterior_ids', [0]*48), ('absolute_error', float('nan')),
                             ('absolute_error', 10**500), ('decision', []), ('decision', {}),
                             ('step', True), ('did_update', 1)]:
            altered = copy.deepcopy(base)
            altered[1][field] = value
            variants.append(altered)
        for item in variants:
            with self.subTest(item=item):
                self.assertEqual(validate(item), 'invalid')

    def test_untrusted_manifest_rejected(self):
        with self.assertRaises(ValueError):
            validate_trajectory_records([row(0)], seed=17, code_sha='bad', data_sha=DATA)

    def test_update_fail_requires_consistent_evidence_and_unchanged_state(self):
        for key, value in [('update_error', float('nan')), ('candidate_limit', 2.),
                           ('state_after_sha256', 'd'*64), ('max_coordinate_ratio', -1)]:
            item = row(0, 'update_fail', False)
            item[key] = value
            self.assertEqual(validate([item]), 'invalid')
        item = row(0, 'update_fail', False)
        item.update(update_error=0., max_coordinate_ratio=0.)
        self.assertEqual(validate([item]), 'invalid')
        item = row(0, 'update_fail', False)
        item.update(update_error=0., max_coordinate_ratio=2.)
        self.assertEqual(validate([item]), 'invalid')
        item = row(0, 'update_fail', False)
        item.update(update_error=5e-5, max_coordinate_ratio=1., candidate_limit=5e-5*(1-5e-13))
        self.assertEqual(validate([item]), 'invalid')


if __name__ == '__main__':
    unittest.main()
