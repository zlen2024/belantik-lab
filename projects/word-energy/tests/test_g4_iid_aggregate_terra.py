import copy
import unittest
import jax
from unittest.mock import patch
from tempfile import TemporaryDirectory
from scripts.g4_iid_aggregate_terra import aggregate_fixture as _aggregate_fixture
from scripts.g4_atomic_fixture_terra import prepare, publish, read_published
from scripts.g4_manifest_fixture_terra import build_manifest, manifest_digest

_old_x64 = None


def setUpModule():
    global _old_x64
    _old_x64 = bool(jax.config.read('jax_enable_x64'))
    jax.config.update('jax_enable_x64', True)


def tearDownModule():
    jax.config.update('jax_enable_x64', _old_x64)


def aggregate_fixture(data, *, campaign):
    manifest = build_manifest(campaign)
    return _aggregate_fixture(data, campaign=campaign, manifest=manifest, trusted_manifest_sha=manifest_digest(manifest))


def records():
    return [{'seed': seed, 'rep': rep, 'status': 'fixture_complete'} for seed in (17, 29, 43) for rep in range(80)]


class AggregateTests(unittest.TestCase):
    @patch('scripts.g4_iid_aggregate_terra.replay_iid_arithmetic', return_value=True)
    def test_denominators_and_failure_counts(self, replay):
        data = records()
        data[0]['status'] = data[1]['status'] = 'fixture_stop'
        data[0]['candidate_decision'] = data[1]['candidate_decision'] = 'update_fail'
        self.assertEqual(aggregate_fixture(data, campaign=7)['status'], 'iid_fixture_gate_pass')
        data[2]['status'] = 'fixture_stop'
        data[2]['candidate_decision'] = 'gradient_fail'
        result = aggregate_fixture(data, campaign=7)
        self.assertEqual(result['status'], 'iid_fixture_gate_fail')
        self.assertEqual(result['failures']['17'], 3)
        self.assertEqual(result['reasons']['17']['update_fail'], 2)
        self.assertEqual(result['replicates_per_seed'], 80)

    @patch('scripts.g4_iid_aggregate_terra.replay_iid_arithmetic', return_value=True)
    def test_duplicate_missing_boolean_id_and_bad_replay_fail_closed(self, replay):
        data = records()
        self.assertEqual(aggregate_fixture(data[:-1], campaign=7)['status'], 'invalid')
        duplicate = copy.deepcopy(data); duplicate[-1] = copy.deepcopy(duplicate[0])
        self.assertEqual(aggregate_fixture(duplicate, campaign=7)['status'], 'invalid')
        bad = copy.deepcopy(data); bad[0]['rep'] = False
        self.assertEqual(aggregate_fixture(bad, campaign=7)['status'], 'invalid')
        bad = records(); bad[0]['cycle'] = bad[0]
        self.assertEqual(aggregate_fixture(bad, campaign=7)['status'], 'invalid')
        replay.return_value = False
        self.assertEqual(aggregate_fixture(data, campaign=7)['status'], 'invalid')

    @patch('scripts.g4_iid_aggregate_terra.replay_iid_arithmetic', return_value=True)
    def test_aggregate_summary_can_be_published_and_read(self, replay):
        summary = aggregate_fixture(records(), campaign=7)
        self.assertEqual(len(summary['record_hashes']), 240)
        self.assertNotEqual(summary, aggregate_fixture(records(), campaign=8))
        changed = records(); changed[0]['extra'] = 'changed'
        self.assertNotEqual(summary['record_hashes'][0]['sha256'], aggregate_fixture(changed, campaign=7)['record_hashes'][0]['sha256'])
        with TemporaryDirectory() as directory:
            digest = prepare(directory, summary)
            publish(directory, 'a'*32, digest)
            self.assertEqual(read_published(directory, 'a'*32, expected_digest=digest), summary)

    @patch('scripts.g4_iid_aggregate_terra.replay_iid_arithmetic', return_value=True)
    def test_snapshot_isolated_from_caller_mutation(self, replay):
        data = records(); baseline = aggregate_fixture(data, campaign=7)
        def mutate(*args, **kwargs):
            data[0]['status'] = 'fixture_stop'
            return True
        replay.side_effect = mutate
        self.assertEqual(aggregate_fixture(data, campaign=7), baseline)

    @patch('scripts.g4_iid_aggregate_terra.replay_iid_arithmetic', return_value=True)
    def test_untrusted_or_changed_manifest_is_invalid(self, replay):
        manifest = build_manifest(7); digest = manifest_digest(manifest)
        self.assertEqual(_aggregate_fixture(records(), campaign=7, manifest=manifest, trusted_manifest_sha='0'*64)['status'], 'invalid')
        altered = copy.deepcopy(manifest); altered['files']['scripts/run_p38.py'] = '0'*64
        self.assertEqual(_aggregate_fixture(records(), campaign=7, manifest=altered, trusted_manifest_sha=digest)['status'], 'invalid')
        class AlwaysEqual:
            def __eq__(self, other):
                return True
        self.assertEqual(_aggregate_fixture(records(), campaign=7, manifest=manifest, trusted_manifest_sha=AlwaysEqual())['status'], 'invalid')

    def test_manifest_requires_x64_before_build(self):
        old = bool(jax.config.read('jax_enable_x64'))
        try:
            jax.config.update('jax_enable_x64', False)
            with self.assertRaises(ValueError):
                build_manifest(7)
        finally:
            jax.config.update('jax_enable_x64', old)


if __name__ == '__main__':
    unittest.main()
