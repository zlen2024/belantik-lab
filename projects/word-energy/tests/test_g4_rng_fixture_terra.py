import copy
import unittest
import numpy as np
from scripts.g4_rng_fixture_terra import synthetic_counts, replay_counts


class RngFixtureTests(unittest.TestCase):
    def test_replay_uses_trusted_identity_and_detects_tamper(self):
        p = np.array([.1, .5, .9])
        record = synthetic_counts('iid', 17, 0, 1, p, campaign=1)
        self.assertTrue(replay_counts(record, 'iid', 17, 0, 1, p, campaign=1))
        self.assertFalse(replay_counts(record, 'iid', 29, 0, 1, p, campaign=1))
        self.assertFalse(replay_counts(record, 'iid', 17, 0, 1, p, campaign=2))
        self.assertFalse(replay_counts(record, 'sensitivity', 17, 0, 1, p, campaign=1, arm=0))
        changed = copy.deepcopy(record)
        changed['payload']['counts'][0] += 1
        self.assertFalse(replay_counts(changed, 'iid', 17, 0, 1, p, campaign=1))
        changed = copy.deepcopy(record)
        changed['payload']['keys'][0] = changed['payload']['keys'][1]
        self.assertFalse(replay_counts(changed, 'iid', 17, 0, 1, p, campaign=1))

    def test_keys_are_unique_across_all_fixture_namespaces(self):
        keys = []
        for seed in (17, 29, 43):
            for step in range(8):
                for stage, arm in [('iid', None)] + [('sensitivity', x) for x in range(4)]:
                    record = synthetic_counts(stage, seed, 0, step, np.full(48, .5), campaign=1, arm=arm)
                    keys.extend(map(tuple, record['payload']['keys']))
        self.assertEqual(len(keys), len(set(keys)))
        b2 = synthetic_counts('iid', 17, 1, 0, np.full(6, .5), campaign=1)
        b16 = synthetic_counts('iid', 17, 1, 0, np.full(48, .5), campaign=1)
        self.assertTrue(set(map(tuple, b2['payload']['keys'])).isdisjoint(set(map(tuple, b16['payload']['keys']))))

    def test_invalid_inputs_rejected(self):
        for kwargs in [dict(stage='bad', seed=17, rep=0, step=0, probabilities=[.5]),
                       dict(stage='iid', seed=True, rep=0, step=0, probabilities=[.5]),
                       dict(stage='sensitivity', seed=17, rep=0, step=0, probabilities=[.5]),
                       dict(stage='iid', seed=17, rep=0, step=0, probabilities=[1+1j])]:
            with self.assertRaises(ValueError):
                synthetic_counts(**kwargs, campaign=1)


if __name__ == '__main__':
    unittest.main()
