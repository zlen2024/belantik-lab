import json
import hashlib
from pathlib import Path
import tempfile
import unittest
from scripts.g4_atomic_fixture_terra import prepare, publish, read_published


class AtomicFixtureTests(unittest.TestCase):
    def test_unpublished_duplicate_and_tampered_blob_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); run = 'a'*32
            digest = prepare(root, {'seed': 17, 'rows': [1, 2]})
            with self.assertRaises(FileNotFoundError):
                read_published(root, run, expected_digest=digest)
            publish(root, run, digest)
            self.assertEqual(read_published(root, run, expected_digest=digest), {'seed': 17, 'rows': [1, 2]})
            other = prepare(root, {'seed': 29})
            (root/(run+'.marker')).write_text(json.dumps({'blob_sha256': other, 'run_id': run}, sort_keys=True, separators=(',', ':')))
            with self.assertRaises(ValueError):
                read_published(root, run, expected_digest=digest)
            (root/(run+'.marker')).write_text(json.dumps({'blob_sha256': digest, 'run_id': run}, sort_keys=True, separators=(',', ':')))
            with self.assertRaises(FileExistsError):
                publish(root, run, digest)
            (root/(digest+'.blob')).write_bytes(b'altered')
            with self.assertRaises(ValueError):
                read_published(root, run, expected_digest=digest)

    def test_partial_or_conflicting_marker_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); run = 'b'*32
            (root/(run+'.marker')).write_text('{')
            with self.assertRaises(json.JSONDecodeError):
                read_published(root, run, expected_digest='a'*64)
            with self.assertRaises(ValueError):
                publish(root, '../bad', 'a'*64)
            with self.assertRaises(ValueError):
                prepare(root, {2: 'two', 10: 'ten'})
            data = b'{"invalid":NaN}'
            digest = hashlib.sha256(data).hexdigest()
            (root/(digest+'.blob')).write_bytes(data)
            with self.assertRaises(ValueError):
                publish(root, 'c'*32, digest)


if __name__ == '__main__':
    unittest.main()
