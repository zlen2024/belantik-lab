"""Read-only software guards; never calls reconstruction or real data."""
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile
import numpy as np
from scripts.rebuild_adam_terra import load_allowed_members


def npy(value):
    buf = io.BytesIO(); np.save(buf, np.asarray(value), allow_pickle=False); return buf.getvalue()


class RebuildGuardTests(unittest.TestCase):
    def test_only_named_members_are_opened(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'fake.npz'
            with ZipFile(path, 'w') as z:
                z.writestr('pw4_center.npy', npy([1, 2]))
                z.writestr('pw4_cues.npy', npy([[3, 4], [5, 6]]))
                z.writestr('unrelated.npy', b'not an npy file')
            opened = []
            original = ZipFile.open
            def spy(z, name, *args, **kwargs):
                opened.append(name); return original(z, name, *args, **kwargs)
            with patch.object(ZipFile, 'open', spy):
                got = load_allowed_members(path)
            self.assertEqual(opened, ['pw4_center.npy', 'pw4_cues.npy'])
            np.testing.assert_array_equal(got['pw4_center'], [1, 2])

    def test_suffixless_alias_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'fake.npz'
            with ZipFile(path, 'w') as z:
                z.writestr('pw4_center.npy', npy([1]))
                z.writestr('pw4_cues.npy', npy([[2, 3]]))
                z.writestr('pw4_center', npy([999]))
            with self.assertRaises(RuntimeError):
                load_allowed_members(path)

    def test_nested_zip_is_not_accepted_as_npy(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'fake.npz'
            nested = io.BytesIO(); np.savez(nested, a=[1])
            with ZipFile(path, 'w') as z:
                z.writestr('pw4_center.npy', nested.getvalue())
                z.writestr('pw4_cues.npy', npy([[2, 3]]))
            with self.assertRaises(ValueError):
                load_allowed_members(path)
