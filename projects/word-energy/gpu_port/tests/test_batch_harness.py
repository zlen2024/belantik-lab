"""Batch harness partial flag, and a smoke run of the whole Tier A batch path (4 real cases, never reports a pass)."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gpu_port.src.batch_harness import run_cases
from scripts import run_r5_thrml


class Harness(unittest.TestCase):
    def test_should_stop_returns_partial_without_running(self):
        params, windows = run_r5_thrml.toy()
        center, cues = windows[0]
        case = {'name': 'a', 'theta_key': 't', 'w': center, 'cues': cues[:1], 'key_path': [5, 1], 'warm': 1, 'n': 2}
        out, gsecs, t_inputs, partial = run_cases([case], {'t': params}, chunk=2, guard=True, should_stop=lambda: True)
        self.assertTrue(partial); self.assertEqual(out, {}); self.assertEqual(gsecs, {})
        out, gsecs, t_inputs, partial = run_cases([case], {'t': params}, chunk=2, guard=True)
        self.assertFalse(partial); self.assertEqual(set(out), {'a'})

    def test_tier_a_batch_smoke_path(self):
        from gpu_port.src import tier_a_batch
        self.assertEqual(tier_a_batch.main(limit=4), 1)        # limit mode never passes (valid=False), but must run to the end without NameError
        import tempfile
        res = json.loads((Path(tempfile.gettempdir()) / 'tier_a_batch_limit.json').read_text(encoding='utf-8'))
        self.assertEqual(res['n'], 4); self.assertEqual(res['equal'], 4); self.assertFalse(res['valid'])


if __name__ == '__main__':
    unittest.main()
