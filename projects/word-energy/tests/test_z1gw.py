"""Z1G-W fixtures: decision table incl. fail-closed cases; short job shape and trace hash."""
import base64, hashlib, sys, unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_z1gw as W, run_r5_thrml as R

BASE = {'converged': True, 'z': 1., 'mean': .03, 'se': .005, 'rhat': 1.01, 'ess': 1000., 'outlier_chains': 0}


def rows(g=None, o=None, tg=400., to=100.):
    out = []
    for s in W.SEEDS:
        out.append(dict(BASE, arm='pt_state', seed=s, tau=tg, **((g or {}) if s == 1 else {})))
        out.append(dict(BASE, arm='pt_orig', seed=s, tau=to, **((o or {}) if s == 1 else {})))
    return out


class Decision(unittest.TestCase):
    def test_table(self):
        self.assertEqual(W.decide_rule(False, rows()), 'wrep_invalid')
        self.assertEqual(W.decide_rule(True, rows()[:-1]), 'wrep_invalid')
        self.assertEqual(W.decide_rule(True, rows() + rows()[:1]), 'wrep_invalid')
        self.assertEqual(W.decide_rule(True, rows(g={'z': float('nan')})), 'wrep_invalid')
        self.assertEqual(W.decide_rule(True, rows(g={'se': 0.})), 'wrep_invalid')
        self.assertEqual(W.decide_rule(True, rows(o={'converged': False})), 'wrep_control_failed')
        self.assertEqual(W.decide_rule(True, rows(g={'z': 5.})), 'wrep_bias')
        self.assertEqual(W.decide_rule(True, rows()), 'wrep_h_slow')
        self.assertEqual(W.decide_rule(True, rows(tg=150.)), 'wrep_gadget_comparable')
        self.assertEqual(W.decide_rule(True, rows(tg=1000.)), 'wrep_inconclusive')
        self.assertEqual(W.decide_rule(True, rows(g={'converged': False, 'outlier_chains': 2})), 'wrep_h_trap')
        self.assertEqual(W.decide_rule(True, rows(g={'converged': False})), 'wrep_inconclusive')


class Job(unittest.TestCase):
    def test_short_job(self):
        p, wins = R.toy(); w, cues = wins[0]; pl = {k: v.tolist() for k, v in p.items()}
        r = W.job(pl, w, cues, 'pt_state', 1, n=40, warm=5); raw = base64.b64decode(r['trace_b64'])
        self.assertEqual(r['trace_shape'], [32, 40]); self.assertEqual(hashlib.sha256(raw).hexdigest(), r['trace_sha256'])
        x = np.unpackbits(np.frombuffer(raw, np.uint8).reshape(32, -1), axis=1)[:, :40]
        self.assertTrue(np.allclose(x.mean(1), r['chain_means']))


if __name__ == '__main__':
    unittest.main()
