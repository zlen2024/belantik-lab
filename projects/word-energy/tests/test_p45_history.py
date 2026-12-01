"""Pindaan 45: the tightened fail-closed decide functions must reproduce every recorded historical verdict (P40, P42, P43, P44)."""
import json, sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_p40 as P40, run_p42 as P42, run_p43 as P43, run_p44 as P44


def load(name):
    return json.loads((ROOT/name).read_text())


def ok(x):
    return all(ok(y) for y in x) if isinstance(x, list) else (x.get('ok', False) if isinstance(x, dict) else bool(x))


class History(unittest.TestCase):
    def test_p40_p44(self):
        for M, f in ((P40, '.p40_results.json'), (P44, '.p44_results.json')):
            d = load(f); fx = bool(d['local_ok'] and d['F4']['ok'])
            self.assertTrue(P40.audits_ok(d['audits_hybrid'], M.T))
            v = M.decide(fx, M.rows_ok(d['rows']) and len(d['d_hyb']) == 3, d['cost_ok'], d['rows'], d['audits_hybrid'], d['fidelity']['pass'])
            self.assertEqual(v, d['verdict'])

    def test_p42(self):
        d = load('.p42_results.json')
        self.assertEqual(P42.decide(all(ok(d[k]) for k in ('F1', 'F2', 'F3', 'F4')), d['tests']), d['verdict'])

    def test_p43(self):
        d = load('.p43_results.json'); fx = all(ok(d[k]) for k in ('F1', 'F2', 'F4')) and max(d['F3_max_abs']) <= 1e-12
        self.assertEqual(P43.decide(fx, d['inv_tests'], d['rows'], 4*2*P43.KEYS)[0], d['verdict'])


if __name__ == '__main__':
    unittest.main()
