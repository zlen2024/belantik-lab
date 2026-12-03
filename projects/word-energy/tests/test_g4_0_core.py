import copy
import unittest

import numpy as np

from scripts import g4_0_core as C


def trace(K):
    x = np.zeros(3200); x[np.linspace(0, 3199, K).astype(int)] = 1
    return x.reshape(32, 100)


def good_records():
    sha = 'abc'

    def r(name, **kw):
        return {'status': 'ok', 'ids': [C.make_id(name, 'hyb', seed=17, t=0)], 'manifest_sha': sha, 'n_runs': 1, **kw}
    sups = {round(.05*i, 2): 1e-8 for i in range(9)}
    return {'manifest': r('manifest', mc='not_approved'), 'dp': r('dp', sups=sups, rho_dom=.4, u_eff=.01/86400),
            'parity': r('parity', n_mismatch=0, n_ood=0), 'smoke': r('smoke', n_equal=48, traj_t0_equal=True),
            'traj': r('traj', n_classical=207, fixtures_ok=True, stop_reason=None, gates={s: {'hybrid_ok': True, 'n_cal_fail': 1} for s in C.SEEDS}),
            'control': r('control', passed=True), 'power': r('power', n_cells=80)}


class Read(unittest.TestCase):
    def test_by_design_needs_no_trace(self):
        self.assertEqual(C.read_posterior(None, 9e-4)['label'], 'unresolved_by_design')

    def test_labels(self):
        ok = C.read_posterior(trace(1600), .5)
        self.assertEqual((ok['label'], ok['reject']), ('tested', False))
        self.assertTrue(C.read_posterior(trace(2600), .5)['reject'])
        self.assertTrue(C.read_posterior(np.zeros((32, 100)), .5)['reject'])
        z = C.read_posterior(np.zeros((32, 100)), .01)
        self.assertEqual((z['label'], z['deg_far']), ('unresolved', True))
        blocky = np.zeros((32, 100)); blocky[:16] = 1
        self.assertEqual(C.read_posterior(blocky, .5)['label'], 'ood')

    def test_bad_input(self):
        for x, r in ((trace(10), np.nan), (trace(10), 1.5), (np.full((32, 100), .5), .5), (np.zeros((32, 99)), .5)):
            with self.assertRaises(ValueError):
                C.read_posterior(x, r)


class Step(unittest.TestCase):
    def q(self, label='tested', reject=False, deg=False):
        return {'label': label, 'reject': reject, 'deg_far': deg}

    def reads(self, *special):
        return list(special) + [self.q()]*(48 - len(special))

    def test_rules(self):
        u = self.q('unresolved'); d = self.q('unresolved_by_design'); o = self.q('ood')
        self.assertEqual(C.step_decision(self.reads(u, o), 0), 'update')
        self.assertEqual(C.step_decision(self.reads(u, o, d), 0), 'retry')
        self.assertEqual(C.step_decision(self.reads(u, o, d), 1), 'step_inconclusive_stop')
        self.assertEqual(C.step_decision(self.reads(d, d, d), 0), 'step_inconclusive_stop')
        self.assertEqual(C.step_decision(self.reads(self.q(deg=True)), 0), 'retry')
        self.assertEqual(C.step_decision(self.reads(self.q(reject=True), u, u, u), 0), 'hybrid_reject')
        with self.assertRaises(ValueError):
            C.step_decision(self.reads()[:47], 0)
        with self.assertRaises(ValueError):
            C.step_decision(self.reads(), 2)


class Gates(unittest.TestCase):
    def env(self):
        return [{'D': 1. + i/100, 'G': .1, 'Lm': 1e-4} for i in range(20)]

    def test_gate(self):
        env = self.env(); good = {'D': 1.4, 'G': .12, 'Lm': 9e-4}
        g = C.seed_gate(env, env, good)
        self.assertTrue(g['hybrid_ok'] and g['calibration_ok'])
        self.assertEqual(g['limits']['Lm'], 1e-3)
        self.assertEqual(C.seed_gate(env, env, dict(good, D=2.))['hybrid_violations'], ['D'])
        cal = [dict(env[0], Lm=1.) for _ in range(20)]
        self.assertTrue(C.seed_gate(env, cal, good)['calibration_ok'])          # Lm not applied to calibration
        cal[0]['G'] = cal[1]['G'] = 1.
        self.assertFalse(C.seed_gate(env, cal, good)['calibration_ok'])
        with self.assertRaises(ValueError):
            C.seed_gate(env[:19], env, good)
        with self.assertRaises(ValueError):
            C.seed_gate(env, env, dict(good, G=np.nan))

    def test_traj_stats(self):
        d = np.ones(300); d[0] = 100; d[20] = 3
        s = C.traj_stats(d, np.ones(300), np.full(300, .2), np.arange(12.), np.zeros(12))
        self.assertEqual((s['D'], round(s['G'], 12), s['Lm']), (3., .2, 11.))
        with self.assertRaises(ValueError):
            C.traj_stats(d, np.zeros(300), d, np.zeros(12), np.zeros(12))

    def test_bias_and_eta_star(self):
        r = np.array([.01, .5, .99])
        self.assertEqual(C.bias_r(r, 'local', 1.)[1], .5)
        self.assertGreater(C.bias_r(r, 'local', 1.)[0], .01)
        self.assertAlmostEqual(float(np.log(C.bias_r(.5, 'uniform', -.4)/(1 - C.bias_r(.5, 'uniform', -.4)))), -.4)
        self.assertEqual(len(C.ARMS), 14)
        det = {(sh, e, s): abs(e) >= .2 for sh, e in C.ARMS for s in C.SEEDS}
        det[('uniform', .4, 17)] = False
        out = C.eta_star(det)
        self.assertIsNone(out['uniform+'])
        self.assertEqual((out['uniform-'], out['local+']), (.2, .5))
        det.pop(('local', 2., 43))
        with self.assertRaises(ValueError):
            C.eta_star(det)

    def test_cost(self):
        ok = C.cost_projection(0., [], 40., 900, 5.262e-5, 5.07)
        self.assertAlmostEqual(ok['projection_usd'], 40*900*1.25*5.262e-5 + .05)
        self.assertFalse(ok['paused'])
        self.assertTrue(C.cost_projection(2., [60.]*10, 40., 800, 5.262e-5, 5.07)['paused'])
        self.assertTrue(C.cost_projection(0., [], 40., 900, 5.262e-5, 8.)['paused'])
        for bad in ((np.nan, [], 40., 1), (-1., [], 40., 1), (0., [], None, 1), (0., [], 40., 1.5)):
            with self.assertRaises((ValueError, TypeError)):
                C.cost_projection(*bad, 5e-5, 5.)


class Verdict(unittest.TestCase):
    def check(self, mutate, want):
        rec = copy.deepcopy(good_records()); mutate(rec)
        self.assertEqual(C.decide_g4_0(rec), want)

    def test_pass(self):
        self.check(lambda r: None, 'g4_0_pass')

    def test_invalid(self):
        muts = [lambda r: r.pop('traj'), lambda r: r.pop('dp'), lambda r: r.pop('manifest'),
                lambda r: r['manifest'].update(mc='approved'),                                      # mc required, missing
                lambda r: r['traj'].update(manifest_sha='old'),                                     # stale chunk
                lambda r: r['traj'].update(n_runs=2), lambda r: r['traj']['ids'].extend(r['traj']['ids']),
                lambda r: r['traj'].update(n_classical=207.0), lambda r: r['parity'].update(n_mismatch=-1),
                lambda r: r['dp']['sups'].update({.4: float('nan')}), lambda r: r['dp']['sups'].update({.4: -1.}),
                lambda r: r['smoke'].update(n_equal=47), lambda r: r['smoke'].update(traj_t0_equal=False),
                lambda r: r['power'].update(n_cells=79), lambda r: r['traj']['gates'].pop(43),
                lambda r: r['traj']['gates'][17].update(n_cal_fail=.5), lambda r: r.update(extra={})]
        for i, m in enumerate(muts):
            with self.subTest(i=i):
                self.check(m, 'g4_0_invalid')

    def test_order(self):
        self.check(lambda r: r['dp']['sups'].update({.1: 1e-6}), 'g4_0_rule_fail')
        self.check(lambda r: r['dp']['sups'].pop(.1), 'g4_0_rule_fail')
        self.check(lambda r: (r['parity'].update(n_mismatch=1), r.pop('traj'), r.pop('smoke')), 'g4_0_rule_fail')
        self.check(lambda r: (r['control'].update(passed=False), r['traj'].update(stop_reason='hybrid_reject')), 'g4_0_controls_fail')
        self.check(lambda r: r['traj'].update(stop_reason='step_inconclusive_stop', gates={}), 'g4_0_envelope_fail')
        self.check(lambda r: r['traj']['gates'][29].update(n_cal_fail=2), 'g4_0_envelope_fail')
        self.check(lambda r: r['traj']['gates'][29].update(hybrid_ok=False), 'g4_0_envelope_fail')
        self.check(lambda r: (r['traj'].update(status='paused_cost'), r.pop('control')), 'paused_cost')


if __name__ == '__main__':
    unittest.main()
