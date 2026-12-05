import copy
import unittest

import numpy as np

from scripts import g4_0_core as C


def trace(K):
    x = np.zeros(3200); x[np.linspace(0, 3199, K).astype(int)] = 1
    return x.reshape(32, 100)


def counts(old=20, cf=0):
    def c(n):
        return {'flag': n, 'reject': 0, 'flag_no_reject': n, 'err02': n, 'tested_no_reject_err02': 0}
    return {str(t): {'0': c(old if t in (1, 2) else 0), '1': c(cf if t == 0 else 0)} for t in range(4)}


def good_records():
    sha = 'abc'

    def r(name, **kw):
        return {'status': 'ok', 'ids': [C.make_id(name, 'hyb', seed=17, t=0)], 'manifest_sha': sha, 'n_runs': 1, **kw}
    sups = {round(.05*i, 2): 1e-8 for i in range(9)}
    tids = C.classical_ids() + [C.make_id('traj', 'hyb', seed=s, t=t, posterior=i, attempt=0) for s in C.SEEDS for t in range(300) for i in range(48)]
    return {'manifest': r('manifest', mc='not_approved'), 'dp': r('dp', sups=sups, rho_dom=.4, u_eff=.01/86400),
            'parity': r('parity', n_mismatch=0, n_ood=0), 'smoke': r('smoke', n_equal=48, traj_t0_equal=True),
            'traj': {**r('traj'), 'ids': tids, **dict(n_classical=207, fixtures_ok=True, stop_reason=None, gates={s: {'hybrid_ok': True, 'n_cal_fail': 1} for s in C.SEEDS})},
            'control': {**r('control'), 'ids': C.control_ids(), 'n_rows': 160, 'counts': counts(), 'passed': True}, 'power': r('power', n_cells=80)}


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

    def test_cost_projection(self):
        r = 5.262e-5
        early = C.cost_projection(3.9, [500.]*19, 900, r, 9.)          # fewer than 20 entries: never extrapolates
        self.assertEqual((early['paused'], early['projection_usd']), (False, None))
        steps = [40.]*18 + [80., 80.]
        at20 = C.cost_projection(.1, steps, 880, r, 5.10)
        self.assertAlmostEqual(at20['mean_s'], 44.)                    # arithmetic mean, not the minimum
        self.assertAlmostEqual(at20['projection_usd'], .1 + 44*880*1.10*r + .15)
        self.assertFalse(at20['paused'])
        self.assertFalse(C.cost_projection(.07, [73.]*20, 880, r, 5.10)['paused'])
        self.assertTrue(C.cost_projection(.07, [76.]*20, 880, r, 5.10)['paused'])
        self.assertTrue(C.cost_projection(.07, [40.]*20, 880, r, 8.)['paused'])
        for bad in ((np.nan, [], 1), (-1., [], 1), (0., [], 1.5), (0., [np.nan], 1), (0., [0.], 1)):
            with self.assertRaises((ValueError, TypeError)):
                C.cost_projection(*bad, r, 5.)

    def test_hard_cap(self):
        w = 4*300*5.262e-5
        self.assertAlmostEqual(w, .0631, places=4)
        self.assertFalse(C.hard_cap(4.0 - w - .15 - 1e-9, w, 5.10))
        self.assertTrue(C.hard_cap(4.0 - w - .15 + 1e-6, w, 5.10))
        self.assertTrue(C.hard_cap(.1, w, 9.30))
        with self.assertRaises(ValueError):
            C.hard_cap(np.nan, w, 5.)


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
        self.check(lambda r: (r['control'].update(passed=False, counts=counts(old=17)), r['traj'].update(stop_reason='hybrid_reject')), 'g4_0_controls_fail')
        self.check(lambda r: r['traj'].update(stop_reason='step_inconclusive_stop', gates={}), 'g4_0_envelope_fail')
        self.check(lambda r: r['traj']['gates'][29].update(n_cal_fail=2), 'g4_0_envelope_fail')
        self.check(lambda r: r['traj']['gates'][29].update(hybrid_ok=False), 'g4_0_envelope_fail')
        self.check(lambda r: (r['traj'].update(status='paused_cost'), r.pop('control')), 'paused_cost')


class Coverage(unittest.TestCase):
    def test_ids(self):
        self.assertEqual(len(C.classical_ids()), 207)
        rec = good_records(); rec['traj']['ids'] = []
        self.assertEqual(C.decide_g4_0(rec), 'g4_0_invalid')
        rec = good_records(); rec['traj']['ids'] = rec['traj']['ids'][:-1]
        self.assertEqual(C.decide_g4_0(rec), 'g4_0_invalid')
        rec = good_records(); rec['traj'].update(ids=C.classical_ids(), stop_reason='hybrid_reject', gates={})
        self.assertEqual(C.decide_g4_0(rec), 'g4_0_envelope_fail')


class Order(unittest.TestCase):
    def test_missing_ids_beats_failed_control(self):
        rec = good_records(); rec['traj']['ids'] = []; rec['control'].update(passed=False, counts=counts(old=0))
        self.assertEqual(C.decide_g4_0(rec), 'g4_0_invalid')


class Control(unittest.TestCase):
    def check(self, mutate, want):
        rec = copy.deepcopy(good_records()); mutate(rec['control'])
        self.assertEqual(C.decide_g4_0(rec), want)

    def test_every_invalid_branch(self):
        muts = [lambda c: c.update(status='fail'), lambda c: c.update(status='invalid'), lambda c: c.update(status='paused_cost'),
                lambda c: c.update(ids=c['ids'][:-1]), lambda c: c['ids'].__setitem__(0, C.make_id('control', 'canary', arm=0, rep=99, posterior=0)),
                lambda c: c.update(n_rows=159), lambda c: c.update(n_rows=160.0), lambda c: c['counts'].pop('3'), lambda c: c['counts']['0'].pop('1'),
                lambda c: c['counts']['0']['0'].update(err02=21), lambda c: c['counts']['0']['0'].update(err02=-1),
                lambda c: c['counts']['0']['0'].update(err02=1.0), lambda c: c['counts']['0']['0'].update(reject=1),
                lambda c: c.update(passed=False), lambda c: c.update(passed=1), lambda c: c.pop('counts')]
        for i, m in enumerate(muts):
            with self.subTest(i=i):
                self.check(m, 'g4_0_invalid')

    def test_pass_boundaries(self):
        self.check(lambda c: c.update(counts=counts(old=18, cf=4)), 'g4_0_pass')
        self.check(lambda c: c.update(counts=counts(old=17), passed=False), 'g4_0_controls_fail')
        self.check(lambda c: c.update(counts=counts(cf=5), passed=False), 'g4_0_controls_fail')
        self.check(lambda c: c.update(counts=counts(cf=5), passed=True), 'g4_0_invalid')

    def test_rows(self):
        good = np.zeros(3200); good[::2] = 1; good = good.reshape(32, 100)
        rows = [C.control_row(good, .5, t, a, k, 'h') for t in range(4) for a in (0, 1) for k in range(20)]
        n = C.control_counts(rows)
        self.assertEqual(n['1']['0']['flag'], 0)
        self.assertFalse(C.control_passed(n))
        biased = C.control_row(good, .4, 1, 0, 0, 'h')
        self.assertTrue(biased['reject'])
        self.assertEqual(C.control_row(np.zeros((32, 100)), .01, 1, 0, 0, 'h')['label'], 'unresolved')
        for bad in (rows[:-1], rows[:-1] + rows[:1]):
            with self.assertRaises(ValueError):
                C.control_counts(bad)
        for args in ((good, np.nan, 1, 0, 0), (good, .5, 4, 0, 0), (good, .5, 1, 0, 20), (good*.5, .5, 1, 0, 0)):
            with self.assertRaises(ValueError):
                C.control_row(*args, 'h')

    def test_nan_p_on_testable_row_is_not_a_flag(self):
        from unittest import mock
        good = np.zeros(3200); good[::2] = 1
        broken = {'cls': np.array([0]), 'p': np.array([np.nan]), 'tau': np.array([1.])}
        with mock.patch.object(C.V, 'rule_A', return_value=broken), self.assertRaises(ValueError):
            C.control_row(good.reshape(32, 100), .5, 1, 0, 0, 'h')


if __name__ == '__main__':
    unittest.main()
