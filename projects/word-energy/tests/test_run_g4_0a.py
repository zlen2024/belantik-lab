"""Cheap checks of the stage driver: arm table, power grid, RNG determinism, trace packing. No MLflow, Modal or full trajectories."""
from pathlib import Path
from unittest import mock
import tempfile
import unittest

import numpy as np

from scripts import run_g4_0a as L


class Driver(unittest.TestCase):
    def test_arms(self):
        arms = L.arm_list(17)
        self.assertEqual(len(arms), 69)
        self.assertEqual(len({a[0] for a in arms}), 69)
        self.assertEqual([sum(a[1] == x for a in arms) for x in ('exact', 'env', 'cal', 'bias')], [1, 20, 20, 28])

    def test_namespaces_differ_and_repeat(self):
        arms = {a[0]: a[3] for a in L.arm_list(17)}
        r = np.full(48, .3)
        np.testing.assert_array_equal(arms['env00'](r, 5), arms['env00'](r, 5))
        self.assertFalse(np.array_equal(arms['env00'](r, 5), arms['cal00'](r, 5)))
        self.assertFalse(np.array_equal(arms['env00'](r, 5), arms['env01'](r, 5)))

    def test_power(self):
        self.assertEqual(len(L.power_cells()), 80)
        self.assertEqual(len(set(L.power_cells())), 80)
        big = L.power_cell(0, .5, .8, 0., n=200, batch=100)
        self.assertGreater(big['power'], .95)

    def test_kernel_hashes_match_frozen(self):
        for path, want in L.KERNEL_SHA.items():
            self.assertEqual(L.sha(path), want, path)

    def test_manifest_hashes_oracle_code_and_spec(self):
        for p in ('scripts/run_r5_thrml.py', 'scripts/run_z1gpt.py', '.p38_classical.json', 'scripts/run_p38b.py'):
            self.assertIn(p, L.HASHED)
        self.assertTrue(any(p.startswith('word_energy/') for p in L.HASHED))
        self.assertTrue(all((L.ROOT/p).exists() for p in L.HASHED))
        self.assertEqual(len(L.spec_sha()), 64)

    def test_later_amendment_keeps_spec_hash(self):
        text = (L.ROOT/'notes'/'SENSE_MECHANISM_GATE_PROTOCOL.md').read_bytes()
        self.assertEqual(L.spec_sha(text), L.spec_sha(text + b'\n## Pindaan 50c: had kos\n\nteks\n'))
        self.assertNotEqual(L.spec_sha(text), L.spec_sha(text.replace(b'r_lo', b'r_xx')))
        self.assertNotEqual(L.spec_sha(text), L.spec_sha(text.replace(b'Hantar semula hibrid', b'X')))

    def test_resend_cap(self):
        from scripts import modal_g4_0a as M
        base = {'billed_s': 0., 'lost_s': 0.}
        self.assertFalse(M.resend_over_cap(base, 4))
        self.assertTrue(M.resend_over_cap(dict(base, smoke_cost=3.7), 4))
        self.assertTrue(M.resend_over_cap(dict(base, project_prior=9.3), 4))

    def test_l4a(self):
        read = {'label': 'tested', 'tau': 1., 'r': .3}
        rows = [{'seed': 17, 't': t, 'attempt': 0, 'reads': [dict(read, tau=3.5), dict(read, tau=3.2 if t == 0 else 1.)] + [read]*46} for t in range(10)]
        rep = L.l4a_report(rows)
        self.assertEqual(rep['steps_with_ge2_tau_in_3_4'], [[17, 0]])
        self.assertEqual([p['posterior'] for p in rep['persistent']], [0])
        self.assertTrue(rep['warning'])
        self.assertFalse(L.l4a_report([{'seed': 17, 't': 0, 'attempt': 0, 'reads': [read]*48}])['warning'])

    def test_l4b_small(self):
        pool = np.array([.1, .5, .9])
        a = L.l4b_chunk(900_000, 50, pool)       # a chunk index the real stage never uses
        self.assertEqual(a, L.l4b_chunk(900_000, 50, pool))
        self.assertEqual(a['steps'], 50)
        self.assertLessEqual(a['tests'], 50*48)
        self.assertGreater(a['tests'], 50*20)        # rho .7/.85 steps are largely out of domain

    def test_send_step_charges_lost_jobs_and_resends(self):
        import modal
        from scripts import modal_g4_0a as M
        ok = {'rows': [], 'seconds': 10.}
        class Fake:
            def __init__(self, *rounds):
                self.rounds = list(rounds)
            def starmap(self, args, **kw):
                return self.rounds.pop(0)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(M.time, 'sleep', lambda s: None):
            path = Path(tmp)/'s.pkl'
            S = {'billed_s': 0., 'lost_s': 0.}
            with mock.patch.object(M, 'step_job', Fake([ok, modal.exception.FunctionTimeoutError('x')], [ok, ok])):
                self.assertEqual(len(M.send_step(S, path, [1, 2])), 2)
            self.assertEqual((S['billed_s'], S['lost_s'], S['inflight']), (30., 1800., 0))
            with mock.patch.object(M, 'step_job', Fake([ok, ValueError('bug')])), self.assertRaises(SystemExit):
                M.send_step(S, path, [1, 2])
            self.assertEqual(S['lost_s'], 3600.)
            self.assertIn('ValueError', S['code_error'])

    def test_trace_roundtrip(self):
        from scripts import modal_g4_0a as M
        x = np.random.default_rng(0).random((32, 100)) < .3
        got = M.unpack([{'trace': np.packbits(x, axis=1).tobytes()}])[0]
        np.testing.assert_array_equal(got, x.astype(float))


class Infra(Exception):
    pass


class Slow(Exception):
    pass


def kind(e):
    return {'Infra': 'infra', 'Slow': 'timeout'}.get(type(e).__name__, 'invalid')


class ControlLoop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        p = mock.patch.object(L, 'STATE', Path(self.tmp.name)); p.start(); self.addCleanup(p.stop)
        self.sent = []

    def run_loop(self, *rounds, spent=1., prior=5.):
        script = list(rounds)

        def send(targets):
            self.sent.append(list(targets)); fail = script.pop(0) if script else {}
            return [fail[t] if t in fail else {'rows': [], 'seconds': 50.} for t in targets]
        return L.control_loop(send, kind, 'sha', spent, prior, 5.262e-5)

    def test_clean(self):
        S, out = self.run_loop()
        self.assertEqual((out, len(S['done']), S['billed_s']), ('complete', 4, 200.))

    def test_one_timeout_resends_only_that_job(self):
        S, out = self.run_loop({2: Slow()})
        self.assertEqual((out, self.sent, S['lost_s']), ('complete', [[0, 1, 2, 3], [2]], 230))

    def test_second_timeout_invalid(self):
        S, out = self.run_loop({2: Slow()}, {2: Slow()})
        self.assertEqual((out, len(self.sent)), ('invalid', 2))

    def test_infra_resends_all_four_at_most_twice(self):
        S, out = self.run_loop({1: Infra()})
        self.assertEqual((out, self.sent[1]), ('complete', [0, 1, 2, 3]))
        self.tearDown_state()
        S, out = self.run_loop({1: Infra()}, {1: Infra()}, {1: Infra()})
        self.assertEqual((out, len(self.sent)), ('invalid', 3))

    def tearDown_state(self):
        (L.STATE/'control_state.pkl').unlink(); self.sent.clear()

    def test_other_error_invalid_without_resend(self):
        S, out = self.run_loop({0: KeyError('x')})
        self.assertEqual((out, len(self.sent)), ('invalid', 1))
        status, ids, extra = L.control_record(S, out, {}, {'ok': True}, None)
        self.assertEqual((status, extra['passed'], len(ids)), ('invalid', False, 160))

    def test_cost_pause_writes_marker_and_no_send(self):
        for spent, prior in ((3.96, 0.), (1., 8.5)):
            S, out = self.run_loop(spent=spent, prior=prior)
            self.assertEqual((out, self.sent), ('paused_cost', []))
            self.assertTrue((L.STATE/'control_paused.json').exists())
            self.assertFalse((L.STATE/'control.json').exists())
        S, out = self.run_loop()                                  # after an amendment: resume, marker removed
        self.assertEqual(out, 'complete')
        self.assertFalse((L.STATE/'control_paused.json').exists())

    def test_client_crash_counts_as_infrastructure(self):
        L.atomic_pickle(L.STATE/'control_state.pkl', {'manifest_sha': 'sha', 'done': {}, 'billed_s': 0., 'lost_s': 0., 'infra': 0,
                                                      'timeouts': {}, 'inflight': [0, 1, 2, 3], 'invalid': None})
        S, out = self.run_loop()
        self.assertEqual((out, S['infra'], S['lost_s']), ('complete', 1, 920))

    def test_artifacts(self):
        rep = L.artifact_report()
        self.assertEqual(sum(v['n'] for v in rep.values()), 200)

    def test_classify(self):
        import modal
        from scripts import modal_g4_0a as M
        self.assertEqual(M.classify(modal.exception.FunctionTimeoutError('x')), 'timeout')
        for e in (modal.exception.ConnectionError('x'), modal.exception.InternalFailure('x'), ConnectionResetError(), TimeoutError()):
            self.assertEqual(M.classify(e), 'infra')
        self.assertEqual(M.classify(ValueError()), 'invalid')


if __name__ == '__main__':
    unittest.main()
