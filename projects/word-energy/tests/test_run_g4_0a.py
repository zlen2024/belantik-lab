"""Cheap checks of the stage driver: arm table, power grid, RNG determinism, trace packing. No MLflow, Modal or full trajectories."""
from pathlib import Path
import json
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
        text = (L.ROOT/'notes'/'SENSE_MECHANISM_GATE_PROTOCOL.md').read_bytes().replace(b'\r\n', b'\n').rstrip()
        self.assertEqual(L.spec_sha(text), L.spec_sha(text + b'\n\n## Pindaan 50d: kemudian\n\nteks\n'))
        for a, b in ((b'r_lo', b'r_xx'), (b'Hantar semula hibrid', b'X'), (b'R = 0.15', b'R = 0.05'), (b'H = 4.0 (G4-0 run 2', b'H = 4.3 (G4-0 run 2')):
            self.assertIn(a, text)
            self.assertNotEqual(L.spec_sha(text), L.spec_sha(text.replace(a, b)))
        c = text.index(b'## Pindaan 50c:')
        with self.assertRaises(ValueError):                          # a '## ' heading inside 50c would cut the hashed span
            L.spec_sha(text[:c] + text[c:].replace(b'\n### 3. Pengawal', b'\n## 3. Pengawal'))
        with self.assertRaises(ValueError):                          # 50c missing
            L.spec_sha(text[:c])

    def test_hard_cap_before_every_send(self):
        from scripts import modal_g4_0a as M
        import modal
        ok = {'rows': [], 'seconds': 10.}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(M.time, 'sleep', lambda s: None):
            path = Path(tmp)/'s.pkl'
            for kw, sends in (({'smoke_cost': 3.9}, 0), ({'project_prior': 9.4}, 0), ({'smoke_cost': 3.78}, 1)):
                fake = Fake([modal.exception.FunctionTimeoutError('x'), ok, ok, ok], [ok]*4)       # a resend must be checked again
                with mock.patch.object(M, 'step_job', fake), self.assertRaises(M.Paused):
                    M.send_step(state(**kw), path, [1, 2, 3, 4])
                self.assertEqual(fake.calls, sends, kw)

    def test_pause_marker_has_no_outcomes(self):
        from scripts import modal_g4_0a as M
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(L, 'STATE', Path(tmp)):
            M.write_paused(state(step_s=[40., 80.], rows=[{'action': 'update'}]), 'hard_cap', (17, 3, 1))
            rec = json.loads((Path(tmp)/'hybrid_paused.json').read_text())
        self.assertEqual((rec['rule'], rec['n_steps'], rec['mean_s'], rec['next']), ('hard_cap', 2, 60., {'seed': 17, 't': 3, 'attempt': 1}))
        self.assertNotIn('update', json.dumps(rec))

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

    def test_send_step_classes(self):
        import grpclib.exceptions
        import modal
        from scripts import modal_g4_0a as M
        ok = {'rows': [], 'seconds': 10.}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(M.time, 'sleep', lambda s: None):
            path = Path(tmp)/'s.pkl'
            for first in (grpclib.exceptions.StreamTerminatedError('x'), AttributeError('x'), ValueError('x')):      # raised by the iterator
                S = state()
                with mock.patch.object(M, 'step_job', Fake(first, [ok, ok])):
                    self.assertEqual(len(M.send_step(S, path, [1, 2])), 2)
                self.assertEqual((S['billed_s'], S['lost_s'], S['inflight'], S.get('code_error')), (20., 600., 0, None))
            for back in (modal.exception.RemoteError('x'), modal.exception.FunctionTimeoutError('x'), modal.exception.InternalFailure('x'), OSError()):
                S = state()
                with mock.patch.object(M, 'step_job', Fake([ok, back], [ok, ok])):
                    M.send_step(S, path, [1, 2])
                self.assertEqual((S['billed_s'], S['lost_s']), (30., 300.), back)
            for back in (ValueError('bug'), AttributeError('bug'), modal.exception.ExecutionError('x')):             # returned: code error
                S = state()
                with mock.patch.object(M, 'step_job', Fake([ok, back])), self.assertRaises(SystemExit):
                    M.send_step(S, path, [1, 2])
                self.assertIn(type(back).__name__, S['code_error'])
            S = state(); fake = Fake(*[OSError()]*6)
            with mock.patch.object(M, 'step_job', fake), self.assertRaises(SystemExit):
                M.send_step(S, path, [1, 2])
            self.assertEqual((fake.calls, S.get('code_error'), S['lost_s']), (6, None, 3600.))

    def test_trace_roundtrip(self):
        from scripts import modal_g4_0a as M
        x = np.random.default_rng(0).random((32, 100)) < .3
        got = M.unpack([{'trace': np.packbits(x, axis=1).tobytes()}])[0]
        np.testing.assert_array_equal(got, x.astype(float))


def state(**kw):
    return dict({'billed_s': 0., 'lost_s': 0., 'smoke_cost': .008, 'project_prior': 5.10, 'step_s': []}, **kw)


class Fake:
    """step_job stand-in: each round is a list of results, or an exception the iterator itself raises."""

    def __init__(self, *rounds):
        self.rounds, self.calls = list(rounds), 0

    def starmap(self, args, **kw):
        self.calls += 1; r = self.rounds.pop(0)
        if isinstance(r, BaseException):
            raise r
        return r


class Infra(Exception):
    pass


class Slow(Exception):
    pass


def kind(e):
    return {'Infra': 'infra', 'Slow': 'timeout'}.get(type(e).__name__, 'invalid')


class PauseIsFinal(unittest.TestCase):
    """50c 3.3 and 3.5: the marker blocks hybrid, and final can only record g4_0_invalid."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup); self.state = Path(self.tmp.name)
        p = mock.patch.object(L, 'STATE', self.state); p.start(); self.addCleanup(p.stop)
        (self.state/'hybrid_paused.json').write_text('{"rule": "hard_cap"}')

    def test_hybrid_refuses(self):
        from scripts import modal_g4_0a as M
        with mock.patch.object(L, 'require', lambda *a: {'manifest_sha': 'sha'}), self.assertRaisesRegex(SystemExit, 'paused for cost'):
            M.hybrid.info.raw_f()

    def test_final_records_invalid_only_with_the_flag(self):
        import sys
        import types
        import word_energy.tracking as W
        (self.state/'manifest.json').write_text(json.dumps({'status': 'fail', 'manifest_sha': 'sha', 'ids': []}))
        with mock.patch.dict(sys.modules, {'mlflow': mock.MagicMock()}) as mods, mock.patch.object(W, 'log_contract', lambda *a: None):
            mods['mlflow'].start_run.return_value.__enter__.return_value.info.run_id = 'run'
            with self.assertRaises(SystemExit):
                L.stage_final(types.SimpleNamespace(abandon_paused=False))
            self.assertFalse((self.state/'final.json').exists())
            L.stage_final(types.SimpleNamespace(abandon_paused=True))
        self.assertEqual(json.loads((self.state/'final.json').read_text())['verdict'], 'g4_0_invalid')


class HardCapPlaces(unittest.TestCase):
    def test_attempt_1_and_resume_are_checked(self):
        from scripts import modal_g4_0a as M
        ok = {'rows': [], 'seconds': 10.}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'s.pkl'
            S = state(smoke_cost=3.786)
            with mock.patch.object(M, 'step_job', Fake([{'rows': [], 'seconds': 200.}])):
                M.send_step(S, path, [1])                                   # attempt 0 fits (one job: W for 1 job)
                with mock.patch.object(M, 'step_job', Fake()) as f, self.assertRaises(M.Paused):
                    M.send_step(S, path, [1, 2, 3, 4])                      # attempt 1 is checked again
                self.assertEqual(f.calls, 0)
            resumed = state(smoke_cost=3.7, lost_s=4*300.*2)                # inflight charges already folded into lost_s
            with mock.patch.object(M, 'step_job', Fake()) as f, self.assertRaises(M.Paused):
                M.send_step(resumed, path, [1, 2, 3, 4])
            self.assertEqual(f.calls, 0)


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

    def test_raised_by_iterator_is_infrastructure(self):             # 50c 3.4(c)
        def send(targets, n=[0]):
            n[0] += 1
            if n[0] == 1:
                raise ValueError('stream')
            return [{'rows': [], 'seconds': 50.} for _ in targets]
        S, out = L.control_loop(send, kind, 'sha', 1., 5., 5.262e-5)
        self.assertEqual((out, S['infra']), ('complete', 1))

    def test_stream_errors_raised_are_infrastructure(self):
        import grpclib.exceptions
        from scripts import modal_g4_0a as M
        for err in (grpclib.exceptions.StreamTerminatedError('x'), AttributeError('x')):
            (L.STATE/'control_state.pkl').unlink(missing_ok=True); script = [err]

            def send(targets):
                if script:
                    raise script.pop(0)
                return [{'rows': [], 'seconds': 50.} for _ in targets]
            S, out = L.control_loop(send, M.classify, 'sha', 1., 5., 5.262e-5)
            self.assertEqual((out, S['infra']), ('complete', 1), err)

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
