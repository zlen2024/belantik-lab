"""Pindaan 50a / G4-0 Modal CPU stages. NOT approved to run until the user approves each one with a cost estimate.
  .venv/Scripts/python -m modal run scripts/modal_g4_0a.py::smoke
  .venv/Scripts/python -m modal run scripts/modal_g4_0a.py::hybrid      # after smoke and the three local classical traj runs
  .venv/Scripts/python -m modal run scripts/modal_g4_0a.py::control     # after traj (Pindaan 50b canary)
Official sampler fast_pt.pt_cf_cached (M3: warm 50, 100 segments) plus the ladder cache; keys [501, 4, seed, t, posterior, attempt].
"""
from pathlib import Path
import hashlib
import sys
import time

import modal

ROOT = Path(__file__).resolve().parents[1]
PINS = ['jax==0.12.0.1', 'jaxlib==0.12.0.1', 'numpy==2.5.4', 'optax==0.2.9', 'thrml==0.1.4', 'equinox==0.13.8', 'jaxtyping==0.3.11', 'scipy==1.18.1']
SHIPPED = ('run_r5_thrml.py', 'run_r5b_pt.py', 'run_z1g.py', 'run_z1gpt.py', 'run_g1.py', 'g23_common.py', 'run_p38.py', 'run_p40.py', 'run_p41.py',
           'run_p42.py', 'run_p43.py', 'fast_pt.py')
image = modal.Image.debian_slim(python_version='3.13').pip_install(*PINS).env({'PYTHONPATH': '/root'}).add_local_dir(
    ROOT/'word_energy', remote_path='/root/word_energy', ignore=['**/__pycache__/**'])
for f_ in SHIPPED:
    image = image.add_local_file(ROOT/'scripts'/f_, f'/root/scripts/{f_}')
image = image.add_local_file(ROOT/'gpu_port'/'src'/'batch_harness.py', '/root/gpu_port/src/batch_harness.py')
app = modal.App('word-energy-g4-0a', image=image)
WARM, N_SEG, WIN_PER_JOB = 50, 100, 4
SMOKE_LIMIT_USD = .10
RETRIES, RETRY_WAIT_S = 6, 60
STEP_TIMEOUT_S = 300


def _sample(theta, wins, seed, t, attempt):
    """All posteriors of the given windows. Returns rows with the packed cold trace (3200 bits)."""
    import numpy as np
    from scripts import run_r5_thrml as R, run_z1gpt as G, fast_pt as F, run_p38 as Q
    jax, _, _ = R._imports(); p = {k: np.asarray(v) for k, v in theta.items()}; out = []
    for i, w, c2 in wins:
        for j, S in enumerate(Q.subsets(c2)):
            pi = 3*i + j; path = (501, 4, seed, t, pi, attempt); key = jax.random.key(path[0])
            for v in path[1:]:
                key = jax.random.fold_in(key, v)
            rng = np.random.default_rng(np.random.SeedSequence(list(path))); cfr = np.random.default_rng(np.random.SeedSequence(list(path) + [7]))
            x = F.pt_cf_cached(G.gadget_ladder(p, w, S), len(S), key, rng, WARM, N_SEG, cfr)[0]
            f, PP, _, _ = R.classical(p); packed = np.packbits(x.astype(bool), axis=1).tobytes()
            out.append({'post': pi, 'oracle': float(R.exact_posterior(f, PP, w, S)), 'trace': packed, 'trace_sha256': hashlib.sha256(packed).hexdigest()})
    return out


@app.function(cpu=1.0, memory=2048, timeout=STEP_TIMEOUT_S, retries=0, max_containers=12)
def step_job(theta, wins, seed, t, attempt):
    from gpu_port.src.batch_harness import cached_classical
    t0 = time.perf_counter()
    with cached_classical():
        rows = _sample(theta, wins, seed, t, attempt)
    return {'rows': rows, 'seconds': time.perf_counter() - t0}


@app.function(cpu=1.0, memory=2048, timeout=450, retries=0, max_containers=4)      # 4 x 450 s x RATE_UPPER = 0.095 <= 0.10
def smoke_job(theta, wins, seed):
    """Uncached first, then cached, same keys, same container."""
    from gpu_port.src.batch_harness import cached_classical
    t0 = time.perf_counter(); plain = _sample(theta, wins, seed, 0, 0); t1 = time.perf_counter()
    with cached_classical():
        cached = _sample(theta, wins, seed, 0, 0)
    t2 = time.perf_counter()
    return {'plain': plain, 'cached': cached, 'plain_s': t1 - t0, 'cached_s': t2 - t1, 'billed_s': time.perf_counter() - t0}


def _canary(theta, w, S, target):
    """40 canary readings of one target: arm 0 without CF, arm 1 with CF; keys [501, 6, target, arm, key]."""
    import numpy as np
    from scripts import run_r5_thrml as R, run_z1gpt as G, fast_pt as F
    jax, _, _ = R._imports(); p = {k: np.asarray(v) for k, v in theta.items()}; out = []
    for arm in (0, 1):
        for k in range(20):
            path = (501, 6, target, arm, k); key = jax.random.key(path[0])
            for v in path[1:]:
                key = jax.random.fold_in(key, v)
            rng = np.random.default_rng(np.random.SeedSequence(list(path))); cfr = np.random.default_rng(np.random.SeedSequence(list(path) + [7])) if arm else None
            x = F.pt_cf_cached(G.gadget_ladder(p, w, S), len(S), key, rng, WARM, N_SEG, cfr)[0]
            f, PP, _, _ = R.classical(p); packed = np.packbits(x.astype(bool), axis=1).tobytes()
            out.append({'posterior': target, 'arm': arm, 'rep': k, 'oracle': float(R.exact_posterior(f, PP, w, S)), 'trace': packed,
                        'trace_sha256': hashlib.sha256(packed).hexdigest()})
    return out


@app.function(cpu=1.0, memory=2048, timeout=230, retries=0, max_containers=4)
def control_job(theta, w, S, target):
    from gpu_port.src.batch_harness import cached_classical
    t0 = time.perf_counter()
    with cached_classical():
        rows = _canary(theta, w, S, target)
    return {'rows': rows, 'seconds': time.perf_counter() - t0}


def classify(e):
    """Pindaan 50b job failures. FunctionTimeoutError is not a builtin TimeoutError; builtin OSError covers connection errors."""
    if isinstance(e, modal.exception.FunctionTimeoutError):
        return 'timeout'
    if isinstance(e, (modal.exception.ConnectionError, modal.exception.InternalFailure, OSError)):
        return 'infra'
    return 'invalid'


def classify_hybrid(e):
    """50c 3.4(b): an exception object in the hybrid result list. 'infra' is resent with the same keys; anything else is a code error."""
    kinds = (modal.exception.FunctionTimeoutError, modal.exception.InternalFailure, modal.exception.RemoteError, modal.exception.ConnectionError, OSError)
    return 'infra' if isinstance(e, kinds) else 'code'


@app.local_entrypoint()
def control():
    import numpy as np
    sys.path.insert(0, str(ROOT))
    from scripts import run_g4_0a as L, g23_common as G23
    man = L.require('dp', 'parity', 'smoke'); tr = L.load('traj')
    if tr is None or tr['manifest_sha'] != man['manifest_sha']:
        raise SystemExit('control needs the traj record')
    if L.load('control') is not None:
        raise SystemExit('control record exists: every stage runs once')
    from scripts import run_p41 as P41, run_r5_thrml as R
    th, diff, rows_t, dinfo = P41.reconstruct()
    f1 = {'oracle_max_abs_diff': float(max(diff[5], diff[6])), 'keys_read': list(dinfo['keys_read'])}
    f1['ok'] = bool(f1['oracle_max_abs_diff'] <= 1e-12 and sorted(f1['keys_read']) == ['pw4_center', 'pw4_cues'])
    args, oracles = {}, {}
    for target, t, w, S, _, _ in P41.targets(rows_t):
        theta = {k: np.asarray(v) for k, v in th[t].items()}; f, PP, _, _ = R.classical(theta)
        oracles[target] = float(R.exact_posterior(f, PP, w, S)); args[target] = (theta, int(w), [int(c) for c in S], target)
    send = lambda targets: list(control_job.starmap([args[t] for t in targets], return_exceptions=True))
    if f1['ok']:
        S, outcome = L.control_loop(send, classify, man['manifest_sha'], tr['cost_upper_usd'], man['project_prior_usd'], G23.RATE_UPPER)
    else:
        S, outcome = {'done': {}, 'billed_s': 0., 'lost_s': 0., 'infra': 0, 'timeouts': {}, 'invalid': 'F1 failed'}, 'invalid'
    if outcome == 'paused_cost':                              # no stage record: resumable only after an amendment
        print('PAUSED_COST'); return
    status, ids, extra = L.control_record(S, outcome, oracles, f1, unpack)
    L.write_stage('control', status, ids, man['manifest_sha'], cost_upper_usd=G23.cost(S['billed_s'] + S['lost_s']), **extra)
    print('CONTROL', status, 'passed', extra['passed'])


def jobs_for(ctx, theta_np, seed, t):
    d = ctx['d']; idx = ctx['P40'].minibatch(len(d['train_center']), seed, t)
    wins = [(n, int(d['train_center'][i]), [int(x) for x in d['train_cues'][i][:2]]) for n, i in enumerate(idx)]
    return [wins[a:a + WIN_PER_JOB] for a in range(0, len(wins), WIN_PER_JOB)]


def unpack(rows):
    import numpy as np
    return [np.unpackbits(np.frombuffer(q['trace'], np.uint8).reshape(32, -1), axis=1)[:, :100].astype(np.float64) for q in rows]


def reads_of(rows):
    from scripts import g4_0_core as C
    return [C.read_posterior(x, q['oracle']) for x, q in zip(unpack(rows), rows)]


@app.local_entrypoint()
def smoke():
    import numpy as np
    sys.path.insert(0, str(ROOT))
    from scripts import run_g4_0a as L, g4_0_core as C, g23_common as G23
    man = L.require('dp', 'parity')
    if L.load('smoke') is not None:
        raise SystemExit('smoke record exists: every stage runs once')
    ctx, st = L.seed_setup(17)
    assert st['fixtures_ok']
    theta = {k: np.asarray(v) for k, v in st['P0'].items()}; groups = jobs_for(ctx, theta, 17, 0)
    res = list(smoke_job.starmap([(theta, w, 17) for w in groups]))
    plain = sorted((q for r in res for q in r['plain']), key=lambda q: q['post']); cached = sorted((q for r in res for q in r['cached']), key=lambda q: q['post'])
    ra, rb = reads_of(plain), reads_of(cached)
    n_equal = sum(a['trace_sha256'] == b['trace_sha256'] and a['oracle'] == b['oracle'] and x == y for a, b, x, y in zip(plain, cached, ra, rb))
    billed = sum(r['billed_s'] for r in res); cost = G23.cost(billed)
    step_s = sum(r['billed_s'] - r['plain_s'] for r in res)
    full = step_s*300*3*C.SAFETY*G23.RATE_UPPER
    status = 'ok' if n_equal == C.N_POST and len(plain) == C.N_POST else 'fail'      # only equality decides validity (50a section 9)
    # Rule A results stay sealed: only hashes and timings are written or printed.
    L.write_stage('smoke', status, [C.make_id('smoke', 'hyb', seed=17, t=0, posterior=i, attempt=0) for i in range(len(plain))], man['manifest_sha'],
                  n_equal=n_equal, traj_t0_equal=None, hashes={q['post']: q['trace_sha256'] for q in cached}, billed_s=billed, cost_upper_usd=cost,
                  step_seconds=step_s, over_cost_limit=bool(cost > SMOKE_LIMIT_USD), jobs=[{k: r[k] for k in ('plain_s', 'cached_s', 'billed_s')} for r in res])
    print('SMOKE equal', n_equal, '/ 48; cost upper', round(cost, 4), 'USD; projected hybrid upper', round(full, 3), 'USD (cap', C.COST_CAP, ')')


class Paused(Exception):
    """A cost rule of 50c section 3 says stop. Final for the hybrid arm."""


def spent_usd(S):
    sys.path.insert(0, str(ROOT))
    from scripts import g23_common as G23
    return S['smoke_cost'] + G23.cost(S['billed_s'] + S['lost_s'])


def round_worst(n_jobs):
    sys.path.insert(0, str(ROOT))
    from scripts import g23_common as G23
    return G23.cost(n_jobs*STEP_TIMEOUT_S)


def write_paused(S, rule, nxt, proj=None):
    """The hybrid pause marker: costs and timings only, no outcome field."""
    import json
    import numpy as np
    sys.path.insert(0, str(ROOT))
    from scripts import run_g4_0a as L, g4_0_core as C
    s = S['step_s']
    L.atomic(L.STATE/'hybrid_paused.json', json.dumps({
        'rule': rule, 'spent_usd': spent_usd(S), 'round_worst_usd': round_worst(WIN_PER_JOB), 'reserve_usd': C.CONTROL_RESERVE, 'cap_usd': C.COST_CAP,
        'project_cap_usd': C.PROJECT_CAP, 'project_prior_usd': S['project_prior'], 'n_steps': len(s), 'mean_s': float(np.mean(s)) if s else None,
        'p90_s': float(np.percentile(s, 90)) if s else None, 'projection': proj, 'billed_s': S['billed_s'], 'lost_s': S['lost_s'],
        'next': dict(zip(('seed', 't', 'attempt'), nxt))}))


def send_step(S, path, args):
    """One (seed, t, attempt), at most 1 + 5 sends with the same keys. The hard cap is checked before every send. Anything raised by
    the iterator is infrastructure (no output of that round is used); exception objects follow classify_hybrid."""
    sys.path.insert(0, str(ROOT))
    from scripts import g4_0_core as C
    for send in range(RETRIES):
        if C.hard_cap(spent_usd(S), round_worst(len(args)), S['project_prior']):
            _save_state(path, S)
            raise Paused('hard_cap')
        S['inflight'] = len(args); _save_state(path, S)
        try:
            res = list(step_job.starmap(args, return_exceptions=True))
        except Exception as e:
            S['lost_s'] += STEP_TIMEOUT_S*len(args); S['inflight'] = 0; _save_state(path, S)
            last = e
        else:
            bad = [r for r in res if isinstance(r, BaseException)]
            S['billed_s'] += sum(r['seconds'] for r in res if not isinstance(r, BaseException)); S['lost_s'] += STEP_TIMEOUT_S*len(bad); S['inflight'] = 0
            code = [e for e in bad if classify_hybrid(e) == 'code']
            if code:
                S['code_error'] = repr(code[0])[:300]
            _save_state(path, S)
            if code:
                raise SystemExit(f'hybrid stopped on a code error: {S["code_error"]} (state saved, lost seconds charged)')
            if not bad:
                return res
            last = bad[0]
        print('INFRA', type(last).__name__, str(last)[:200], '| send', send + 1, 'of', RETRIES, flush=True)
        if send < RETRIES - 1:
            time.sleep(RETRY_WAIT_S)
    raise SystemExit(f'hybrid stopped: {RETRIES - 1} resends failed in a row (state saved; the run can be resumed)')


def _save_state(path, obj):
    import pickle
    tmp = path.with_suffix('.tmp')
    with open(tmp, 'wb') as fh:
        pickle.dump(obj, fh)
    tmp.replace(path)


@app.local_entrypoint()
def hybrid():
    import pickle
    import numpy as np
    sys.path.insert(0, str(ROOT))
    from scripts import run_g4_0a as L, g4_0_core as C, g23_common as G23
    man = L.require('dp', 'parity', 'smoke'); sm = L.load('smoke')
    if L.load('traj') is not None:
        raise SystemExit('traj record exists: every stage runs once')
    if (L.STATE/'hybrid_paused.json').exists():              # 50c 3.3
        raise SystemExit('hybrid is paused for cost: close with final --abandon-paused (g4_0_invalid)')
    classical = {s: L.classical_summary(s, man['manifest_sha']) for s in C.SEEDS}          # all 207 must exist first
    ctx, sts = None, {}
    for s in C.SEEDS:
        ctx, sts[s] = L.seed_setup(s, ctx)
    host, Q = ctx['host'], ctx['Q']
    exact = {s: np.load(L.STATE/f'traj_{s}'/'exact.npz')['theta'] for s in C.SEEDS}
    path = L.STATE/'hybrid_state.pkl'
    if path.exists():
        with open(path, 'rb') as fh:
            S = pickle.load(fh)
        if S['manifest_sha'] != man['manifest_sha']:
            raise SystemExit('stale hybrid state')
        if S.get('code_error'):                                # 50a.1: never resumed
            raise SystemExit('hybrid stopped on a code error: close with final --abandon-paused (g4_0_invalid)')
    else:
        S = {'manifest_sha': man['manifest_sha'], 't': 0, 'stop': None, 'smoke_equal': None, 'billed_s': 0., 'lost_s': 0., 'step_s': [], 'rows': [],
             'seed': {s: {'P': {k: np.asarray(v) for k, v in sts[s]['P0'].items()}, 'opt': sts[s]['st0'], 'd': [], 'rel': [], 'L': []} for s in C.SEEDS}}
    paused = None; S['smoke_cost'] = sm['cost_upper_usd']; S['project_prior'] = man['project_prior_usd']
    # rows of an uncommitted step (pause/stop mid-step) are re-read with the same keys and must hash the same
    prior = S.setdefault('prior', {})
    prior.update({(q['seed'], q['t'], q['attempt']): q['sha'] for q in S['rows'] if q['t'] >= S['t']})
    if S.get('inflight'):                                      # client died with jobs out: charge them in full
        S['lost_s'] += STEP_TIMEOUT_S*S['inflight']; S['inflight'] = 0
        _save_state(path, S)
    if S['stop'] is None:
        S['rows'] = [q for q in S['rows'] if q['t'] < S['t']]
    while S['t'] < C.T and S['stop'] is None and paused is None:
        t = S['t']; pend = {}
        for si, s in enumerate(C.SEEDS):                       # a step is committed only after all three seeds finished it
            spent = sm['cost_upper_usd'] + G23.cost(S['billed_s'] + S['lost_s'])
            proj = C.cost_projection(spent, S['step_s'], (C.T - t)*3 - si, G23.RATE_UPPER, man['project_prior_usd'])
            if proj['paused']:
                paused = proj; write_paused(S, 'projection', (s, t, 0), proj); break
            me = S['seed'][s]; P = host.P(me['P']); theta = {k: np.asarray(v) for k, v in me['P'].items()}; groups = jobs_for(ctx, theta, s, t)
            step_billed = 0.
            for attempt in (0, 1):
                try:
                    res = send_step(S, path, [(theta, w, s, t, attempt) for w in groups])
                except Paused as e:
                    paused = {'rule': str(e), 'spent_usd': spent_usd(S)}; write_paused(S, str(e), (s, t, attempt)); break
                secs = sum(r['seconds'] for r in res); step_billed += secs
                rows = sorted((q for r in res for q in r['rows']), key=lambda q: q['post'])
                if t == 0 and s == 17 and attempt == 0:
                    S['smoke_equal'] = all(sm['hashes'][str(q['post'])] == q['trace_sha256'] for q in rows)
                    if not S['smoke_equal']:
                        S['stop'] = 'smoke_mismatch'
                if prior.get((s, t, attempt), [q['trace_sha256'] for q in rows]) != [q['trace_sha256'] for q in rows]:
                    S['code_error'] = 'resumed hashes differ'; _save_state(path, S)
                    raise SystemExit('resumed step does not reproduce the recorded hashes')
                reads = reads_of(rows); _, ws, us = ctx['P40'].batch_rows(ctx['d'], len(ctx['d']['train_center']), s, t)
                if np.abs(host.r_exact(P, ws, us) - np.array([q['oracle'] for q in rows])).max() > 1e-10:
                    S['code_error'] = 'remote oracle differs'; _save_state(path, S)
                    raise SystemExit('remote oracle differs from host oracle')
                action = C.step_decision(reads, attempt)
                S['rows'].append({'seed': s, 't': t, 'attempt': attempt, 'action': action, 'reads': reads,
                                  'trace': [q['trace'] for q in rows], 'sha': [q['trace_sha256'] for q in rows]})
                if action != 'retry' or S['stop']:
                    break
            if paused:
                break
            S['step_s'].append(step_billed)
            if S['stop'] is None and action != 'update':
                S['stop'] = action
            if S['stop']:
                break
            r_hat = np.array([x.mean() for x in unpack(rows)])
            Pn, opt, rel, _, _ = L.advance(ctx, sts[s], P, me['opt'], t, r_hat=r_hat)
            pend[s] = (Pn, opt, rel)
        if paused or S['stop']:
            break
        for s, (Pn, opt, rel) in pend.items():
            me = S['seed'][s]; me['P'] = {k: np.asarray(v) for k, v in Pn.items()}; me['opt'] = opt; me['rel'].append(rel)
            me['d'].append(float(np.linalg.norm(Q.flat(Pn) - exact[s][t])))
            if t + 1 in C.CHECKS:
                me['L'].append(L.dev_loss(ctx, Pn))
        S['t'] = t + 1; _save_state(path, S)
        if t % 10 == 0:
            print('STEP', t, 'billed upper USD', round(sm['cost_upper_usd'] + G23.cost(S['billed_s'] + S['lost_s']), 3), flush=True)
    _save_state(path, S)
    if paused:                                                 # 50c 3.3: final for the hybrid; no stage record, close with final --abandon-paused
        print('PAUSED_COST', paused); return
    if S['stop'] == 'smoke_mismatch':
        L.write_stage('traj', 'fail', C.classical_ids(), man['manifest_sha'], n_classical=207, fixtures_ok=False, stop_reason='smoke_mismatch', gates={},
                      cost_upper_usd=sm['cost_upper_usd'] + G23.cost(S['billed_s'] + S['lost_s'])); return
    gates, detected = {}, {}
    if S['stop'] is None:
        for s in C.SEEDS:
            c, me = classical[s], S['seed'][s]
            hyb = C.traj_stats(me['d'], c['d_ref'], me['rel'], me['L'], c['L_exact'])
            gates[s] = C.seed_gate(c['env'], c['cal'], hyb) | {'hybrid': hyb}
    for s in C.SEEDS:
        for a, (shape, eta) in enumerate(C.ARMS):
            detected[(shape, eta, s)] = bool(classical[s]['bias'][(a, 3200)])
    ids = C.classical_ids() + [C.make_id('traj', 'hyb', seed=q['seed'], t=q['t'], posterior=i, attempt=q['attempt']) for q in S['rows'] for i in range(C.N_POST)]
    file_sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    provenance = {'hybrid_state_sha256': file_sha(path), 'classical_npz_sha256': {f'{s}/{a[0]}': file_sha(L.STATE/f'traj_{s}'/f'{a[0]}.npz') for s in C.SEEDS for a in L.arm_list(s)},
                  'bias_arms': C.ARMS, 'hybrid_rows': [{'seed': q['seed'], 't': q['t'], 'attempt': q['attempt'], 'action': q['action'], 'sha': q['sha'],
                                                       'reads': [[r['label'], r['p'], r['tau'], r['K'], r['r']] for r in q['reads']]} for q in S['rows']]}
    L.write_stage('traj', 'ok', ids, man['manifest_sha'], n_classical=207, fixtures_ok=all(v['fixtures_ok'] for v in sts.values()),
                  stop_reason=S['stop'], gates=gates, smoke_equal=S['smoke_equal'], eta_star=C.eta_star(detected),
                  bias_violations={f'{s}_{a}_{M}': v for s in C.SEEDS for (a, M), v in classical[s]['bias'].items()},
                  billed_s=S['billed_s'], lost_s=S['lost_s'], l4a=L.l4a_report(S['rows']), **provenance, cost_upper_usd=sm['cost_upper_usd'] + G23.cost(S['billed_s'] + S['lost_s']))
