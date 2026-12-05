"""Pindaan 50a / G4-0 local stages (USD 0): manifest, dp, parity, traj (classical), power, final.
  .venv/Scripts/python scripts/run_g4_0a.py manifest --project-prior-usd X
  .venv/Scripts/python scripts/run_g4_0a.py dp | parity | traj --seed 17 | power | final
Modal stages smoke and hybrid: scripts/modal_g4_0a.py. The `control` stage is NOT written (see the note on section 6a).
Every stage record is written once, atomically, into .g4_0a/; an existing record is never overwritten.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import g4_0_core as C
from scripts import g4_vec as V

STATE = ROOT/'.g4_0a'
KERNEL_SHA = {'scripts/g4_vec_jax.py': '0c79231ce07ec6a214b0d250344028e4741f10e76e6e60999baaa4b4716555e4',
              'scripts/g4_vec.py': '6c30e71d38fbc59d6595dd6bc1193963e7db9a6890801ee793ffda865494e2c0'}
HASHED = ('notes/SENSE_MECHANISM_GATE_PROTOCOL.md', 'scripts/g4_vec.py', 'scripts/g4_vec_jax.py', 'scripts/g4_dp_bound.py', 'scripts/g4_0_core.py',
          'scripts/run_g4_0a.py', 'scripts/modal_g4_0a.py', 'scripts/fast_pt.py', 'scripts/run_p43.py', 'scripts/run_p38.py', 'scripts/run_p40.py',
          'scripts/g23_common.py', 'gpu_port/src/batch_harness.py', '.p48_rows.json.gz',
          'scripts/run_r5_thrml.py', 'scripts/run_z1gpt.py', 'scripts/run_z1g.py', 'scripts/run_r5b_pt.py', 'scripts/run_p42.py', 'scripts/run_g1.py',
          'scripts/run_p38b.py', '.p38_classical.json',
          *sorted(str(p.relative_to(ROOT)).replace('\\', '/') for p in (ROOT/'word_energy').rglob('*.py') if '__pycache__' not in p.parts),
          'scripts/run_p41.py', '.p40_results.json', '.p41_results.json', '.p43_results.json', '.p46_results.json')
ARTIFACT_SHA = {'.p41_results.json': '5dd3b4729fc70cd7d5aaf89e32cbef35fdffc53c6d7c0837e65b46f0b1930a7f',
                '.p43_results.json': '299d461a17cb1a24c5c9fd0536340c6603a07166df8881db4579efb0c423b830'}
CONTROL_TIMEOUT_S, CONTROL_INFRA_RESENDS, CONTROL_TIMEOUT_RESENDS = 230, 2, 1
POWER_R = (.01, .1, .5, .9, .99); POWER_SHIFT = (.1, .2, .4, .8); POWER_RHO = (0., .4); POWER_N = 20_000; POWER_BATCH = 2000


def sha(path):
    return hashlib.sha256((ROOT/path).read_bytes()).hexdigest()


def atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + '.tmp'); tmp.write_text(text, encoding='utf-8'); tmp.replace(path)


def spec_sha(data=None):
    """Hash of the frozen text from the 50a heading to the end of the 50c section (its subsections are ### only). Later
    amendments start with a new '## ' heading and do not change the hash. Fails closed if 50c is missing or cut short."""
    s = (ROOT/'notes'/'SENSE_MECHANISM_GATE_PROTOCOL.md').read_bytes() if data is None else data
    s = s.replace(b'\r\n', b'\n'); i = s.index(b'## Pindaan 50a:'); c = s.index(b'\n## Pindaan 50c:', i) + 1; j = s.find(b'\n## ', c + 3)
    j = len(s) if j < 0 else j
    if b'\n### 7. Had' not in s[c:j]:
        raise ValueError('frozen 50c text is incomplete (a "## " heading inside it?)')
    return hashlib.sha256(s[i:j].rstrip()).hexdigest()


def load(stage):
    f = STATE/f'{stage}.json'
    return json.loads(f.read_text(encoding='utf-8')) if f.exists() else None


def manifest():
    m = load('manifest')
    if m is None or m['status'] != 'ok':
        raise SystemExit('run a successful manifest stage first')
    changed = [p for p, h in m['hashes'].items() if sha(p) != h and p != 'notes/SENSE_MECHANISM_GATE_PROTOCOL.md']
    if changed or m['spec_sha256'] != spec_sha():
        raise SystemExit(f'files or frozen spec text changed since the manifest: {changed}')
    return m


def write_stage(stage, status, ids, man_sha, **kw):
    f = STATE/f'{stage}.json'
    if f.exists():
        raise SystemExit(f'{f.name} exists: every stage runs once')
    atomic(f, json.dumps({'status': status, 'n_runs': 1, 'manifest_sha': man_sha, 'ids': ids, **kw}, indent=1, default=float))
    print(stage.upper(), status, flush=True)


def require(*stages):
    man = manifest()
    for s in stages:
        r = load(s)
        if r is None or r['status'] != 'ok' or r['manifest_sha'] != man['manifest_sha']:
            raise SystemExit(f'stage {s} must have succeeded first')
    return man


# ---------------------------------------------------------------- fixtures (Pindaan 50 section 4 F1)

def seed_setup(seed, ctx=None):
    from scripts import run_p38 as Q, run_p40 as P40
    from scripts.run_p38b import load_theta
    cls = json.loads((ROOT/'.p38_classical.json').read_text())
    if ctx is None:
        D, info = Q.load_pw4(); d, h2 = Q.make_pw2(D)
        ctx = {'Q': Q, 'P40': P40, 'd': d, 'info': info, 'pw2_ok': h2 == cls['pw2_hashes'], 'host': Q.Host()}
    th, th_sha = load_theta(f'IB2_{seed}_start'); d, host = ctx['d'], ctx['host']
    opt, prec, st0 = P40.restored_state(host, seed, d['train_center'], d['train_cues'])
    r1 = float(max(np.abs(np.asarray(prec[k]) - th[k]).max() for k in th))
    ok = bool(ctx['pw2_ok'] and sorted(ctx['info']['keys_read']) == ['pw4_center', 'pw4_cues'] and th_sha == cls['manifest'][f'IB2_{seed}_start']['sha256'] and r1 <= 1e-8)
    return ctx, {'seed': seed, 'theta': th, 'P0': host.P(th), 'opt': opt, 'st0': st0, 'fixtures_ok': ok, 'R1': r1, 'theta_sha256': th_sha}


def stage_manifest(args):
    from scripts import g23_common as G23
    if (STATE/'manifest.json').exists():
        raise SystemExit('manifest exists')
    if args.project_prior_usd is None or not math.isfinite(args.project_prior_usd) or args.project_prior_usd < 0:
        raise SystemExit('--project-prior-usd (cumulative Modal CPU upper bound so far) is required')
    hashes = {p: sha(p) for p in HASHED}
    ctx, per = None, {}
    for s in C.SEEDS:
        ctx, st = seed_setup(s, ctx); per[s] = {k: st[k] for k in ('fixtures_ok', 'R1', 'theta_sha256')}
    ok = all(hashes[p] == h for p, h in {**KERNEL_SHA, **ARTIFACT_SHA}.items()) and all(v['fixtures_ok'] for v in per.values())
    git = lambda *a: subprocess.run(['git', *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    body = {'spec_sha256': spec_sha(), 'env_full': G23.env_report(ROOT), 'hashes': hashes, 'git_commit': git('rev-parse', 'HEAD'), 'git_dirty': git('status', '--porcelain', '--untracked-files=no'),
            'env': G23.env_report(ROOT)['versions'], 'rate_upper': G23.RATE_UPPER, 'project_prior_usd': args.project_prior_usd, 'seeds': C.SEEDS,
            'mc': 'not_approved', 'backend': 'local CPU (classical); Modal CPU thrml 0.1.4 (hybrid)', 'fixtures': per,
            'data_hashes': ctx['info']['hashes'], 'keys_read': ctx['info']['keys_read']}
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()
    write_stage('manifest', 'ok' if ok else 'fail', [C.make_id('manifest', 'exact')], digest, **body)


def stage_dp(args):
    from scripts import g4_dp_bound as D
    man = require()
    res = D.run_dp(progress=lambda x: print('DP rho', x['rho'], 'sup', f"{x['sup']:.4g}", flush=True))
    write_stage('dp', 'ok' if res['ok'] else 'fail', [C.make_id('dp', 'mc')], man['manifest_sha'], sups={x['rho']: x['sup'] for x in res['per_rho']},
                rho_dom=res['rho_dom'], u_eff=res['u_eff'], detail=res)


def stage_parity(args):
    from scripts import g4_dp_bound as D
    man = require('dp')
    rs = D.r_grid(); res = D.run_parity(np.unique(np.concatenate([rs, D.mirror_grid(rs)])), progress=lambda i, n: print('PARITY', i, '/', n, flush=True) if i % 100 == 0 else None)
    write_stage('parity', 'ok' if res['ok'] else 'fail', [C.make_id('parity', 'mc')], man['manifest_sha'], **{k: v for k, v in res.items() if k != 'ok'})


# ---------------------------------------------------------------- classical trajectories

def iid_reading(key, r, M):
    return np.array([np.random.default_rng(np.random.SeedSequence(key + [i])).binomial(M, r[i])/M for i in range(len(r))])


def arm_list(seed):
    """(name, lane, id fields, posterior(r, t) or None for exact): exact, 20 env, 20 cal, 28 bias = 69."""
    out = [('exact', 'exact', {}, None)]
    for lane, ns, n in (('env', 2, C.N_ENV), ('cal', 3, C.N_CAL)):
        out += [(f'{lane}{k:02d}', lane, {'rep': k, 'M': C.M_IID}, lambda r, t, ns=ns, k=k: iid_reading([501, ns, seed, k, t], r, C.M_IID)) for k in range(n)]
    for a, (shape, eta) in enumerate(C.ARMS):
        for M in C.BIAS_M:
            out.append((f'bias{a:02d}_M{M}', 'bias', {'arm': a, 'M': M},
                        lambda r, t, a=a, M=M, shape=shape, eta=eta: iid_reading([501, 5, seed, a, M, t], C.bias_r(r, shape, eta), M)))
    return out


def advance(ctx, st, P, opt_state, t, r_hat=None, post=None):
    """One update. Returns (P, opt_state, rel_err, r_exact, r_hat)."""
    Q, P40, host, d = ctx['Q'], ctx['P40'], ctx['host'], ctx['d']
    _, ws, us = P40.batch_rows(d, len(d['train_center']), st['seed'], t); r = host.r_exact(P, ws, us); g = host.grad(P, ws, us, r, Q.coef(C.B))
    if post is not None:
        r_hat = post(r, t)
    if r_hat is None:
        gh, rel = g, 0.
    else:
        gh = host.grad(P, ws, us, r_hat, Q.coef(C.B)); a, b = Q.flat(g), Q.flat(gh); rel = float(np.linalg.norm(b - a)/max(np.linalg.norm(a), Q.NORM_FLOOR))
    u, opt_state = st['opt'].update(gh, opt_state, P)
    return host.optax.apply_updates(P, u), opt_state, rel, r, r_hat


def dev_loss(ctx, P):
    return float(ctx['host'].loss(P, ctx['d']['dev_center'], ctx['d']['dev_cues']))


def stage_traj(args):
    man = require('dp', 'parity', 'smoke')
    if args.seed not in C.SEEDS:
        raise SystemExit('--seed 17|29|43')
    ctx, st = seed_setup(args.seed)
    if not st['fixtures_ok']:
        raise SystemExit('fixtures failed')
    Q = ctx['Q']; out = STATE/f'traj_{args.seed}'; out.mkdir(parents=True, exist_ok=True); exact = None
    for name, lane, ids, post in arm_list(args.seed):
        f = out/f'{name}.npz'
        if f.exists():                                       # resume: finished trajectories are kept, keys are deterministic
            z = np.load(f)
            if str(z['manifest_sha']) != man['manifest_sha']:
                raise SystemExit(f'stale chunk {f}')
            if name == 'exact':
                exact = z['theta']
            continue
        P, s = st['P0'], st['st0']; d, rel, L, theta = [], [], [], []
        for t in range(C.T):
            P, s, e, _, _ = advance(ctx, st, P, s, t, post=post); flat = Q.flat(P); rel.append(e)
            if name == 'exact':
                theta.append(flat)
            else:
                d.append(float(np.linalg.norm(flat - exact[t])))
            if t + 1 in C.CHECKS:
                L.append(dev_loss(ctx, P))
        arrays = {'rel_err': np.array(rel), 'L_dev': np.array(L), 'd': np.array(d), 'manifest_sha': man['manifest_sha']}
        if name == 'exact':
            exact = arrays['theta'] = np.stack(theta)
        tmp = out/f'{name}.tmp.npz'; np.savez(tmp, **arrays); tmp.replace(f)
        print('TRAJ', args.seed, name, flush=True)


def classical_summary(seed, man_sha):
    """Stats of one seed's 69 trajectories: d_ref, env, cal, bias detection."""
    out = STATE/f'traj_{seed}'; Z = {}
    for name, *_ in arm_list(seed):
        z = np.load(out/f'{name}.npz')
        if str(z['manifest_sha']) != man_sha:
            raise ValueError('stale chunk')
        Z[name] = {k: z[k] for k in ('rel_err', 'L_dev', 'd')}
    d_ref = np.median(np.stack([Z[f'env{k:02d}']['d'] for k in range(C.N_ENV)]), axis=0); Lx = Z['exact']['L_dev']
    stat = lambda n: C.traj_stats(Z[n]['d'], d_ref, Z[n]['rel_err'], Z[n]['L_dev'], Lx)
    env = [stat(f'env{k:02d}') for k in range(C.N_ENV)]; lim = C.limits(env)
    return {'d_ref': d_ref, 'L_exact': Lx, 'env': env, 'cal': [stat(f'cal{k:02d}') for k in range(C.N_CAL)],
            'bias': {(a, M): C.violated(stat(f'bias{a:02d}_M{M}'), lim) for a in range(len(C.ARMS)) for M in C.BIAS_M}}


# ---------------------------------------------------------------- power (80 cells, descriptive)

def power_cells():
    return [(r, sign*s, rho) for r in POWER_R for s in POWER_SHIFT for sign in (1, -1) for rho in POWER_RHO]


def power_cell(i, r, shift, rho, n=POWER_N, batch=POWER_BATCH):
    true = float(C.bias_r(r, 'uniform', shift)); rej = done = rep = 0
    while done < n:
        b = min(batch, n - done); rng = np.random.default_rng(np.random.SeedSequence([501, 9, i, rep]))
        p = V.rule_A(V.markov_batch(rng, np.full(b, true), np.full(b, rho)), np.full(b, r))['p']
        rej += int((p[np.isfinite(p)] < C.ALPHA).sum()); done += b; rep += 1
    return {'r': r, 'logit_shift': shift, 'rho': rho, 'n': n, 'rejections': rej, 'power': rej/n}


def stage_power(args):
    man = require('dp', 'parity')
    if load('traj') is None or load('control') is None:
        raise SystemExit('stage order: traj, control, then power')
    l4b = run_l4b(progress=lambda i, n: print('L4B', i, '/', n, flush=True))
    cells = []
    for i, c in enumerate(power_cells()):
        cells.append(power_cell(i, *c)); print('POWER', i + 1, '/ 80', flush=True)
    write_stage('power', 'ok', [C.make_id('power', 'power', arm=i) for i in range(len(cells))] + [C.make_id('power', 'l4b', rep=i) for i in range(l4b['n_chunks'])],
                man['manifest_sha'], n_cells=len(cells), cells=cells, l4b=l4b)


# ---------------------------------------------------------------- L4a (warning only) and L4b (descriptive)

L4A_P48_REFERENCE = {'n': 14_400, 'tau_median': 1.016, 'tau_q99': 1.82, 'tau_q999': 2.23, 'tau_max': 3.09, 'n_gt_3': 1}
L4B_STEPS, L4B_CHUNK_STEPS = 2_000_000, 4096
L4B_RHO = (0., .2, .4, .55, .7, .85)
L4B_STRESS = (1e-4, 3e-4, 1e-3, .003, .01, .1, .5, .9, .99, .999, .9997)


def l4a_report(rows):
    """rows: hybrid rows with 'seed', 't', 'attempt', 'reads'. Attempt-0 reads only; posterior index is fixed."""
    marked, steps, warn_steps = {}, {}, []
    for q in rows:
        if q['attempt'] != 0:
            continue
        band = 0
        for i, r in enumerate(q['reads']):
            in_band = r['tau'] is not None and 3. < r['tau'] <= 4.
            band += int(in_band); key = (q['seed'], i); steps[key] = steps.get(key, 0) + 1
            if in_band or r['label'] == 'ood':
                marked.setdefault(key, []).append(r['r'])
        if band >= 2:
            warn_steps.append([q['seed'], q['t']])
    persistent = [{'seed': s, 'posterior': i, 'fraction': len(v)/steps[(s, i)], 'r': v} for (s, i), v in sorted(marked.items()) if len(v) >= .2*steps[(s, i)]]
    return {'reference_p48': L4A_P48_REFERENCE, 'steps_with_ge2_tau_in_3_4': warn_steps, 'persistent': persistent, 'warning': bool(warn_steps or persistent)}


def l4b_chunk(idx, n_steps, pool):
    """n_steps simulated steps of 48 posteriors (46 from the P48 oracle pool inside the domain, 2 from the stress set), one rho per step."""
    import jax
    import jax.numpy as jnp
    from scripts import g4_vec_jax as J
    rng = np.random.default_rng(np.random.SeedSequence([501, 8, idx])); n = L4B_CHUNK_STEPS
    r = np.concatenate([rng.choice(pool, (n, 46)), rng.choice(np.array(L4B_STRESS), (n, 2))], axis=1)
    rho = np.repeat(rng.choice(np.array(L4B_RHO), n)[:, None], C.N_POST, axis=1)
    key = jax.random.fold_in(jax.random.fold_in(jax.random.key(501), 8), idx)
    cnt = J._sim(key, jnp.asarray(r.ravel()), jnp.asarray(rho.ravel()))
    flat = jnp.asarray(r.ravel()); step = 1 << 13                  # slices keep the binomial matrix near 50 MB
    p = np.concatenate([J.rule_A_from_counts(cnt[a:a + step], flat[a:a + step], pad=step)[1] for a in range(0, n*C.N_POST, step)])
    K = np.asarray(cnt).sum((1, 2)).reshape(n, C.N_POST); p = p.reshape(n, C.N_POST)
    design = np.minimum(r, 1. - r) < C.R_LO
    tested = np.isfinite(p) & ~design; reject = tested & (np.where(np.isfinite(p), p, 1.) < C.ALPHA)
    deg_far = ((K == 0) | (K == V.N)) & (V.N*np.minimum(r, 1. - r) > 7.) & ~design
    guard = (((~tested).sum(1) < C.INCONCLUSIVE_AT) & ~deg_far.any(1))[:n_steps]      # step guard of section 4, before any rejection
    tested, reject = tested[:n_steps], reject[:n_steps]
    return {'steps': int(n_steps), 'tests': int(tested.sum()), 'rejections': int(reject.sum()), 'steps_passing_guard': int(guard.sum()),
            'tests_in_passing_steps': int(tested[guard].sum()), 'rejections_in_passing_steps': int(reject[guard].sum())}


def run_l4b(total=L4B_STEPS, progress=None):
    import gzip
    pool = np.array([q['oracle'] for q in json.load(gzip.open(ROOT/'.p48_rows.json.gz', 'rt'))], dtype=np.float64)
    pool = pool[np.minimum(pool, 1. - pool) >= C.R_LO]; n_chunks = -(-total//L4B_CHUNK_STEPS); out = STATE/'l4b'; out.mkdir(parents=True, exist_ok=True)
    man_sha = (load('manifest') or {}).get('manifest_sha'); sums = {}
    for i in range(n_chunks):
        f = out/f'{i:05d}.json'
        if f.exists():
            part = json.loads(f.read_text())
            if part.pop('manifest_sha') != man_sha:
                raise SystemExit(f'stale chunk {f}')
        else:
            part = l4b_chunk(i, min(L4B_CHUNK_STEPS, total - i*L4B_CHUNK_STEPS), pool); atomic(f, json.dumps(dict(part, manifest_sha=man_sha)))
        for k, v in part.items():
            sums[k] = sums.get(k, 0) + v
        if progress and (i % 20 == 0 or i == n_chunks - 1):
            progress(i + 1, n_chunks)
    return {**sums, 'n_chunks': n_chunks, 'rate_unconditional': sums['rejections']/max(sums['tests'], 1),
            'rate_in_passing_steps': sums['rejections_in_passing_steps']/max(sums['tests_in_passing_steps'], 1), 'definition': 'guard = untested < 3 and no far degenerate; no CP claim'}


# ---------------------------------------------------------------- control (Pindaan 50b)

def artifact_report():
    """(a), descriptive: counts per (file, target, arm) on the recorded N = 32,000 artifacts. No p-values, no verdict effect."""
    out = {}
    for name, want in ARTIFACT_SHA.items():
        if sha(name) != want:
            raise ValueError(f'artifact hash differs: {name}')
        for q in json.loads((ROOT/name).read_text())['rows']:
            c = out.setdefault(f"{name}|{q['target']}|{q['arm']}", {'n': 0, 'err02': 0, 'degenerate': 0, 'tau_gt_4': 0, 'rhat_nonfinite': 0, 'minority_lt_5': 0})
            K = q['mean']*32_000
            c['n'] += 1; c['err02'] += int(abs(q['mean'] - q['oracle']) >= .02); c['degenerate'] += int(bool(q['degenerate'])); c['tau_gt_4'] += int(q['tau'] > 4)
            c['rhat_nonfinite'] += int(not math.isfinite(q['rhat'])); c['minority_lt_5'] += int(min(K, 32_000 - K) < 5)
    return out


def atomic_pickle(path, obj):
    import pickle
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as fh:
        pickle.dump(obj, fh)
    tmp.replace(path)


def control_loop(send, classify, man_sha, spent_before_usd, project_prior_usd, rate_upper):
    """Job control of Pindaan 50b. send(list of targets) -> list (same order) of {'rows', 'seconds'} or an exception object
    (it may also raise). classify(exc) -> 'infra' | 'timeout' | 'invalid'. Returns (state, outcome) with outcome 'complete',
    'invalid' or 'paused_cost'. State persists across pauses and client crashes; keys never change."""
    import pickle
    path = STATE/'control_state.pkl'
    if path.exists():
        with open(path, 'rb') as fh:
            S = pickle.load(fh)
        if S['manifest_sha'] != man_sha:
            raise SystemExit('stale control state')
    else:
        S = {'manifest_sha': man_sha, 'done': {}, 'billed_s': 0., 'lost_s': 0., 'infra': 0, 'timeouts': {}, 'inflight': [], 'invalid': None}
    if S['inflight']:                                        # the client died with jobs out: infrastructure interruption
        S['lost_s'] += CONTROL_TIMEOUT_S*len(S['inflight']); S['infra'] += 1; S['inflight'] = []; S['done'] = {}
        if S['infra'] > CONTROL_INFRA_RESENDS:
            S['invalid'] = 'infrastructure failures exceeded'
    worst = 4*CONTROL_TIMEOUT_S*rate_upper
    while S['invalid'] is None and len(S['done']) < len(C.CONTROL_TARGETS):
        spent = spent_before_usd + (S['billed_s'] + S['lost_s'])*rate_upper
        if not all(math.isfinite(v) and v >= 0 for v in (spent, project_prior_usd)):
            raise ValueError('bad cost input')
        if spent + worst > C.COST_CAP or project_prior_usd + spent + worst > C.PROJECT_CAP:
            atomic_pickle(path, S)
            atomic(STATE/'control_paused.json', json.dumps({'spent_usd': spent, 'billed_s': S['billed_s'], 'lost_s': S['lost_s'], 'reason': 'cost cap'}))
            return S, 'paused_cost'
        todo = [t for t in C.CONTROL_TARGETS if t not in S['done']]
        S['inflight'] = todo; atomic_pickle(path, S)
        raised = False
        try:
            res = send(todo)
        except Exception as e:                               # 50c 3.4(c): raised by the iterator = infrastructure
            res, raised = [e]*len(todo), True
        S['inflight'] = []
        if len(res) != len(todo):
            S['invalid'] = 'wrong number of job results'; break
        kinds = []
        for t, r in zip(todo, res):
            if isinstance(r, BaseException):
                kind = 'infra' if raised else classify(r); kinds.append(kind); S['lost_s'] += CONTROL_TIMEOUT_S
                if kind == 'timeout':
                    S['timeouts'][t] = S['timeouts'].get(t, 0) + 1
                    if S['timeouts'][t] > CONTROL_TIMEOUT_RESENDS:
                        S['invalid'] = f'second timeout of target {t}'
                elif kind != 'infra':
                    S['invalid'] = f'{type(r).__name__}: {str(r)[:200]}'
            else:
                S['done'][t] = r; S['billed_s'] += r['seconds']
        if 'infra' in kinds and S['invalid'] is None:        # all four are resent with the same keys
            S['infra'] += 1; S['done'] = {}
            if S['infra'] > CONTROL_INFRA_RESENDS:
                S['invalid'] = 'infrastructure failures exceeded'
        atomic_pickle(path, S)
    atomic_pickle(path, S)
    paused = STATE/'control_paused.json'
    if paused.exists():
        paused.unlink()
    return S, 'invalid' if S['invalid'] else 'complete'


def control_record(S, outcome, oracles, f1, unpack):
    """Build (status, ids, extra fields). Any defect gives status 'invalid'; nothing is ever counted as a flag by failing."""
    extra = {'f1': f1, 'billed_s': S['billed_s'], 'lost_s': S['lost_s'], 'infra_resends': S['infra'], 'timeouts': S['timeouts']}
    ids = C.control_ids()
    try:
        if outcome != 'complete':
            raise ValueError(S['invalid'] or outcome)
        if f1.get('ok') is not True:
            raise ValueError('F1 failed')
        rows = []
        for t in C.CONTROL_TARGETS:
            job = S['done'][t]['rows']
            for q, x in zip(job, unpack(job)):
                if q['posterior'] != t or not abs(q['oracle'] - oracles[t]) <= 1e-10:
                    raise ValueError('remote oracle or target differs')
                rows.append(C.control_row(x, q['oracle'], t, q['arm'], q['rep'], q['trace_sha256']))
        counts = C.control_counts(rows)
        extra.update({'n_rows': len(rows), 'rows': rows, 'counts': counts, 'passed': C.control_passed(counts), 'artifacts': artifact_report(),
                      't3_registered': counts['3']['0']['tested_no_reject_err02']})
        return 'ok', ids, extra
    except (ValueError, KeyError, TypeError, IndexError) as e:
        extra.update({'n_rows': 0, 'reason': str(e)[:300], 'passed': False})
        return 'invalid', ids, extra


# ---------------------------------------------------------------- final

def stage_final(args):
    import mlflow
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    from scripts import run_p38 as Q
    man = load('manifest')
    if man is None:
        raise SystemExit('no manifest')
    if (STATE/'final.json').exists():
        raise SystemExit('final.json exists: every stage runs once')
    if man['status'] == 'ok':
        manifest()                                                  # files and spec unchanged
    rec = {}
    for name in C.STAGES[:-1]:
        r = load(name)
        if r is not None:
            r['ids'] = [tuple(i) for i in r['ids']]; rec[name] = r
    if 'dp' in rec:
        rec['dp']['sups'] = {float(k): v for k, v in rec['dp']['sups'].items()}
    if 'traj' in rec:
        rec['traj']['gates'] = {int(k): v for k, v in rec['traj']['gates'].items()}
    paused = ((STATE/'hybrid_paused.json').exists() or ('traj' not in rec and (STATE/'hybrid_state.pkl').exists())
              or ('control' not in rec and (STATE/'control_paused.json').exists()))
    if paused and not args.abandon_paused:
        raise SystemExit('a run is paused or unfinished: no verdict (use --abandon-paused only if it will never be resumed)')
    if 'smoke' in rec and 'traj' in rec:                            # the t = 0 binding is only known after traj
        rec['smoke']['traj_t0_equal'] = rec['traj'].get('smoke_equal')
    verdict = 'g4_0_invalid' if paused else C.decide_g4_0(rec)
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(Q.EXPERIMENT)
    with mlflow.start_run(run_name='g4-0a-calibration') as run:      # logged before the record, so a logging failure can be repeated
        mlflow.set_tags({'stage': 'pindaan50a-g4-0', 'execution_tier': 'thrml_simulator', 'device_class': 'remote_simulator', 'verdict': verdict,
                         'semcor_read': 'false', 'pw_eval_read': 'false', 'host_move': 'cluster-flip', 'rerun_of_mlflow': '0810f72494194238a2bcc6291ead713b', 'execution_tier_classical': 'classical'})
        log_contract(mlflow, RunContract('thrml_simulator', 'remote_simulator', 'G4-0 run 2 (Pindaan 50a/50b/50c): hybrid PT+CF IB2 T=300 against exact and IID envelopes, DP-certified rule A',
                                         'loss = mean_j A_{S\\j} - A_S', '{-1,+1} spins; r(h=+1)', 'beta = 1; kappa ladder', 'gadget PT+CF M3; classical exact/IID arms',
                                         501, 'WikiText-2 FIT pw2 (pw4_* only)', '190k train / 10k dev', 'gadget k=2 43 spins, k=1 22 spins',
                                         'two-state Markov null is a stress model; FIT-dev only; simulator, no chip', chain_count=V.C_CH, burn_in=50, sample_count=V.N_SMP),
                     {'verdict': verdict})
        for f in sorted(STATE.glob('*.json')):
            mlflow.log_artifact(str(f), 'stages')
        if (STATE/'hybrid_state.pkl').exists():                      # trajectory npz files are bound by the hashes in traj.json
            mlflow.log_artifact(str(STATE/'hybrid_state.pkl'), 'state')
        run_id = run.info.run_id
    write_stage('final', 'ok', [C.make_id('final', 'exact')], man['manifest_sha'], verdict=verdict, mlflow_run=run_id, abandoned=bool(paused))
    print('RUN', run_id, 'VERDICT', verdict)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=('manifest', 'dp', 'parity', 'traj', 'power', 'final'))
    ap.add_argument('--seed', type=int); ap.add_argument('--project-prior-usd', type=float); ap.add_argument('--abandon-paused', action='store_true')
    args = ap.parse_args()
    {'manifest': stage_manifest, 'dp': stage_dp, 'parity': stage_parity, 'traj': stage_traj, 'power': stage_power, 'final': stage_final}[args.stage](args)


if __name__ == '__main__':
    main()
