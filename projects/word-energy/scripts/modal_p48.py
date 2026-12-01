"""Pindaan 48 / P48 on Modal CPU (spec frozen in commit cef9e27): hybrid IB2 T = 100 with PT+CF M3 via fast_pt.pt_cf_cached.
  .venv/Scripts/python -m modal run scripts/modal_p48.py            # full run (approved: "Pradaftar dan run", <= USD 1.6 at 3x)
Gadget keys: key(48) folded with (seed, t, pi); rng SeedSequence([48, seed, t, pi]); CF rng + [7]; pi = 3i + j. 4 windows per job.
"""
from pathlib import Path
import gzip, json, subprocess, sys, time

import modal

ROOT = Path(__file__).resolve().parents[1]
PINS = ['jax==0.12.0.1', 'jaxlib==0.12.0.1', 'numpy==2.5.4', 'optax==0.2.9', 'thrml==0.1.4', 'equinox==0.13.8', 'jaxtyping==0.3.11', 'scipy==1.18.1']
F_OUT, F_ROWS, D_TRAIN = ROOT/'.p48_results.json', ROOT/'.p48_rows.json.gz', ROOT/'.p48_train'
image = modal.Image.debian_slim(python_version='3.13').pip_install(*PINS).env({'PYTHONPATH': '/root'}).add_local_dir(
    ROOT/'word_energy', remote_path='/root/word_energy', ignore=['**/__pycache__/**'])
for f_ in ('run_r5_thrml.py', 'run_r5b_pt.py', 'run_z1g.py', 'run_z1gpt.py', 'run_g1.py', 'g23_common.py', 'run_p38.py', 'run_p40.py', 'run_p41.py', 'run_p42.py',
           'run_p43.py', 'fast_pt.py', 'run_p48.py'):
    image = image.add_local_file(ROOT/'scripts'/f_, f'/root/scripts/{f_}')
app = modal.App('word-energy-p48', image=image)
JOB_EST_S = 12*3.
LEAN_FILES = ('G3Linear.lean', 'P43ClusterFlip.lean')


@app.function(cpu=1.0, memory=2048, timeout=1800, retries=0, max_containers=12)
def remote_windows(theta, wins, seed, t, n, warm):
    """wins: list of (i, w, c2). Returns rows for all 3 posteriors of each window."""
    from scripts import run_p38 as Q, run_p48 as P
    out = []
    for i, w, c2 in wins:
        for j, S in enumerate(Q.subsets(c2)):
            pi = 3*i + j; r = P.pt_post_fast(theta, w, S, (48, seed, t, pi), n=n, warm=warm)
            r.update({'seed': seed, 't': t, 'post': pi}); out.append(r)
    return out


def lean_ok():
    res = []
    for f_ in LEAN_FILES:
        r = subprocess.run(['lake', 'env', 'lean', f_], cwd=ROOT/'theory', stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900)
        res.append((r.returncode == 0 and 'sorry' not in r.stdout + r.stderr, r.returncode))
    return all(a for a, _ in res), [b for _, b in res]


def local_part():
    sys.path.insert(0, str(ROOT))
    import numpy as np
    from scripts import run_p38 as Q, run_p48 as P, g23_common as C
    from scripts.run_p38b import load_theta
    from scripts.modal_p38 import fixtures
    cls = json.loads((ROOT/'.p38_classical.json').read_text())
    D, dinfo = Q.load_pw4(); d, h2 = Q.make_pw2(D); assert h2 == cls['pw2_hashes'], 'pw2 differs from P38'
    f1 = {'keys_read': dinfo['keys_read'], 'ok': sorted(dinfo['keys_read']) == ['pw4_center', 'pw4_cues']}
    host = Q.Host(); ntr = len(d['train_center']); lean = lean_ok(); ctx = {'Q': Q, 'P': P, 'C': C, 'host': host, 'd': d, 'ntr': ntr}
    thetas, shas, P0, st0, r1, opt = {}, {}, {}, {}, {}, None
    for s in P.SEEDS:
        th, shas[s] = load_theta(f'IB2_{s}_start'); assert shas[s] == cls['manifest'][f'IB2_{s}_start']['sha256']; thetas[s] = th
        opt, prec, st0[s] = P.restored_state(host, s, d['train_center'], d['train_cues']); P0[s] = host.P(th)
        r1[s] = float(max(np.abs(np.asarray(prec[k]) - th[k]).max() for k in th))
    fx = fixtures(Q, C, host, d, thetas[17], P.minibatch(ntr, 17, 0))
    L0 = {s: host.loss(P0[s], d['dev_center'], d['dev_cues']) for s in P.SEEDS}
    ex = {s: P.trajectory(host, opt, P0[s], st0[s], d, ntr, s, lambda r, t: r) for s in P.SEEDS}
    print('EXACT done', flush=True)
    d_iid = {c: {s: [] for s in P.SEEDS} for c in P.CHECKS}; dL_iid = {c: {s: [] for s in P.SEEDS} for c in P.CHECKS}
    for s in P.SEEDS:
        for k in range(P.K_IID):
            Pk = P.trajectory(host, opt, P0[s], st0[s], d, ntr, s, lambda r, t, k=k, s=s: P.iid_post(r, s, k, t)[0])
            for c in P.CHECKS:
                d_iid[c][s].append(P.dist(Pk[c], ex[s][c])); dL_iid[c][s].append(host.loss(Pk[c], d['dev_center'], d['dev_cues']) - L0[s])
        print('IID done seed', s, flush=True)
    dL_ex = {c: {s: host.loss(ex[s][c], d['dev_center'], d['dev_cues']) - L0[s] for s in P.SEEDS} for c in P.CHECKS}
    ok_local = bool(f1['ok'] and fx['F2_ok'] and fx['F3_ok'] and lean[0] and all(v <= 1e-8 for v in r1.values()))
    rep = {'spec_commit': P.SPEC, 'F1': f1, 'fixtures': fx, 'lean': {'ok': lean[0], 'exit': lean[1], 'files': LEAN_FILES}, 'R1_max_abs_diff': r1, 'theta_start_sha256': shas,
           'L0_dev': L0, 'dL_exact': dL_ex, 'd_iid': d_iid, 'median_d_iid': {c: {s: float(np.median(v)) for s, v in dd.items()} for c, dd in d_iid.items()},
           'dL_iid_mean': {c: {s: float(np.mean(v)) for s, v in dd.items()} for c, dd in dL_iid.items()}, 'local_ok': ok_local}
    print('LOCAL', json.dumps({k: v for k, v in rep.items() if k not in ('d_iid',)}), flush=True)
    ctx.update({'thetas': thetas, 'P0': P0, 'st0': st0, 'opt': opt, 'ex': ex, 'rep': rep}); return ctx


D_STATE = ROOT/'.p48_state'; LOST_ATTEMPT2_USD = 0.10; RETRIES, RETRY_WAIT_S = 6, 60
P48_APPROVED_CAP = 4.426144053640582 + 2.5        # Pindaan 48b: user approved up to USD 2.5 for P48


def _save(name, obj):
    """Atomic pickle into .p48_state/ (Pindaan 48a)."""
    import pickle
    D_STATE.mkdir(exist_ok=True); tmp = D_STATE/(name + '.tmp')
    with open(tmp, 'wb') as fh:
        pickle.dump(obj, fh)
    tmp.replace(D_STATE/name)


def _load(name, spec):
    import pickle
    f = D_STATE/name
    if not f.exists():
        return None
    with open(f, 'rb') as fh:
        obj = pickle.load(fh)
    return obj if obj.get('spec') == spec else None


def _is_conn_error(e):
    s = f'{type(e).__name__}: {e}'
    return any(x in s for x in ('SSL', 'Connection', 'connection', '_transport', 'getaddrinfo', 'StreamTerminated', 'Timeout', 'timed out', 'GRPC', 'grpc', 'Unavailable'))


@app.local_entrypoint()
def main():
    import numpy as np, mlflow, optax
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    sys.path.insert(0, str(ROOT))
    from scripts import run_p38 as Q, run_p48 as P, g23_common as C
    from word_energy.sense_gate_training import CLIP, LR
    t0 = time.monotonic()
    loc_state = _load('local.pkl', P.SPEC)
    if loc_state is None:
        ctx = local_part(); host, d, ntr, rep = ctx['host'], ctx['d'], ctx['ntr'], ctx['rep']
        _save('local.pkl', {'spec': P.SPEC, 'rep': rep, 'ex': {s: {c: {k: np.asarray(v) for k, v in pp.items()} for c, pp in e.items()} for s, e in ctx['ex'].items()},
                            'thetas': ctx['thetas'], 'P0': {s: {k: np.asarray(v) for k, v in pp.items()} for s, pp in ctx['P0'].items()}, 'st0': ctx['st0']})
        ex, thetas, P0, st0 = ctx['ex'], ctx['thetas'], ctx['P0'], ctx['st0']
    else:
        print('RESUME local part from .p48_state/local.pkl', flush=True)
        D, _ = Q.load_pw4(); d, _ = Q.make_pw2(D); host = Q.Host(); ntr = len(d['train_center']); rep = loc_state['rep']
        ex, thetas, P0, st0 = loc_state['ex'], loc_state['thetas'], {s: host.P(v) for s, v in loc_state['P0'].items()}, loc_state['st0']
    opt = optax.chain(optax.clip_by_global_norm(CLIP), optax.adam(LR))
    spent = 4.426144053640582 + LOST_ATTEMPT2_USD   # cumulative upper after P44 (.p44_results.json) + lost attempt 2 (Pindaan 48a); P45-P47 local
    assert abs(json.loads((ROOT/'.p44_results.json').read_text())['cost_usd_upper_cumulative'] - 4.426144053640582) < 1e-9
    st = _load('step.pkl', P.SPEC)
    if st is None:
        i0 = P.minibatch(ntr, 17, 0)[0]; w0, c0 = int(d['train_center'][i0]), [int(x) for x in d['train_cues'][i0][:2]]
        rem = remote_windows.remote(thetas[17], [(0, w0, c0)], 0, 0, 20, 5)
        loc = [P.pt_post_fast(thetas[17], w0, S, (48, 0, 0, j), n=20, warm=5) for j, S in enumerate(Q.subsets(c0))]
        f4 = {'equal': [a['trace_sha256'] == b['trace_sha256'] for a, b in zip(loc, rem)]}; f4['ok'] = all(f4['equal'])
        st = {'spec': P.SPEC, 'f4': f4, 't_next': 0, 'Ps': {s: {k: np.asarray(v) for k, v in pp.items()} for s, pp in P0.items()}, 'sts': dict(st0), 'rows': [], 'audits': [],
              'Ph': {}, 'secs': sum(r['seconds'] for r in rem), 'secs_lost': 0., 'per_post': [], 'per_job': JOB_EST_S, 'retries': 0}
        _save('step.pkl', st)
    else:
        print('RESUME from step', st['t_next'], flush=True)
    f4 = st['f4']; print('F4', f4, flush=True); fixtures_ok = bool(rep['local_ok'] and f4['ok'])
    dirs = P.directions(Q.flat(P0[17]).size)
    rows, audits, Ph, per_post = st['rows'], st['audits'], {c: {s: host.P(v) for s, v in m.items()} for c, m in st['Ph'].items()}, st['per_post']
    secs, secs_lost, per_job = st['secs'], st['secs_lost'], st['per_job']; cost_ok, stop, gate_fail = True, None, False
    if not fixtures_ok:
        stop = 'fixtures failed'
    else:
        Ps = {s: host.P(v) for s, v in st['Ps'].items()}; sts = dict(st['sts']); n_jobs = len(P.SEEDS)*P.B//P.WIN_PER_JOB
        for t in range(st['t_next'], P.T):
            specs = {s: P.batch_rows(d, ntr, s, t) for s in P.SEEDS}; est = spent + C.cost(secs + secs_lost + n_jobs*per_job)
            if est > min(P.COST_CAP, P48_APPROVED_CAP):
                cost_ok = False; stop = f'cost guard before step {t}: projected {est:.2f}'; break
            jobs = []
            for s in P.SEEDS:
                th = {k: np.asarray(v) for k, v in Ps[s].items()}; wins = [(n_i, int(d['train_center'][i]), [int(x) for x in d['train_cues'][i][:2]]) for n_i, i in enumerate(specs[s][0])]
                jobs += [(th, wins[a:a + P.WIN_PER_JOB], s, t, P.N_SEG, P.WARM) for a in range(0, len(wins), P.WIN_PER_JOB)]
            for attempt in range(RETRIES):
                try:
                    res = list(remote_windows.starmap(jobs, return_exceptions=True)); break
                except Exception as e:                    # connection loss (Pindaan 48a): resend the whole step with the same keys
                    if not _is_conn_error(e) or attempt == RETRIES - 1:
                        raise
                    secs_lost += n_jobs*per_job; st['retries'] += 1
                    print('RETRY step', t, 'attempt', attempt + 1, type(e).__name__, str(e)[:120], flush=True); time.sleep(RETRY_WAIT_S)
            bad = [str(r) for r in res if not isinstance(r, list)]
            if bad:
                raise SystemExit(f'job failed: {bad[:3]}')
            new = [x for r in res for x in r]; rows.extend(new); js = [sum(x['seconds'] for x in r) for r in res]; secs += sum(js)
            per_job = max(JOB_EST_S if t == 0 else 0., float(np.percentile(js, 90))); per_post += [x['seconds'] for x in new]
            for s in P.SEEDS:
                _, ws, us = specs[s]; rr = sorted([x for x in new if x['seed'] == s], key=lambda x: x['post'])
                rh = np.array([x['mean'] for x in rr]); se = np.array([x['se'] for x in rr]); r = host.r_exact(Ps[s], ws, us)
                audits.append(Q.audit(host, Ps[s], ws, us, Q.coef(P.B), r, rh, se, dirs) | {'seed': s, 't': t})
                u, sts[s] = opt.update(host.grad(Ps[s], ws, us, rh, Q.coef(P.B)), sts[s], Ps[s]); Ps[s] = host.optax.apply_updates(Ps[s], u)
                if t + 1 in P.CHECKS:
                    Ph.setdefault(t + 1, {})[s] = Ps[s]
            nconv = sum(x['converged'] for x in new)
            if t % 5 == 0 or t == P.T - 1 or nconv < len(new):
                print('STEP', t, 'converged', nconv, '/', len(new), 'max|z|', round(max(abs(x['z']) for x in new), 2), 'max|z_d|', round(max(abs(z) for a in audits[-3:] for z in a['z_d']), 2),
                      'cost_upper_cum', round(spent + C.cost(secs + secs_lost), 3), 'p90_job_s', round(per_job, 1), 'mean_post_s', round(float(np.mean([x['seconds'] for x in new])), 2), flush=True)
            if t == 0 and nconv < len(new):
                gate_fail = True; stop = 'mixing gate at t = 0'; break
            st.update({'t_next': t + 1, 'Ps': {s: {k: np.asarray(v) for k, v in pp.items()} for s, pp in Ps.items()}, 'sts': dict(sts), 'rows': rows, 'audits': audits,
                       'Ph': {c: {s: {k: np.asarray(v) for k, v in pp.items()} for s, pp in m.items()} for c, m in Ph.items()}, 'secs': secs, 'secs_lost': secs_lost,
                       'per_post': per_post, 'per_job': per_job})
            _save('step.pkl', st)
    complete = all(c in Ph and len(Ph[c]) == len(P.SEEDS) for c in P.CHECKS)
    d_hyb = {c: {s: P.dist(Ph[c][s], ex[s][c]) for s in Ph[c]} for c in Ph}
    dL_hyb = {c: {s: host.loss(Ph[c][s], d['dev_center'], d['dev_cues']) - rep['L0_dev'][s] for s in Ph[c]} for c in Ph}
    fid_pass, fid_per = P.fidelity_ok(d_hyb, rep['d_iid']) if complete else (False, {})
    integrity = P.rows_ok(rows) and complete
    verdict = 'p48_mixing_fail' if (gate_fail and fixtures_ok and cost_ok) else P.decide(fixtures_ok, integrity, cost_ok, rows, audits, fid_pass)
    if complete:
        D_TRAIN.mkdir(exist_ok=True)
        for s in P.SEEDS:
            np.savez(D_TRAIN/f'IB2_{s}_hyb_t100.npz', **{k: np.asarray(v) for k, v in Ph[100][s].items()})
    summ = {'n_rows': len(rows), 'n_converged': sum(r['converged'] for r in rows), 'max_abs_z': max((abs(r['z']) for r in rows), default=None),
            'mean_z': float(np.mean([r['z'] for r in rows])) if rows else None, 'max_rhat': max((r['rhat'] for r in rows), default=None),
            'min_ess': min((r['ess'] for r in rows), default=None), 'max_tau': max((r['tau'] for r in rows), default=None),
            'max_abs_zd': max((abs(z) for a in audits for z in a['z_d']), default=None), 'min_cos': min((a['cos'] for a in audits if a['g_norm'] >= Q.NORM_FLOOR), default=None),
            'fid_ratio': {c: {s: d_hyb[c][s]/rep['median_d_iid'][c][s] for s in d_hyb[c]} for c in d_hyb}, 'mean_cf_acc': float(np.mean([r['cf_acc'] for r in rows])) if rows else None,
            'mean_post_s': float(np.mean(per_post)) if per_post else None, 'p90_post_s': float(np.percentile(per_post, 90)) if per_post else None}
    compact = [{k: r[k] for k in ('seed', 't', 'post', 'w', 'cues', 'oracle', 'mean', 'se', 'z', 'rhat', 'ess', 'tau', 'converged', 'cf_acc', 'seconds')} for r in rows]
    with gzip.open(F_ROWS, 'wt') as fh:
        json.dump(compact, fh)
    out = {**{k: v for k, v in rep.items() if k != 'd_iid'}, 'd_iid': rep['d_iid'], 'F4': f4, 'd_hyb': d_hyb, 'dL_hybrid': dL_hyb, 'fidelity': {'pass': fid_pass, 'per_checkpoint': fid_per},
           'audits_hybrid': audits, 'summary': summ, 'cost_ok': cost_ok, 'stop_reason': stop, 'integrity': integrity, 'verdict': verdict, 'remote_seconds': secs,
           'remote_seconds_lost_retries': secs_lost, 'lost_attempt2_usd_upper': LOST_ATTEMPT2_USD, 'retries': st['retries'],
           'cost_usd_base': C.cost(secs + secs_lost, False), 'cost_usd_upper': C.cost(secs + secs_lost) + LOST_ATTEMPT2_USD,
           'cost_usd_upper_cumulative': spent + C.cost(secs + secs_lost), 'wall_seconds': time.monotonic() - t0}
    F_OUT.write_text(json.dumps(out, indent=1, default=str))
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(Q.EXPERIMENT)
    with mlflow.start_run(run_name='p48-long-hybrid') as run:
        mlflow.set_tags({'stage': 'pindaan48-p48', 'execution_tier': 'thrml_simulator', 'device_class': 'remote_simulator', 'verdict': verdict, 'semcor_read': 'false', 'pw_eval_read': 'false',
                         'execution_tier_exact': 'classical', 'execution_tier_iid': 'classical', 'execution_tier_hybrid': 'thrml_simulator+host_cluster_flip',
                         'host_move': 'cluster-flip MH is a host move, not native Gibbs; on Z1 it needs host-in-the-loop'})
        log_contract(mlflow, RunContract('thrml_simulator', 'remote_simulator', 'P48 hybrid IB2 T=100: PT+CF M3 cached sampler vs exact vs 10 IID replicates, fidelity at t=25/50/75/100, WikiText-2 FIT pw2',
                     'loss = mean_j A_{S\\j} - A_S; logP~ = sum b s + sum J s s', '{-1,+1} spins; r(h=+1)', 'beta = 1; kappa ladder 1,.7,.5,.35,.25',
                     'gadget PT+CF (fast_pt.pt_cf_cached) 50 warm + 100 segments; IID M=1000 K=10; clip 5 + Adam .01 restored state; T=100 B=16', 48, 'WikiText-2 FIT pw2 (pw4_* only)',
                     '190k train / 10k dev (P38 split)', 'gadget k=2 43 spins, k=1 22 spins', 'one hybrid trajectory per seed; 100 steps; simulator + host CF move; no extro-sim, no chip; remote seconds exclude container interpreter start',
                     chain_count=32, burn_in=P.WARM, sample_count=P.N_SEG),
                     {'verdict': verdict, 'cost_usd_upper': out['cost_usd_upper']})
        mlflow.log_dict(out, 'results.json'); mlflow.log_artifact(str(F_ROWS), 'rows')
        for f_ in LEAN_FILES:
            mlflow.log_artifact(str(ROOT/'theory'/f_), 'lean')
        for f_ in ('modal_p48.py', 'run_p48.py', 'fast_pt.py', 'run_p43.py', 'run_p40.py', 'run_p38.py'):
            mlflow.log_artifact(str(ROOT/'scripts'/f_), 'source_snapshot')
        print('RUN', run.info.run_id)
    print('VERDICT', verdict, stop, json.dumps(summ, default=str), 'cost_upper_cum', round(out['cost_usd_upper_cumulative'], 3))
