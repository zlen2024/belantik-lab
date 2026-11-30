"""Pindaan 38 / P38 on Modal CPU (spec frozen in commit f151dc8).
  .venv/Scripts/python -m modal run scripts/modal_p38.py --stage classical   # 12 full + 3 start checkpoints, dev loss table
  .venv/Scripts/python -m modal run scripts/modal_p38.py --stage hybrid      # fixtures F1-F4, exact twin + IID (local), gadget-PT hybrid
Gadget keys: key(38) folded with (seed, t, pi); rng SeedSequence([38, seed, t, pi]); pi = 3i + j (j: 0 S, 1 S\\1, 2 S\\2).
"""
from pathlib import Path
import hashlib, io, json, subprocess, sys, time

import modal

ROOT = Path(__file__).resolve().parents[1]
PINS = ['jax==0.12.0.1', 'jaxlib==0.12.0.1', 'numpy==2.5.4', 'optax==0.2.9', 'thrml==0.1.4', 'equinox==0.13.8', 'jaxtyping==0.3.11', 'scipy==1.18.1']
F_TRAIN, F_CLS, F_OUT = ROOT/'.p38_train', ROOT/'.p38_classical.json', ROOT/'.p38_results.json'
image = modal.Image.debian_slim(python_version='3.13').pip_install(*PINS).env({'PYTHONPATH': '/root'}).add_local_dir(
    ROOT/'word_energy', remote_path='/root/word_energy', ignore=['**/__pycache__/**'])
for f_ in ('run_r5_thrml.py', 'run_r5b_pt.py', 'run_z1g.py', 'run_z1gpt.py', 'run_g1.py', 'g23_common.py', 'run_p38.py'):
    image = image.add_local_file(ROOT/'scripts'/f_, f'/root/scripts/{f_}')
app = modal.App('word-energy-p38', image=image)
JOB_EST_S = 3*18.          # one job = one window = 3 posteriors (spec §7 estimate, re-projected from measured seconds)


def train_core(arm, seed, center, cues, updates):
    import time as t_, platform
    import numpy as np
    from word_energy.ising.exact_training import _imports
    from word_energy.shared_topics_training import optimise_portable
    from word_energy import ising_selector_b as IBm, sense_mixture_b as Bm
    jax, _, _ = _imports(); t0 = t_.monotonic()
    if arm == 'IB2':
        f, p = IBm.make_functions(), IBm.init_params(seed, 2000, 2000, 'IB2')
    else:
        K, d = {'B2': (2, 21), 'B2d6': (2, 6), 'B1w': (1, 32)}[arm]; f, p = Bm.make_functions(), Bm.init_params(seed, 2000, 2000, K, d)
    p, hist = optimise_portable(f, p, np.asarray(center, np.int64), np.asarray(cues, np.int64), seed, t0, updates=updates, time_limit=1800)
    return {'arm': arm, 'seed': seed, 'updates': updates, 'params': {k: np.asarray(v) for k, v in p.items()}, 'history': hist,
            'seconds': t_.monotonic() - t0, 'env': {'jax': jax.__version__, 'platform': platform.platform()}}


@app.function(cpu=2.0, memory=4096, timeout=3600, retries=0)
def remote_train(arm, seed, center, cues, updates):
    return train_core(arm, seed, center, cues, updates)


@app.function(cpu=1.0, memory=2048, timeout=1800, retries=0)
def remote_window(theta, w, c2, seed, t, i, n, warm):
    from scripts import g23_common as C, run_p38 as Q
    out = []
    for j, S in enumerate(Q.subsets(c2)):
        pi = 3*i + j; r = C.pt_post(theta, w, S, (38, seed, t, pi), (38, seed, t, pi), n=n, warm=warm)
        r.update({'seed': seed, 't': t, 'post': pi}); out.append(r)
    return out


def lean_ok():
    r = subprocess.run(['lake', 'env', 'lean', 'G3Linear.lean'], cwd=ROOT/'theory', stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900)
    return r.returncode == 0 and 'sorry' not in r.stdout + r.stderr, r.returncode


def spent_before():
    g3 = json.loads((ROOT/'.g3_results.json').read_text()); return float(g3['cost_usd_upper_g2_plus_g3'])


def load_params(name):
    import numpy as np
    blob = (F_TRAIN/f'{name}.npz').read_bytes()
    with np.load(io.BytesIO(blob)) as z:
        return {k: np.asarray(z[k], np.float64) for k in z.files}, hashlib.sha256(blob).hexdigest()


def classical(Q, C):
    import numpy as np, mlflow
    from word_energy import sense_mixture_b as Bm
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    D, dinfo = Q.load_pw4(); d, h2 = Q.make_pw2(D); spent = spent_before()
    jobs = [(a, s, d['train_center'].astype(np.int16), d['train_cues'].astype(np.int16), 6000) for a in Q.ARMS for s in Q.SEEDS]
    jobs += [('IB2', s, d['train_center'].astype(np.int16), d['train_cues'].astype(np.int16), Q.U_START) for s in Q.SEEDS]
    est = spent + 2*C.cost(len(jobs)*120.)
    print('classical jobs', len(jobs), 'projected cumulative upper', round(est, 3), flush=True)
    if est > Q.COST_CAP:
        raise SystemExit('cost guard')
    res = list(remote_train.starmap(jobs, return_exceptions=True)); bad = [str(r) for r in res if not isinstance(r, dict)]
    if bad:
        raise SystemExit(f'training failed: {bad[:3]}')
    F_TRAIN.mkdir(exist_ok=True); man = {}; secs = 0.
    host = Q.Host(); fB = Bm.make_functions()
    for r in res:
        name = f"{r['arm']}_{r['seed']}" + ('_start' if r['updates'] == Q.U_START else '')
        buf = io.BytesIO(); np.savez_compressed(buf, **r['params']); blob = buf.getvalue(); (F_TRAIN/f'{name}.npz').write_bytes(blob); secs += r['seconds']
        P = host.P(r['params']); f = host._loss if r['arm'] == 'IB2' else host.jax.jit(fB['loss'])
        L = sum(len(d['dev_center'][i:i + 2500])*float(f(P, host.jnp.asarray(d['dev_center'][i:i + 2500]), host.jnp.asarray(d['dev_cues'][i:i + 2500])))
                for i in range(0, Q.N_DEV, 2500))/Q.N_DEV
        man[name] = {'sha256': hashlib.sha256(blob).hexdigest(), 'seconds': r['seconds'], 'updates': r['updates'], 'n_params': int(sum(np.size(v) for v in r['params'].values())),
                     'loss_first_last': [r['history'][0][0], r['history'][-1][0]], 'dev_loss': L, 'env': r['env']}
        print(name, json.dumps({k: v for k, v in man[name].items() if k != 'env'}), flush=True)
    table = {a: {'dev_mean': float(np.mean([man[f'{a}_{s}']['dev_loss'] for s in Q.SEEDS])), 'dev_sd': float(np.std([man[f'{a}_{s}']['dev_loss'] for s in Q.SEEDS], ddof=1)),
                 'n_params': man[f'{a}_{Q.SEEDS[0]}']['n_params'], 'seconds_mean': float(np.mean([man[f'{a}_{s}']['seconds'] for s in Q.SEEDS]))} for a in Q.ARMS}
    out = {'spec_commit': Q.SPEC, 'data': dinfo, 'pw2_hashes': h2, 'manifest': man, 'table': table, 'remote_seconds': secs,
           'cost_usd_base': 2*C.cost(secs, False), 'cost_usd_upper': 2*C.cost(secs), 'cost_usd_upper_cumulative': spent + 2*C.cost(secs)}
    F_CLS.write_text(json.dumps(out, indent=1))
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(Q.EXPERIMENT)
    with mlflow.start_run(run_name='p38-classical') as run:
        mlflow.set_tags({'stage': 'pindaan38-p38', 'execution_tier': 'classical', 'device_class': 'cpu_gpu_simulator', 'semcor_read': 'false', 'pw_eval_read': 'false'})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'P38 classical arms IB2/B2/B2-d6/B1w on WikiText-2 FIT pw2 (Modal CPU)', 'held-out cue CE (model loss)', 'IB2 {-1,+1} h; B mixtures',
                     'n/a (exact)', 'Adam .01 clip 5 batch 128; 6000 updates (start: 500)', 0, f"s1-v4-fixture {dinfo['fixture_run']} pw4_* only -> pw2", '190k train / 10k dev SeedSequence([38,0])',
                     'vocab 2000 centres x 2000 cues', 'FIT-dev not independent; development only; no semantic claim'), {'cost_usd_upper': out['cost_usd_upper']})
        mlflow.log_dict(out, 'classical.json'); mlflow.log_artifact(str(ROOT/'scripts'/'modal_p38.py'), 'source_snapshot'); mlflow.log_artifact(str(ROOT/'scripts'/'run_p38.py'), 'source_snapshot')
        print('RUN', run.info.run_id)
    print('TABLE', json.dumps(table), 'cost_upper', round(out['cost_usd_upper'], 3))


def fixtures(Q, C, host, d, theta, windows):
    """F2 gradient identity (8 windows), F3 k=2 gadget certificate + TV + mapping (2 windows)."""
    import numpy as np
    from scripts import run_r5_thrml as R, run_z1g as Z
    P = host.P(theta); idx = windows[:8]; ws, us, _ = Q.posterior_rows(d['train_center'][idx], d['train_cues'][idx][:, :2])
    c = Q.coef(len(idx)); g = Q.flat(host.grad(P, ws, us, host.r_exact(P, ws, us), c)); ga = Q.flat(host.autodiff(P, d['train_center'][idx], d['train_cues'][idx]))
    f2 = float(np.abs(g - ga).max()/max(1., np.abs(ga).max()))
    cert = Z.certificate(Z.place(2), 2); f, PP, sc, logZ = R.classical(theta); tv, mp = [], []
    for i in windows[:2]:
        S = [int(x) for x in d['train_cues'][i][:2]]; w = int(d['train_center'][i]); b, e, J = R.mapping(theta, logZ, w, S); ex = Z.exact_compare(b, e, J, 2)
        tv.append(ex['tv_joint']); mp.append(abs(ex['p_h_orig'] - R.exact_posterior(f, PP, w, S)))
    return {'F2_rel': f2, 'F2_ok': f2 <= 1e-10, 'F3_cert_ok': bool(cert['ok']), 'F3_tv_max': float(max(tv)), 'F3_map_max': float(max(mp)),
            'F3_ok': bool(cert['ok'] and max(tv) <= 1e-12 and max(mp) <= 1e-12)}


def hybrid(Q, C):
    import numpy as np, mlflow
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    t0 = time.monotonic(); cls = json.loads(F_CLS.read_text()); spent = cls['cost_usd_upper_cumulative']
    D, dinfo = Q.load_pw4(); d, h2 = Q.make_pw2(D); assert h2 == cls['pw2_hashes'], 'pw2 differs from the classical stage'
    f1 = {'keys_read': dinfo['keys_read'], 'ok': sorted(dinfo['keys_read']) == ['pw4_center', 'pw4_cues']}
    lean = lean_ok(); host = Q.Host(); jnp = host.jnp; ntr = len(d['train_center'])
    thetas, shas = {}, {}
    for s in Q.SEEDS:
        thetas[s], shas[s] = load_params(f'IB2_{s}_start'); assert shas[s] == cls['manifest'][f'IB2_{s}_start']['sha256']
    fx = fixtures(Q, C, host, d, thetas[17], Q.minibatch(ntr, 17, 0)); print('F1', f1, 'F2/F3', json.dumps(fx), 'LEAN', lean, flush=True)
    # F4: local vs Modal bitwise trace on one posterior
    i0 = Q.minibatch(ntr, 17, 0)[0]; w0, c0 = int(d['train_center'][i0]), [int(x) for x in d['train_cues'][i0][:2]]
    call = remote_window.spawn(thetas[17], w0, c0, 0, 0, 0, 200, 5); loc = [C.pt_post(thetas[17], w0, S, (38, 0, 0, j), (38, 0, 0, j), n=200, warm=5) for j, S in enumerate(Q.subsets(c0))]
    rem = call.get(); secs = sum(r['seconds'] for r in rem)
    f4 = {'equal': [a['trace_sha256'] == b['trace_sha256'] for a, b in zip(loc, rem)]}; f4['ok'] = all(f4['equal']); print('F4', f4, flush=True)
    fixtures_ok = bool(f1['ok'] and fx['F2_ok'] and fx['F3_ok'] and f4['ok'] and lean[0])
    # exact twin and IID trajectories (local)
    opt = host.optax.adam(Q.LR); dim = Q.flat(host.P(thetas[17])).size; dirs = Q.directions(dim)
    L0 = {s: host.loss(host.P(thetas[s]), d['dev_center'], d['dev_cues']) for s in Q.SEEDS}

    def batch(s, t):
        idx = Q.minibatch(ntr, s, t); ws, us, Ss = Q.posterior_rows(d['train_center'][idx], d['train_cues'][idx][:, :2]); return idx, ws, us, Ss

    def run_traj(s, post):
        P = host.P(thetas[s]); st = opt.init(P)
        for t in range(Q.T):
            _, ws, us, _ = batch(s, t); r = host.r_exact(P, ws, us); g = host.grad(P, ws, us, post(r, s, t), Q.coef(Q.B))
            u, st = opt.update(g, st, P); P = host.optax.apply_updates(P, u)
        return host.loss(P, d['dev_center'], d['dev_cues'])
    dL_ex = {s: run_traj(s, lambda r, s_, t: r) - L0[s] for s in Q.SEEDS}
    dL_iid = {s: run_traj(s, lambda r, s_, t: Q.iid_post(r, s_, t)[0]) - L0[s] for s in Q.SEEDS}
    print('L0', L0, 'dL_ex', dL_ex, 'dL_iid', dL_iid, flush=True)
    rows, audits, iid_audits, cost_ok, stop, gate_fail, dL_hyb = [], [], [], True, None, False, {}
    for s in Q.SEEDS:                         # IID audit along the exact twin's first step, for reference
        P = host.P(thetas[s]); _, ws, us, _ = batch(s, 0); r = host.r_exact(P, ws, us); rh, se = Q.iid_post(r, s, 0)
        iid_audits.append(Q.audit(host, P, ws, us, Q.coef(Q.B), r, rh, se, dirs) | {'seed': s, 't': 0})
    if not fixtures_ok or not all(v < 0 for v in dL_ex.values()):
        stop = 'fixtures failed' if not fixtures_ok else 'dL_ex >= 0 for a seed: hybrid not sent'
    else:
        Ps = {s: host.P(thetas[s]) for s in Q.SEEDS}; sts = {s: opt.init(Ps[s]) for s in Q.SEEDS}; per_job = JOB_EST_S
        for t in range(Q.T):
            specs = {s: batch(s, t) for s in Q.SEEDS}
            est = spent + C.cost(secs + len(Q.SEEDS)*Q.B*per_job)
            if est > Q.COST_CAP:
                cost_ok = False; stop = f'cost guard before step {t}: projected {est:.2f}'; break
            jobs = [({k: np.asarray(v) for k, v in Ps[s].items()}, int(d['train_center'][i]), [int(x) for x in d['train_cues'][i][:2]], s, t, n_i, Q.N_SEG, Q.WARM)
                    for s in Q.SEEDS for n_i, i in enumerate(specs[s][0])]
            res = list(remote_window.starmap(jobs, return_exceptions=True)); bad = [str(r) for r in res if not isinstance(r, list)]
            if bad:
                raise SystemExit(f'job failed: {bad[:3]}')
            new = [x for r in res for x in r]; rows.extend(new); js = [sum(x['seconds'] for x in r) for r in res]; secs += sum(js); per_job = max(per_job, float(np.percentile(js, 90)))
            for s in Q.SEEDS:
                _, ws, us, _ = specs[s]; rr = sorted([x for x in new if x['seed'] == s], key=lambda x: x['post'])
                rh = np.array([x['mean'] for x in rr]); se = np.array([x['se'] for x in rr]); r = host.r_exact(Ps[s], ws, us)
                audits.append(Q.audit(host, Ps[s], ws, us, Q.coef(Q.B), r, rh, se, dirs) | {'seed': s, 't': t})
                u, sts[s] = opt.update(host.grad(Ps[s], ws, us, rh, Q.coef(Q.B)), sts[s], Ps[s]); Ps[s] = host.optax.apply_updates(Ps[s], u)
            nconv = sum(x['converged'] for x in new)
            print('STEP', t, 'converged', nconv, '/', len(new), 'max|z|', round(max(abs(x['z']) for x in new), 2), 'max|z_d|', round(max(abs(z) for a in audits[-3:] for z in a['z_d']), 2),
                  'cost_upper', round(spent + C.cost(secs), 3), flush=True)
            if t == 0 and nconv < len(new):
                gate_fail = True; stop = 'mixing gate at t = 0'; break
        else:
            dL_hyb = {s: host.loss(Ps[s], d['dev_center'], d['dev_cues']) - L0[s] for s in Q.SEEDS}
    integrity = Q.rows_ok(rows) and len(dL_hyb) == len(Q.SEEDS)
    learn_pass, learn_per, learn_tol = Q.learning_ok(dL_ex, dL_hyb, dL_iid) if dL_hyb else (False, {}, {})
    if gate_fail and fixtures_ok and cost_ok:
        verdict = 'p38_mixing_fail'
    else:
        verdict = Q.decide(fixtures_ok, integrity, cost_ok, dL_ex, rows, audits, learn_pass)
    summ = {'n_rows': len(rows), 'n_converged': sum(r['converged'] for r in rows), 'max_abs_z': max((abs(r['z']) for r in rows), default=None),
            'max_rhat': max((r['rhat'] for r in rows), default=None), 'min_ess': min((r['ess'] for r in rows), default=None), 'max_tau': max((r['tau'] for r in rows), default=None),
            'max_abs_zd': max((abs(z) for a in audits for z in a['z_d']), default=None), 'min_cos': min((a['cos'] for a in audits if a['g_norm'] >= Q.NORM_FLOOR), default=None),
            'max_rel_err': max((a['rel_err'] for a in audits), default=None), 'literal_sd_dL_iid': float(np.std(list(dL_iid.values()), ddof=1))}
    out = {'spec_commit': Q.SPEC, 'data': dinfo, 'pw2_hashes': h2, 'theta_start_sha256': shas, 'F1': f1, 'fixtures': fx, 'F4': f4, 'lean': {'ok': lean[0], 'exit': lean[1]},
           'L0_dev': L0, 'dL_exact': dL_ex, 'dL_iid': dL_iid, 'dL_hybrid': dL_hyb, 'learning': {'pass': learn_pass, 'per_seed': learn_per, 'tol': learn_tol},
           'audits_hybrid': audits, 'audits_iid_t0': iid_audits, 'rows': rows, 'summary': summ, 'cost_ok': cost_ok, 'stop_reason': stop, 'integrity': integrity, 'verdict': verdict,
           'remote_seconds': secs, 'cost_usd_base': C.cost(secs, False), 'cost_usd_upper': C.cost(secs), 'cost_usd_upper_cumulative': spent + C.cost(secs), 'wall_seconds': time.monotonic() - t0}
    F_OUT.write_text(json.dumps(out, indent=1, default=str))
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(Q.EXPERIMENT)
    with mlflow.start_run(run_name='p38-hybrid') as run:
        mlflow.set_tags({'stage': 'pindaan38-p38', 'execution_tier': 'thrml_simulator', 'device_class': 'remote_simulator', 'verdict': verdict, 'semcor_read': 'false', 'pw_eval_read': 'false',
                         'execution_tier_exact_twin': 'classical', 'execution_tier_iid': 'classical', 'execution_tier_hybrid': 'thrml_simulator', 'execution_tier_dev_eval': 'classical'})
        log_contract(mlflow, RunContract('thrml_simulator', 'remote_simulator', 'P38 hybrid IB2: 16 gadget-PT steps from 500-update checkpoint vs exact twin and IID on WikiText-2 FIT pw2',
                     'loss = mean_j A_{S\\j} - A_S; logP~ = sum b s + sum J s s', '{-1,+1} spins; r(h=+1)', 'beta = 1; kappa ladder 1,.7,.5,.35,.25',
                     'gadget pt_state 200 warm + 1000 segments; IID M=1000; Adam lr 1e-2 T=16 B=16', 38, f"s1-v4-fixture pw4_* -> pw2 {h2['train_center'][:12]}", '190k train / 10k dev',
                     'gadget k=2 43 spins, k=1 22 spins', 'short segment only; FIT-dev not independent; simulator only; no extro-sim, no chip', chain_count=32, burn_in=Q.WARM, sample_count=Q.N_SEG),
                     {'verdict': verdict, 'cost_usd_upper': out['cost_usd_upper']})
        mlflow.log_dict(out, 'results.json'); mlflow.log_artifact(str(ROOT/'theory'/'G3Linear.lean'), 'lean')
        for f_ in ('modal_p38.py', 'run_p38.py', 'g23_common.py'):
            mlflow.log_artifact(str(ROOT/'scripts'/f_), 'source_snapshot')
        print('RUN', run.info.run_id)
    print('VERDICT', verdict, stop, json.dumps(summ), 'dL_ex', dL_ex, 'dL_hyb', dL_hyb, 'cost_upper_cum', round(out['cost_usd_upper_cumulative'], 3))


@app.local_entrypoint()
def main(stage: str = 'classical'):
    sys.path.insert(0, str(ROOT))
    from scripts import run_p38 as Q, g23_common as C
    {'classical': classical, 'hybrid': hybrid}[stage](Q, C)
