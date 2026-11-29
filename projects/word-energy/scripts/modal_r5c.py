"""R5c on Modal CPU (spec §R5c.5): 60 windows x 3 arms = 180 containers. The grid and checkpoints are loaded locally
(hash-checked), the synthetic parameters and cues are passed as job arguments, results are hashed into a local JSONL,
then decided and logged to local MLflow.
  .venv/Scripts/python -m modal run scripts/modal_r5c.py --mode equiv     # one PT job local vs Modal (cold mean within 1e-12)
  .venv/Scripts/python -m modal run scripts/modal_r5c.py --mode spawn     # all 180 jobs, then decide + MLflow
"""
from pathlib import Path
import hashlib, json, sys, time

import modal

ROOT = Path(__file__).resolve().parents[1]
PINS = ['jax==0.12.0.1', 'jaxlib==0.12.0.1', 'numpy==2.5.4', 'optax==0.2.9', 'thrml==0.1.4', 'equinox==0.13.8', 'jaxtyping==0.3.11']
OUT = ROOT/'.r5c_results.jsonl'; EQ = ROOT/'.r5c_modal_equiv.json'

image = (modal.Image.debian_slim(python_version='3.13').pip_install(*PINS).env({'PYTHONPATH': '/root'})
         .add_local_dir(ROOT/'word_energy', remote_path='/root/word_energy', ignore=['**/__pycache__/**'])
         .add_local_file(ROOT/'scripts/run_r5_thrml.py', '/root/scripts/run_r5_thrml.py')
         .add_local_file(ROOT/'scripts/run_r5b_pt.py', '/root/scripts/run_r5b_pt.py')
         .add_local_file(ROOT/'scripts/run_r5c.py', '/root/scripts/run_r5c.py'))
app = modal.App('word-energy-r5c-pt', image=image)


@app.function(cpu=1.0, memory=2048, timeout=3600, retries=0)
def remote_job(arm, params, w, cues, gid):
    import platform
    from scripts import run_r5c as X
    r = X.run_job(arm, params, w, cues, gid); r['platform'] = platform.platform(); return r


def _sha(r):
    return hashlib.sha256(json.dumps({k: v for k, v in r.items() if k not in ('profile', 'platform', 'sha256', 'ess_per_s')}, sort_keys=True).encode()).hexdigest()


def _setup():
    sys.path.insert(0, str(ROOT))
    from scripts import run_r5c as X
    grid, ckpts = X.build_grid(); return X, grid, ckpts


@app.local_entrypoint()
def main(mode: str = 'equiv'):
    X, grid, ckpts = _setup()
    if mode == 'equiv':
        gw = grid[0]; args = ('pt', {k: v.tolist() for k, v in ckpts[gw['ckpt']]['params'].items()}, gw['center'], gw['cues'], gw['gid'])
        t0 = time.monotonic(); loc = X.run_job(*args); tl = time.monotonic() - t0; rem = remote_job.remote(*args)
        out = {'gid': gw['gid'], 'local_mean': loc['mean'], 'remote_mean': rem['mean'], 'abs_diff_mean': abs(loc['mean'] - rem['mean']),
               'abs_diff_rhat': abs(loc['rhat'] - rem['rhat']), 'local_seconds': tl, 'remote_profile': rem['profile'], 'remote_platform': rem['platform']}
        out['equivalent'] = out['abs_diff_mean'] <= 1e-12; EQ.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
    elif mode == 'spawn':
        if not json.loads(EQ.read_text()).get('equivalent'):
            raise SystemExit('equivalence check has not passed')
        args = [(a, {k: v.tolist() for k, v in ckpts[gw['ckpt']]['params'].items()}, gw['center'], gw['cues'], gw['gid']) for gw in grid for a in X.ARMS]
        res = list(remote_job.starmap(args, return_exceptions=True)); errs = [str(r) for r in res if not isinstance(r, dict)]
        with OUT.open('w') as fh:
            for r in res:
                if isinstance(r, dict):
                    r['sha256'] = _sha(r); fh.write(json.dumps(r) + '\n')
        print(json.dumps({'jobs': len(args), 'ok': len(res) - len(errs), 'errors': errs[:5]}))
        decide(X, grid, ckpts)


def decide(X=None, grid=None, ckpts=None):
    import mlflow, importlib.metadata as md, numpy as np
    if X is None:
        X, grid, ckpts = _setup()
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    rows = [json.loads(l) for l in OUT.read_text().splitlines()]
    for r in rows:
        if r['sha256'] != _sha(r):
            raise ValueError('result hash mismatch')
    gids = [gw['gid'] for gw in grid]; ok, mrows = X.mapping_check(grid, ckpts); verdict = X.decide_rule(ok, rows, gids)
    meta = {gw['gid']: gw for gw in grid}; by = {(r['gid'], r['arm']): r for r in rows}
    conv = lambda r: (not r['degenerate']) and r['rhat'] <= 1.05 and r['ess'] >= 400
    desc = {}
    for a in X.ARMS:
        rs = [r for r in rows if r['arm'] == a]
        desc[a] = {'n': len(rs), 'n_converged': int(sum(conv(r) for r in rs)),
                   'max_abs_z_converged': max((abs(r['z']) for r in rs if conv(r) and r['z'] is not None), default=None),
                   'median_ess_per_1000_sweeps': float(np.median([r['ess_per_1000_sweeps'] for r in rs])), 'median_ess_per_s': float(np.median([r['ess_per_s'] for r in rs])),
                   'median_total_s': float(np.median([r['profile']['total_s'] for r in rs]))}
    pt = [by[(g, 'pt')] for g in gids if (g, 'pt') in by]
    desc['pt_profile_median'] = {k: float(np.median([r['profile'][k] for r in pt])) for k in ('classical_normaliser_s', 'thrml_compile_s', 'thrml_s', 'host_swap_s', 'total_s')}
    desc['ratio_ess_per_s_pt_over_basew_median'] = float(np.median([by[(g, 'pt')]['ess_per_s']/by[(g, 'basew')]['ess_per_s'] for g in gids]))
    desc['ratio_ess_per_s_pt_over_baset_median'] = float(np.median([by[(g, 'pt')]['ess_per_s']/by[(g, 'baset')]['ess_per_s'] for g in gids]))
    strata = {}
    for key in ('center', 'cond', 'k'):
        for v in sorted({meta[g][key] for g in gids}, key=str):
            gs = [g for g in gids if meta[g][key] == v]
            strata[f'{key}={v}'] = {a: {'converged': int(sum(conv(by[(g, a)]) for g in gs)), 'n': len(gs)} for a in X.ARMS}
    desc['strata'] = strata
    desc['extreme_posterior_windows'] = [g for g in gids if not (.01 <= by[(g, 'pt')]['exact'] <= .99)]
    desc['sum_abs_kappa_range'] = [min(r['sum_abs_kappa'] for r in pt), max(r['sum_abs_kappa'] for r in pt)]
    summary = {'verdict': verdict, 'mapping_ok': ok, 'n_rows': len(rows), 'descriptive': desc, 'equivalence': json.loads(EQ.read_text()),
               'checkpoints': {k: v['run_id'] for k, v in ckpts.items()}, 'container_s_total': sum(r['profile']['total_s'] for r in rows)}
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(R_EXP)
    with mlflow.start_run(run_name='r5c-pt-decision') as run:
        mlflow.set_tags({'stage': 'pindaan25-r5c', 'execution_tier': 'thrml_simulator', 'device_class': 'remote_simulator', 'backend': f"thrml {md.version('thrml')} on Modal CPU",
                         'verdict': verdict, 'semcor_read': 'false', 'pw_read': 'false', 'training': 'none'})
        log_contract(mlflow, RunContract('thrml_simulator', 'remote_simulator', 'R5c: kappa-ladder PT in THRML on trained P21 checkpoints vs exact, with baselines and cost profile',
                     'E(s) = -(sum b s + sum J s s) per replica, Delta_s recomputed classically', 'spins {-1,+1}; THRML bool True=+1', 'beta = 1',
                     'R5b PT scheme + dispersed starts; Base-W 25k and Base-T 125k single-replica sweeps; 32 ensembles', 25,
                     ','.join(v['run_id'] for v in ckpts.values()), 'synthetic EVAL windows only (P17-structure generators)', 'star: h + k K6 leaf cliques',
                     'simulator, not hardware; host-side swaps; emission normaliser classical; O1 only'), {'verdict': verdict})
        mlflow.log_dict({'summary': summary, 'mapping_rows': mrows, 'jobs': rows}, 'results.json')
        for f in ('run_r5c.py', 'run_r5b_pt.py', 'run_r5_thrml.py', 'modal_r5c.py'):
            mlflow.log_artifact(str(ROOT/'scripts'/f), 'source_snapshot')
        print('RUN', run.info.run_id)
    print(json.dumps(summary, indent=1, default=str))


R_EXP = 'word-energy-sense-mechanism-gate'
