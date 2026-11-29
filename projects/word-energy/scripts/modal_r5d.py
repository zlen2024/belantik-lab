"""R5d on Modal CPU (spec §R5d.5-R5d.7): K2 (6 R5b toys x 10 replicates, PT) then E (60 R5c windows x 3 arms),
after a local-vs-Modal equivalence check; E runs only if K1 and K2 pass. Results are hashed into local JSONL files.
  .venv/Scripts/python -m modal run scripts/modal_r5d.py --mode all
"""
from pathlib import Path
import hashlib, json, math, sys, time

import modal

ROOT = Path(__file__).resolve().parents[1]
PINS = ['jax==0.12.0.1', 'jaxlib==0.12.0.1', 'numpy==2.5.4', 'optax==0.2.9', 'thrml==0.1.4', 'equinox==0.13.8', 'jaxtyping==0.3.11', 'scipy==1.18.1']
F_EQ, F_K1, F_K2, F_E = (ROOT/'.r5d_modal_equiv.json', ROOT/'.r5d_k1.json', ROOT/'.r5d_k2.jsonl', ROOT/'.r5d_e.jsonl')

image = (modal.Image.debian_slim(python_version='3.13').pip_install(*PINS).env({'PYTHONPATH': '/root'})
         .add_local_dir(ROOT/'word_energy', remote_path='/root/word_energy', ignore=['**/__pycache__/**'])
         .add_local_file(ROOT/'scripts/run_r5_thrml.py', '/root/scripts/run_r5_thrml.py')
         .add_local_file(ROOT/'scripts/run_r5b_pt.py', '/root/scripts/run_r5b_pt.py')
         .add_local_file(ROOT/'scripts/run_r5d.py', '/root/scripts/run_r5d.py'))
app = modal.App('word-energy-r5d', image=image)


@app.function(cpu=1.0, memory=2048, timeout=3600, retries=0)
def remote_job(arm, params, w, cues, grid_index, replicate, stage):
    import platform
    from scripts import run_r5d as D
    r = D.run_job(arm, params, w, cues, grid_index, replicate, stage); r['platform'] = platform.platform(); return r


def _sha(r):
    return hashlib.sha256(json.dumps({k: v for k, v in r.items() if k not in ('profile', 'platform', 'sha256')}, sort_keys=True).encode()).hexdigest()


def _write(path, res):
    with path.open('w') as fh:
        for r in res:
            r['sha256'] = _sha(r); fh.write(json.dumps(r) + '\n')


def _read(path):
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    for r in rows:
        if r['sha256'] != _sha(r):
            raise ValueError('result hash mismatch')
    return rows


def setup():
    sys.path.insert(0, str(ROOT))
    from scripts import run_r5d as D, run_r5c as X, run_r5_thrml as R
    grid, ckpts = X.build_grid(); ex = []
    for gw in grid:
        p = ckpts[gw['ckpt']]['params']; f, P, _, _ = R.classical(p); ex.append(R.exact_posterior(f, P, gw['center'], gw['cues']))
    n_meas = sum(D.measurable(r) for r in ex); alpha_w = .05/n_meas
    return D, X, R, grid, ckpts, ex, n_meas, alpha_w


def plist(p):
    return {k: v.tolist() for k, v in p.items()}


@app.local_entrypoint()
def main(mode: str = 'all'):
    D, X, R, grid, ckpts, ex, n_meas, alpha_w = setup(); print(json.dumps({'n_measurable': n_meas, 'alpha_w': alpha_w}), flush=True)
    k1 = json.loads(F_K1.read_text())
    if not k1['pass']:
        raise SystemExit('K1 failed: measurement_not_calibrated')
    gw = grid[0]; args = ('pt', plist(ckpts[gw['ckpt']]['params']), gw['center'], gw['cues'], 0, 0, 'E')
    loc = D.run_job(*args); rem = remote_job.remote(*args)
    eq = {'local_mean': float(sum(loc['chain_means'])/32), 'remote_mean': float(sum(rem['chain_means'])/32), 'equivalent': loc['chain_means'] == rem['chain_means'],
          'remote_platform': rem['platform']}
    F_EQ.write_text(json.dumps(eq, indent=1)); print(json.dumps(eq), flush=True)
    if not eq['equivalent']:
        raise SystemExit('equivalence failed')
    tp, wins = R.toy(); k2args = [('pt', plist(tp), w, cues, i, rep, 'K2') for i, (w, cues) in enumerate(wins) for rep in range(10)]
    res = list(remote_job.starmap(k2args, return_exceptions=True)); errs = [str(r) for r in res if not isinstance(r, dict)]
    _write(F_K2, [r for r in res if isinstance(r, dict)]); k2 = _read(F_K2)
    k2dec = [D.decide_window(r, alpha_w)['decision'] for r in k2]
    k2_pass = (not errs) and len(k2) == 60 and k2dec.count('fail_outside') <= 1
    print(json.dumps({'K2_errors': errs[:3], 'K2_counts': {c: k2dec.count(c) for c in set(k2dec)}, 'K2_pass': k2_pass}), flush=True)
    if not k2_pass:
        decide(D, X, grid, ckpts, ex, n_meas, alpha_w, k1, k2, k2dec, k2_pass, []); return
    eargs = [(a, plist(ckpts[g['ckpt']]['params']), g['center'], g['cues'], gi, 0, 'E') for gi, g in enumerate(grid) for a in D.ARMS]
    res = list(remote_job.starmap(eargs, return_exceptions=True)); errs = [str(r) for r in res if not isinstance(r, dict)]
    _write(F_E, [r for r in res if isinstance(r, dict)]); print(json.dumps({'E_jobs': len(eargs), 'E_errors': errs[:3]}), flush=True)
    decide(D, X, grid, ckpts, ex, n_meas, alpha_w, k1, k2, k2dec, k2_pass, _read(F_E))


def decide(D, X, grid, ckpts, ex, n_meas, alpha_w, k1, k2, k2dec, k2_pass, rows):
    import mlflow, importlib.metadata as md, numpy as np
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    ok, mrows = X.mapping_check(grid, ckpts) if rows else (True, [])
    v, d = D.verdict(ok, rows, len(grid), k1['pass'], k2_pass, alpha_w) if rows else ('measurement_not_calibrated', {})
    table = []
    for r in rows:
        g = grid[r['grid_index']]; meas = D.measurable(r['exact']); dec = D.decide_window(r, alpha_w) if meas else {'decision': 'unresolvable_at_budget'}
        table.append({'gid': g['gid'], 'arm': r['arm'], 'class': 'measurable' if meas else 'unresolvable_at_budget', 'exact': r['exact'],
                      'mean': float(np.mean(r['chain_means'])), 'abs_err': abs(float(np.mean(r['chain_means'])) - r['exact']), 'rhat': r['rhat'],
                      'minority_readouts': r['minority_readouts'], 'ensembles_with_minority': r['ensembles_with_minority'], 'complete_excursions': r['complete_excursions'],
                      'flips': int(sum(r['chain_flips'])), **{k: dec.get(k) for k in ('decision', 'logodds_lo', 'logodds_hi')}, 'total_s': r['profile']['total_s']})
    by_arm = {a: {c: sum(1 for t in table if t['arm'] == a and t['decision'] == c) for c in ('pass_equivalent', 'fail_outside', 'inconclusive', 'unresolvable_at_budget')} for a in D.ARMS}
    summary = {'verdict': v, 'detail': d, 'n_measurable': n_meas, 'alpha_w': alpha_w, 'K1_pass': k1['pass'], 'K2_pass': k2_pass,
               'K2_counts': {c: k2dec.count(c) for c in set(k2dec)}, 'mapping_ok': ok, 'by_arm': by_arm, 'equivalence': json.loads(F_EQ.read_text())}
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='r5d-decision') as run:
        mlflow.set_tags({'stage': 'pindaan26-r5d', 'execution_tier': 'thrml_simulator', 'device_class': 'remote_simulator', 'backend': f"thrml {md.version('thrml')} on Modal CPU",
                         'verdict': v, 'semcor_read': 'false', 'pw_read': 'false', 'training': 'none'})
        log_contract(mlflow, RunContract('thrml_simulator', 'remote_simulator', 'R5d: calibrated log-odds equivalence of PT cold-slot posterior on trained P21 checkpoints',
                     'E(s) = -(sum b s + sum J s s) per replica, Delta_s classical', 'spins {-1,+1}; THRML bool True=+1', 'beta = 1',
                     'R5b PT + exact conditional starts; paired-ensemble t interval, Bonferroni, delta = log 2', 26, ','.join(v_['run_id'] for v_ in ckpts.values()),
                     'synthetic EVAL windows only', 'star: h + k K6 leaf cliques', 'simulator, not hardware; development replication on a seen grid'), {'verdict': v})
        mlflow.log_dict({'summary': summary, 'table': table, 'k1': k1, 'k2': k2, 'mapping_rows': mrows}, 'results.json')
        for f in ('run_r5d.py', 'modal_r5d.py', 'run_r5c.py', 'run_r5b_pt.py', 'run_r5_thrml.py'):
            mlflow.log_artifact(str(ROOT/'scripts'/f), 'source_snapshot')
        print('RUN', run.info.run_id)
    print(json.dumps(summary, indent=1, default=str))
    for t in table:
        if t['arm'] == 'pt' or t['decision'] == 'fail_outside':
            print(json.dumps({k: (round(v_, 5) if isinstance(v_, float) else v_) for k, v_ in t.items()}))
