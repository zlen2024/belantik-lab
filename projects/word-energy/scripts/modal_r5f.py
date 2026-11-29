"""R5f on Modal CPU: equivalence (one PT-normal run local vs Modal), then 20 PT-normal + 10 PT-long runs on W*, decide, log.
  .venv/Scripts/python -m modal run scripts/modal_r5f.py
"""
from pathlib import Path
import hashlib, json, sys

import modal

ROOT = Path(__file__).resolve().parents[1]
PINS = ['jax==0.12.0.1', 'jaxlib==0.12.0.1', 'numpy==2.5.4', 'optax==0.2.9', 'thrml==0.1.4', 'equinox==0.13.8', 'jaxtyping==0.3.11', 'scipy==1.18.1']
F_EQ, F_RUNS, F_CAL = ROOT/'.r5f_modal_equiv.json', ROOT/'.r5f_runs.jsonl', ROOT/'.r5f_cal.json'
image = (modal.Image.debian_slim(python_version='3.13').pip_install(*PINS).env({'PYTHONPATH': '/root'})
         .add_local_dir(ROOT/'word_energy', remote_path='/root/word_energy', ignore=['**/__pycache__/**'])
         .add_local_file(ROOT/'scripts/run_r5_thrml.py', '/root/scripts/run_r5_thrml.py').add_local_file(ROOT/'scripts/run_r5b_pt.py', '/root/scripts/run_r5b_pt.py')
         .add_local_file(ROOT/'scripts/run_r5d.py', '/root/scripts/run_r5d.py').add_local_file(ROOT/'scripts/run_r5e.py', '/root/scripts/run_r5e.py')
         .add_local_file(ROOT/'scripts/run_r5f.py', '/root/scripts/run_r5f.py'))
app = modal.App('word-energy-r5f', image=image)


@app.function(cpu=1.0, memory=2048, timeout=3600, retries=0)
def remote_job(params, arm, m):
    import platform
    from scripts import run_r5f as F
    r = F.run_job(params, arm, m); r['platform'] = platform.platform(); return r


def _sha(r):
    return hashlib.sha256(json.dumps({k: v for k, v in r.items() if k not in ('profile', 'platform', 'sha256')}, sort_keys=True).encode()).hexdigest()


@app.local_entrypoint()
def main():
    sys.path.insert(0, str(ROOT))
    import math, numpy as np, mlflow, importlib.metadata as md
    from scripts import run_r5f as F, run_r5e as E, run_r5_thrml as R
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    cal = json.loads(F_CAL.read_text())
    if not cal['pass']:
        raise SystemExit('calibration failed: measurement_not_calibrated')
    p, ckpt = E.load_window(); pl = {k: v.tolist() for k, v in p.items()}
    _, _, _, logZ = R.classical(p); b, e, J = R.mapping(p, logZ, E.CENTER, E.CUES); f, P, _, _ = R.classical(p)
    brute_ok = abs(R.brute_posterior(b, e, J) - R.exact_posterior(f, P, E.CENTER, E.CUES)) <= 1e-10
    loc = F.run_job(pl, 'normal', 0); rem = remote_job.remote(pl, 'normal', 0)
    eq = {'local_r_hat': loc['r_hat'], 'remote_r_hat': rem['r_hat'], 'equivalent': loc['chain_means'] == rem['chain_means'] if 'chain_means' in loc else loc['r_hat'] == rem['r_hat'],
          'remote_platform': rem['platform']}
    F_EQ.write_text(json.dumps(eq, indent=1)); print(json.dumps(eq), flush=True)
    if not eq['equivalent']:
        raise SystemExit('equivalence failed')
    args = [(pl, 'normal', m) for m in range(E.M_NORMAL)] + [(pl, 'long', m) for m in range(E.M_LONG)]
    res = list(remote_job.starmap(args, return_exceptions=True)); errs = [str(r) for r in res if not isinstance(r, dict)]
    rows = [r for r in res if isinstance(r, dict)]
    with F_RUNS.open('w') as fh:
        for r in rows:
            r['sha256'] = _sha(r); fh.write(json.dumps(r) + '\n')
    v, d = F.verdict(rows, cal['pass'], brute_ok)
    lng = [r for r in rows if r['arm'] == 'long']; norm = [r for r in rows if r['arm'] == 'normal']
    lo, hi, mu, se = F.prob_interval([r['r_hat'] for r in lng], lng[0]['exact']) if len(lng) > 1 else (None, None, None, None)
    summary = {'verdict': v, 'detail': d, 'errors': errs[:3], 'brute_ok': brute_ok, 'equivalence': eq, 'calibration_pass': cal['pass'], 'exact': norm[0]['exact'] if norm else None,
               'normal': {'r_hat': [r['r_hat'] for r in norm], 'diag_fail': sum(not E.diag_ok(r) for r in norm), 'median_excursions': float(np.median([r['complete_excursions'] for r in norm]))},
               'long': {'r_hat': [r['r_hat'] for r in lng], 'mean_r_hat': mu, 'ci_logodds': [lo, hi], 'class': E.classify_interval(lo, hi) if lo is not None else None,
                        'diag_fail': sum(not E.diag_ok(r) for r in lng)},
               'median_total_s': {a: float(np.median([r['profile']['total_s'] for r in rows if r['arm'] == a])) for a in ('normal', 'long')}}
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='r5f-decision') as run:
        mlflow.set_tags({'stage': 'pindaan28-r5f', 'execution_tier': 'thrml_simulator', 'device_class': 'remote_simulator', 'backend': f"thrml {md.version('thrml')} on Modal CPU",
                         'verdict': v, 'semcor_read': 'false', 'pw_read': 'false', 'training': 'none'})
        log_contract(mlflow, RunContract('thrml_simulator', 'remote_simulator', 'R5f: PT minority-mass replication on W* = 20261224:pure:c10:k2', 'E(s) per replica, Delta_s classical',
                     'spins {-1,+1}', 'beta = 1', 'R5d PT; 20 normal + 10 long independent runs; prob-scale t interval mapped to log-odds, delta log 2', 28, ckpt,
                     'synthetic EVAL window only', 'star: h + 2 K6 leaves', 'simulator; one seen window; no generalisation'), {'verdict': v})
        mlflow.log_dict({'summary': summary, 'runs': rows, 'calibration': cal}, 'results.json')
        for f_ in ('run_r5f.py', 'run_r5e.py', 'modal_r5f.py', 'run_r5d.py'):
            mlflow.log_artifact(str(ROOT/'scripts'/f_), 'source_snapshot')
        print('RUN', run.info.run_id)
    print(json.dumps(summary, indent=1, default=str))
