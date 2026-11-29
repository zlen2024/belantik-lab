"""R5b on Modal CPU (spec §R5b.5): one container per job; toy parameters are generated deterministically inside the
container (no data is uploaded). Results are returned, stored with SHA-256 in a local JSONL, then decided and logged locally.
  .venv/Scripts/python -m modal run scripts/modal_r5b.py --mode equiv     # one job local vs Modal (cold mean within 1e-12)
  .venv/Scripts/python -m modal run scripts/modal_r5b.py --mode spawn     # all 27 jobs, then decide + MLflow
"""
from pathlib import Path
import hashlib, json, sys, time

import modal

ROOT = Path(__file__).resolve().parents[1]
PINS = ['jax==0.12.0.1', 'jaxlib==0.12.0.1', 'numpy==2.5.4', 'optax==0.2.9', 'thrml==0.1.4', 'equinox==0.13.8', 'jaxtyping==0.3.11']
EQUIV_JOB = ('o1pt', 0, -1); OUT = ROOT/'.r5b_results.jsonl'; EQ = ROOT/'.r5b_modal_equiv.json'

image = (modal.Image.debian_slim(python_version='3.13').pip_install(*PINS).env({'PYTHONPATH': '/root'})
         .add_local_dir(ROOT/'word_energy', remote_path='/root/word_energy', ignore=['**/__pycache__/**'])
         .add_local_file(ROOT/'scripts/run_r5_thrml.py', '/root/scripts/run_r5_thrml.py')
         .add_local_file(ROOT/'scripts/run_r5b_pt.py', '/root/scripts/run_r5b_pt.py'))
app = modal.App('word-energy-r5b-pt', image=image)


@app.function(cpu=1.0, memory=2048, timeout=3600, retries=0)
def remote_job(kind, i, j):
    import platform
    from scripts import run_r5b_pt as B
    r = B.run_job(kind, i, j); r['platform'] = platform.platform(); return r


def _sha(r):
    return hashlib.sha256(json.dumps({k: v for k, v in r.items() if k not in ('seconds', 'platform', 'sha256')}, sort_keys=True).encode()).hexdigest()


@app.local_entrypoint()
def main(mode: str = 'equiv'):
    sys.path.insert(0, str(ROOT))
    from scripts import run_r5b_pt as B
    if mode == 'equiv':
        t0 = time.monotonic(); loc = B.run_job(*EQUIV_JOB); tl = time.monotonic() - t0; rem = remote_job.remote(*EQUIV_JOB)
        out = {'job': EQUIV_JOB, 'local_mean': loc['mean'], 'remote_mean': rem['mean'], 'abs_diff_mean': abs(loc['mean'] - rem['mean']),
               'abs_diff_rhat': abs(loc['rhat'] - rem['rhat']), 'local_seconds': tl, 'remote_seconds': rem['seconds'], 'remote_platform': rem['platform']}
        out['equivalent'] = out['abs_diff_mean'] <= 1e-12; EQ.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
    elif mode == 'spawn':
        if not json.loads(EQ.read_text()).get('equivalent'):
            raise SystemExit('equivalence check has not passed')
        jobs = B.jobs(); res = list(remote_job.starmap(jobs, return_exceptions=True)); errs = [str(r) for r in res if not isinstance(r, dict)]
        with OUT.open('w') as fh:
            for r in res:
                if isinstance(r, dict):
                    r['sha256'] = _sha(r); fh.write(json.dumps(r) + '\n')
        print(json.dumps({'jobs': len(jobs), 'ok': len(res) - len(errs), 'errors': errs}))
        if not errs:
            decide()


def decide():
    sys.path.insert(0, str(ROOT))
    import mlflow, importlib.metadata as md
    from scripts import run_r5b_pt as B
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    rows = [json.loads(l) for l in OUT.read_text().splitlines()]
    for r in rows:
        if r['sha256'] != _sha(r):
            raise ValueError('result hash mismatch')
    ok, mrows = B.mapping_check(); verdict = B.decide_rule(ok, rows)
    for r in rows:
        r['class'] = B.classify(r); r['z'] = (r['value'] - r['exact'])/r['se_value'] if r['se_value'] > 0 and r['class'] == 'ok' else None
    summary = {'verdict': verdict, 'mapping_ok': ok, 'mapping_rows': mrows, 'equivalence': json.loads(EQ.read_text()),
               'class_counts': {c: sum(r['class'] == c for r in rows) for c in sorted({r['class'] for r in rows})},
               'max_abs_z': max((abs(r['z']) for r in rows if r['z'] is not None), default=None), 'container_seconds_total': sum(r['seconds'] for r in rows)}
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='r5b-pt-decision') as run:
        mlflow.set_tags({'stage': 'pindaan24-r5b', 'execution_tier': 'thrml_simulator', 'device_class': 'remote_simulator', 'backend': f"thrml {md.version('thrml')} on Modal CPU",
                         'verdict': verdict, 'semcor_read': 'false', 'pw_read': 'false', 'training': 'none'})
        log_contract(mlflow, RunContract('thrml_simulator', 'remote_simulator', 'R5b: kappa-ladder Hamiltonian replica exchange in THRML on six R5 toys',
                     'E(s) = -(sum b s + sum J s s) per replica, Delta_s recomputed', 'spins {-1,+1}; THRML bool True=+1', 'beta = 1',
                     f'THRML block Gibbs 2 sweeps/segment + DEO full-energy swaps; {B.C} ensembles; ladder {B.LADDER}; {B.WARM_SEG}+{B.N_SEG} segments', 24,
                     'R5 toy (IB2 init 2026, V=12)', 'synthetic toy only', 'star: h + k K6 leaf cliques, 5 replicas',
                     'simulator, not hardware; host-side swaps; emission normaliser classical'), {'verdict': verdict})
        mlflow.log_dict({'summary': summary, 'jobs': rows}, 'results.json'); mlflow.log_artifact(str(ROOT/'scripts/run_r5b_pt.py'), 'source_snapshot')
        mlflow.log_artifact(str(Path(__file__)), 'source_snapshot'); print('RUN', run.info.run_id)
    print(json.dumps(summary | {'mapping_rows': None}, indent=1, default=str))
    for r in rows:
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                          if k in ('kind', 'i', 'j', 'class', 'exact', 'value', 'z', 'rhat', 'ess', 'acceptance_per_edge', 'seconds')}))
