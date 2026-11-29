"""Pindaan 32 / Z1G on Modal CPU: placement certificate and exact checks locally, local-vs-Modal equivalence (one job),
then 6 windows x {gadget 2-colour, original 7-block} THRML sampling (12 jobs); decide and log.
  .venv/Scripts/python -m modal run scripts/modal_z1g.py
"""
from pathlib import Path
import json, sys

import modal

ROOT = Path(__file__).resolve().parents[1]
PINS = ['jax==0.12.0.1', 'jaxlib==0.12.0.1', 'numpy==2.5.4', 'optax==0.2.9', 'thrml==0.1.4', 'equinox==0.13.8', 'jaxtyping==0.3.11', 'scipy==1.18.1']
F_OUT = ROOT/'.z1g_results.json'
image = modal.Image.debian_slim(python_version='3.13').pip_install(*PINS).env({'PYTHONPATH': '/root'}).add_local_dir(
    ROOT/'word_energy', remote_path='/root/word_energy', ignore=['**/__pycache__/**'])
for f_ in ('run_r5_thrml.py', 'run_z1g.py'):
    image = image.add_local_file(ROOT/'scripts'/f_, f'/root/scripts/{f_}')
app = modal.App('word-energy-z1g', image=image)


@app.function(cpu=1.0, memory=2048, timeout=3600, retries=0)
def remote_job(b, e, J, k, kind, seed):
    import platform
    from scripts import run_z1g as Z
    r = Z.run_job(b, e, J, k, kind, seed); r['platform'] = platform.platform(); return r


@app.local_entrypoint()
def main():
    sys.path.insert(0, str(ROOT))
    import numpy as np, mlflow, importlib.metadata as md
    from scripts import run_z1g as Z
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    wins = Z.windows(); pl = Z.place(2); cert = Z.certificate(pl, 2)
    cert_out = {**cert, 'h': pl['h'], 'cues': pl['cues'], 'aux': {f'{u}-{v}': t for (u, v), t in pl['aux'].items()}}
    ex, graphs = [], []
    for wid, p, w, cues in wins:
        r, g = Z.exact_window(p, w, cues); ex.append({'id': wid, **r}); graphs.append(g)
        print(json.dumps({'id': wid, 'tv': r['tv_joint'], 'dp_h': r['abs_p_h_gadget_minus_oracle'], 'o2': r['o2_max_abs'], 'max_a': round(r['max_abs_aux_coupling'], 3)}), flush=True)
    exact_ok = all(r['ok'] for r in ex)
    out = {'certificate': cert_out, 'exact': ex, 'exact_ok': exact_ok}
    if cert['ok'] and exact_ok:
        args = [([float(x) for x in b], [list(map(int, t)) for t in e], [float(x) for x in J], 2, kind, i) for i, (b, e, J) in enumerate(graphs) for kind in ('gadget', 'original')]
        loc = Z.run_job(*args[0]); rem = remote_job.remote(*args[0])
        eq = {'equivalent': loc['chain_means'] == rem['chain_means'], 'local_mean': loc['mean'], 'remote_mean': rem['mean'], 'remote_platform': rem['platform']}
        out['modal_equivalence'] = eq; print(json.dumps(eq), flush=True)
        if not eq['equivalent']:
            raise SystemExit('equivalence failed')
        res = list(remote_job.starmap(args, return_exceptions=True))
        if any(not isinstance(r, dict) for r in res):
            raise SystemExit(f'job failed: {[str(r) for r in res if not isinstance(r, dict)]}')
        for r in res:
            r['id'] = ex[r['seed']]['id']; ref = ex[r['seed']]['oracle']; r['oracle'] = ref; r['z'] = (r['mean'] - ref)/r['se'] if r['se'] > 0 else 0.
            r['converged'] = (not r['degenerate']) and r['rhat'] <= 1.05 and r['ess'] >= 400
        out['sampling'] = [{k: v for k, v in r.items() if k != 'chain_means'} for r in res]
        for r in out['sampling']:
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in ('id', 'kind', 'mean', 'oracle', 'z', 'rhat', 'ess', 'converged')}), flush=True)
        gad = [r for r in res if r['kind'] == 'gadget']
    else:
        gad = []
    out['verdict'] = Z.decide_rule(cert['ok'], exact_ok, gad); out['n_gadget_converged'] = sum(r['converged'] for r in gad)
    F_OUT.write_text(json.dumps(out, indent=1, default=str))
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='z1g-gadget') as run:
        mlflow.set_tags({'stage': 'pindaan32-z1g', 'execution_tier': 'thrml_simulator', 'device_class': 'remote_simulator', 'verdict': out['verdict'], 'semcor_read': 'false'})
        log_contract(mlflow, RunContract('thrml_simulator', 'remote_simulator', 'Z1G: auxiliary-gadget IB2 k=2 on Z1 offsets', 'logP~ = sum b s + sum J s s', '{-1,+1} spins', 'beta = 1 (absorbed)',
                     'block Gibbs: gadget 2 colours vs original 7 blocks; 1000 warm + 2000 x 2 sweeps', 32, 'synthetic', 'toy R5 windows 0-2 + R5c grid 0/12/38',
                     'star+K6 -> bipartite gadget, 43 spins 72 edges', 'simulator only; no chip feasibility, J range or programmability claim', chain_count=32, burn_in=1000, sample_count=2000),
                     {'verdict': out['verdict'], 'thrml': md.version('thrml')})
        mlflow.log_dict(out, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot'); mlflow.log_artifact(str(ROOT/'scripts'/'run_z1g.py'), 'source_snapshot')
        print('RUN', run.info.run_id)
    print('VERDICT', out['verdict'], 'converged', out['n_gadget_converged'], '/', len(gad))
