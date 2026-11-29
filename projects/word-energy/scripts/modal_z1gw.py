"""Pindaan 34 / Z1G-W on Modal CPU: local checks (Lean exit codes, P33 regression), short local-vs-Modal equivalence, then
W* x {gadget pt_state, pt_orig} x 3 seeds at N_SEG 8000 (6 jobs); full traces saved.
  .venv/Scripts/python -m modal run scripts/modal_z1gw.py
"""
from pathlib import Path
import base64, json, subprocess, sys

import modal

ROOT = Path(__file__).resolve().parents[1]
PINS = ['jax==0.12.0.1', 'jaxlib==0.12.0.1', 'numpy==2.5.4', 'optax==0.2.9', 'thrml==0.1.4', 'equinox==0.13.8', 'jaxtyping==0.3.11', 'scipy==1.18.1']
F_OUT, F_TR = ROOT/'.z1gw_results.json', ROOT/'.z1gw_traces.npz'
image = modal.Image.debian_slim(python_version='3.13').pip_install(*PINS).env({'PYTHONPATH': '/root'}).add_local_dir(
    ROOT/'word_energy', remote_path='/root/word_energy', ignore=['**/__pycache__/**'])
for f_ in ('run_r5_thrml.py', 'run_r5b_pt.py', 'run_z1g.py', 'run_z1gpt.py', 'run_z1gw.py'):
    image = image.add_local_file(ROOT/'scripts'/f_, f'/root/scripts/{f_}')
app = modal.App('word-energy-z1gw', image=image)


@app.function(cpu=1.0, memory=2048, timeout=3600, retries=0)
def remote_job(params, w, cues, arm, seed, n):
    import platform
    from scripts import run_z1gw as W
    r = W.job(params, w, cues, arm, seed, n=n); r['platform'] = platform.platform(); return r


def lean_ok(name):
    r = subprocess.run(['lake', 'env', 'lean', name], cwd=ROOT/'theory', stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900)
    return r.returncode == 0 and 'sorry' not in r.stdout + r.stderr, r.returncode


@app.local_entrypoint()
def main():
    sys.path.insert(0, str(ROOT))
    import numpy as np, mlflow, importlib.metadata as md
    from scripts import run_z1gw as W, run_z1gpt as G, run_z1g as Z
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    lean = {n: lean_ok(n) for n in ('Z1GptSwap.lean', 'Z1GptCritic.lean')}
    p33 = json.loads((ROOT/'.z1gpt_results.json').read_text()); reg = G.decide_rule(p33['fixtures_ok'], p33['sampling'])
    wid, p, w, cues = [x for x in Z.windows() if x[0] == W.WSTAR][0]; pl = {k: v.tolist() for k, v in p.items()}
    loc = W.job(pl, w, cues, 'pt_state', 1, n=200); rem = remote_job.remote(pl, w, cues, 'pt_state', 1, 200)
    eq = {'equivalent': loc['chain_means'] == rem['chain_means'] and loc['trace_sha256'] == rem['trace_sha256'], 'remote_platform': rem['platform']}
    checks = {'lean': {k: {'ok': v[0], 'exit': v[1]} for k, v in lean.items()}, 'p33_regression': reg, 'modal_equivalence': eq}
    fixtures_ok = all(v[0] for v in lean.values()) and reg == 'gadget_pt_partial' and eq['equivalent']
    print(json.dumps(checks), flush=True); out = {'window': wid, 'checks': checks, 'fixtures_ok': fixtures_ok}; rows = []
    if fixtures_ok:
        res = list(remote_job.starmap([(pl, w, cues, a, s, W.N_SEG) for a in W.ARMS for s in W.SEEDS], return_exceptions=True))
        if any(not isinstance(r, dict) for r in res):
            raise SystemExit(f'job failed: {[str(r) for r in res if not isinstance(r, dict)]}')
        np.savez_compressed(F_TR, **{f"{r['arm']}_{r['seed']}": np.frombuffer(base64.b64decode(r['trace_b64']), np.uint8) for r in res})
        for r in res:
            rows.append({k: v for k, v in r.items() if k != 'trace_b64'})
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in ('arm', 'seed', 'mean', 'oracle', 'z', 'rhat', 'ess', 'tau', 'converged', 'outlier_chains', 'chain_z_max', 'mean_round_trips')}), flush=True)
    out['rows'] = rows; out['verdict'] = W.decide_rule(fixtures_ok, rows)
    out['tau_ratio_median'] = W.tau_ratio(rows) if len(rows) == 6 else None
    F_OUT.write_text(json.dumps(out, indent=1, default=str))
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='z1gw-wstar') as run:
        mlflow.set_tags({'stage': 'pindaan34-z1gw', 'execution_tier': 'thrml_simulator', 'device_class': 'remote_simulator', 'verdict': out['verdict'], 'semcor_read': 'false'})
        log_contract(mlflow, RunContract('thrml_simulator', 'remote_simulator', 'Z1G-W: W* replication, gadget PT vs original PT, 3 seeds', 'logP~ = sum b s + sum J s s', '{-1,+1} spins', 'beta = 1; kappa ladder 1,.7,.5,.35,.25 with Delta recomputed',
                     'PT: 500 warm + 8000 segments x 2 sweeps per replica; gadget 2-colour, orig 7-block', 34, 'synthetic', 'R5c grid38 W*',
                     'gadget 43 spins 72 edges x 5 rungs vs 13 spins 42 edges', 'simulator only; single window; no chip claim', chain_count=32, burn_in=500, sample_count=8000),
                     {'verdict': out['verdict'], 'thrml': md.version('thrml')})
        mlflow.log_dict(out, 'results.json')
        if F_TR.exists():
            mlflow.log_artifact(str(F_TR), 'traces')
        for f_ in ('modal_z1gw.py', 'run_z1gw.py', 'run_z1gpt.py'):
            mlflow.log_artifact(str(ROOT/'scripts'/f_), 'source_snapshot')
        print('RUN', run.info.run_id)
    print('VERDICT', out['verdict'], 'tau_ratio', out['tau_ratio_median'])
