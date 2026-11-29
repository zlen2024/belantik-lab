"""Pindaan 33 / Z1G-PT on Modal CPU: fixtures 1-3 locally, local-vs-Modal equivalence (one job), then 6 windows x 3 arms (18 jobs).
  .venv/Scripts/python -m modal run scripts/modal_z1gpt.py
"""
from pathlib import Path
import json, sys

import modal

ROOT = Path(__file__).resolve().parents[1]
PINS = ['jax==0.12.0.1', 'jaxlib==0.12.0.1', 'numpy==2.5.4', 'optax==0.2.9', 'thrml==0.1.4', 'equinox==0.13.8', 'jaxtyping==0.3.11', 'scipy==1.18.1']
F_OUT = ROOT/'.z1gpt_results.json'
image = modal.Image.debian_slim(python_version='3.13').pip_install(*PINS).env({'PYTHONPATH': '/root'}).add_local_dir(
    ROOT/'word_energy', remote_path='/root/word_energy', ignore=['**/__pycache__/**'])
for f_ in ('run_r5_thrml.py', 'run_r5b_pt.py', 'run_z1g.py', 'run_z1gpt.py'):
    image = image.add_local_file(ROOT/'scripts'/f_, f'/root/scripts/{f_}')
app = modal.App('word-energy-z1gpt', image=image)


@app.function(cpu=1.0, memory=2048, timeout=3600, retries=0)
def remote_job(params, w, cues, wi, arm):
    import platform
    from scripts import run_z1gpt as G
    r = G.run_job(params, w, cues, wi, arm); r['platform'] = platform.platform(); return r


@app.local_entrypoint()
def main():
    sys.path.insert(0, str(ROOT))
    import mlflow, importlib.metadata as md
    from scripts import run_z1gpt as G, run_z1g as Z
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    wins = Z.windows(); fx = []
    for wi, (wid, p, w, cues) in enumerate(wins):
        lad = G.gadget_ladder(p, w, cues); fx.append({'id': wid, 'aux_invariance': G.aux_invariance(lad, 2), 'swap_logical_vs_full': G.swap_logical_vs_full(lad, 2)})
    pls = [{k: v.tolist() for k, v in p.items()} for _, p, _, _ in wins]
    a = G.run_job(pls[0], wins[0][2], wins[0][3], 0, 'pt_state', warm=20, n=200); b = G.run_job(pls[0], wins[0][2], wins[0][3], 0, 'pt_label', warm=20, n=200)
    bit = a['chain_means'] == b['chain_means'] and a['acceptance_per_edge'] == b['acceptance_per_edge']
    fixtures_ok = bit and all(r['aux_invariance'] <= G.TOL and r['swap_logical_vs_full'] <= 1e-12 for r in fx)
    out = {'fixtures': fx, 'state_label_bitwise': bit, 'fixtures_ok': fixtures_ok, 'lean': 'theory/Z1GptSwap.lean exit 0, standard axioms'}
    print(json.dumps(out), flush=True); rows = []
    if fixtures_ok:
        args = [(pls[wi], wins[wi][2], wins[wi][3], wi, arm) for wi in range(len(wins)) for arm in G.ARMS]
        loc = G.run_job(*args[0]); rem = remote_job.remote(*args[0])
        eq = {'equivalent': loc['chain_means'] == rem['chain_means'], 'local_mean': loc['mean'], 'remote_mean': rem['mean'], 'remote_platform': rem['platform']}
        out['modal_equivalence'] = eq; print(json.dumps(eq), flush=True)
        if not eq['equivalent']:
            raise SystemExit('equivalence failed')
        res = list(remote_job.starmap(args, return_exceptions=True))
        if any(not isinstance(r, dict) for r in res):
            raise SystemExit(f'job failed: {[str(r) for r in res if not isinstance(r, dict)]}')
        for r in res:
            r['id'] = wins[r['wi']][0]; r['mean_round_trips'] = sum(r['round_trips_per_chain'])/len(r['round_trips_per_chain'])
            rows.append({k: v for k, v in r.items() if k not in ('chain_means', 'round_trips_per_chain')})
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in ('id', 'arm', 'mean', 'oracle', 'z', 'rhat', 'ess', 'converged', 'mean_round_trips', 'coupling_reprogrammings')}), flush=True)
        st = {r['id']: r['chain_means'] for r in res if r['arm'] == 'pt_state'}; lb = {r['id']: r['chain_means'] for r in res if r['arm'] == 'pt_label'}
        out['state_label_identical_all_windows'] = all(st[k] == lb[k] for k in st)
    out['sampling'] = rows; out['verdict'] = G.decide_rule(fixtures_ok, rows)
    out['n_converged'] = {arm: sum(r['converged'] for r in rows if r['arm'] == arm) for arm in G.ARMS}
    F_OUT.write_text(json.dumps(out, indent=1, default=str))
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='z1gpt') as run:
        mlflow.set_tags({'stage': 'pindaan33-z1gpt', 'execution_tier': 'thrml_simulator', 'device_class': 'remote_simulator', 'verdict': out['verdict'], 'semcor_read': 'false'})
        log_contract(mlflow, RunContract('thrml_simulator', 'remote_simulator', 'Z1G-PT: PT on Z1 gadget graph (state/label swap) vs original PT', 'logP~ = sum b s + sum J s s', '{-1,+1} spins', 'beta = 1; kappa ladder 1,.7,.5,.35,.25 with Delta recomputed',
                     'PT: 500 warm + 2000 segments x 2 sweeps per replica, DEO swaps on host; gadget 2-colour, orig 7-block', 33, 'synthetic', 'toy R5 windows 0-2 + R5c grid 0/12/38',
                     'gadget 43 spins 72 edges x 5 rungs', 'simulator only; no claim on flashing cost, chip PT practicality or speed', chain_count=32, burn_in=500, sample_count=2000),
                     {'verdict': out['verdict'], 'thrml': md.version('thrml')})
        mlflow.log_dict(out, 'results.json')
        for f_ in ('modal_z1gpt.py', 'run_z1gpt.py'):
            mlflow.log_artifact(str(ROOT/'scripts'/f_), 'source_snapshot')
        mlflow.log_artifact(str(ROOT/'theory'/'Z1GptSwap.lean'), 'lean')
        print('RUN', run.info.run_id)
    print('VERDICT', out['verdict'], out['n_converged'])
