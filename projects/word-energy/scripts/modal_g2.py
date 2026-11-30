"""Pindaan 36 / G2 on Modal CPU (spec frozen in commit 421eac9).
  .venv/Scripts/python -m modal run scripts/modal_g2.py
"""
from pathlib import Path
import json, sys, time

import modal

ROOT = Path(__file__).resolve().parents[1]
PINS = ['jax==0.12.0.1', 'jaxlib==0.12.0.1', 'numpy==2.5.4', 'optax==0.2.9', 'thrml==0.1.4', 'equinox==0.13.8', 'jaxtyping==0.3.11', 'scipy==1.18.1']
F_OUT = ROOT/'.g2_results.json'
image = modal.Image.debian_slim(python_version='3.13').pip_install(*PINS).env({'PYTHONPATH': '/root'}).add_local_dir(
    ROOT/'word_energy', remote_path='/root/word_energy', ignore=['**/__pycache__/**'])
for f_ in ('run_r5_thrml.py', 'run_r5b_pt.py', 'run_z1g.py', 'run_z1gpt.py', 'run_g1.py', 'g23_common.py', 'run_g2.py'):
    image = image.add_local_file(ROOT/'scripts'/f_, f'/root/scripts/{f_}')
app = modal.App('word-energy-g2', image=image)


@app.function(cpu=1.0, memory=2048, timeout=600, retries=0)
def remote_env():
    from scripts import g23_common as C
    return C.env_report('/root')


@app.function(cpu=1.0, memory=2048, timeout=1800, retries=0)
def remote_host(items):
    import time as t_
    from scripts import g23_common as C
    t0 = t_.monotonic(); out = {wid: C.host_quantities(p, w, c) for wid, p, w, c in items}; return out, t_.monotonic() - t0


@app.function(cpu=1.0, memory=2048, timeout=1800, retries=0)
def remote_bit(theta, w, cues, i):
    from scripts import run_g2 as G2
    return G2.bit_job(theta, w, cues, i)


@app.function(cpu=1.0, memory=2048, timeout=1800, retries=0)
def remote_pilot(theta, w, S, pi):
    from scripts import run_g2 as G2
    return G2.pilot_job(theta, w, S, pi)


@app.local_entrypoint()
def main():
    sys.path.insert(0, str(ROOT))
    import mlflow
    from scripts import run_g2 as G2, g23_common as C
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    t0 = time.monotonic(); theta, run21, sha21 = C.theta0(); mb, mb_idx, pool = C.minibatch()
    print(json.dumps({'theta0_run': run21, 'minibatch_idx': mb_idx, 'pool_k2': pool, 'mb': mb}), flush=True)
    secs = 0.
    # (1) environment
    loc_env = C.env_report(ROOT); rem_env = remote_env.remote()
    env = {'local_versions_ok': loc_env['versions'] == C.PINS, 'remote_versions_ok': rem_env['versions'] == C.PINS,
           'sources_equal': loc_env['sources'] == rem_env['sources'], 'n_sources': len(loc_env['sources']),
           'local_python': loc_env['python'], 'remote_python': rem_env['python'], 'remote_platform': rem_env['platform'],
           'source_mismatch': sorted(k for k in set(loc_env['sources']) | set(rem_env['sources']) if loc_env['sources'].get(k) != rem_env['sources'].get(k))}
    print('ENV', json.dumps(env), flush=True)
    # (2) host parity
    items = G2.windows27(theta, mb)
    call_h = remote_host.spawn([(wid, {k: v for k, v in p.items()}, w, c) for wid, p, w, c in items])
    call_b = [remote_bit.spawn(theta, *mb[i], i) for i in range(G2.N_BITWISE)]
    loc_h = {wid: C.host_quantities(p, w, c) for wid, p, w, c in items}
    rem_h, s_h = call_h.get(); secs += s_h
    per = {wid: C.max_rel_diff(loc_h[wid], rem_h[wid]) for wid in loc_h}; host = {'max_rel': max(per.values()), 'n': len(per), 'per_window': per}
    print('HOST', host['max_rel'], flush=True)
    # (3) k = 1 gadget
    k1 = G2.k1_checks(theta, mb); print('K1', json.dumps({k: v for k, v in k1.items() if k != 'certificate'}), flush=True)
    # (4) bitwise traces
    loc_b = [G2.bit_job(theta, *mb[i], i) for i in range(G2.N_BITWISE)]
    rem_b = [c.get() for c in call_b]; secs += sum(r['seconds'] for r in rem_b)
    bit = {'equal': [a['trace_sha256'] == b['trace_sha256'] for a, b in zip(loc_b, rem_b)], 'sha': [a['trace_sha256'] for a in loc_b]}
    print('BIT', json.dumps(bit['equal']), flush=True)
    # (5) mixing pilot
    specs = G2.pilot_specs(mb); est = C.cost(len(specs)*60 + secs)
    if est > C.COST_GUARD:
        raise SystemExit(f'cost guard: estimate {est:.2f} USD')
    res = list(remote_pilot.starmap([(theta, w, S, pi) for pi, w, S in specs], return_exceptions=True))
    pilot = [r for r in res if isinstance(r, dict)]; errors = [str(r) for r in res if not isinstance(r, dict)]; secs += sum(r['seconds'] for r in pilot)
    for r in sorted(pilot, key=lambda r: r['post']):
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in ('post', 'w', 'cues', 'oracle', 'mean', 'z', 'rhat', 'ess', 'tau', 'converged')}), flush=True)
    checks = {'env': env['local_versions_ok'] and env['remote_versions_ok'] and env['sources_equal'],
              'host_parity': host['max_rel'] <= G2.TOL_HOST, 'k1_gadget': k1['ok'], 'bitwise': all(bit['equal']),
              'mixing_pilot': (not errors) and G2.pilot_ok(pilot, len(specs))}
    verdict, fails = G2.decide(checks)
    summ = {'max_abs_z': max((abs(r['z']) for r in pilot), default=None), 'max_rhat': max((r['rhat'] for r in pilot), default=None),
            'min_ess': min((r['ess'] for r in pilot), default=None), 'max_tau': max((r['tau'] for r in pilot), default=None),
            'n_converged': sum(r['converged'] for r in pilot), 'n': len(pilot)}
    out = {'spec_commit': '421eac9', 'theta0_run': run21, 'theta0_sha256': sha21, 'minibatch': mb, 'minibatch_idx': mb_idx, 'pool_k2': pool,
           'env': env, 'host': host, 'k1': k1, 'bitwise': bit, 'pilot': pilot, 'pilot_errors': errors, 'pilot_summary': summ, 'checks': checks,
           'verdict': verdict, 'fails': fails, 'remote_seconds': secs, 'cost_usd_base': C.cost(secs, False), 'cost_usd_upper': C.cost(secs), 'wall_seconds': time.monotonic() - t0}
    F_OUT.write_text(json.dumps(out, indent=1, default=str))
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='g2-parity') as run:
        mlflow.set_tags({'stage': 'pindaan36-g2', 'execution_tier': 'thrml_simulator', 'device_class': 'remote_simulator', 'verdict': verdict, 'semcor_read': 'false'})
        log_contract(mlflow, RunContract('thrml_simulator', 'remote_simulator', 'G2: local vs Modal parity + gadget PT mixing pilot at P21 theta0', 'logP~ = sum b s + sum J s s', '{-1,+1} spins; h readout r(h=+1)',
                     'beta = 1; kappa ladder 1,.7,.5,.35,.25 with Delta recomputed', 'gadget pt_state: 500 warm + 4000 segments x 2 sweeps', 36, 'synthetic generate17 train_* only', '16 k=2 train windows SeedSequence([37,1]) + 11 G1 windows',
                     'gadget k=2: 43 spins / k=1: 22 spins', 'simulator only; no extro-sim, no chip', chain_count=32, burn_in=500, sample_count=4000),
                     {'verdict': verdict, 'theta0_run': run21, 'cost_usd_upper': out['cost_usd_upper']})
        mlflow.log_dict(out, 'results.json')
        for f_ in ('modal_g2.py', 'run_g2.py', 'g23_common.py'):
            mlflow.log_artifact(str(ROOT/'scripts'/f_), 'source_snapshot')
        print('RUN', run.info.run_id)
    print('VERDICT', verdict, fails, json.dumps(summ), 'cost_upper', round(out['cost_usd_upper'], 3))
