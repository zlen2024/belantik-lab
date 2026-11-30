"""Pindaan 37 / G3 on Modal CPU (spec frozen in commit 421eac9). Requires .g2_results.json with verdict g2_pass.
  .venv/Scripts/python -m modal run scripts/modal_g3.py
Gadget posterior keys: key(37) folded with (seed, phase*1000 + t, posterior); rng SeedSequence([37, seed, phase*1000 + t, posterior]).
phase 1 = audit along the exact trajectory (seed 1, t = 0..5); phase 2 = gadget trajectories (seeds 1..3, t = 0..4).
"""
from pathlib import Path
import json, subprocess, sys, time

import modal

ROOT = Path(__file__).resolve().parents[1]
PINS = ['jax==0.12.0.1', 'jaxlib==0.12.0.1', 'numpy==2.5.4', 'optax==0.2.9', 'thrml==0.1.4', 'equinox==0.13.8', 'jaxtyping==0.3.11', 'scipy==1.18.1']
F_OUT = ROOT/'.g3_results.json'
image = modal.Image.debian_slim(python_version='3.13').pip_install(*PINS).env({'PYTHONPATH': '/root'}).add_local_dir(
    ROOT/'word_energy', remote_path='/root/word_energy', ignore=['**/__pycache__/**'])
for f_ in ('run_r5_thrml.py', 'run_r5b_pt.py', 'run_z1g.py', 'run_z1gpt.py', 'run_g1.py', 'g23_common.py'):
    image = image.add_local_file(ROOT/'scripts'/f_, f'/root/scripts/{f_}')
app = modal.App('word-energy-g3', image=image)
JOB_EST_S = 45.


@app.function(cpu=1.0, memory=2048, timeout=1800, retries=0)
def remote_post(theta, w, S, seed, phase, t, pi):
    from scripts import g23_common as C
    tag = phase*1000 + t; r = C.pt_post(theta, w, S, (37, seed, tag, pi), (37, seed, tag, pi))
    r.update({'seed': seed, 'phase': phase, 't': t, 'post': pi}); return r


def lean_ok():
    r = subprocess.run(['lake', 'env', 'lean', 'G3Linear.lean'], cwd=ROOT/'theory', stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900)
    return r.returncode == 0 and 'sorry' not in r.stdout + r.stderr, r.returncode


@app.local_entrypoint()
def main():
    sys.path.insert(0, str(ROOT))
    import numpy as np, mlflow
    from scripts import g23_common as C, run_g3 as G3
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    t0 = time.monotonic(); g2 = json.loads((ROOT/'.g2_results.json').read_text()); g2_pass = g2['verdict'] == 'g2_pass'
    spent = g2.get('cost_usd_upper', 0.); lean = lean_ok(); print('G2', g2['verdict'], 'LEAN', lean, flush=True)
    theta, run21, sha21 = C.theta0(); mb, mb_idx, pool = C.minibatch()
    assert [[w, list(c)] for w, c in mb] == [[w, list(c)] for w, c in g2['minibatch']], 'minibatch differs from G2'
    host = G3.Host(mb); opt = G3.adam(); P0 = host.to_jax(theta); dim = host.flat(P0).size; dirs = G3.directions(dim)
    specs = [(3*i + j, w, S) for i, (w, cues) in enumerate(mb) for j, S in enumerate(C.subsets(cues))]
    gad_rows, secs, cost_ok, stop_reason = [], 0., True, None

    def numpy_params(P):
        return {k: np.asarray(v, dtype=np.float64) for k, v in P.items()}

    def run_batch(jobs):
        nonlocal secs, cost_ok, stop_reason
        est = spent + C.cost(secs + len(jobs)*JOB_EST_S)
        if est > C.COST_GUARD:
            cost_ok = False; stop_reason = f'cost guard before batch: projected {est:.2f} USD'; return None
        res = list(remote_post.starmap(jobs, return_exceptions=True)); bad = [str(r) for r in res if not isinstance(r, dict)]
        ok = [r for r in res if isinstance(r, dict)]; secs += sum(r['seconds'] for r in ok); gad_rows.extend(ok)
        if bad:
            raise SystemExit(f'job failed: {bad[:3]}')
        if spent + C.cost(secs) > C.COST_GUARD:
            cost_ok = False; stop_reason = f'cost guard after batch: {spent + C.cost(secs):.2f} USD'
        return ok

    # exact trajectory
    ex_P, st = [P0], opt.init(P0); ex_L, ex_G = [host.loss(P0)], []
    for t in range(G3.T + 1):
        Gs, r = host.jacs(ex_P[t]); ex_G.append((Gs, r))
        if t < G3.T:
            P, st = G3.adam_step(host, opt, st, ex_P[t], G3.assemble(Gs, r)); ex_P.append(P); ex_L.append(host.loss(P))
    dL_exact = ex_L[-1] - ex_L[0]; print('EXACT L', [round(x, 5) for x in ex_L], flush=True)
    # IID arm: audit (seed 1) and trajectories (seeds 1..3), local
    iid_audit = []
    for t in range(G3.T + 1):
        Gs, r = ex_G[t]; rh, se = G3.iid_post(r, 1, G3.PH_AUDIT, t); iid_audit.append(G3.audit_row(Gs, r, rh, se, dirs) | {'t': t})
    iid_L = {}
    for s in G3.SEEDS:
        P, st = P0, opt.init(P0)
        for t in range(G3.T):
            Gs, r = host.jacs(P); rh, _ = G3.iid_post(r, s, G3.PH_TRAJ, t); P, st = G3.adam_step(host, opt, st, P, G3.assemble(Gs, rh))
        iid_L[s] = host.loss(P)
    dL_iid = [iid_L[s] - ex_L[0] for s in G3.SEEDS]; print('IID dL', [round(x, 5) for x in dL_iid], flush=True)
    # gadget audit along the exact trajectory
    audits = []
    ok = run_batch([(numpy_params(ex_P[t]), w, S, 1, G3.PH_AUDIT, t, pi) for t in range(G3.T + 1) for pi, w, S in specs])
    if ok is not None:
        for t in range(G3.T + 1):
            rows = sorted([r for r in ok if r['t'] == t], key=lambda r: r['post']); Gs, r = ex_G[t]
            a = G3.audit_row(Gs, r, np.array([x['mean'] for x in rows]), np.array([x['se'] for x in rows]), dirs) | {'t': t}; audits.append(a)
            print('AUDIT', json.dumps({k: (np.round(v, 4).tolist() if isinstance(v, (list, float)) else v) for k, v in a.items()}), flush=True)
    # gadget trajectories, seeds in parallel per step
    gad_L = {}
    if cost_ok and ok is not None:
        Ps = {s: P0 for s in G3.SEEDS}; sts = {s: opt.init(P0) for s in G3.SEEDS}
        for t in range(G3.T):
            ok = run_batch([(numpy_params(Ps[s]), w, S, s, G3.PH_TRAJ, t, pi) for s in G3.SEEDS for pi, w, S in specs])
            if ok is None:
                break
            for s in G3.SEEDS:
                rows = sorted([r for r in ok if r['seed'] == s], key=lambda r: r['post']); Gs, _ = host.jacs(Ps[s])
                Ps[s], sts[s] = G3.adam_step(host, opt, sts[s], Ps[s], G3.assemble(Gs, np.array([x['mean'] for x in rows])))
            print('TRAJ step', t, 'converged', sum(r['converged'] for r in ok), '/', len(ok), 'cost_upper', round(spent + C.cost(secs), 3), flush=True)
            if not cost_ok:
                break
        else:
            gad_L = {s: host.loss(Ps[s]) for s in G3.SEEDS}
    dL_gad = {s: gad_L[s] - ex_L[0] for s in gad_L}
    integrity = G3.rows_ok(gad_rows, G3.expected_keys()) and len(dL_gad) == len(G3.SEEDS)
    learn_pass, learn_per, learn_tol = G3.learning_ok(ex_L[0], dL_exact, dL_gad, dL_iid) if dL_gad else (False, {}, None)
    verdict = G3.decide(g2_pass, lean[0], integrity, dL_exact, cost_ok, gad_rows, audits, learn_pass)
    summ = {'n_rows': len(gad_rows), 'n_converged': sum(r['converged'] for r in gad_rows), 'max_abs_z': max((abs(r['z']) for r in gad_rows), default=None),
            'max_rhat': max((r['rhat'] for r in gad_rows), default=None), 'min_ess': min((r['ess'] for r in gad_rows), default=None),
            'max_abs_zd': max((abs(z) for a in audits for z in a['z_d']), default=None), 'min_cos': min((a['cos'] for a in audits), default=None),
            'iid_max_abs_zd': max(abs(z) for a in iid_audit for z in a['z_d']), 'iid_min_cos': min(a['cos'] for a in iid_audit)}
    out = {'spec_commit': '421eac9', 'g2_verdict': g2['verdict'], 'lean': {'ok': lean[0], 'exit': lean[1]}, 'theta0_run': run21, 'theta0_sha256': sha21,
           'minibatch': mb, 'exact_L': ex_L, 'dL_exact': dL_exact, 'iid_L': iid_L, 'dL_iid': dL_iid, 'gadget_L': gad_L, 'dL_gadget': dL_gad,
           'learning': {'pass': learn_pass, 'per_seed': learn_per, 'tol': learn_tol}, 'audits_gadget': audits, 'audits_iid': iid_audit,
           'gadget_rows': gad_rows, 'summary': summ, 'cost_ok': cost_ok, 'stop_reason': stop_reason, 'integrity': integrity, 'verdict': verdict,
           'remote_seconds': secs, 'cost_usd_base': C.cost(secs, False), 'cost_usd_upper': C.cost(secs), 'cost_usd_upper_g2_plus_g3': spent + C.cost(secs),
           'wall_seconds': time.monotonic() - t0}
    F_OUT.write_text(json.dumps(out, indent=1, default=str))
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='g3-gradient') as run:
        mlflow.set_tags({'stage': 'pindaan37-g3', 'execution_tier': 'thrml_simulator', 'device_class': 'remote_simulator', 'verdict': verdict, 'semcor_read': 'false',
                         'execution_tier_exact': 'classical', 'execution_tier_iid': 'classical', 'execution_tier_gadget': 'thrml_simulator'})
        log_contract(mlflow, RunContract('thrml_simulator', 'remote_simulator', 'G3: exact vs IID vs gadget-PT IB2 gradient + 5-step Adam on a fixed synthetic minibatch', 'loss = mean_j A_{S\\j} - A_S; logP~ = sum b s + sum J s s', '{-1,+1} spins; r(h=+1)',
                     'beta = 1; kappa ladder 1,.7,.5,.35,.25', 'gadget pt_state 500 warm + 4000 segments; IID M=1000; Adam lr 1e-2 T=5', 37, 'synthetic generate17 train_* only', '16 k=2 train windows SeedSequence([37,1])',
                     'gadget k=2 43 spins, k=1 22 spins', 'one minibatch, one checkpoint lineage; simulator only; no extro-sim, no chip', chain_count=32, burn_in=500, sample_count=4000),
                     {'verdict': verdict, 'theta0_run': run21, 'cost_usd_upper': out['cost_usd_upper']})
        mlflow.log_dict(out, 'results.json'); mlflow.log_artifact(str(ROOT/'theory'/'G3Linear.lean'), 'lean')
        for f_ in ('modal_g3.py', 'run_g3.py', 'g23_common.py'):
            mlflow.log_artifact(str(ROOT/'scripts'/f_), 'source_snapshot')
        print('RUN', run.info.run_id)
    print('VERDICT', verdict, json.dumps(summ), 'dL_exact', round(dL_exact, 5), 'dL_gad', {s: round(v, 5) for s, v in dL_gad.items()}, 'cost_upper', round(out['cost_usd_upper_g2_plus_g3'], 3))
