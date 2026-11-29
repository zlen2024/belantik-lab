"""R5g on Modal CPU: equivalence (one run, all 32 chain_means) then 9 windows x 10 PT runs; decide and log.
  .venv/Scripts/python -m modal run scripts/modal_r5g.py
"""
from pathlib import Path
import hashlib, json, sys

import modal

ROOT = Path(__file__).resolve().parents[1]
PINS = ['jax==0.12.0.1', 'jaxlib==0.12.0.1', 'numpy==2.5.4', 'optax==0.2.9', 'thrml==0.1.4', 'equinox==0.13.8', 'jaxtyping==0.3.11', 'scipy==1.18.1']
F_EQ, F_RUNS = ROOT/'.r5g_modal_equiv.json', ROOT/'.r5g_runs.jsonl'
image = modal.Image.debian_slim(python_version='3.13').pip_install(*PINS).env({'PYTHONPATH': '/root'}).add_local_dir(
    ROOT/'word_energy', remote_path='/root/word_energy', ignore=['**/__pycache__/**'])
for f_ in ('run_r5_thrml.py', 'run_r5b_pt.py', 'run_r5d.py', 'run_r5e.py', 'run_r5f.py', 'run_r5g.py'):
    image = image.add_local_file(ROOT/'scripts'/f_, f'/root/scripts/{f_}')
app = modal.App('word-energy-r5g', image=image)


@app.function(cpu=1.0, memory=2048, timeout=3600, retries=0)
def remote_job(params, w, cues, grid_index, run):
    import platform
    from scripts import run_r5g as G
    r = G.run_job(params, w, cues, grid_index, run); r['platform'] = platform.platform(); return r


def _sha(r):
    return hashlib.sha256(json.dumps({k: v for k, v in r.items() if k not in ('profile', 'platform', 'sha256')}, sort_keys=True).encode()).hexdigest()


@app.local_entrypoint()
def main():
    sys.path.insert(0, str(ROOT))
    import numpy as np, mlflow, importlib.metadata as md
    from scripts import run_r5g as G, run_r5c as X, run_r5f as F, run_r5e as E, run_r5_thrml as R
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    grid, ck = X.build_grid(); feats = []
    for gi, g in enumerate(grid):
        p = ck[g['ckpt']]['params']; f, P, _, _ = R.classical(p)
        feats.append((gi, R.exact_posterior(f, P, g['center'], g['cues']), float(np.abs(p['kappa'][g['center']]).sum())))
    sel = G.select(feats); wins = sel['near'] + sel['hard'] + sel['easy']
    if wins != G.EXPECTED:
        raise SystemExit(f'subset differs from frozen list: {wins}')
    sub = [grid[gi] for gi in wins]; ok, _ = X.mapping_check(sub, ck)
    pl = {gi: {k: v.tolist() for k, v in ck[grid[gi]['ckpt']]['params'].items()} for gi in wins}
    a0 = (pl[wins[0]], grid[wins[0]]['center'], grid[wins[0]]['cues'], wins[0], 0)
    loc = G.run_job(*a0); rem = remote_job.remote(*a0)
    eq = {'equivalent': loc['chain_means'] == rem['chain_means'], 'local_r_hat': loc['r_hat'], 'remote_r_hat': rem['r_hat'], 'remote_platform': rem['platform']}
    F_EQ.write_text(json.dumps(eq, indent=1)); print(json.dumps(eq), flush=True)
    if not eq['equivalent']:
        raise SystemExit('equivalence failed')
    args = [(pl[gi], grid[gi]['center'], grid[gi]['cues'], gi, m) for gi in wins for m in range(G.RUNS)]
    res = list(remote_job.starmap(args, return_exceptions=True)); errs = [str(r) for r in res if not isinstance(r, dict)]
    rows = [r for r in res if isinstance(r, dict)]
    with F_RUNS.open('w') as fh:
        for r in rows:
            r['sha256'] = _sha(r); fh.write(json.dumps(r) + '\n')
    v, d = G.verdict(rows, wins, ok)
    cat = {gi: c for c, gs in sel.items() for gi in gs}; per = {}
    for gi in wins:
        rs = [r for r in rows if r['grid_index'] == gi]
        if not rs:
            continue
        lo, hi, mu, se = F.prob_interval([r['r_hat'] for r in rs], rs[0]['exact'])
        per[str(gi)] = {'gid': grid[gi]['gid'], 'category': cat[gi], 'exact': rs[0]['exact'], 'covered': sum(r['covered'] for r in rs), 'n': len(rs),
                        'decisions': {c: sum(r['decision'] == c for r in rs) for c in ('pass_equivalent', 'inconclusive', 'fail_outside')},
                        'between_run_mean': mu, 'between_run_ci_logodds': [lo, hi], 'between_run_class': E.classify_interval(lo, hi),
                        'r_hat_range': [min(r['r_hat'] for r in rs), max(r['r_hat'] for r in rs)], 'median_rhat': float(np.median([r['rhat'] for r in rs]))}
    by_cat = {c: {'covered': sum(per[str(g)]['covered'] for g in gs if str(g) in per), 'n': sum(per[str(g)]['n'] for g in gs if str(g) in per)} for c, gs in sel.items()}
    summary = {'verdict': v, 'detail': d, 'errors': errs[:3], 'mapping_ok': ok, 'equivalence': eq, 'subset': sel, 'per_window': per, 'by_category': by_cat,
               'between_run_bias_flag': [g for g, x in per.items() if x['between_run_class'] == 'minority_bias_outside_margin'],
               'median_total_s': float(np.median([r['profile']['total_s'] for r in rows])) if rows else None}
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='r5g-decision') as run:
        mlflow.set_tags({'stage': 'pindaan29-r5g', 'execution_tier': 'thrml_simulator', 'device_class': 'remote_simulator', 'backend': f"thrml {md.version('thrml')} on Modal CPU",
                         'verdict': v, 'semcor_read': 'false', 'pw_read': 'false', 'training': 'none'})
        log_contract(mlflow, RunContract('thrml_simulator', 'remote_simulator', 'R5g: between-run coverage audit of the R5d per-window interval', 'E(s) per replica, Delta_s classical',
                     'spins {-1,+1}', 'beta = 1', 'R5d PT; 9 windows x 10 runs; R5d paired-ensemble interval alpha .05/42', 29, ','.join(v_['run_id'] for v_ in ck.values()),
                     'synthetic EVAL windows only', 'star: h + k K6 leaves', 'simulator; seen grid; subset only'), {'verdict': v})
        mlflow.log_dict({'summary': summary, 'runs': rows}, 'results.json')
        for f_ in ('run_r5g.py', 'modal_r5g.py', 'run_r5d.py'):
            mlflow.log_artifact(str(ROOT/'scripts'/f_), 'source_snapshot')
        print('RUN', run.info.run_id)
    print(json.dumps(summary, indent=1, default=str))
