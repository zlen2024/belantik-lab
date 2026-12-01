"""Pindaan 47 / P47 (spec frozen in commit 58673a6): bitwise equivalence and speed of fast_pt.pt_cf_cached vs run_p43.pt_cf. Local, USD 0.
  .venv/Scripts/python scripts/run_p47.py
"""
from pathlib import Path
import json, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5_thrml as R, run_z1gpt as G, run_p38 as Q, run_p41 as P41, run_p43 as P43, run_p46 as P46, fast_pt as F

SPEC = '58673a6'; SETTINGS = {'M3': (3, 50, 100), 'R': (0, 200, 1000)}; N_CMP = 2*(4 + P46.N_S); SPEEDUP_MIN = 2.0


def run(fn, theta, w, S, key_path, warm, n):
    jax, _, _ = R._imports(); p = {a: np.asarray(v) for a, v in theta.items()}; lad = G.gadget_ladder(p, w, list(S))
    key = jax.random.key(key_path[0])
    for x in key_path[1:]:
        key = jax.random.fold_in(key, x)
    rng = np.random.default_rng(np.random.SeedSequence(list(key_path))); cfr = np.random.default_rng(np.random.SeedSequence(list(key_path) + [7]))
    t0 = time.monotonic(); out = fn(lad, len(S), key, rng, warm, n, cfr); return out, time.monotonic() - t0


def same(a, b):
    return bool(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2] and a[3] == b[3])


def decide(rows, speedup):
    keys = {(r['setting'], r['set'], r['id']) for r in rows}
    if len(rows) != N_CMP or len(keys) != N_CMP or not np.isfinite(speedup) or not all(np.isfinite(r['t_old']) and np.isfinite(r['t_new']) for r in rows):
        return 'p47_invalid'
    if not all(r['equal'] for r in rows):
        return 'p47_not_bitwise'
    return 'p47_faster' if speedup >= SPEEDUP_MIN else 'p47_no_gain'


def main():
    import mlflow
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    t0 = time.monotonic(); th40, _, rows_t, _ = P41.reconstruct(); th44, _, rows44, _ = P46.reconstruct_p44(); tg = P41.targets(rows_t); Ssel = P46.select_s(rows44)
    items = [('H', target, th40[t], w, Sx, lambda ai, target=target: (46, ai, target, 0)) for target, t, w, Sx, _, _ in tg]
    items += [('S', j, th44[(r['seed'], r['t'])], r['w'], r['cues'], lambda ai, j=j: (46, ai, 1000 + j)) for j, r in enumerate(Ssel)]
    # warm-up: one call per k for both samplers (excluded from timing)
    warmup = {}
    for kk in (2, 1):
        it = next(i for i in items if len(i[4]) == kk)
        for name, fn in (('old', P43.pt_cf), ('new', F.pt_cf_cached)):
            warmup[f'{name}_k{kk}'] = run(fn, it[2], it[3], it[4], (47, 0, kk), 5, 10)[1]
    print('WARMUP', json.dumps({a: round(b, 2) for a, b in warmup.items()}), flush=True)
    rows = []
    for setting, (ai, warm, n) in SETTINGS.items():
        for set_, id_, theta, w, Sx, kp in items:
            new_first = (set_ == 'S' and id_ % 2 == 1)
            if new_first:
                b, tb = run(F.pt_cf_cached, theta, w, Sx, kp(ai), warm, n); a, ta = run(P43.pt_cf, theta, w, Sx, kp(ai), warm, n)
            else:
                a, ta = run(P43.pt_cf, theta, w, Sx, kp(ai), warm, n); b, tb = run(F.pt_cf_cached, theta, w, Sx, kp(ai), warm, n)
            rows.append({'setting': setting, 'set': set_, 'id': id_, 'k': len(Sx), 'equal': same(a, b), 't_old': ta, 't_new': tb})
        sr = [r for r in rows if r['setting'] == setting]
        print('SETTING', setting, json.dumps({'n': len(sr), 'equal': sum(r['equal'] for r in sr), 't_old_S': round(float(np.mean([r['t_old'] for r in sr if r['set'] == 'S'])), 2),
              't_new_S': round(float(np.mean([r['t_new'] for r in sr if r['set'] == 'S'])), 2)}), flush=True)
    m3 = [r for r in rows if r['setting'] == 'M3' and r['set'] == 'S']
    speedup = float(np.mean([r['t_old'] for r in m3])/np.mean([r['t_new'] for r in m3])) if m3 else float('nan')
    rS = [r for r in rows if r['setting'] == 'R' and r['set'] == 'S']
    verdict = decide(rows, speedup)
    summ = {'n_equal': sum(r['equal'] for r in rows), 'n': len(rows), 'speedup_M3': speedup,
            'speedup_R': float(np.mean([r['t_old'] for r in rS])/np.mean([r['t_new'] for r in rS])) if rS else None,
            'mean_s': {f'{s}_{v}': float(np.mean([r[v] for r in rows if r['setting'] == s and r['set'] == 'S'])) for s in SETTINGS for v in ('t_old', 't_new')},
            'not_equal': [r for r in rows if not r['equal']], 'warmup': warmup, 'cache_structures': len(F.cache_keys())}
    out = {'spec_commit': SPEC, 'rows': rows, 'summary': summ, 'verdict': verdict, 'wall_seconds': time.monotonic() - t0, 'cost_usd_modal': 0.}
    (ROOT/'.p47_results.json').write_text(json.dumps(out, indent=1, default=str))
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(Q.EXPERIMENT)
    with mlflow.start_run(run_name='p47-jit-reuse') as run_:
        mlflow.set_tags({'stage': 'pindaan47-p47', 'execution_tier': 'thrml_simulator', 'device_class': 'cpu_gpu_simulator', 'verdict': verdict, 'semcor_read': 'false', 'pw_eval_read': 'false'})
        log_contract(mlflow, RunContract('thrml_simulator', 'cpu_gpu_simulator', 'P47 compile-reuse PT+CF: bitwise equivalence and speed vs run_p43.pt_cf', 'logP~ = sum b s + sum J s s (gadget)', '{-1,+1} spins; r(h=+1)',
                     'beta = 1; kappa ladder 1,.7,.5,.35,.25', 'PT+CF from hinton init; settings M3 50/100 and R 200/1000', 47, 'reconstructed P40 seed-17 and P44 thetas (pw4_* only)',
                     'P46 H (4 targets, key 0) + S (54 posteriors)', 'gadget k=2 43 spins, k=1 22 spins', 'laptop timing only; bitwise on this machine only', chain_count=32, burn_in=50, sample_count=100),
                     {'verdict': verdict, 'speedup_M3': speedup})
        mlflow.log_dict(out, 'results.json')
        for f_ in ('fast_pt.py', 'run_p47.py'):
            mlflow.log_artifact(str(ROOT/'scripts'/f_), 'source_snapshot')
        print('RUN_ID', run_.info.run_id)
    print('VERDICT', verdict, json.dumps({k: v for k, v in summ.items() if k != 'not_equal'}, default=str))


if __name__ == '__main__':
    main()
