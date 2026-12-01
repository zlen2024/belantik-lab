"""CPU reference and laptop timings for one P48 step (3 seeds x 16 windows x 3 posteriors = 144, M3, step t = 0, keys (48, seed, 0, pi)).
Serial, single process, CPU backend; times the official reference (fast_pt.pt_cf_cached) and the guarded candidate on the same inputs
(alternating order), and stores the reference fingerprints so the GPU run can be compared bitwise. pw4_* keys only.
  .venv/Scripts/python gpu_port/src/bench_ref.py
"""
from pathlib import Path
import json
import os
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
WARM, N = 50, 100


def bench_cases():
    from scripts import run_p38 as Q, run_p48 as P
    from scripts.run_p38b import load_theta
    D, dinfo = Q.load_pw4(); d, _ = Q.make_pw2(D); ntr = len(d['train_center'])
    if sorted(dinfo['keys_read']) != ['pw4_center', 'pw4_cues']:
        raise RuntimeError('unexpected data keys')
    thetas, cases = {}, []
    for s in P.SEEDS:
        thetas[f'start_{s}'], _ = load_theta(f'IB2_{s}_start'); idx, _, _ = P.batch_rows(d, ntr, s, 0)
        for n_i, i in enumerate(idx):
            w, c2 = int(d['train_center'][i]), [int(x) for x in d['train_cues'][i][:2]]
            for j, S in enumerate(Q.subsets(c2)):
                pi = 3*n_i + j; cases.append({'name': f'B_{s}_{pi}', 'theta_key': f'start_{s}', 'w': w, 'cues': [int(x) for x in S], 'key_path': [48, s, 0, pi], 'warm': WARM, 'n': N})
    assert len(cases) == 144
    return thetas, cases


def main():
    import jax
    if jax.default_backend() != 'cpu':
        raise RuntimeError('bench reference requires the CPU backend')
    from scripts import fast_pt, run_p47
    from fingerprint import output_hashes
    from guarded_sampler import guarded_pt_cf
    thetas, cases = bench_cases(); rows, seen = [], set(); t0 = time.monotonic()
    for i, c in enumerate(cases):
        th = thetas[c['theta_key']]; path = tuple(c['key_path']); sig = len(c['cues']); cold = sig not in seen; seen.add(sig)
        if i % 2 == 0:
            ref, tr = run_p47.run(fast_pt.pt_cf_cached, th, c['w'], c['cues'], path, c['warm'], c['n']); cand, tc = run_p47.run(guarded_pt_cf, th, c['w'], c['cues'], path, c['warm'], c['n'])
        else:
            cand, tc = run_p47.run(guarded_pt_cf, th, c['w'], c['cues'], path, c['warm'], c['n']); ref, tr = run_p47.run(fast_pt.pt_cf_cached, th, c['w'], c['cues'], path, c['warm'], c['n'])
        hr, hc = output_hashes(ref), output_hashes(cand)
        rows.append({**c, 'ref_hashes': hr, 'cand_equal': hr == hc, 'cpu_ref_seconds': tr, 'cpu_cand_seconds': tc, 'cold': cold}); print(c['name'], hr == hc, round(tr, 2), round(tc, 2), flush=True)
    hot = [r for r in rows if not r['cold']]
    out = {'backend': 'cpu', 'jax': jax.__version__, 'n': len(rows), 'all_cand_equal': all(r['cand_equal'] for r in rows), 'rows': rows,
           'cpu_ref_total_s': sum(r['cpu_ref_seconds'] for r in rows), 'cpu_cand_total_s': sum(r['cpu_cand_seconds'] for r in rows),
           'cpu_ref_hot_mean_s': float(np.mean([r['cpu_ref_seconds'] for r in hot])), 'cpu_cand_hot_mean_s': float(np.mean([r['cpu_cand_seconds'] for r in hot])), 'elapsed_seconds': time.monotonic() - t0}
    (ROOT/'gpu_port'/'results'/'cpu_bench.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    print('BENCH', out['n'], 'cand_equal', out['all_cand_equal'], 'ref_total', round(out['cpu_ref_total_s'], 1), 'cand_total', round(out['cpu_cand_total_s'], 1), flush=True)


if __name__ == '__main__':
    main()
