"""Tier A for the batched candidate A4 against the stored CPU reference (CPU backend). Bitwise comparison of the 116 P47 cases.
  .venv/Scripts/python gpu_port/src/tier_a_batch.py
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


def main(chunk=48, limit=None, dest_name='tier_a_batch.json'):
    """limit: run only the first N cases (a smoke path for tests; never reports a pass)."""
    import jax
    if jax.default_backend() != 'cpu':
        raise RuntimeError('CPU Tier A requires the CPU backend')
    from scripts import run_p47
    from export_cpu_ref import build_items
    from batch_harness import run_cases
    from tier_a_ref import load_ref, compare_case, candidate_hashes
    from fingerprint import output_hashes
    index = json.loads((ROOT/'gpu_port'/'results'/'cpu_ref_index.json').read_text(encoding='utf-8')); byname = {c['name']: c for c in index['cases']}
    items, oracle_diff, keys_read = build_items(); cases, thetas = [], {}
    for setting, (arm, warm, n) in run_p47.SETTINGS.items():
        for kind, ident, theta, w, cues, keypath in items:
            name = f'{setting}_{kind}_{ident}'; thetas[name] = theta
            cases.append({'name': name, 'theta_key': name, 'w': int(w), 'cues': [int(x) for x in cues], 'key_path': list(keypath(arm)), 'warm': warm, 'n': n})
    dest_dir = ROOT/'gpu_port'/'results'
    if limit:
        import tempfile
        cases = cases[:limit]; dest_dir = Path(tempfile.gettempdir()); dest_name = 'tier_a_batch_limit.json'    # smoke runs never touch tracked artifacts
    t0 = time.monotonic(); out, gsecs, t_in, partial = run_cases(cases, thetas, chunk=chunk, guard=True)
    elapsed = time.monotonic() - t0
    if partial:
        raise RuntimeError('unexpected partial run')
    rows = []
    for c in cases:
        eq, detail = compare_case(load_ref(c['name']), out[c['name']])
        row = {'name': c['name'], 'equal': eq, 'candidate_hashes': output_hashes(out[c['name']]), 'reference_hashes': byname[c['name']]['hashes']}
        if detail:
            row['mismatch'] = detail
        rows.append(row)
    src = ROOT/'gpu_port'/'src'; import hashlib
    cand = {n: hashlib.sha256((src/n).read_bytes()).hexdigest() for n in ('pt_cf_gpu.py', 'pt_cf_gpu_batch.py', 'batch_harness.py', 'guarded_sampler.py', 'swap_guard.py')}
    res = {'backend': jax.default_backend(), 'entry': 'pt_cf_gpu_batch via batch_harness (guards applied)', 'chunk': chunk, 'n': len(rows), 'equal': sum(r['equal'] for r in rows), 'rows': rows,
           'group_seconds': gsecs, 'host_inputs_seconds': t_in, 'elapsed_seconds': elapsed, 'candidate': cand, 'jax': jax.__version__, 'oracle_max_diff': oracle_diff, 'keys_read': keys_read}
    res['valid'] = bool(not limit and len(rows) == 116 and len({r['name'] for r in rows}) == 116)
    res['pass'] = bool(res['valid'] and res['equal'] == 116)
    (dest_dir/dest_name).write_text(json.dumps(res, indent=1), encoding='utf-8')
    print('TIER_A_BATCH', res['equal'], '/', res['n'], 'pass', res['pass'], 'elapsed', round(elapsed, 1), 'groups', {k: round(v, 1) for k, v in gsecs.items()}, flush=True)
    for r in rows:
        if not r['equal']:
            print('MISMATCH', r['name'], r.get('mismatch'), flush=True)
    return 0 if res['pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
