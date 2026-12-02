"""A4 on the CPU backend for the same 144-posterior P48 step as the GPU benchmark (hot, repeated), and the official pipeline's ladder cost.
Separates the contribution of batching from that of the GPU, and gives an artifact for the end-to-end comparison.
  .venv/Scripts/python gpu_port/src/bench_a4_cpu.py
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


def main(repeats=3):
    import jax
    if jax.default_backend() != 'cpu':
        raise RuntimeError('requires the CPU backend')
    from bench_ref import bench_cases
    from batch_harness import cached_classical, inputs_for, run_cases
    thetas, cases = bench_cases(); ref = json.loads((ROOT/'gpu_port'/'results'/'cpu_bench.json').read_text(encoding='utf-8'))
    t0 = time.monotonic()
    for c in cases:                                              # official pipeline: ladder rebuilt for every posterior (no cache)
        inputs_for(thetas[c['theta_key']], c['w'], c['cues'], tuple(c['key_path']))
    ladder_uncached = time.monotonic() - t0
    from fingerprint import output_hashes
    refs = {r['name']: r['ref_hashes'] for r in ref['rows']}
    runs = []
    for r in range(repeats):
        out, gsecs, t_in, partial = run_cases(cases, thetas, chunk=48, guard=True)
        if partial or any(output_hashes(out[c['name']]) != refs[c['name']] for c in cases):
            raise RuntimeError('A4 CPU output differs from the stored reference fingerprints')
        runs.append({'candidate_seconds': sum(gsecs.values()), 'groups': gsecs, 'ladder_cached_seconds': t_in, 'all_144_equal': True})
        print('RUN', r, round(runs[-1]['candidate_seconds'], 2), round(t_in, 2), flush=True)
    res = {'backend': 'cpu', 'jax': jax.__version__, 'n': len(cases), 'ladder_uncached_seconds': ladder_uncached, 'runs': runs,
           'cpu_reference_sampler_total_s': ref['cpu_ref_total_s'], 'cpu_a3_total_s': ref['cpu_cand_total_s'],
           'end_to_end_official_s_estimate': ref['cpu_ref_total_s'] + ladder_uncached,
           'end_to_end_a4_cpu_hot_s': float(np.mean([r['candidate_seconds'] + r['ladder_cached_seconds'] for r in runs[1:]]))}
    (ROOT/'gpu_port'/'results'/'cpu_bench_a4.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    print('BENCH_A4_CPU', json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items() if k not in ('runs',)}), flush=True)


if __name__ == '__main__':
    main()
