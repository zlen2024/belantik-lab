"""Export the CPU reference (fast_pt.pt_cf_cached) for the 116 P47 cases, one file per case, for offline GPU comparison.

Writes gpu_port/results/cpu_ref/<setting>_<set>_<id>.npz (arrays: cold_h, logical_spins, swap_acc, cf_acc; small, tracked in git)
and gpu_port/results/cpu_ref_index.json (fingerprints, oracle, keys, seconds; committed). CPU backend only; pw4_* keys only.
  .venv/Scripts/python gpu_port/src/export_cpu_ref.py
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

from scripts import fast_pt, run_p41, run_p46, run_p47, run_r5_thrml as R
from tier_a import output_hashes


def build_items():
    """The same 58 (kind, id, theta, w, cues, keypath) items as tier_a.main (4 H + 54 S)."""
    th40, diff40, rows_t, info40 = run_p41.reconstruct()
    th44, diff44, rows44, info44 = run_p46.reconstruct_p44()
    d = np.asarray([diff40[5], diff40[6], diff44], dtype=float)
    if not np.isfinite(d).all() or d.max() > 1e-12:
        raise RuntimeError('checkpoint oracle reconstruction failed')
    for info in (info40, info44):
        if sorted(info['keys_read']) != ['pw4_center', 'pw4_cues']:
            raise RuntimeError('unexpected data keys')
    items = [('H', target, th40[t], w, cues, lambda arm, target=target: (46, arm, target, 0)) for target, t, w, cues, _, _ in run_p41.targets(rows_t)]
    items += [('S', j, th44[(r['seed'], r['t'])], r['w'], r['cues'], lambda arm, j=j: (46, arm, 1000 + j)) for j, r in enumerate(run_p46.select_s(rows44))]
    assert len(items) == 58
    return items, float(d.max()), info40['keys_read']


def oracle_of(theta, w, cues):
    p = {a: np.asarray(v) for a, v in theta.items()}; f, PP, _, _ = R.classical(p)
    return float(R.exact_posterior(f, PP, w, list(cues)))


def main():
    import jax
    if jax.default_backend() != 'cpu':
        raise RuntimeError('reference export requires the CPU backend')
    items, oracle_diff, keys_read = build_items()
    out_dir = ROOT/'gpu_port'/'results'/'cpu_ref'; out_dir.mkdir(parents=True, exist_ok=True)
    index = {'backend': 'cpu', 'jax': jax.__version__, 'oracle_reconstruction_max_diff': oracle_diff, 'keys_read': keys_read, 'cases': []}
    t0 = time.monotonic()
    for setting, (arm, warm, n) in run_p47.SETTINGS.items():
        for kind, ident, theta, w, cues, keypath in items:
            path = keypath(arm); out, secs = run_p47.run(fast_pt.pt_cf_cached, theta, w, cues, path, warm, n)
            name = f'{setting}_{kind}_{ident}'
            np.savez_compressed(out_dir/f'{name}.npz', cold_h=out[0], logical_spins=out[1], swap_acc=np.asarray(out[2], np.float64), cf_acc=np.asarray([np.nan if out[3] is None else out[3]]))
            rec = {'name': name, 'setting': setting, 'set': kind, 'id': ident, 'k': len(cues), 'w': int(w), 'cues': [int(c) for c in cues], 'key_path': list(path), 'warm': warm, 'n': n,
                   'oracle': oracle_of(theta, w, cues), 'hashes': output_hashes(out), 'seconds': secs}
            index['cases'].append(rec); print(name, round(secs, 2), flush=True)
    index['n'] = len(index['cases']); index['elapsed_seconds'] = time.monotonic() - t0
    (ROOT/'gpu_port'/'results'/'cpu_ref_index.json').write_text(json.dumps(index, indent=1), encoding='utf-8')
    print('DONE', index['n'], round(index['elapsed_seconds']), flush=True)


if __name__ == '__main__':
    main()
