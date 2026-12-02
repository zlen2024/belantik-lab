"""Tier A against the stored CPU reference (results/cpu_ref*), using the GUARDED entry point (swap guard + pt_cf_gpu).

Bitwise comparison of x, L, swap rates and CF rate with the reference bytes exported by export_cpu_ref.py (same keys, same cases).
Also runs the full-gadget swap fixture (logical vs full gadget energy difference) on every distinct ladder.
Backend can be CPU (default) or the GPU on Modal (see modal_tier_b.py); this file holds the shared comparison logic.
  .venv/Scripts/python gpu_port/src/tier_a_ref.py
"""
from pathlib import Path
import hashlib
import json
import os
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
REF_DIR = ROOT/'gpu_port'/'results'/'cpu_ref'


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def candidate_hashes():
    src = ROOT/'gpu_port'/'src'
    return {n: file_hash(src/n) for n in ('pt_cf_gpu.py', 'guarded_sampler.py', 'swap_guard.py')}


def load_ref(name, ref_dir=REF_DIR):
    z = np.load(ref_dir/f'{name}.npz'); cf = float(z['cf_acc'][0])
    if np.isnan(cf):
        raise ValueError(f'reference CF rate for {name} is not finite (all 116 cases use CF); refusing to treat it as None')
    return z['cold_h'], z['logical_spins'], [float(v) for v in z['swap_acc']], cf


def compare_case(ref, cand):
    """Return (equal, detail). Detail locates the first differing output/element for offline diagnosis; it never decides pass."""
    from tier_a import identical, mismatch_detail
    eq = bool(identical(ref, cand))
    return eq, (None if eq else mismatch_detail(ref, cand))


def swap_fixture(lad, k, n_pairs=1000, seed=0):
    """max |dE_full - dE_logical| over random full-gadget state pairs and adjacent rungs (run_z1gpt fixture 2)."""
    from scripts import run_z1gpt as G
    return float(G.swap_logical_vs_full(lad, k, n_pairs, seed))


def main():
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    import jax
    if jax.default_backend() != 'cpu':
        raise RuntimeError('CPU Tier A requires the CPU backend')
    from scripts import run_p47, run_z1gpt as G
    from export_cpu_ref import build_items
    from guarded_sampler import guarded_pt_cf
    index = json.loads((ROOT/'gpu_port'/'results'/'cpu_ref_index.json').read_text(encoding='utf-8'))
    cases = {c['name']: c for c in index['cases']}; assert len(cases) == 116
    items, oracle_diff, keys_read = build_items(); rows = []; t0 = time.monotonic(); fixtures = {}
    dest = ROOT/'gpu_port'/'results'/'tier_a_guarded.json'
    def save(final=False, err=None):
        res = {'backend': jax.default_backend(), 'entry': 'guarded_pt_cf', 'n': len(rows), 'equal': sum(r['equal'] for r in rows), 'rows': rows, 'swap_fixture_max_abs': fixtures,
               'candidate': candidate_hashes(), 'oracle_max_diff': oracle_diff, 'keys_read': keys_read, 'jax': jax.__version__, 'elapsed_seconds': time.monotonic() - t0,
               'valid': bool(final and len(rows) == 116 and len({r['name'] for r in rows}) == 116), 'error': err}
        res['pass'] = bool(res['valid'] and res['equal'] == 116 and all(v <= 1e-12 for v in fixtures.values()) and len(fixtures) > 0)
        dest.write_text(json.dumps(res, indent=1), encoding='utf-8'); return res
    for setting, (arm, warm, n) in run_p47.SETTINGS.items():
        for kind, ident, theta, w, cues, keypath in items:
            name = f'{setting}_{kind}_{ident}'; c = cases[name]; path = keypath(arm); assert list(path) == c['key_path'] and warm == c['warm'] and n == c['n']
            out, secs = run_p47.run(guarded_pt_cf, theta, w, cues, path, warm, n)
            eq, detail = compare_case(load_ref(name), out)
            row = {'name': name, 'equal': eq, 'candidate_seconds': secs, 'reference_seconds': c['seconds'], 'candidate_hashes': __import__('tier_a').output_hashes(out), 'reference_hashes': c['hashes']}
            if detail:
                row['mismatch'] = detail
            fk = f'k{len(cues)}_w{w}_{"-".join(map(str, cues))}'
            if fk not in fixtures:
                p = {a: np.asarray(v) for a, v in theta.items()}; fixtures[fk] = swap_fixture(G.gadget_ladder(p, w, list(cues)), len(cues))
            rows.append(row); print(name, eq, round(secs, 2), flush=True); save()
    res = save(final=True); print('TIER_A', res['equal'], '/', res['n'], 'pass', res['pass'], 'swap_fixture_max', max(fixtures.values()), flush=True)
    return 0 if res['pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
