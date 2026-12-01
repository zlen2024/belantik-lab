"""Reproduce all P47 comparisons on CPU; only pw4_* inputs via project loaders.

Never reads P48 state; writes only the named output under gpu_port/results.
Execute explicitly: python gpu_port/src/tier_a.py
"""
from pathlib import Path
import hashlib
import json
import os
import struct
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

from scripts import fast_pt, run_p41, run_p46, run_p47
from pt_cf_gpu import pt_cf_gpu


def identical(a, b):
    """Compare each output without numpy's cross-dtype or signed-zero equality."""
    for x, y in zip(a[:2], b[:2]):
        x, y = np.asarray(x), np.asarray(y)
        if (not np.isfinite(x).all() or not np.isfinite(y).all() or
                x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes()):
            return False
    if len(a[2]) != len(b[2]):
        return False
    if any(not np.isfinite(x) or not np.isfinite(y) or
           struct.pack('!d', float(x)) != struct.pack('!d', float(y)) for x, y in zip(a[2], b[2])):
        return False
    if a[3] is None or b[3] is None:
        return a[3] is None and b[3] is None
    return (np.isfinite(a[3]) and np.isfinite(b[3]) and
            struct.pack('!d', float(a[3])) == struct.pack('!d', float(b[3])))


def mismatch_detail(a, b):
    """Locate a differing output; this is diagnostic and never determines pass."""
    for label, x, y in zip(('cold_h', 'logical_spins'), a[:2], b[:2]):
        x, y = np.asarray(x), np.asarray(y)
        if x.shape != y.shape or x.dtype != y.dtype:
            return {'output': label, 'old_shape': list(x.shape), 'new_shape': list(y.shape),
                    'old_dtype': str(x.dtype), 'new_dtype': str(y.dtype)}
        if x.tobytes() != y.tobytes():
            byte = int(np.flatnonzero(np.frombuffer(x.tobytes(), dtype=np.uint8) !=
                                      np.frombuffer(y.tobytes(), dtype=np.uint8))[0])
            return {'output': label, 'first_byte': byte,
                    'element_index': [int(i) for i in np.unravel_index(byte // x.dtype.itemsize, x.shape)]}
    return {'output': 'acceptance_rates_or_nonfinite'}


from fingerprint import output_hashes  # noqa: E402  (moved to a backend-neutral module; identical code)


def main():
    import jax
    if jax.default_backend() != 'cpu':
        raise RuntimeError('Tier A requires CPU backend')
    th40, diff40, rows_t, info40 = run_p41.reconstruct()
    th44, diff44, rows44, info44 = run_p46.reconstruct_p44()
    differences = np.asarray([diff40[5], diff40[6], diff44], dtype=float)
    if not np.isfinite(differences).all() or differences.max() > 1e-12:
        raise RuntimeError('checkpoint oracle reconstruction failed')
    for info in (info40, info44):
        if sorted(info['keys_read']) != ['pw4_center', 'pw4_cues']:
            raise RuntimeError('unexpected data keys')
    targets = run_p41.targets(rows_t)
    selected = run_p46.select_s(rows44)
    items = [('H', target, th40[t], w, cues,
              lambda arm, target=target: (46, arm, target, 0))
             for target, t, w, cues, _, _ in targets]
    items += [('S', j, th44[(row['seed'], row['t'])], row['w'], row['cues'],
               lambda arm, j=j: (46, arm, 1000 + j))
              for j, row in enumerate(selected)]
    if len(items) != 58:
        raise RuntimeError('expected 4 H and 54 S cases')
    rows = []
    start = time.monotonic()
    dest = ROOT / 'gpu_port' / 'results' / 'tier_a.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    candidate_hash = hashlib.sha256(Path(pt_cf_gpu.__code__.co_filename).read_bytes()).hexdigest()
    def save_progress(error=None):
        # A crash or interrupted run must never be mistaken for a completed gate.
        result = {'backend': jax.default_backend(), 'n': len(rows), 'valid': False,
                  'equal': sum(r['equal'] for r in rows), 'rows': rows,
                  'oracle_max_diff': float(differences.max()), 'keys_read': info40['keys_read'],
                  'elapsed_seconds': time.monotonic() - start,
                  'candidate_sha256': candidate_hash, 'pass': False, 'error': error}
        dest.write_text(json.dumps(result, indent=2), encoding='utf-8')
    save_progress()
    for setting, (arm, warm, n) in run_p47.SETTINGS.items():
        for kind, ident, theta, w, cues, keypath in items:
            path = keypath(arm)
            old, old_seconds = run_p47.run(fast_pt.pt_cf_cached, theta, w, cues, path, warm, n)
            new, new_seconds = run_p47.run(pt_cf_gpu, theta, w, cues, path, warm, n)
            row = {'setting': setting, 'set': kind, 'id': ident, 'k': len(cues),
                   'equal': identical(old, new), 'old_seconds': old_seconds,
                   'new_seconds': new_seconds, 'reference_hashes': output_hashes(old),
                   'candidate_hashes': output_hashes(new)}
            if not row['equal']:
                row['mismatch'] = mismatch_detail(old, new)
            rows.append(row)
            save_progress()
            print(json.dumps(row), flush=True)
    expected = {(setting, kind, ident) for setting in run_p47.SETTINGS
                for kind, count in (('H', 4), ('S', 54)) for ident in range(count)}
    keys = {(r['setting'], r['set'], r['id']) for r in rows}
    valid = len(rows) == 116 and len(keys) == 116 and keys == expected
    result = {'backend': jax.default_backend(), 'n': len(rows), 'valid': valid,
              'equal': sum(r['equal'] for r in rows), 'rows': rows,
              'oracle_max_diff': max(diff40[5], diff40[6], diff44),
              'keys_read': info40['keys_read'],
              'elapsed_seconds': time.monotonic() - start,
              'candidate_sha256': candidate_hash}
    result['pass'] = bool(valid and result['equal'] == 116)
    dest.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('Tier A:', result['equal'], '/ 116; pass:', result['pass'], flush=True)
    return 0 if result['pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
