"""Shared batch runner: builds per-posterior inputs exactly like run_p47.run, guards every ladder, groups by (k, warm, n) and runs A4."""
import contextlib
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@contextlib.contextmanager
def cached_classical():
    """Memoise ``run_r5_thrml.classical(p)`` by the exact bytes of p (a pure function of the parameters).

    ``classical`` rebuilds the jitted IB2 functions on every call, so ladders for many posteriors that share the same parameters repeat
    the same computation. The cached return values are the same objects the first call returned (read-only use in ``ladder``/``mapping``);
    equality with the uncached ladders is checked bit-for-bit by gpu_port/tests/test_ladder_cache.py. Not used by the reference pipeline.
    """
    from scripts import run_r5_thrml as R
    original, memo = R.classical, {}

    def cached(p, *args, **kwargs):
        if args or kwargs:
            return original(p, *args, **kwargs)
        key = tuple((k, hashlib.sha256(np.ascontiguousarray(np.asarray(v)).tobytes()).hexdigest(), np.asarray(v).shape, str(np.asarray(v).dtype)) for k, v in sorted(p.items()))
        if key not in memo:
            memo[key] = original(p)
        return memo[key]
    R.classical = cached
    try:
        yield memo
    finally:
        R.classical = original


def inputs_for(theta, w, cues, key_path):
    from scripts import run_r5_thrml as R, run_z1gpt as G
    jax, _, _ = R._imports()
    p = {a: np.asarray(v) for a, v in theta.items()}
    lad = G.gadget_ladder(p, w, list(cues))
    key = jax.random.key(key_path[0])
    for x in key_path[1:]:
        key = jax.random.fold_in(key, x)
    rng = np.random.default_rng(np.random.SeedSequence(list(key_path)))
    cfr = np.random.default_rng(np.random.SeedSequence(list(key_path) + [7]))
    return {'lad': lad, 'key': key, 'rng': rng, 'cf_rng': cfr}


def run_cases(cases, thetas, chunk=48, guard=True, should_stop=None):
    """cases: dicts with name, theta_key, w, cues, key_path, warm, n. Returns ({name: output}, {group: seconds}, host_prep_seconds, partial).
    ``should_stop`` (callable) is checked before each (k, warm, n) group; if it returns True the remaining groups are skipped and partial=True."""
    from gpu_port.src.pt_cf_gpu_batch import pt_cf_gpu_batch
    from gpu_port.src.swap_guard import assert_cf_flip_residual_invariant, assert_swap_residual_shared
    groups = {}
    for c in cases:
        groups.setdefault((len(c['cues']), c['warm'], c['n']), []).append(c)
    out, group_seconds, t_inputs, partial = {}, {}, 0., False
    for (k, warm, n), cs in groups.items():
        if should_stop is not None and should_stop():
            partial = True
            break
        t0 = time.monotonic()
        with cached_classical():
            items = [inputs_for(thetas[c['theta_key']], c['w'], c['cues'], tuple(c['key_path'])) for c in cs]
        if guard:
            for it in items:
                assert_swap_residual_shared(it['lad'], k)
                assert_cf_flip_residual_invariant(it['lad'], k)
        t_inputs += time.monotonic() - t0
        t1 = time.monotonic()
        res = pt_cf_gpu_batch(items, k, warm, n, chunk=chunk)
        group_seconds[f'k{k}_w{warm}_n{n}'] = time.monotonic() - t1
        for c, r in zip(cs, res):
            out[c['name']] = r
    return out, group_seconds, t_inputs, partial
