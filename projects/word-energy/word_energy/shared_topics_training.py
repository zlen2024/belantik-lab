"""Pindaan 16 training core (no MLflow, no Windows calls) so the same code runs locally and in a Modal container.

`optimise_portable` is the frozen Pindaan 10 loop of `scripts/run_ising_b.optimise` (Adam .01, clip 5, batch 128,
`batches(n, seed, UPDATES)`), with a portable peak-RSS budget check instead of the Windows-only working-set call.
Equality with `optimise` is a fixture test.
"""
from __future__ import annotations

import os
import platform
import sys
import time

import numpy as np

from word_energy.ising.exact_training import _imports
from word_energy.sense_gate_training import BATCH, CLIP, LR, batches
from word_energy import ising_selector_b as IBm, sense_mixture_b as Bm

UPDATES = 6000                       # same value as scripts.run_sense_b.UPDATES (checked in the fixture test)
B2_K, B2_D = 2, 21
TIME_LIMIT_S = 900; MEM_LIMIT = 2*1024**3


def peak_rss():
    if os.name == 'nt':
        from scripts.run_ising_corrected_joint import peak_working_set
        return peak_working_set()
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == 'darwin' else r*1024)


def optimise_portable(f, p, center, cues, seed, started, updates=UPDATES, time_limit=TIME_LIMIT_S):
    jax, jnp, optax = _imports(); order = batches(len(center), seed, updates)
    opt = optax.chain(optax.clip_by_global_norm(CLIP), optax.adam(LR)); st = opt.init(p)

    @jax.jit
    def step(p, st, c, u):
        value, gr = jax.value_and_grad(f['loss'])(p, c, u); upd, st = opt.update(gr, st, p)
        return optax.apply_updates(p, upd), st, value, optax.global_norm(gr)
    hist = []
    for u in range(updates):
        p, st, value, norm = step(p, st, jnp.asarray(center[order[u]]), jnp.asarray(cues[order[u]]))
        row = (float(value), float(norm))
        if not np.isfinite(row).all():
            raise FloatingPointError('non-finite training value')
        hist.append(row)
        if (u + 1) % 500 == 0 and (peak_rss() > MEM_LIMIT or time.monotonic() - started > time_limit):
            raise RuntimeError('compute budget exceeded')
    return p, hist


def model(arm, seed, n_c, n_q):
    if arm == 'IB2':
        return IBm.make_functions(), IBm.init_params(seed, n_c, n_q, 'IB2')
    if arm == 'B2':
        return Bm.make_functions(), Bm.init_params(seed, n_c, n_q, B2_K, B2_D)
    raise ValueError(arm)


def train_core(arm, seed, center, cues, n_c, n_q, updates=UPDATES):
    """Train one frozen-recipe model on TRAIN windows; returns numpy params, history, cost and environment."""
    jax, _, optax = _imports()
    if jax.default_backend() != 'cpu':
        raise ValueError('CPU required (float64 frozen reference)')
    started = time.monotonic(); f, p = model(arm, seed, n_c, n_q)
    p, hist = optimise_portable(f, p, np.asarray(center), np.asarray(cues), seed, started, updates)
    return {'params': {k: np.asarray(v) for k, v in p.items()}, 'history': hist, 'seconds': time.monotonic() - started,
            'peak_rss_bytes': peak_rss(), 'env': {'jax': jax.__version__, 'optax': optax.__version__, 'numpy': np.__version__,
                                                  'python': platform.python_version(), 'platform': platform.platform(),
                                                  'cpu_count': os.cpu_count()}}
