"""Pindaan 21 scheduled pi mask optimiser (moved verbatim from scripts/run_ising_b_warm.py so Modal containers run the same code).

optimise_masked (P18) with the pi gradient multiplied by 0 for updates < frozen_until, then by 1; one Adam state, no reset.
"""
import time

import numpy as np

from word_energy.ising.exact_training import _imports
from word_energy.sense_gate_training import CLIP, LR, batches
from word_energy.shared_topics_training import UPDATES, TIME_LIMIT_S, MEM_LIMIT, peak_rss

WARM = 3000


def pi_frozen_until(arm):
    return {'loo': 0, 'loo_pi0': UPDATES, 'loo_warm': WARM}[arm]


def masks(p):
    _, jnp, _ = _imports(); on = {k: jnp.ones_like(v) for k, v in p.items()}; off = dict(on); off['pi'] = jnp.zeros_like(p['pi']); return on, off


def optimise_sched(f, p, center, cues, seed, started, frozen_until, updates=UPDATES, time_limit=TIME_LIMIT_S):
    """optimise_masked with the pi mask switched off->on at update `frozen_until` (mask is a step argument; one Adam state)."""
    jax, jnp, optax = _imports(); order = batches(len(center), seed, updates)
    opt = optax.chain(optax.clip_by_global_norm(CLIP), optax.adam(LR)); st = opt.init(p); on, off = masks(p)

    @jax.jit
    def step(p, st, c, u, mask):
        value, gr = jax.value_and_grad(f['loss'])(p, c, u); gr = jax.tree_util.tree_map(lambda g, m: g*m, gr, mask)
        upd, st = opt.update(gr, st, p)
        return optax.apply_updates(p, upd), st, value, optax.global_norm(gr)
    hist = []
    for u in range(updates):
        p, st, value, norm = step(p, st, jnp.asarray(center[order[u]]), jnp.asarray(cues[order[u]]), off if u < frozen_until else on)
        row = (float(value), float(norm))
        if not np.isfinite(row).all():
            raise FloatingPointError('non-finite training value')
        hist.append(row)
        if (u + 1) % 500 == 0 and (peak_rss() > MEM_LIMIT or time.monotonic() - started > time_limit):
            raise RuntimeError('compute budget exceeded')
    return p, hist


def clip_rates(hist):
    n = np.array([h[1] for h in hist]); return {'clip_frac_1_3000': float(np.mean(n[:WARM] > CLIP)), 'clip_frac_3001_6000': float(np.mean(n[WARM:] > CLIP))}
