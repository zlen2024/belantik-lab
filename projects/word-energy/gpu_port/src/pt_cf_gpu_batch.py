"""A4: batched PT+CF device scan (many posteriors with the same structure in one vmapped scan).

Per posterior, everything before the scan is exactly the A3 code path (same key splits, same hinton_init, same NumPy tapes drawn in the
reference order from that posterior's OWN generators); only the compiled scan is vmapped over the posterior axis. Outputs per posterior are
finalised exactly as in ``pt_cf_gpu``. Identity with the reference is NOT assumed: Tier A/B compare bytes.
Chunks are padded to a fixed size by repeating the last item (padding results are discarded), so each structure compiles once.
"""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gpu_port.src import pt_cf_gpu as a3
from scripts import fast_pt as base
from scripts import run_p43 as p43
from scripts import run_r5b_pt as model
from scripts import run_r5_thrml as ref
from scripts import run_z1g as graph

_BATCH_CACHE = {}


def _prepare(lad, k, key, rng, warm, n, cf_rng, init_fn):
    """The A3 pre-scan logic for one posterior; returns the scan inputs and the metadata needed to finalise."""
    if warm < 0 or n <= 0:
        raise ValueError('warm must be nonnegative and n positive')
    if k not in (1, 2) or not lad:
        raise ValueError('only nonempty k=1 or k=2 ladders are supported')
    for rung in lad:
        for name in ('logical', 'gadget'):
            bias, _, weights = rung[name]
            if not np.isfinite(np.asarray(bias)).all() or not np.isfinite(np.asarray(weights)).all():
                raise ValueError('non-finite model parameter')
    jax, jnp, _ = ref._imports()
    from thrml.models import IsingEBM, hinton_init
    nr, chains = len(lad), model.C
    idx = graph.gadget_blocks(k, lad[0]['n_aux'])
    ng = len(lad[0]['gadget'][0])
    sets = p43.cf_sets(lad, k)
    edges = lad[0]['gadget'][1]
    if not all(r['gadget'][1] == edges for r in lad):
        raise ValueError('gadget edge structure differs across rungs')
    if not all(r['logical'][1] == lad[0]['logical'][1] for r in lad):
        raise ValueError('logical edge structure differs across rungs')
    nodes, gedges, blocks, gibbs = base._structure(k, edges, ng, idx)
    bg = jnp.stack([jnp.asarray(r['gadget'][0]) for r in lad])
    jg = jnp.stack([jnp.asarray(r['gadget'][2]) for r in lad])
    lb = jnp.stack([jnp.asarray(r['logical'][0]) for r in lad])
    lj = jnp.stack([jnp.asarray(r['logical'][2]) for r in lad])
    physical = []
    for s in range(nr):
        key, ki = jax.random.split(key)
        if init_fn is None:
            m = IsingEBM(nodes, gedges, bg[s], jg[s], jnp.array(1.0))
            physical.append(hinton_init(ki, m, blocks, (chains,)))
        else:
            physical.append(init_fn(s))
    state = tuple(jnp.stack([jnp.asarray(physical[s][b]) for s in range(nr)]) for b in range(len(idx)))
    key_tape = a3._key_tape_for(nr, chains, warm + n)(key)
    cfu, swu = [], []
    for t in range(warm + n):
        u = np.zeros((nr, k, chains), dtype=np.float64)
        if cf_rng is not None:
            for s in range(nr):
                for j in range(k):
                    u[s, j] = cf_rng.random(chains)
        cfu.append(u)
        u = np.zeros((nr - 1, chains), dtype=np.float64)
        for i in range(t % 2, nr - 1, 2):
            u[i] = rng.random(chains)
        swu.append(u)
    cf_tape = jnp.asarray(np.stack(cfu))
    swap_tape = jnp.asarray(np.stack(swu))
    scan = a3._scan_for(k, nr, chains, ng, idx, lad[0]['logical'][1], sets, gibbs, cf_rng is not None)
    return {'scan': scan, 'args': (state, bg, jg, lb, lj, key_tape, cf_tape, swap_tape), 'nr': nr, 'chains': chains, 'warm': warm, 'n': n, 'use_cf': cf_rng is not None}


def _finalize(meta, xs, ls, swaps, cfs):
    nr, chains, warm, n = meta['nr'], meta['chains'], meta['warm'], meta['n']
    x = np.asarray(xs[warm:]).T.astype(np.float64)
    L = np.asarray(ls[warm:]).transpose(1, 0, 2)
    sw = np.asarray(swaps).sum(axis=0).astype(np.float64)
    tried = np.array([sum(t % 2 == i % 2 for t in range(warm + n)) * chains for i in range(nr - 1)])
    cf = None if not meta['use_cf'] else float(np.mean([np.mean(list((row / chains).flat)) for row in np.asarray(cfs)]))
    return x, L, (sw / np.maximum(tried, 1)).tolist(), cf


def pt_cf_gpu_batch(items, k, warm, n, chunk=48):
    """items: list of dicts {lad, key, rng, cf_rng, init_fn(optional)}; all with the same k, warm, n. Returns one output tuple per item."""
    jax, jnp, _ = ref._imports()
    prepared = [_prepare(it['lad'], k, it['key'], it['rng'], warm, n, it.get('cf_rng'), it.get('init_fn')) for it in items]
    if not prepared:
        return []
    if len({id(p['scan']) for p in prepared}) != 1:
        raise ValueError('items do not share one compiled structure')
    outputs = []
    for start in range(0, len(prepared), chunk):
        part = prepared[start:start + chunk]
        real = len(part)
        padded = part + [part[-1]] * (chunk - real)
        ck = (id(part[0]['scan']), chunk)
        if ck not in _BATCH_CACHE:
            _BATCH_CACHE[ck] = jax.jit(jax.vmap(part[0]['scan']))
        batched = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *[p['args'] for p in padded])
        _, (xs, ls, swaps, cfs) = _BATCH_CACHE[ck](*batched)
        xs, ls, swaps, cfs = (np.asarray(v) for v in (xs, ls, swaps, cfs))
        for b in range(real):
            outputs.append(_finalize(part[b], xs[b], ls[b], swaps[b], cfs[b]))
    return outputs
