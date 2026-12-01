"""Experimental PT+CF device scan with NumPy-compatible random tapes.

This is a candidate, not the official sampler. The NumPy RNG streams and JAX
key splits match ``scripts.fast_pt.pt_cf_cached``. Acceptance arithmetic is
performed on the device: equality with the reference must be established by
tests on each backend, not assumed from the shared random tapes.
"""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import fast_pt as base
from scripts import run_p43 as p43
from scripts import run_r5b_pt as model
from scripts import run_r5_thrml as ref
from scripts import run_z1g as graph

_SCAN_CACHE = {}


_KEY_TAPE_CACHE = {}


def _key_tape_for(nr, chains, steps):
    """Compiled function key -> (steps, nr, chains) key tape, equal to the reference loop
    ``key, kr = split(key); keys = split(kr, chains)`` repeated nr times per step (threefry is deterministic)."""
    jax, jnp, _ = ref._imports()
    ck = (nr, chains, steps)
    if ck not in _KEY_TAPE_CACHE:
        def body(key, _):
            per_rung = []
            for _r in range(nr):
                key, kr = jax.random.split(key)
                per_rung.append(jax.random.split(kr, chains))
            return key, jnp.stack(per_rung)

        def tape(key):
            _, out = jax.lax.scan(body, key, None, length=steps)
            return out
        _KEY_TAPE_CACHE[ck] = jax.jit(tape)
    return _KEY_TAPE_CACHE[ck]


def _scan_for(k, nr, chains, ng, idx, logical_edges, sets, gibbs, use_cf):
    """Return reusable compiled scan; model parameters remain dynamic inputs.

    JAX specializes by input shape, dtype and device, including tape length.
    """
    jax, jnp, _ = ref._imports()
    nl = 1 + 6 * k
    le = np.asarray(logical_edges, dtype=np.int32)
    sk = (k, nr, chains, ng, tuple(tuple(x) for x in idx),
          tuple(tuple(x) for x in logical_edges),
          tuple((tuple(a), tuple(b)) for a, b in sets), bool(use_cf), model.SWEEPS,
          id(gibbs))
    if sk in _SCAN_CACHE:
        return _SCAN_CACHE[sk]
    edges0, edges1 = jnp.asarray(le[:, 0]), jnp.asarray(le[:, 1])
    block_pos = p43.block_pos(idx)
    flip_positions = [[block_pos[g] for g in leaves + aux] for leaves, aux in sets]

    def run(state, bg, jg, lb, lj, key_tape, cf_tape, swap_tape):
        def logical(st):
            all_spin = jnp.zeros((nr, chains, ng), dtype=jnp.float64)
            for b, indices in enumerate(idx):
                all_spin = all_spin.at[:, :, jnp.asarray(indices)].set(2.0 * st[b] - 1.0)
            return all_spin[:, :, :nl]

        def logw(L, biases, couplings):
            return L @ biases + (L[:, edges0] * L[:, edges1]) @ couplings

        def body(st, inp):
            t, key_t, cf_t, swap_t = inp
            rung_states = [gibbs(bg[s], jg[s], [v[s] for v in st], key_t[s]) for s in range(nr)]
            st = tuple(jnp.stack([rung_states[s][b] for s in range(nr)]) for b in range(len(idx)))
            cf_counts = jnp.zeros((nr, k), dtype=jnp.int32)
            if use_cf:
                for s in range(nr):
                    for j, (leaves, _) in enumerate(sets):
                        L = logical(st)[s]
                        L2 = L.at[:, jnp.asarray(leaves)].multiply(-1.0)
                        delta = logw(L2, lb[s], lj[s]) - logw(L, lb[s], lj[s])
                        yes = cf_t[s, j] < jnp.exp(jnp.minimum(0.0, delta))
                        cf_counts = cf_counts.at[s, j].set(jnp.sum(yes, dtype=jnp.int32))
                        blocks_out = list(st)
                        for b, col in flip_positions[j]:
                            blocks_out[b] = blocks_out[b].at[s, :, col].set(jnp.logical_xor(blocks_out[b][s, :, col], yes))
                        st = tuple(blocks_out)
            L = logical(st)
            swap_counts = jnp.zeros((nr - 1,), dtype=jnp.int32)
            for i in range(nr - 1):
                a, b = L[i], L[i + 1]
                delta = -logw(a, lb[i], lj[i]) - logw(b, lb[i+1], lj[i+1]) + logw(b, lb[i], lj[i]) + logw(a, lb[i+1], lj[i+1])
                yes = (t % 2 == i % 2) & (swap_t[i] < jnp.exp(jnp.minimum(0.0, delta)))
                swap_counts = swap_counts.at[i].set(jnp.sum(yes, dtype=jnp.int32))
                blocks_out = list(st)
                for bidx in range(len(st)):
                    left, right = st[bidx][i], st[bidx][i+1]
                    blocks_out[bidx] = blocks_out[bidx].at[i].set(jnp.where(yes[:, None], right, left)).at[i+1].set(jnp.where(yes[:, None], left, right))
                st = tuple(blocks_out)
                li, ljj = L[i], L[i+1]
                L = L.at[i].set(jnp.where(yes[:, None], ljj, li)).at[i+1].set(jnp.where(yes[:, None], li, ljj))
            return st, (st[0][0, :, 0], L[0].astype(jnp.int8), swap_counts, cf_counts)

        times = jnp.arange(key_tape.shape[0])
        return jax.lax.scan(body, state, (times, key_tape, cf_tape, swap_tape))

    compiled = jax.jit(run)
    _SCAN_CACHE[sk] = compiled
    return compiled


def pt_cf_gpu(lad, k, key, rng, warm, n, cf_rng=None, init_fn=None):
    """Same interface as pt_cf_cached; output parity is not assumed.

    Random variates are generated on the host, in the precise order used by
    the reference. All Gibbs, CF, and replica-swap state transitions run in
    one device scan. For rejected/unsupported cases this function raises.
    """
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
    nl = 1 + 6 * k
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
    le = np.asarray(lad[0]['logical'][1], dtype=np.int32)
    physical = []
    for s in range(nr):
        key, ki = jax.random.split(key)
        if init_fn is None:
            m = IsingEBM(nodes, gedges, bg[s], jg[s], jnp.array(1.0))
            physical.append(hinton_init(ki, m, blocks, (chains,)))
        else:
            physical.append(init_fn(s))
    state = tuple(jnp.stack([jnp.asarray(physical[s][b]) for s in range(nr)]) for b in range(len(idx)))

    # Keep the exact reference sequence, including the order of RNG draws.
    key_tape = _key_tape_for(nr, chains, warm + n)(key)           # A3: same split chain as the reference, generated on the device in one scan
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
    scan = _scan_for(k, nr, chains, ng, idx, lad[0]['logical'][1], sets, gibbs, cf_rng is not None)
    _, (xs, ls, swaps, cfs) = scan(state, bg, jg, lb, lj, key_tape, cf_tape, swap_tape)
    x = np.asarray(xs[warm:]).T.astype(np.float64)
    L = np.asarray(ls[warm:]).transpose(1, 0, 2)
    sw = np.asarray(swaps).sum(axis=0).astype(np.float64)
    tried = np.array([sum(t % 2 == i % 2 for t in range(warm + n)) * chains for i in range(nr - 1)])
    cf = None if cf_rng is None else float(np.mean([np.mean(list((row / chains).flat)) for row in np.asarray(cfs)]))
    return x, L, (sw / np.maximum(tried, 1)).tolist(), cf
