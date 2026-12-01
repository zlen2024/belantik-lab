"""Pindaan 47 / P47 (spec frozen in commit 58673a6): PT+CF with compile reuse.
pt_cf_cached(lad, k, key, rng, warm, n, cf_rng=None, init_fn=None) has the same interface and RNG/key sequence as run_p43.pt_cf.
The SpinNodes, Blocks and the jitted vmapped Gibbs segment are built once per gadget structure (k, edge list, blocks); the biases and
weights of each rung are passed as traced inputs instead of being baked into a fresh closure, so XLA compiles once per structure.
"""
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5_thrml as R, run_r5b_pt as B, run_z1g as Z, run_p43 as P43

_CACHE = {}


def _structure(k, eg, ng, idx):
    """(nodes, edges, blocks, step) for one gadget structure; step(bg, Jg, init_list, keys) -> list of final block states (vmapped over chains)."""
    sk = (k, ng, tuple(map(tuple, eg)), tuple(tuple(b) for b in idx))
    if sk in _CACHE:
        return _CACHE[sk]
    jax, jnp, _ = R._imports()
    from thrml import Block, SpinNode, SamplingSchedule, sample_states
    from thrml.models import IsingEBM, IsingSamplingProgram
    nodes = [SpinNode() for _ in range(ng)]; edges = [(nodes[u], nodes[v]) for u, v in eg]; blocks = [Block([nodes[i] for i in blk]) for blk in idx]
    seg = SamplingSchedule(n_warmup=B.SWEEPS, n_samples=1, steps_per_sample=1)

    def one(bg, Jg, init, kk):
        prog = IsingSamplingProgram(IsingEBM(nodes, edges, bg, Jg, jnp.array(1.0)), blocks, [])
        return [x[-1] for x in sample_states(kk, prog, seg, init, [], blocks)]
    step = jax.jit(jax.vmap(one, in_axes=(None, None, 0, 0)))
    _CACHE[sk] = (nodes, edges, blocks, step)
    return _CACHE[sk]


def cache_keys():
    return list(_CACHE)


def pt_cf_cached(lad, k, key, rng, warm, n, cf_rng=None, init_fn=None):
    """Same as run_p43.pt_cf (same key splits, same host-side swap and CF steps) with per-structure compile reuse."""
    jax, jnp, _ = R._imports()
    from thrml.models import IsingEBM, hinton_init
    Rn = len(lad); Cn = B.C; nl = 1 + 6*k; idx = Z.gadget_blocks(k, lad[0]['n_aux']); ng = len(lad[0]['gadget'][0]); pos = P43.block_pos(idx); sets = P43.cf_sets(lad, k)
    eg = lad[0]['gadget'][1]; assert all(l['gadget'][1] == eg for l in lad), 'gadget edge structure differs across rungs'
    nodes, edges, blocks, step = _structure(k, eg, ng, idx)
    params, init = [], []
    for s in range(Rn):
        bg, _, Jg = lad[s]['gadget']; params.append((jnp.asarray(bg), jnp.asarray(Jg)))
        key, ki = jax.random.split(key)
        if init_fn is None:
            model = IsingEBM(nodes, edges, params[s][0], params[s][1], jnp.array(1.0))
            init.append([np.array(a) for a in hinton_init(ki, model, blocks, (Cn,))])
        else:
            init.append(init_fn(s))
    phys = [[a.copy() for a in init[s]] for s in range(Rn)]; acc = np.zeros(Rn - 1); tried = np.zeros(Rn - 1); cold, cold_l = [], []; cf_acc = []
    for t in range(warm + n):
        for s in range(Rn):
            key, kr = jax.random.split(key); st = step(params[s][0], params[s][1], [jnp.asarray(a) for a in phys[s]], jax.random.split(kr, Cn)); phys[s] = [np.array(a) for a in st]
        if cf_rng is not None:
            phys, a = P43.cf_step(lad, phys, k, idx, ng, cf_rng, sets, pos); cf_acc.append(np.mean(list(a.values())))
        S = [B.to_spins(phys[s], idx, ng)[:, :nl] for s in range(Rn)]
        for i in range(t % 2, Rn - 1, 2):
            Li, Lj = lad[i]['logical'], lad[i + 1]['logical']
            pa = B.accept_prob(B.energy(S[i], *Li), B.energy(S[i + 1], *Lj), B.energy(S[i + 1], *Li), B.energy(S[i], *Lj))
            sw = rng.random(Cn) < pa; acc[i] += sw.sum(); tried[i] += Cn
            for b in range(len(idx)):
                a_, c_ = phys[i][b].copy(), phys[i + 1][b].copy(); phys[i][b][sw], phys[i + 1][b][sw] = c_[sw], a_[sw]
            Si, Sj = S[i].copy(), S[i + 1].copy(); S[i][sw], S[i + 1][sw] = Sj[sw], Si[sw]
        if t >= warm:
            cold.append(phys[0][0][:, 0].astype(np.float64)); cold_l.append(S[0].astype(np.int8))
    return np.stack(cold, 1), np.stack(cold_l, 1), (acc/np.maximum(tried, 1)).tolist(), float(np.mean(cf_acc)) if cf_acc else None
