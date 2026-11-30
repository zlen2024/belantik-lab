"""Shared pieces for Pindaan 36 (G2) and 37 (G3), spec frozen in commit 421eac9.

Posterior index for minibatch window i: 3*i + j, with j = 0 -> S (both cues), j = 1 -> S without cue 1, j = 2 -> S without cue 2.
All posteriors are r(h = +1) (z = 0 in the IB2 functions). No mlflow import at module level (this module also runs on Modal).
"""
from pathlib import Path
import hashlib, math, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5_thrml as R, run_r5b_pt as B, run_z1g as Z, run_z1gpt as G

B_MB, N_SEG, WARM, M_IID = 16, 4000, 500, 1000
# Modal base rates (TERRA_TRAINING_APPROACH_REVIEW.md §5): 1 physical core + 2 GiB per job; upper bound 3x
RATE = 0.0000131 + 2*0.00000222; RATE_UPPER = 3*RATE; COST_GUARD = 4.0
_FUNCS = None


def subsets(cues):
    c = list(cues); return [c, c[1:], c[:1]]          # S, S\1, S\2


def minibatch():
    """16 train windows with exactly 2 cues; reads only train_* keys of generate17(20261221, 'mixed')."""
    from scripts import run_ising_b_purity as P
    g, cond = R.P21[1], R.P21[2]; d = P.generate17(g, cond)
    cues = d['train_cues']; ncue = (cues >= 0).sum(1); pool = np.flatnonzero(ncue == 2)
    assert (d['train_k'][pool] == 2).all(), 'train_k disagrees with the cue count'
    rng = np.random.default_rng(np.random.SeedSequence([37, 1])); pick = np.sort(rng.choice(pool.size, B_MB, replace=False))
    idx = pool[pick]
    return [(int(d['train_center'][i]), [int(c) for c in cues[i] if c >= 0]) for i in idx], idx.tolist(), int(pool.size)


def theta0():
    """P21 checkpoint (R5 'real'), loaded with the existing hash checks; data_hash covers the generator output for identity only."""
    from mlflow.tracking import MlflowClient
    from word_energy.tracking import tracking_uri
    from scripts import run_ising_b_warm as W, run_ising_b_purity as P
    client = MlflowClient(tracking_uri()); exp = client.get_experiment_by_name(R.EXPERIMENT)
    arm, g, cond, seed = R.P21; run, res, p = W.load(client, exp, arm, g, cond, seed, P.data_hash(P.generate17(g, cond)))
    return {k: np.asarray(v, dtype=np.float64) for k, v in p.items()}, run.info.run_id, res['checkpoint_sha256']


def pt_post(params, w, cues, key_path, rng_path, n=N_SEG, warm=WARM):
    """Gadget pt_state PT for r(h=+1 | w, cues); keys: key(key_path[0]) folded with key_path[1:]; rng SeedSequence(rng_path)."""
    jax, _, _ = R._imports(); t0 = time.monotonic(); p = {k: np.asarray(v) for k, v in params.items()}; cues = list(cues)
    key = jax.random.key(key_path[0])
    for x in key_path[1:]:
        key = jax.random.fold_in(key, x)
    rng = np.random.default_rng(np.random.SeedSequence(list(rng_path)))
    x, extra = G.pt_gadget(G.gadget_ladder(p, w, cues), len(cues), key, rng, 'state', warm, n)
    f, P, _, _ = R.classical(p); ex = R.exact_posterior(f, P, w, cues); st = B.stats_fc(x); z = G.score_z(st, ex)
    Cn, N = x.shape; tau = Cn*N/st['ess'] if st['ess'] > 0 else float('inf')
    packed = np.packbits(x.astype(bool), axis=1).tobytes()
    return {'w': int(w), 'cues': cues, 'oracle': ex, **st, 'z': z, 'converged': G.converged(st, z), 'tau': tau,
            'trace_sha256': hashlib.sha256(packed).hexdigest(), 'mean_round_trips': float(np.mean(extra['round_trips_per_chain'])),
            'acceptance_per_edge': extra['acceptance_per_edge'], 'seconds': time.monotonic() - t0}


def host_quantities(params, w, cues):
    """Deterministic host-side quantities for one window (G2.1 (2)); all float64 numpy arrays."""
    from scripts import run_g1 as G1
    global _FUNCS
    if _FUNCS is None:
        _FUNCS = G1.funcs()
    p = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}; f, P, sc, logZ = R.classical(p); out = {'logZ_w': logZ[w]}
    for j, S in enumerate(subsets(cues)):
        b, e, J = R.mapping(p, logZ, w, S); bg, eg, Jg, _ = Z.gadget(b, e, J, len(S))
        out[f'b{j}'], out[f'J{j}'], out[f'bg{j}'], out[f'Jg{j}'] = b, J, bg, Jg
        out[f'ph{j}'] = np.array([Z.p_h(b, e, J, len(S))]); out[f'oracle{j}'] = np.array([R.exact_posterior(f, P, w, S)])
    jax, jnp, F, loss, fvec = _FUNCS; PJ = G1.as_jax(jnp, p)
    out['loss'] = np.array([float(loss(PJ, w, tuple(cues)))]); out['grad'] = G1.tree_flat(jax.grad(lambda q: loss(q, w, tuple(cues)))(PJ))
    return out


def max_rel_diff(a, b):
    worst = 0.
    for k in a:
        x, y = np.asarray(a[k], np.float64), np.asarray(b[k], np.float64)
        if x.shape != y.shape:
            return float('inf')
        worst = max(worst, float((np.abs(x - y)/np.maximum(1., np.abs(x))).max()) if x.size else 0.)
    return worst


def source_hashes(root):
    root = Path(root); files = sorted([*root.glob('word_energy/**/*.py'), *[root/'scripts'/f for f in SHIPPED]])
    return {str(f.relative_to(root)).replace('\\', '/'): hashlib.sha256(f.read_bytes()).hexdigest() for f in files if '__pycache__' not in f.parts}


SHIPPED = ('run_r5_thrml.py', 'run_r5b_pt.py', 'run_z1g.py', 'run_z1gpt.py', 'run_g1.py', 'g23_common.py')
PINS = {'jax': '0.12.0.1', 'jaxlib': '0.12.0.1', 'numpy': '2.5.4', 'optax': '0.2.9', 'thrml': '0.1.4', 'equinox': '0.13.8', 'jaxtyping': '0.3.11', 'scipy': '1.18.1'}


def env_report(root):
    import importlib.metadata as md, platform
    return {'versions': {k: md.version(k) for k in PINS}, 'python': platform.python_version(), 'platform': platform.platform(), 'sources': source_hashes(root)}


def cost(seconds, upper=True):
    return seconds*(RATE_UPPER if upper else RATE)
