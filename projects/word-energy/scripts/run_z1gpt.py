"""Pindaan 33 / Z1G-PT (spec frozen in commit 24e7a7d): parallel tempering on the Z1 auxiliary-gadget graph.

Arms:
  pt_state - replica states swapped between temperature slots (as R5b), 2-colour Gibbs per replica.
  pt_label - physical replicas keep their states; the temperature labels (coupling sets) are swapped (readout + reprogramming only).
  pt_orig  - R5b PT on the original 7-block graph (baseline).
Gibbs keys are tied to the temperature index and swap uniforms are shared, so pt_state and pt_label are bitwise identical.
Swap decisions use the logical energy (rung-dependent part); auxiliary terms cancel (Lean theory/Z1GptSwap.lean, fixture 2).
"""
from pathlib import Path
import sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5_thrml as R, run_r5b_pt as B, run_z1g as Z

ARMS = ('pt_state', 'pt_label', 'pt_orig'); TOL = 1e-12


def gadget_ladder(p, w, cues):
    """Per rung: (logical b, e, J) and gadget (bg, eg, Jg)."""
    k = len(cues); out = []
    for b, e, J, _ in B.ladder(p, w, cues):
        bg, eg, Jg, aux = Z.gadget(b, e, J, k); out.append({'logical': (b, e, J), 'gadget': (bg, eg, Jg), 'n_aux': len(aux)})
    return out


def aux_invariance(lad, k):
    """Fixture 1: auxiliary couplings (and all non-h edges/biases) identical across rungs."""
    n = 1 + 6*k; ref = lad[0]['gadget']; worst = 0.
    for r in lad[1:]:
        bg, eg, Jg = r['gadget']
        if eg != ref[1]:
            return float('inf')
        aux_e = [i for i, (u, v) in enumerate(eg) if u >= n or v >= n]
        worst = max(worst, float(np.abs(Jg[aux_e] - ref[2][aux_e]).max()), float(np.abs(bg[1:] - ref[0][1:]).max()))
    return worst


def swap_logical_vs_full(lad, k, n_pairs=1000, seed=0):
    """Fixture 2: max |dE_full - dE_logical| over random state pairs and adjacent rung pairs."""
    rng = np.random.default_rng(seed); n = 1 + 6*k; ng = len(lad[0]['gadget'][0]); worst = 0.
    for i in range(len(lad) - 1):
        X = rng.choice([-1., 1.], size=(n_pairs, ng)); Y = rng.choice([-1., 1.], size=(n_pairs, ng))
        def d(key, sl):
            Ei, Ej = lad[i][key], lad[i + 1][key]
            return (B.energy(X[:, sl], *Ei) + B.energy(Y[:, sl], *Ej) - B.energy(Y[:, sl], *Ei) - B.energy(X[:, sl], *Ej))
        worst = max(worst, float(np.abs(d('gadget', slice(None)) - d('logical', slice(0, n))).max()))
    return worst


def pt_gadget(lad, k, key, rng, mode, warm=B.WARM_SEG, n=B.N_SEG):
    """PT on gadget graphs. mode 'state' or 'label'. Returns cold h readout (C, n) and diagnostics."""
    jax, jnp, _ = R._imports()
    from thrml import Block, SpinNode, SamplingSchedule, sample_states
    from thrml.models import IsingEBM, IsingSamplingProgram, hinton_init
    Rn = len(lad); C = B.C; nl = 1 + 6*k; idx = Z.gadget_blocks(k, lad[0]['n_aux']); ng = len(lad[0]['gadget'][0])
    seg = SamplingSchedule(n_warmup=B.SWEEPS, n_samples=1, steps_per_sample=1); steps, init = [], []
    for s in range(Rn):
        bg, eg, Jg = lad[s]['gadget']; nodes = [SpinNode() for _ in range(ng)]
        model = IsingEBM(nodes, [(nodes[u], nodes[v]) for u, v in eg], jnp.asarray(bg), jnp.asarray(Jg), jnp.array(1.0))
        blocks = [Block([nodes[i] for i in blk]) for blk in idx]; prog = IsingSamplingProgram(model, blocks, [])
        steps.append(jax.jit(jax.vmap(lambda i, kk, prog=prog, blocks=blocks: [x[-1] for x in sample_states(kk, prog, seg, i, [], blocks)])))
        key, ki = jax.random.split(key); init.append([np.array(a) for a in hinton_init(ki, model, blocks, (C,))])
    rows = np.arange(C)
    # state mode: slot s holds temperature s. label mode: phys[c, r] = state of physical replica r; temp_of[c, r].
    phys = [[a.copy() for a in init[s]] for s in range(Rn)]; temp_of = np.tile(np.arange(Rn), (C, 1))
    labels = np.tile(np.arange(Rn), (C, 1)); acc = np.zeros(Rn - 1); tried = np.zeros(Rn - 1); rt = B.RoundTrips(C, Rn); cold = []; reprogram = 0
    def holder(s):                                       # physical replica holding temperature s, per chain
        return np.argmax(temp_of == s, axis=1) if mode == 'label' else np.full(C, s)
    def gather(s):
        h = holder(s); return [np.stack([phys[h[c]][b][c] for c in range(C)]) for b in range(len(idx))]
    def scatter(s, st):
        h = holder(s)
        for b in range(len(idx)):
            for c in range(C):
                phys[h[c]][b][c] = st[b][c]
    for t in range(warm + n):
        for s in range(Rn):
            key, kr = jax.random.split(key); st = steps[s]([jnp.asarray(a) for a in gather(s)], jax.random.split(kr, C))
            scatter(s, [np.array(a) for a in st])
        S = [B.to_spins(gather(s), idx, ng)[:, :nl] for s in range(Rn)]
        for i in range(t % 2, Rn - 1, 2):
            Li, Lj = lad[i]['logical'], lad[i + 1]['logical']
            pa = B.accept_prob(B.energy(S[i], *Li), B.energy(S[i + 1], *Lj), B.energy(S[i + 1], *Li), B.energy(S[i], *Lj))
            sw = rng.random(C) < pa; acc[i] += sw.sum(); tried[i] += C
            if mode == 'state':
                for b in range(len(idx)):
                    a_, c_ = phys[i][b].copy(), phys[i + 1][b].copy(); phys[i][b][sw], phys[i + 1][b][sw] = c_[sw], a_[sw]
            else:
                hi, hj = holder(i), holder(i + 1); temp_of[rows[sw], hi[sw]] = i + 1; temp_of[rows[sw], hj[sw]] = i; reprogram += 2*int(sw.sum())
                assert (np.sort(temp_of, axis=1) == np.arange(Rn)).all(), 'temp_of is not a permutation (P34 Z1W.1 (3))'
            Si, Sj = S[i].copy(), S[i + 1].copy(); S[i][sw], S[i + 1][sw] = Sj[sw], Si[sw]
            li, lj = labels[:, i].copy(), labels[:, i + 1].copy(); labels[sw, i], labels[sw, i + 1] = lj[sw], li[sw]
        rt.update(labels)
        if t >= warm:
            cold.append(gather(0)[0][:, 0].astype(np.float64))
    x = np.stack(cold, 1)
    return x, {'acceptance_per_edge': (acc/np.maximum(tried, 1)).tolist(), 'round_trips_per_chain': rt.count.tolist(),
               'coupling_reprogrammings': reprogram if mode == 'label' else None}


def run_job(params, w, cues, wi, arm, warm=B.WARM_SEG, n=B.N_SEG):
    jax, _, _ = R._imports(); t0 = time.monotonic(); p = {k_: np.asarray(v) for k_, v in params.items()}; cues = list(cues)
    key = jax.random.fold_in(jax.random.key(33), wi); rng = np.random.default_rng(np.random.SeedSequence([33, wi]))
    if arm == 'pt_orig':
        key = jax.random.fold_in(key, 1); rng = np.random.default_rng(np.random.SeedSequence([33, wi, 1]))
        x, extra = B.pt_run(B.ladder(p, w, cues), key, rng, warm, n)
    else:
        x, extra = pt_gadget(gadget_ladder(p, w, cues), len(cues), key, rng, arm.split('_')[1], warm, n)
    f, P, _, _ = R.classical(p); ex = R.exact_posterior(f, P, w, cues); st = B.stats_fc(x)
    z = score_z(st, ex); conv = converged(st, z)
    return {'wi': wi, 'arm': arm, 'oracle': ex, **st, 'z': z, 'converged': conv, **extra, 'chain_means': x.mean(1).tolist(), 'seconds': time.monotonic() - t0}


def score_z(st, ex):
    """P34 Z1W.1 (1): z = NaN unless SE is finite and positive (was 0 when SE = 0)."""
    return (st['mean'] - ex)/st['se'] if np.isfinite(st['se']) and st['se'] > 0 else float('nan')


def converged(st, z):
    return bool((not st['degenerate']) and np.isfinite(z) and np.isfinite(st['rhat']) and np.isfinite(st['ess']) and st['rhat'] <= B.RHAT_MAX and st['ess'] >= B.ESS_MIN)


def rows_valid(rows, keys, expected):
    """P34 Z1W.1 (2): rows unique and complete over `keys`, all statistics finite."""
    ids = [tuple(r[k] for k in keys) for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        return False
    return all(np.isfinite(r[k]) for r in rows for k in ('z', 'mean', 'se', 'rhat', 'ess'))


def decide_rule(fixtures_ok, rows, expected=None):
    if expected is None:
        expected = [(wi, a) for wi in range(6) for a in ARMS]
    if not fixtures_ok or not rows_valid(rows, ('wi', 'arm'), expected):
        return 'gadget_pt_not_valid'
    gad = [r for r in rows if r['arm'] in ('pt_state', 'pt_label')]
    if any(r['converged'] and abs(r['z']) > 4 for r in gad):
        return 'gadget_pt_mismatch'
    if gad and len(gad) == 12 and all(r['converged'] for r in gad):
        return 'gadget_pt_mixes'
    return 'gadget_pt_partial'
