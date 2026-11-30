"""P41 critic diagnostic (exploratory, post hoc; never re-decides the frozen P41 verdict). Local CPU only (no Modal / cloud / hardware).
  .venv/Scripts/python scripts/p41_critic_runs.py TARGET ARM K0 K1      -> appends to .p41_critic_runs.jsonl
Same kernel as run_p41.pt_state (gadget PT, kappa ladder, C=32, warm 200, N_SEG 1000, same swap rule), plus bookkeeping only:
replica identity is carried through every swap, and after each segment the basin label (cluster overlap with A* < 0) of every
cue cluster is recorded for every rung. A change of a replica's label between consecutive segments is a crossing made by the
Gibbs kernel (swaps move whole states, they never change a replica's label). NEW keys: key(4141) folded with (target, k);
swap rng SeedSequence([4141, target, k]); E init SeedSequence([4141, target, k, 1]). Theta from .p40_critic_theta.npz (pw4_* only).
"""
from pathlib import Path
import json, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5_thrml as R, run_r5b_pt as B, run_z1g as Z, run_z1gpt as G, run_p41 as P41
from scripts.p41_critic_model import TARGETS, theta

WARM, N_SEG = P41.WARM, P41.N_SEG; BASE = 4141   # argv[5] = 41 reproduces the committed P41 keys exactly (replay)


def pt_track(lad, k, key, rng, warm, n, init_fn, Astars):
    jax, jnp, _ = R._imports()
    from thrml import Block, SpinNode, SamplingSchedule, sample_states
    from thrml.models import IsingEBM, IsingSamplingProgram, hinton_init
    Rn = len(lad); Cn = B.C; nl = 1 + 6*k; idx = Z.gadget_blocks(k, lad[0]['n_aux']); ng = len(lad[0]['gadget'][0])
    seg = SamplingSchedule(n_warmup=B.SWEEPS, n_samples=1, steps_per_sample=1); steps, init = [], []
    for s in range(Rn):
        bg, eg, Jg = lad[s]['gadget']; nodes = [SpinNode() for _ in range(ng)]
        model = IsingEBM(nodes, [(nodes[u], nodes[v]) for u, v in eg], jnp.asarray(bg), jnp.asarray(Jg), jnp.array(1.0))
        blocks = [Block([nodes[i] for i in blk]) for blk in idx]; prog = IsingSamplingProgram(model, blocks, [])
        steps.append(jax.jit(jax.vmap(lambda i, kk, prog=prog, blocks=blocks: [x[-1] for x in sample_states(kk, prog, seg, i, [], blocks)])))
        key, ki = jax.random.split(key)
        init.append([np.array(a) for a in hinton_init(ki, model, blocks, (Cn,))] if init_fn is None else init_fn(s))
    phys = [[a.copy() for a in init[s]] for s in range(Rn)]; rid = np.tile(np.arange(Rn), (Cn, 1)); cold = []
    def labels(S):  # (Rn, Cn, npos) bool, by slot
        return np.stack([np.stack([(S[s][:, 1 + 6*q:7 + 6*q]@A) < 0 for q, A in enumerate(Astars)], -1) for s in range(Rn)])
    S0 = [B.to_spins(phys[s], idx, ng)[:, :nl] for s in range(Rn)]; lab0 = labels(S0)
    rep_lab = [np.take_along_axis(lab0.transpose(1, 0, 2), np.argsort(rid, 1)[:, :, None], 1)]  # (Cn, Rn_replica, npos)
    slot_hist, lab_hist = [], []
    for t in range(warm + n):
        for s in range(Rn):
            key, kr = jax.random.split(key); st = steps[s]([jnp.asarray(a) for a in phys[s]], jax.random.split(kr, Cn)); phys[s] = [np.array(a) for a in st]
        S = [B.to_spins(phys[s], idx, ng)[:, :nl] for s in range(Rn)]
        lab_g = labels(S)                                         # labels right after the Gibbs step (before swaps), by slot
        rep_lab.append(np.take_along_axis(lab_g.transpose(1, 0, 2), np.argsort(rid, 1)[:, :, None], 1))
        slot_hist.append(rid.copy())                              # slot -> replica, at the time of the Gibbs step
        for i in range(t % 2, Rn - 1, 2):
            Li, Lj = lad[i]['logical'], lad[i + 1]['logical']
            pa = B.accept_prob(B.energy(S[i], *Li), B.energy(S[i + 1], *Lj), B.energy(S[i + 1], *Li), B.energy(S[i], *Lj))
            sw = rng.random(Cn) < pa
            for b in range(len(idx)):
                a_, c_ = phys[i][b].copy(), phys[i + 1][b].copy(); phys[i][b][sw], phys[i + 1][b][sw] = c_[sw], a_[sw]
            Si, Sj = S[i].copy(), S[i + 1].copy(); S[i][sw], S[i + 1][sw] = Sj[sw], Si[sw]
            ri, rj = rid[sw, i].copy(), rid[sw, i + 1].copy(); rid[sw, i], rid[sw, i + 1] = rj, ri
        lab_s = labels(S)
        if t >= warm:
            cold.append(phys[0][0][:, 0].astype(np.float64)); lab_hist.append(lab_s[0])   # cold slot labels after swaps (Cn, npos)
    return np.stack(cold, 1), np.stack(lab_hist, 1), np.stack(rep_lab, 0), np.stack(slot_hist, 0)


def run(target, arm, k):
    jax, _, _ = R._imports(); t0 = time.monotonic(); t, w, S = TARGETS[target]; p = theta(t); lad = G.gadget_ladder(p, w, S); kk = len(S)
    Astars = [np.array(P41.basin_star(lad, kk, q)[0], float) for q in range(kk)]
    key = jax.random.fold_in(jax.random.fold_in(jax.random.key(BASE), target), k); rng = np.random.default_rng(np.random.SeedSequence([BASE, target, k]))
    fn = None if arm == 'D' else P41.stationary_init(lad, kk, np.random.default_rng(np.random.SeedSequence([BASE, target, k, 1])))
    x, lab, rep, slots = pt_track(lad, kk, key, rng, WARM, N_SEG, fn, Astars)
    f, PP, _, _ = R.classical(p); ex = R.exact_posterior(f, PP, w, S); st = B.stats_fc(x); z = G.score_z(st, ex)
    # crossings per replica (Gibbs-made label changes), with the rung (slot) where they happened
    ch = rep[1:] != rep[:-1]                                     # (T, Cn, Rn_rep, npos)
    Rn = len(lad); slot_of = np.argsort(slots, 2)                # (T, Cn, Rn_rep) replica -> slot at Gibbs time
    cross_by_rung = np.zeros((Rn, kk), int)
    for q in range(kk):
        tt, cc, rr = np.nonzero(ch[..., q]); np.add.at(cross_by_rung[:, q], slot_of[tt, cc, rr], 1)
    out = {'target': target, 'arm': arm, 'k': k, 'oracle': ex, **st, 'z': z, 'chain_means': x.mean(1).round(5).tolist(),
           'fracB_cold': lab.mean((0, 1)).tolist(), 'fracB_cold_per_chain': lab.mean(1).round(4).T.tolist(),
           'chains_ever_B_cold': lab.any(1).sum(0).tolist(),
           'init_B_replicas_by_rung': rep[0].sum(0).T.tolist(),            # per cluster, per replica index (== rung at t=0)
           'replicas_B_at_end': rep[-1].sum((0, 1)).tolist(),
           'crossings_total': ch.sum((0, 1, 2)).tolist(), 'crossings_by_rung': cross_by_rung.T.tolist(),
           'replicas_ever_crossing': ch.any(0).sum((0, 1)).tolist(),
           'crossings_after_warm': ch[WARM:].sum((0, 1, 2)).tolist(),
           'fracB_cold_by_block': [lab[:, i*100:(i + 1)*100].mean((0, 1)).round(4).tolist() for i in range(N_SEG//100)],
           'fracB_all_replicas_t0_t10_t50_t200': [rep[i].mean((0, 1)).round(4).tolist() for i in (0, 10, 50, 200)],
           'seconds': time.monotonic() - t0}
    return out


if __name__ == '__main__':
    tg, arm, k0, k1 = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    if len(sys.argv) > 5:
        BASE = int(sys.argv[5])
    for k in range(k0, k1):
        r = run(tg, arm, k); r['base'] = BASE
        with open(ROOT/'.p41_critic_runs.jsonl', 'a') as fh:
            fh.write(json.dumps(r) + '\n')
        print(json.dumps({a: (round(v, 4) if isinstance(v, float) else v) for a, v in r.items() if a in ('target', 'arm', 'k', 'mean', 'z', 'fracB_cold', 'chains_ever_B_cold', 'crossings_total', 'crossings_by_rung', 'seconds')}), flush=True)
