"""Pindaan 25 / R5c (spec frozen in commit a38029f): kappa-ladder PT in THRML on 60 rule-selected synthetic windows from
10 trained P21 checkpoints, vs exact, with equal-work (Base-W) and ~5x-work (Base-T) single-replica baselines, dispersed
starts (ensembles 0-15 h=+1, 16-31 h=-1 in every replica), raw per-chain summaries and a per-component time profile.
The PT step is the frozen R5b scheme (scripts/run_r5b_pt.py); this module only adds init override, profiling and the grid.
"""
from pathlib import Path
import json, math, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5_thrml as R, run_r5b_pt as B
from word_energy.ising.exact_training import _imports

GENS = (20261221, 20261222, 20261223, 20261224, 20261225); CONDS = ('pure', 'mixed'); CENTERS = (0, 10, 20); KS = (2, 4)
ARMS = ('pt', 'basew', 'baset'); BASEW = (5002, 10000, 2); BASET = (25002, 50000, 2); C = B.C


# ---------------------------------------------------------------- grid (R5c.1)

def pick_windows(eval_center, eval_cues):
    """First EVAL window with k=2 and first with k=4 for each frozen center, by index order."""
    out = []
    for c in CENTERS:
        idx = np.flatnonzero(eval_center == c); ks = (eval_cues[idx] >= 0).sum(1)
        for k in KS:
            i = int(idx[np.flatnonzero(ks == k)[0]]); out.append((c, k, i, [int(x) for x in eval_cues[i] if x >= 0]))
    return out


def build_grid(client=None):
    from mlflow.tracking import MlflowClient
    from word_energy.tracking import tracking_uri
    from scripts import run_ising_b_warm as W, run_ising_b_purity as P
    client = client or MlflowClient(tracking_uri()); exp = client.get_experiment_by_name(R.EXPERIMENT); grid, ckpts = [], {}
    for g in GENS:
        for cond in CONDS:
            data = P.generate17(g, cond); run, _, p = W.load(client, exp, 'loo_warm', g, cond, 17, P.data_hash(data))
            ckpts[f'{g}:{cond}'] = {'run_id': run.info.run_id, 'params': {k: np.asarray(v) for k, v in p.items()}}
            for c, k, i, cues in pick_windows(data['eval_center'], data['eval_cues']):
                grid.append({'gid': f'{g}:{cond}:c{c}:k{k}', 'ckpt': f'{g}:{cond}', 'g': g, 'cond': cond, 'center': c, 'k': k, 'eval_index': i, 'cues': cues})
    return grid, ckpts


# ---------------------------------------------------------------- runs with dispersed starts and profiling

def disperse(init_blocks):
    """Force h (block 0) to +1 for ensembles 0-15 and -1 for 16-31."""
    out = [np.array(a) for a in init_blocks]; out[0][:C//2, 0] = True; out[0][C//2:, 0] = False; return out


def pt_profiled(models, key, rng, warm=B.WARM_SEG, n=B.N_SEG):
    jax, jnp, _ = _imports()
    from thrml import SamplingSchedule, sample_states
    from thrml.models import IsingSamplingProgram, hinton_init
    prof = {'thrml_compile_s': 0., 'thrml_s': 0., 'host_swap_s': 0.}
    R_ = len(models); seg = SamplingSchedule(n_warmup=B.SWEEPS, n_samples=1, steps_per_sample=1); steps, states = [], []
    nlen = len(models[0][0]); idx = R.coloring((nlen - 1)//R.D)
    for b, e, J, _ in models:
        model, nodes, blocks = R.thrml_model(b, e, J); prog = IsingSamplingProgram(model, blocks, [])
        steps.append(jax.jit(jax.vmap(lambda i, k, prog=prog, blocks=blocks: [x[-1] for x in sample_states(k, prog, seg, i, [], blocks)])))
        key, ki = jax.random.split(key); states.append(disperse(hinton_init(ki, model, blocks, (C,))))
    labels = np.tile(np.arange(R_), (C, 1)); acc = np.zeros(R_ - 1); tried = np.zeros(R_ - 1); rt = B.RoundTrips(C, R_); cold = []
    for t in range(warm + n):
        for r in range(R_):
            key, kr = jax.random.split(key); t0 = time.perf_counter()
            states[r] = [np.array(a) for a in steps[r]([jnp.asarray(a) for a in states[r]], jax.random.split(kr, C))]
            prof['thrml_compile_s' if t == 0 else 'thrml_s'] += time.perf_counter() - t0
        t0 = time.perf_counter(); S = [B.to_spins(st, idx, nlen) for st in states]
        for i in range(t % 2, R_ - 1, 2):
            (bi, ei, Ji, _), (bj, ej, Jj, _) = models[i], models[i + 1]
            pa = B.accept_prob(B.energy(S[i], bi, ei, Ji), B.energy(S[i + 1], bj, ej, Jj), B.energy(S[i + 1], bi, ei, Ji), B.energy(S[i], bj, ej, Jj))
            sw = rng.random(C) < pa; acc[i] += sw.sum(); tried[i] += C
            for blk in range(len(idx)):
                a, c = states[i][blk].copy(), states[i + 1][blk].copy(); states[i][blk][sw], states[i + 1][blk][sw] = c[sw], a[sw]
            Si, Sj = S[i].copy(), S[i + 1].copy(); S[i][sw], S[i + 1][sw] = Sj[sw], Si[sw]
            li, lj = labels[:, i].copy(), labels[:, i + 1].copy(); labels[sw, i], labels[sw, i + 1] = lj[sw], li[sw]
        rt.update(labels); prof['host_swap_s'] += time.perf_counter() - t0
        if t >= warm:
            cold.append(np.asarray(states[0][0])[:, 0].astype(np.float64))
    x = np.stack(cold, 1)
    return x, {'acceptance_per_edge': (acc/np.maximum(tried, 1)).tolist(), 'round_trips_per_chain': rt.count.tolist()}, prof


def base_profiled(b, e, J, key, sched_tuple):
    jax, jnp, _ = _imports()
    from thrml import SamplingSchedule, sample_states
    from thrml.models import IsingSamplingProgram, hinton_init
    model, nodes, blocks = R.thrml_model(b, e, J); prog = IsingSamplingProgram(model, blocks, [])
    sched = SamplingSchedule(n_warmup=sched_tuple[0], n_samples=sched_tuple[1], steps_per_sample=sched_tuple[2]); ki, kr = jax.random.split(key)
    run = jax.jit(jax.vmap(lambda i, k: sample_states(k, prog, sched, i, [], [blocks[0]])))
    init = [jnp.asarray(a) for a in disperse(hinton_init(ki, model, blocks, (C,)))]
    t0 = time.perf_counter(); out = run(init, jax.random.split(kr, C))[0]; out = np.asarray(out[..., 0]).astype(np.float64)
    return out, {'thrml_total_s': time.perf_counter() - t0}


def sweeps(arm):
    return {'pt': len(B.LADDER)*B.SWEEPS*(B.WARM_SEG + B.N_SEG), 'basew': BASEW[0] + (BASEW[1] - 1)*BASEW[2] + 0, 'baset': BASET[0] + (BASET[1] - 1)*BASET[2]}[arm]


def run_job(arm, params, w, cues, gid):
    jax, _, _ = _imports(); t_all = time.perf_counter(); p = {k: np.asarray(v) for k, v in params.items()}
    seed = int.from_bytes(gid.encode(), 'little') % (2**31)
    key = jax.random.fold_in(jax.random.key(25), seed*3 + ARMS.index(arm)); rng = np.random.default_rng(np.random.SeedSequence([25, seed, ARMS.index(arm)]))
    t0 = time.perf_counter(); f, P, sc, logZ = R.classical(p); exact = R.exact_posterior(f, P, w, cues)
    if arm == 'pt':
        models = B.ladder(p, w, cues); prof = {'classical_normaliser_s': time.perf_counter() - t0}
        x, extra, pp = pt_profiled(models, key, rng); prof.update(pp)
    else:
        b, e, J = R.mapping(p, logZ, w, cues); prof = {'classical_normaliser_s': time.perf_counter() - t0}
        x, pp = base_profiled(b, e, J, key, BASEW if arm == 'basew' else BASET); prof.update(pp); extra = {}
    st = B.stats_fc(x); prof['total_s'] = time.perf_counter() - t_all
    res = {'gid': gid, 'arm': arm, 'w': w, 'cues': cues, 'k': len(cues), 'exact': exact, **st, **extra, 'profile': prof,
           'chain_means': x.mean(1).tolist(), 'chain_flips': np.abs(np.diff(x, axis=1)).sum(1).astype(int).tolist(),
           'sweeps_per_ensemble': sweeps(arm), 'sum_abs_kappa': float(np.abs(p['kappa'][w]).sum())}
    res['z'] = (st['mean'] - exact)/st['se'] if st['se'] > 0 else None
    res['ess_per_1000_sweeps'] = st['ess']/(res['sweeps_per_ensemble']*C/1000); res['ess_per_s'] = st['ess']/prof['total_s']
    return res


# ---------------------------------------------------------------- checks and decision (R5c.4)

def mapping_check(grid, ckpts):
    rows, ok = [], True
    for gw in grid:
        p = ckpts[gw['ckpt']]['params']; w, cues = gw['center'], gw['cues']; _, _, _, logZ = R.classical(p)
        b1, e1, J1 = R.mapping(p, logZ, w, cues); m = B.ladder(p, w, cues)
        same = bool(np.array_equal(m[0][0], b1) and m[0][1] == e1 and np.array_equal(m[0][2], J1)); worst = 0.
        if gw['k'] == 2:
            for s, (b, e, J, _) in zip(B.LADDER, m):
                f, P, _, _ = R.classical(B.scaled(p, s)); worst = max(worst, abs(R.brute_posterior(b, e, J) - R.exact_posterior(f, P, w, cues)))
        rows.append({'gid': gw['gid'], 's1_equals_r5': same, 'max_brute_minus_formula': worst}); ok &= same and worst <= 1e-10
    return ok, rows


def finite(v):
    if isinstance(v, (list, tuple)):
        return all(finite(x) for x in v)
    if isinstance(v, dict):
        return all(finite(x) for x in v.values())
    if isinstance(v, float):
        return math.isfinite(v)
    return True


def grid_ok(rows, gids):
    keys = [(r['gid'], r['arm']) for r in rows]
    return len(keys) == len(set(keys)) and set(keys) == {(g, a) for g in gids for a in ARMS}


def decide_rule(mapping_ok, rows, gids):
    if not mapping_ok:
        return 'pt_mapping_error'
    pt = [r for r in rows if r['arm'] == 'pt']
    finite_ok = all(finite({k: v for k, v in r.items() if k not in ('rhat',)}) and (math.isfinite(r['rhat']) or r['arm'] != 'pt') for r in rows)
    if not grid_ok(rows, gids) or not finite_ok or len(pt) != len(gids):
        return 'invalid_run'
    if any(r['degenerate'] or r['rhat'] > B.RHAT_MAX or r['ess'] < B.ESS_MIN for r in pt):
        return 'pt_not_converged_realistic'
    zs = [r['z'] for r in pt if r['z'] is not None and r['se'] > 0]
    if len(zs) != len(gids):
        return 'invalid_run'
    return 'pt_transfers_realistic' if all(abs(z) <= B.Z_MAX for z in zs) else 'pt_mismatch_realistic'
