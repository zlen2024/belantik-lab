"""Pindaan 26 / R5d (spec frozen in commit 7bfe012): measurement repair + calibration for PT on trained P21 checkpoints.

Changes vs R5c: exact conditional starts (h = +1 for ensembles 0-15, -1 for 16-31; every leaf block drawn exactly from
P(u_j | h) by enumerating the 64 K6 states with that replica's fields), unique seeds from the stable grid index,
measurability class N*min(r, 1-r) >= 50 (N = 64,000 cold readouts), paired-ensemble t interval (Bonferroni) mapped to a
log-odds error interval with margin delta = log 2, minimum diagnostics, explicit gate order, calibration stages K1/K2.
"""
from pathlib import Path
import json, math, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5_thrml as R, run_r5b_pt as B
from word_energy.ising.exact_training import _imports
from word_energy.star_posterior import pair_products, states

C = 32; HALF = 16; N_READ = 2000; N_COLD = C*N_READ; MEAS_MIN = 50; DELTA = math.log(2); ALPHA = .05
RHAT_MAX = 1.05; MIN_EXC = 30; MIN_ENS = 4; ARMS = ('pt', 'basew', 'baset'); BASEW = (5002, 10000, 2); BASET = (25002, 50000, 2)
S6 = states(6); P6 = pair_products(6)


# ---------------------------------------------------------------- exact conditional starts (R5d.2)

def leaf_fields(model_b, model_J, k, h):
    """Per-cue leaf field (6,) given h, and intra-leaf couplings (15,), recovered from the mapped graph arrays."""
    out = []
    for j in range(k):
        base = 1 + 6*j; f = model_b[base:base + 6] + h*model_J[21*j:21*j + 6]; out.append((f, model_J[21*j + 6:21*j + 21]))
    return out


def draw_leaves(f, Jint, rng, n):
    lw = S6@f + P6@Jint; p = np.exp(lw - lw.max()); p /= p.sum(); return S6[rng.choice(64, size=n, p=p)]


def conditional_init(b, J, k, rng):
    """Block-state list (7 arrays, bool) with h fixed by ensemble half and leaves ~ P(u_j | h) exactly."""
    h = np.where(np.arange(C) < HALF, 1., -1.); n = 1 + 6*k; S = np.zeros((C, n)); S[:, 0] = h
    for hv in (1., -1.):
        rows = np.flatnonzero(h == hv)
        for j, (f, Jint) in enumerate(leaf_fields(b, J, k, hv)):
            S[np.ix_(rows, range(1 + 6*j, 7 + 6*j))] = draw_leaves(f, Jint, rng, len(rows))
    return [S[:, ix] > 0 for ix in R.coloring(k)]


# ---------------------------------------------------------------- samplers with conditional starts

def pt_run(models, key, rng, k, warm=B.WARM_SEG, n=B.N_SEG):
    jax, jnp, _ = _imports()
    from thrml import SamplingSchedule, sample_states
    from thrml.models import IsingSamplingProgram
    R_ = len(models); seg = SamplingSchedule(n_warmup=B.SWEEPS, n_samples=1, steps_per_sample=1); steps, st = [], []
    nlen = 1 + 6*k; idx = R.coloring(k); prof = {'thrml_compile_s': 0., 'thrml_s': 0., 'host_swap_s': 0.}
    for b, e, J, _ in models:
        model, nodes, blocks = R.thrml_model(b, e, J); prog = IsingSamplingProgram(model, blocks, [])
        steps.append(jax.jit(jax.vmap(lambda i, kk, prog=prog, blocks=blocks: [x[-1] for x in sample_states(kk, prog, seg, i, [], blocks)])))
        st.append([np.array(a) for a in conditional_init(b, J, k, rng)])
    labels = np.tile(np.arange(R_), (C, 1)); acc = np.zeros(R_ - 1); tried = np.zeros(R_ - 1); rt = B.RoundTrips(C, R_); cold = []
    for t in range(warm + n):
        for r in range(R_):
            key, kr = jax.random.split(key); t0 = time.perf_counter()
            st[r] = [np.array(a) for a in steps[r]([jnp.asarray(a) for a in st[r]], jax.random.split(kr, C))]
            prof['thrml_compile_s' if t == 0 else 'thrml_s'] += time.perf_counter() - t0
        t0 = time.perf_counter(); S = [B.to_spins(s_, idx, nlen) for s_ in st]
        for i in range(t % 2, R_ - 1, 2):
            (bi, ei, Ji, _), (bj, ej, Jj, _) = models[i], models[i + 1]
            pa = B.accept_prob(B.energy(S[i], bi, ei, Ji), B.energy(S[i + 1], bj, ej, Jj), B.energy(S[i + 1], bi, ei, Ji), B.energy(S[i], bj, ej, Jj))
            sw = rng.random(C) < pa; acc[i] += sw.sum(); tried[i] += C
            for blk in range(len(idx)):
                a, c = st[i][blk].copy(), st[i + 1][blk].copy(); st[i][blk][sw], st[i + 1][blk][sw] = c[sw], a[sw]
            Si, Sj = S[i].copy(), S[i + 1].copy(); S[i][sw], S[i + 1][sw] = Sj[sw], Si[sw]
            li, lj = labels[:, i].copy(), labels[:, i + 1].copy(); labels[sw, i], labels[sw, i + 1] = lj[sw], li[sw]
        rt.update(labels); prof['host_swap_s'] += time.perf_counter() - t0
        if t >= warm:
            cold.append(np.asarray(st[0][0])[:, 0].astype(np.float64))
    return np.stack(cold, 1), {'acceptance_per_edge': (acc/np.maximum(tried, 1)).tolist(), 'round_trips_per_chain': rt.count.tolist()}, prof


def base_run(b, e, J, k, key, rng, sched_tuple):
    jax, jnp, _ = _imports()
    from thrml import SamplingSchedule, sample_states
    from thrml.models import IsingSamplingProgram
    model, nodes, blocks = R.thrml_model(b, e, J); prog = IsingSamplingProgram(model, blocks, [])
    sched = SamplingSchedule(n_warmup=sched_tuple[0], n_samples=sched_tuple[1], steps_per_sample=sched_tuple[2])
    run = jax.jit(jax.vmap(lambda i, kk: sample_states(kk, prog, sched, i, [], [blocks[0]])))
    t0 = time.perf_counter(); out = run([jnp.asarray(a) for a in conditional_init(b, J, k, rng)], jax.random.split(key, C))[0]
    return np.asarray(out[..., 0]).astype(np.float64), {'thrml_total_s': time.perf_counter() - t0}


# ---------------------------------------------------------------- measurement (R5d.3-R5d.4)

def measurable(r):
    return N_COLD*min(r, 1 - r) >= MEAS_MIN


def minority_stats(x, r):
    """x (C, n) indicator of h=+1. Minority state fixed from exact r. Complete excursions = majority->minority...->majority."""
    m = (x == 1.) if r < .5 else (x == 0.); exc = 0
    for row in m:
        d = np.diff(row.astype(int)); starts = np.flatnonzero(d == 1); ends = np.flatnonzero(d == -1)
        exc += int(sum(1 for s in starts if np.any(ends > s)))
    return {'minority_readouts': int(m.sum()), 'ensembles_with_minority': int((m.sum(1) > 0).sum()), 'complete_excursions': exc}


def interval(chain_means, alpha_w):
    """Paired-ensemble t interval on the probability scale: Y_j = (mean_j + mean_{j+16})/2, 15 df, two-sided alpha_w."""
    from scipy.stats import t as tdist
    y = (np.asarray(chain_means[:HALF]) + np.asarray(chain_means[HALF:]))/2; mu = float(y.mean()); se = float(y.std(ddof=1)/math.sqrt(HALF))
    q = float(tdist.ppf(1 - alpha_w/2, HALF - 1)); return mu - q*se, mu + q*se, mu, se


def logit(p):
    return math.log(p/(1 - p))


def window_decision(chain_means, r, alpha_w, rhat, mstats):
    L, U, mu, se = interval(chain_means, alpha_w)
    lo = -math.inf if L <= 0 else (math.inf if L >= 1 else logit(L) - logit(r))          # endpoints outside (0,1) are infinite (spec R5d.4)
    hi = math.inf if U >= 1 else (-math.inf if U <= 0 else logit(U) - logit(r))
    diag_ok = rhat <= RHAT_MAX and mstats['complete_excursions'] >= MIN_EXC and mstats['ensembles_with_minority'] >= MIN_ENS
    if not (math.isfinite(lo) and math.isfinite(hi)) or not diag_ok or not math.isfinite(se):
        dec = 'inconclusive'
    elif -DELTA <= lo and hi <= DELTA:
        dec = 'pass_equivalent'
    elif lo > DELTA or hi < -DELTA:
        dec = 'fail_outside'
    else:
        dec = 'inconclusive'
    return {'L': L, 'U': U, 'mean_pairs': mu, 'se_pairs': se, 'logodds_lo': lo, 'logodds_hi': hi, 'diag_ok': bool(diag_ok), 'decision': dec}


# ---------------------------------------------------------------- K1: two-state reference (R5d.5)

K1_R = (.5, .1, .01, .002); K1_L = (1, 10, 50); K1_REPS = 1000; K1_WARM = 500


def two_state(r, L, reps, rng, warm=K1_WARM, n=N_READ, start_split=True):
    """Stationary-at-r two-state chain with mean minority run length L (minority = state 1). Returns (reps, C, n) of state 1 indicator."""
    qm = 1/L; qM = r*qm/(1 - r); s = np.zeros((reps, C), bool); s[:, :HALF] = True if start_split else False
    out = np.empty((reps, C, n), bool)
    for t in range(warm + n):
        u = rng.random((reps, C)); s = np.where(s, u >= qm, u < qM)
        if t >= warm:
            out[:, :, t - warm] = s
    return out


def k1(alpha_w, seed=261):
    rng = np.random.default_rng(np.random.SeedSequence([seed])); cells = []
    for r in K1_R:
        for L in K1_L:
            res = {'r': r, 'L': L}
            for tag, r_true in (('null', r), ('power_odds4', 1/(1 + math.exp(-(logit(r) + math.log(4)))) if r < .5 else None)):
                if r_true is None:
                    continue
                X = two_state(r_true, L, K1_REPS, rng).astype(float); dec = []; cover = []
                for x in X:
                    # state 1 is the minority; express as "h=+1" indicator with exact r of the claim
                    rh = B.R.chain_stats(x)['rhat'] if x.var() > 0 else float('inf')
                    d = window_decision(x.mean(1), r, alpha_w, rh, minority_stats(x, r)); dec.append(d['decision'])
                    if d['decision'] != 'inconclusive':
                        cover.append(d['L'] <= r_true <= d['U'])
                res[tag] = {'fail_outside': dec.count('fail_outside')/K1_REPS, 'pass_equivalent': dec.count('pass_equivalent')/K1_REPS,
                            'inconclusive': dec.count('inconclusive')/K1_REPS, 'coverage_decided': float(np.mean(cover)) if cover else None, 'n_decided': len(cover)}
            res['pass'] = res['null']['fail_outside'] <= .01 and (res['null']['coverage_decided'] is None or res['null']['coverage_decided'] >= .99)
            cells.append(res); print(json.dumps(res), flush=True)
    return {'cells': cells, 'pass': all(c['pass'] for c in cells), 'alpha_w': alpha_w}


# ---------------------------------------------------------------- jobs (K2 and E)

def run_job(arm, params, w, cues, grid_index, replicate=0, stage='E'):
    jax, _, _ = _imports(); t_all = time.perf_counter(); p = {k: np.asarray(v) for k, v in params.items()}; k = len(cues)
    tag = (26 if stage == 'E' else 2602)
    key = jax.random.fold_in(jax.random.fold_in(jax.random.key(tag), grid_index*3 + ARMS.index(arm)), replicate)
    rng = np.random.default_rng(np.random.SeedSequence([tag, grid_index, ARMS.index(arm), replicate]))
    t0 = time.perf_counter(); f, P, sc, logZ = R.classical(p); exact = R.exact_posterior(f, P, w, cues)
    if arm == 'pt':
        models = B.ladder(p, w, cues); prof = {'classical_normaliser_s': time.perf_counter() - t0}
        x, extra, pp = pt_run(models, key, rng, k); prof.update(pp)
    else:
        b, e, J = R.mapping(p, logZ, w, cues); prof = {'classical_normaliser_s': time.perf_counter() - t0}
        x, pp = base_run(b, e, J, k, key, rng, BASEW if arm == 'basew' else BASET); prof.update(pp); extra = {}
    st = B.stats_fc(x); prof['total_s'] = time.perf_counter() - t_all
    return {'stage': stage, 'grid_index': grid_index, 'replicate': replicate, 'arm': arm, 'w': w, 'cues': cues, 'k': k, 'exact': exact,
            **st, **extra, **minority_stats(x, exact), 'chain_means': x.mean(1).tolist(), 'chain_flips': np.abs(np.diff(x, axis=1)).sum(1).astype(int).tolist(),
            'profile': prof, 'seed_key': [tag, grid_index, ARMS.index(arm), replicate]}


def decide_window(row, alpha_w):
    return window_decision(row['chain_means'], row['exact'], alpha_w, row['rhat'], row)


# ---------------------------------------------------------------- verdict (R5d.6)

def verdict(mapping_ok, rows, n_grid, k1_pass, k2_pass, alpha_w):
    keys = [(r['grid_index'], r['arm']) for r in rows]; seeds = [tuple(r['seed_key']) for r in rows]
    finite_ok = all(all(math.isfinite(v) for v in r['chain_means']) and math.isfinite(r['exact']) for r in rows)
    if (not mapping_ok or len(keys) != len(set(keys)) or set(keys) != {(g, a) for g in range(n_grid) for a in ARMS}
            or len(seeds) != len(set(seeds)) or not finite_ok):
        return 'invalid_run', {}
    if not (k1_pass and k2_pass):
        return 'measurement_not_calibrated', {}
    pt = [r for r in rows if r['arm'] == 'pt' and measurable(r['exact'])]
    dec = [decide_window(r, alpha_w)['decision'] for r in pt]
    d = {'n_measurable': len(pt), 'counts': {c: dec.count(c) for c in ('pass_equivalent', 'fail_outside', 'inconclusive')}}
    if not pt:
        return 'pt_inconclusive_realistic', d
    if 'fail_outside' in dec:
        return 'pt_bias_detected', d
    if all(x == 'pass_equivalent' for x in dec):
        return 'pt_equivalent_realistic', d
    if dec.count('pass_equivalent') >= .8*len(dec):
        return 'pt_mostly_equivalent', d
    return 'pt_inconclusive_realistic', d


if __name__ == '__main__':
    if sys.argv[1] == 'k1':
        a = float(sys.argv[2]); out = k1(a); Path(ROOT/'.r5d_k1.json').write_text(json.dumps(out, indent=1)); print('K1 pass', out['pass'])
