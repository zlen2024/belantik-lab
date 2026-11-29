"""Pindaan 29 / R5g (spec frozen in commit f4e3363): between-run replication audit of the R5d per-window interval.
9 rule-selected windows (from exact r and sum|kappa| only) x 10 independent PT runs (R5d procedure, new seeds, chain_means kept).
"""
from pathlib import Path
import json, math, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5d as D, run_r5e as E, run_r5f as F, run_r5_thrml as R, run_r5b_pt as B
from word_energy.ising.exact_training import _imports

RUNS = 10; ALPHA_W = .05/42; EXPECTED = [2, 22, 4, 38, 10, 28, 0, 1, 12]


def select(features):
    """features: list of (grid_index, exact r, sum|kappa|). Rule of §R5g.1 over measurable windows."""
    pool = [f for f in features if D.measurable(f[1])]; np_ = lambda f: D.N_COLD*min(f[1], 1 - f[1])
    near = [f[0] for f in sorted(pool, key=lambda f: (np_(f), f[0]))[:3]]
    hard = [f[0] for f in sorted(pool, key=lambda f: (-f[2], f[0])) if f[0] not in near][:3]
    med = float(np.median([f[2] for f in pool]))
    easy = [f[0] for f in sorted(pool, key=lambda f: f[0]) if f[2] < med and f[0] not in near + hard][:3]
    return {'near': near, 'hard': hard, 'easy': easy}


def run_job(params, w, cues, grid_index, run):
    jax, _, _ = _imports(); t0 = time.perf_counter(); p = {k: np.asarray(v) for k, v in params.items()}
    key = jax.random.fold_in(jax.random.key(29), grid_index*100 + run); rng = np.random.default_rng(np.random.SeedSequence([29, grid_index, run]))
    f, P, sc, logZ = R.classical(p); exact = R.exact_posterior(f, P, w, cues)
    x, extra, prof = D.pt_run(B.ladder(p, w, cues), key, rng, len(cues))
    st = B.stats_fc(x); ms = D.minority_stats(x, exact); cm = x.mean(1).tolist()
    dec = D.window_decision(cm, exact, ALPHA_W, st['rhat'], ms)
    return {'grid_index': grid_index, 'run': run, 'seed_key': [29, grid_index, run], 'exact': exact, 'r_hat': float(x.mean()), 'chain_means': cm,
            **st, **ms, **extra, 'interval': [dec['L'], dec['U']], 'decision': dec['decision'], 'covered': bool(dec['L'] <= exact <= dec['U']),
            'profile': prof | {'total_s': time.perf_counter() - t0}}


def clopper_pearson(k, n, alpha=.05):
    from scipy.stats import beta
    lo = 0. if k == 0 else float(beta.ppf(alpha/2, k, n - k + 1)); hi = 1. if k == n else float(beta.ppf(1 - alpha/2, k + 1, n - k)); return lo, hi


def verdict(rows, windows, mapping_ok=True):
    keys = [(r['grid_index'], r['run']) for r in rows]; seeds = [tuple(r['seed_key']) for r in rows]
    need = lambda r: [r['exact'], r['r_hat'], *r['chain_means'], *r['interval']]
    finite = all(all(isinstance(v, float) and not math.isnan(v) for v in need(r)) for r in rows)
    if not mapping_ok or len(keys) != len(set(keys)) or set(keys) != {(g, m) for g in windows for m in range(RUNS)} or len(seeds) != len(set(seeds)) or not finite:
        return 'invalid_run', {}
    per = {g: sum(r['covered'] for r in rows if r['grid_index'] == g) for g in windows}; k = sum(per.values()); n = len(rows); cov = k/n
    d = {'covered': k, 'n': n, 'coverage': cov, 'clopper_pearson': clopper_pearson(k, n), 'per_window': per}
    if cov < .90 or any(v <= 5 for v in per.values()):
        return 'r5d_intervals_anticonservative', d
    if cov >= .95 and all(v >= 8 for v in per.values()):
        return 'r5d_intervals_reliable_on_subset', d
    return 'r5d_intervals_partially_reliable', d
