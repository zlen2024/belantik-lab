"""Pindaan 48 / P48 (spec frozen in commit cef9e27): hybrid IB2 T = 100 with PT+CF M3 (warm 50, N_SEG 100) via fast_pt.pt_cf_cached.
Host-side pieces. Reuses run_p40 (minibatches, restored Adam, IID replicates, directions, audits_ok). Modal driver: scripts/modal_p48.py.
"""
from pathlib import Path
import hashlib, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_p38 as Q, run_p40 as P40

SPEC = 'cef9e27'; SEEDS = Q.SEEDS; T = 100; B = P40.B; K_IID = P40.K_IID; WARM, N_SEG = 50, 100; WIN_PER_JOB = 4
Z_POST, Z_DIR, FID = 4.96, 4.54, P40.FID; CHECKS = (25, 50, 75, 100)
COST_CAP = 9.50
minibatch, directions, iid_post, restored_state, batch_rows, dist, audits_ok = (P40.minibatch, P40.directions, P40.iid_post, P40.restored_state,
                                                                                P40.batch_rows, P40.dist, P40.audits_ok)


def pt_post_fast(params, w, cues, key_path, n=N_SEG, warm=WARM):
    """r(h=+1 | w, cues) with fast_pt.pt_cf_cached; key(key_path[0]) folded with key_path[1:]; rng SeedSequence(key_path); CF rng key_path + [7]."""
    from scripts import run_r5_thrml as R, run_r5b_pt as Bm, run_z1gpt as G, fast_pt as F
    jax, _, _ = R._imports(); t0 = time.monotonic(); p = {k: np.asarray(v) for k, v in params.items()}; cues = list(cues)
    key = jax.random.key(key_path[0])
    for x in key_path[1:]:
        key = jax.random.fold_in(key, x)
    rng = np.random.default_rng(np.random.SeedSequence(list(key_path))); cfr = np.random.default_rng(np.random.SeedSequence(list(key_path) + [7]))
    x, _, swap_acc, cf_acc = F.pt_cf_cached(G.gadget_ladder(p, w, cues), len(cues), key, rng, warm, n, cfr)
    f, PP, _, _ = R.classical(p); ex = R.exact_posterior(f, PP, w, cues); st = Bm.stats_fc(x); z = G.score_z(st, ex)
    Cn, N = x.shape; tau = Cn*N/st['ess'] if st['ess'] > 0 else float('inf')
    return {'w': int(w), 'cues': cues, 'oracle': ex, **st, 'z': z, 'converged': G.converged(st, z), 'tau': tau,
            'trace_sha256': hashlib.sha256(np.packbits(x.astype(bool), axis=1).tobytes()).hexdigest(), 'swap_acc': swap_acc, 'cf_acc': cf_acc,
            'seconds': time.monotonic() - t0}


def trajectory(host, opt, P0, st0, d, ntr, seed, post):
    """T = 100 steps; returns {t: params after t updates} for t in CHECKS."""
    P, st, out = P0, st0, {}
    for t in range(T):
        _, ws, us = batch_rows(d, ntr, seed, t); r = host.r_exact(P, ws, us); g = host.grad(P, ws, us, post(r, t), Q.coef(B))
        u, st = opt.update(g, st, P); P = host.optax.apply_updates(P, u)
        if t + 1 in CHECKS:
            out[t + 1] = P
    return out


def fidelity_ok(d_hyb, d_iid):
    """d_hyb[c][seed] <= 3 x median(d_iid[c][seed]) for every checkpoint c and seed."""
    per = {c: {s: bool(c in d_hyb and s in d_hyb[c] and np.isfinite(d_hyb[c][s]) and d_hyb[c][s] <= FID*float(np.median(d_iid[c][s]))) for s in SEEDS} for c in CHECKS}
    return all(v for c in per.values() for v in c.values()), per


def expected_keys():
    return [(s, t, pi) for s in SEEDS for t in range(T) for pi in range(3*B)]


def rows_ok(rows):
    keys = [(r['seed'], r['t'], r['post']) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != set(expected_keys()):
        return False
    return all(all(np.isfinite(r[k]) for k in ('z', 'mean', 'se', 'rhat', 'ess')) and r['se'] > 0 for r in rows)


def decide(fixtures_ok, integrity, cost_ok, rows, audits, fid_pass):
    if not (fixtures_ok and integrity and cost_ok and audits_ok(audits, T)):
        return 'p48_invalid'
    if any(not r['converged'] for r in rows):
        return 'p48_mixing_fail'
    if any(not np.isfinite(r['z']) or abs(r['z']) > Z_POST for r in rows) or any(not np.isfinite(z) or abs(z) > Z_DIR for a in audits for z in a['z_d']):
        return 'p48_bias'
    if not fid_pass:
        return 'p48_fidelity_fail'
    if any(a['g_norm'] >= Q.NORM_FLOOR and not (a['cos'] >= Q.COS_MIN) for a in audits):
        return 'p48_noisy'
    return 'p48_pass'
