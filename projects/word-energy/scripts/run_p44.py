"""Pindaan 44 / P44 (spec frozen in commit ae1bab3): P40 hybrid IB2 trajectory fidelity rerun with gadget PT+CF (run_p43.pt_cf), T = 8.
Host-side pieces. Reuses run_p40 (minibatches SeedSequence([40, seed, t]), restored Adam, IID replicates, directions) unchanged; only the
sampler, the gadget keys (key(44)), T and the Bonferroni thresholds change. Modal driver: scripts/modal_p44.py.
"""
from pathlib import Path
import hashlib, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_p38 as Q, run_p40 as P40

SPEC = 'ae1bab3'; SEEDS = Q.SEEDS; T = 8; B = P40.B; K_IID = P40.K_IID
Z_POST, Z_DIR, FID = 4.45, 3.98, P40.FID
COST_CAP = 4.75
HARD = [(17, 5, 150), (17, 6, 444)]        # (seed, t, center word) of the P40 hard windows; descriptive only
minibatch, directions, iid_post, restored_state, batch_rows, dist, fidelity_ok = (P40.minibatch, P40.directions, P40.iid_post, P40.restored_state,
                                                                                  P40.batch_rows, P40.dist, P40.fidelity_ok)


def pt_post_cf(params, w, cues, key_path, rng_path, n, warm, cf=True):
    """g23_common.pt_post with the sampler replaced by run_p43.pt_cf; CF rng SeedSequence(rng_path + [7]) (cf=False -> plain PT state mode)."""
    from scripts import run_r5_thrml as R, run_r5b_pt as Bm, run_z1gpt as G, run_p43 as P43
    jax, _, _ = R._imports(); t0 = time.monotonic(); p = {k: np.asarray(v) for k, v in params.items()}; cues = list(cues)
    key = jax.random.key(key_path[0])
    for x in key_path[1:]:
        key = jax.random.fold_in(key, x)
    rng = np.random.default_rng(np.random.SeedSequence(list(rng_path)))
    cfr = np.random.default_rng(np.random.SeedSequence(list(rng_path) + [7])) if cf else None
    x, _, swap_acc, cf_acc = P43.pt_cf(G.gadget_ladder(p, w, cues), len(cues), key, rng, warm, n, cfr)
    f, PP, _, _ = R.classical(p); ex = R.exact_posterior(f, PP, w, cues); st = Bm.stats_fc(x); z = G.score_z(st, ex)
    Cn, N = x.shape; tau = Cn*N/st['ess'] if st['ess'] > 0 else float('inf')
    return {'w': int(w), 'cues': cues, 'oracle': ex, **st, 'z': z, 'converged': G.converged(st, z), 'tau': tau,
            'trace_sha256': hashlib.sha256(np.packbits(x.astype(bool), axis=1).tobytes()).hexdigest(), 'swap_acc': swap_acc, 'cf_acc': cf_acc,
            'seconds': time.monotonic() - t0}


def trajectory(host, opt, P0, st0, d, ntr, seed, post):
    """run_p40.trajectory truncated at T = 8 steps."""
    P, st = P0, st0
    for t in range(T):
        _, ws, us = batch_rows(d, ntr, seed, t); r = host.r_exact(P, ws, us); g = host.grad(P, ws, us, post(r, t), Q.coef(B))
        u, st = opt.update(g, st, P); P = host.optax.apply_updates(P, u)
    return P


def expected_keys():
    return [(s, t, pi) for s in SEEDS for t in range(T) for pi in range(3*B)]


def rows_ok(rows):
    keys = [(r['seed'], r['t'], r['post']) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != set(expected_keys()):
        return False
    return all(all(np.isfinite(r[k]) for k in ('z', 'mean', 'se', 'rhat', 'ess')) and r['se'] > 0 for r in rows)


def decide(fixtures_ok, integrity, cost_ok, rows, audits, fid_pass):
    if not (fixtures_ok and integrity and cost_ok and P40.audits_ok(audits, T)):           # Pindaan 45 E5
        return 'p44_invalid'
    if any(not r['converged'] for r in rows):
        return 'p44_mixing_fail'
    if any(not np.isfinite(r['z']) or abs(r['z']) > Z_POST for r in rows) or any(not np.isfinite(z) or abs(z) > Z_DIR for a in audits for z in a['z_d']):
        return 'p44_bias'
    if not fid_pass:
        return 'p44_fidelity_fail'
    if any(a['g_norm'] >= Q.NORM_FLOOR and not (a['cos'] >= Q.COS_MIN) for a in audits):
        return 'p44_noisy'
    return 'p44_pass'


def hard_rows(rows):
    return [{k: r[k] for k in ('seed', 't', 'post', 'w', 'cues', 'z', 'mean', 'oracle', 'converged', 'rhat', 'ess', 'cf_acc')}
            for r in rows if (r['seed'], r['t'], r['w']) in HARD]
