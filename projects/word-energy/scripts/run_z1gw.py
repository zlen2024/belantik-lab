"""Pindaan 34 / Z1G-W (spec frozen in commit 9688208): W*-only paired replication, gadget pt_state vs pt_orig, 3 seeds, N_SEG 8000.
Saves full cold h traces; fail-closed decision (unique/complete rows, finite z, SE > 0)."""
from pathlib import Path
import base64, hashlib, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5_thrml as R, run_r5b_pt as B, run_z1gpt as G

ARMS = ('pt_state', 'pt_orig'); SEEDS = (1, 2, 3); N_SEG = 8000; WSTAR = 'grid38:20261224:pure:c10:k2'; Z_MAX = 4.0


def job(params, w, cues, arm, seed, n=N_SEG, warm=B.WARM_SEG):
    jax, _, _ = R._imports(); t0 = time.monotonic(); p = {k: np.asarray(v) for k, v in params.items()}; cues = list(cues); ai = ARMS.index(arm)
    key = jax.random.fold_in(jax.random.fold_in(jax.random.key(34), seed), ai); rng = np.random.default_rng(np.random.SeedSequence([34, seed, ai]))
    if arm == 'pt_state':
        x, extra = G.pt_gadget(G.gadget_ladder(p, w, cues), len(cues), key, rng, 'state', warm, n)
    else:
        x, extra = B.pt_run(B.ladder(p, w, cues), key, rng, warm, n)
    f, P, _, _ = R.classical(p); ex = R.exact_posterior(f, P, w, cues); st = B.stats_fc(x); z = G.score_z(st, ex)
    Cn, N = x.shape; tau = Cn*N/st['ess'] if st['ess'] > 0 else float('inf'); m = x.mean(1)
    zc = (m - ex)/np.sqrt(ex*(1 - ex)*tau/N) if np.isfinite(tau) else np.full(Cn, np.nan)
    packed = np.packbits(x.astype(bool), axis=1).tobytes()
    return {'arm': arm, 'seed': seed, 'oracle': ex, **st, 'z': z, 'converged': G.converged(st, z), 'tau': tau,
            'outlier_chains': int(np.sum(np.abs(zc) > 4)), 'chain_z_max': float(np.nanmax(np.abs(zc))) if np.isfinite(zc).any() else float('nan'),
            'chain_means': m.tolist(), 'cold_flips_per_chain': np.abs(np.diff(x, axis=1)).sum(1).astype(int).tolist(),
            'acceptance_per_edge': extra['acceptance_per_edge'], 'mean_round_trips': float(np.mean(extra['round_trips_per_chain'])),
            'trace_b64': base64.b64encode(packed).decode(), 'trace_shape': [Cn, N], 'trace_sha256': hashlib.sha256(packed).hexdigest(),
            'seconds': time.monotonic() - t0}


def decide_rule(fixtures_ok, rows):
    expected = [(a, s) for a in ARMS for s in SEEDS]
    if not fixtures_ok or not G.rows_valid(rows, ('arm', 'seed'), expected) or any(not (r['se'] > 0) for r in rows):
        return 'wrep_invalid'
    orig = [r for r in rows if r['arm'] == 'pt_orig']; gad = [r for r in rows if r['arm'] == 'pt_state']
    if any((not r['converged']) or abs(r['z']) > Z_MAX for r in orig):
        return 'wrep_control_failed'
    if any(r['converged'] and abs(r['z']) > Z_MAX for r in gad):
        return 'wrep_bias'
    if all(r['converged'] and abs(r['z']) <= Z_MAX for r in gad):
        ratio = tau_ratio(rows)
        if 2 <= ratio <= 8:
            return 'wrep_h_slow'
        if ratio < 2:
            return 'wrep_gadget_comparable'
        return 'wrep_inconclusive'
    if any((not r['converged']) and r['outlier_chains'] >= 1 for r in gad):
        return 'wrep_h_trap'
    return 'wrep_inconclusive'


def tau_ratio(rows):
    """median over seeds of tau_gadget(s) / tau_orig(s) (paired by seed)."""
    t = {(r['arm'], r['seed']): r['tau'] for r in rows}; return float(np.median([t[('pt_state', s)]/t[('pt_orig', s)] for s in SEEDS]))
