"""Pindaan 40 / P40 (spec frozen in commit 3a1ac4f): hybrid IB2 trajectory fidelity on WikiText-2 FIT pw2.
Host-side pieces (restored Adam, minibatches, IID replicates, fidelity, decision). Modal driver: scripts/modal_p40.py.
Reuses P38 data loaders (pw4_* keys only), Host (batched exact posteriors / surrogate gradient / directional derivatives) and audit.
"""
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_p38 as Q

SPEC = '3a1ac4f'; SEEDS = Q.SEEDS; T = 12; B = 16; K_IID = 10; M_IID = 1000; U0 = 500
Z_POST, Z_DIR, FID = 4.53, 4.07, 3.0
COST_CAP = 4.75


def minibatch(n_train, seed, t):
    return np.sort(np.random.default_rng(np.random.SeedSequence([40, seed, t])).choice(n_train, B, replace=False))


def directions(dim):
    rng = np.random.default_rng(np.random.SeedSequence([40, 99])); D = rng.normal(size=(Q.N_DIR, dim)); return D/np.linalg.norm(D, axis=1, keepdims=True)


def iid_post(r, seed, k, t):
    rng = np.random.default_rng(np.random.SeedSequence([40, 9, seed, k, t])); return rng.binomial(M_IID, r)/M_IID, np.sqrt(r*(1 - r)/M_IID)


def restored_state(host, seed, tc, tu):
    """Rebuild the frozen loop (clip 5 + Adam .01, batches(n, seed, 500)) from init; return (opt, params, state)."""
    from word_energy import ising_selector_b as IBm
    from word_energy.sense_gate_training import CLIP, LR, batches
    jax, jnp, optax = host.jax, host.jnp, host.optax; F = IBm.make_functions()
    opt = optax.chain(optax.clip_by_global_norm(CLIP), optax.adam(LR))

    @jax.jit
    def step(p, st, c, u):
        g = jax.grad(F['loss'])(p, c, u); up, st = opt.update(g, st, p); return optax.apply_updates(p, up), st
    p = IBm.init_params(seed, 2000, 2000, 'IB2'); st = opt.init(p); order = batches(len(tc), seed, U0)
    for k in range(U0):
        p, st = step(p, st, jnp.asarray(tc[order[k]]), jnp.asarray(tu[order[k]]))
    return opt, p, st


def batch_rows(d, ntr, seed, t):
    idx = minibatch(ntr, seed, t); ws, us, _ = Q.posterior_rows(d['train_center'][idx], d['train_cues'][idx][:, :2]); return idx, ws, us


def trajectory(host, opt, P0, st0, d, ntr, seed, post):
    """post(r_exact, t) -> r used for the step. Returns final params."""
    P, st = P0, st0
    for t in range(T):
        _, ws, us = batch_rows(d, ntr, seed, t); r = host.r_exact(P, ws, us); g = host.grad(P, ws, us, post(r, t), Q.coef(B))
        u, st = opt.update(g, st, P); P = host.optax.apply_updates(P, u)
    return P


def dist(P, Pref):
    return float(np.linalg.norm(Q.flat(P) - Q.flat(Pref)))


def fidelity_ok(d_hyb, d_iid):
    """per seed: d_hyb <= 3 x median(d_iid[seed]) (explicit E2 noise scale: K IID replicates from the same theta_s)."""
    per = {s: bool(s in d_hyb and np.isfinite(d_hyb[s]) and d_hyb[s] <= FID*float(np.median(d_iid[s]))) for s in d_iid}
    return all(per.values()) and len(per) == len(SEEDS), per


def expected_keys():
    return [(s, t, pi) for s in SEEDS for t in range(T) for pi in range(3*B)]


def rows_ok(rows):
    keys = [(r['seed'], r['t'], r['post']) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != set(expected_keys()):
        return False
    return all(all(np.isfinite(r[k]) for k in ('z', 'mean', 'se', 'rhat', 'ess')) and r['se'] > 0 for r in rows)


def audits_ok(audits, T_):
    """Pindaan 45 E5: exactly 3 x T audits with unique (seed, t), each with 6 finite z_d (g/|g| + N_DIR fixed) and finite g_norm and cos."""
    keys = {(a.get('seed'), a.get('t')) for a in audits}
    if len(audits) != len(SEEDS)*T_ or keys != {(s, t) for s in SEEDS for t in range(T_)}:
        return False
    return all(len(a['z_d']) == Q.N_DIR + 1 and all(np.isfinite(z) for z in a['z_d']) and np.isfinite(a['g_norm']) and np.isfinite(a['cos']) for a in audits)


def decide(fixtures_ok, integrity, cost_ok, rows, audits, fid_pass):
    if not (fixtures_ok and integrity and cost_ok and audits_ok(audits, T)):
        return 'p40_invalid'
    if any(not r['converged'] for r in rows):
        return 'p40_mixing_fail'
    if any(not np.isfinite(r['z']) or abs(r['z']) > Z_POST for r in rows) or any(not np.isfinite(z) or abs(z) > Z_DIR for a in audits for z in a['z_d']):
        return 'p40_bias'
    if not fid_pass:
        return 'p40_fidelity_fail'
    if any(a['g_norm'] >= Q.NORM_FLOOR and not (a['cos'] >= Q.COS_MIN) for a in audits):
        return 'p40_noisy'
    return 'p40_pass'
