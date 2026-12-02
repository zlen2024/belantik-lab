"""Pindaan 50 / G4-0 (spec frozen in commit 6812c81): local calibration before hybrid G4 training. USD 0 (no Modal, no GPU).
  .venv/Scripts/python scripts/run_g4_0.py [--stage traj|null|power|final|all] [--workers 11]
Stages: traj  = exact + K=10 IID trajectories (T=300, seeds 17/29/43) -> delta_s(t), eps_s(t)
        null  = 1e8 simulated Markov-chain tests of the repaired rule z* (resumable chunks in .g4_0_null/)
        power = descriptive power table
        final = fixtures, verdict, MLflow
"""
from pathlib import Path
import json
import math
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
SPEC = '6812c81'; SEEDS = (17, 29, 43); T = 300; CHECKS = (100, 200, 300); K_IID = 10
ALPHA_STAR = 1.0e-7; ALPHAS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7); N_NULL = 10**8; CHUNK = 500_000; PASS_MAX = 20
RHOS = (0., .3, .6, .8); STRESS_R = (1e-4, 3e-4, 1e-3, .003, .01, .1, .5, .9, .99, .999, .9997); C_CH, N_SMP = 32, 100
D_NULL = ROOT/'.g4_0_null'; F_OUT = ROOT/'.g4_0_results.json'


# ---------------------------------------------------------------- the repaired rule (Pindaan 50, section 1)

def zstar_test(x, r):
    """x (C, n) cold readings in {0, 1}; r exact oracle. Returns dict with p, z, lam, n_eff, mode, degenerate, mix_ok. Rejection iff p < ALPHA_STAR."""
    from scipy.stats import binomtest
    from scripts import run_r5b_pt as B
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all() or not np.isfinite(r) or not 0. <= r <= 1.:
        raise ValueError('non-finite reading or oracle outside [0, 1]')
    st = B.stats_fc(x); N = x.size; tau = max(1., N/st['ess']) if st['ess'] > 0 else float(N); n_eff = N/tau; lam = n_eff*min(r, 1. - r); m = st['mean']
    degenerate = bool(st['degenerate']); mix_ok = bool(degenerate or (st['rhat'] <= 1.05 and st['ess'] >= 400.))
    if r in (0., 1.):
        p, z, mode = (1. if m == r else 0.), float('nan'), 'boundary'
    elif lam >= 20.:
        z = (m - r)/math.sqrt(r*(1. - r)/n_eff); p = math.erfc(abs(z)/math.sqrt(2.)); mode = 'normal'
    else:
        n = max(1, int(round(n_eff))); k = min(n, max(0, int(round(m*n_eff)))); p = float(binomtest(k, n, r, alternative='two-sided').pvalue); z = float('nan'); mode = 'binomial'
    return {'p': p, 'z': z, 'lam': lam, 'n_eff': n_eff, 'mode': mode, 'degenerate': degenerate, 'mix_ok': mix_ok, 'mean': m, 'ess': st['ess'], 'rhat': st['rhat']}


# ---------------------------------------------------------------- null simulation

def markov_chains(rng, r, rho, c=C_CH, n=N_SMP):
    """Stationary two-state chains: marginal r, lag-1 autocorrelation rho. r, rho arrays of shape (B,). Returns bool (B, c, n)."""
    Bn = len(r); x = np.empty((Bn, c, n), dtype=bool); rr = r[:, None]; rh = rho[:, None]
    x[:, :, 0] = rng.random((Bn, c)) < rr
    p11 = rr + rh*(1. - rr); p01 = rr*(1. - rh)
    for t in range(1, n):
        x[:, :, t] = rng.random((Bn, c)) < np.where(x[:, :, t - 1], p11, p01)
    return x


def r_pool():
    import gzip
    rows = json.load(gzip.open(ROOT/'.p48_rows.json.gz', 'rt'))
    return np.array([float(q['oracle']) for q in rows], dtype=np.float64)


def null_chunk(args):
    """One chunk of CHUNK simulated tests; returns counts of p < alpha for every alpha in ALPHAS."""
    idx, n_tests = args; f = D_NULL/f'chunk_{idx:05d}.json'
    if f.exists():
        return json.loads(f.read_text())
    rng = np.random.default_rng(np.random.SeedSequence([50, 0, idx])); pool = r_pool(); counts = np.zeros(len(ALPHAS), dtype=np.int64); done = 0; B = 2000
    while done < n_tests:
        b = min(B, n_tests - done)
        r = np.where(rng.random(b) < .5, rng.choice(pool, b), rng.choice(np.array(STRESS_R), b)); rho = rng.choice(np.array(RHOS), b)
        x = markov_chains(rng, r, rho)
        for i in range(b):
            p = zstar_test(x[i], float(r[i]))['p']
            counts += np.array([p < a for a in ALPHAS])
        done += b
    out = {'idx': idx, 'n': n_tests, 'counts': counts.tolist()}
    D_NULL.mkdir(exist_ok=True); f.with_suffix('.tmp').write_text(json.dumps(out)); f.with_suffix('.tmp').replace(f)
    return out


def power_cell(args):
    r, shift, rho, seed = args
    rng = np.random.default_rng(np.random.SeedSequence([50, 1, seed])); n = 2000; rej = 0; ntot = 20000
    for _ in range(ntot//n):
        x = markov_chains(rng, np.full(n, min(max(r + shift, 1e-6), 1 - 1e-6)), np.full(n, rho))
        rej += sum(zstar_test(x[i], r)['p'] < ALPHA_STAR for i in range(n))
    return {'r': r, 'shift': shift, 'rho': rho, 'power': rej/ntot}


# ---------------------------------------------------------------- trajectories

def calib_seed(seed):
    """Exact trajectory and K IID replicates, T = 300 with checkpoints; returns d_iid, L_dev per checkpoint."""
    from word_energy.ising.exact_training import _imports
    _imports()
    from scripts import run_p38 as Q, run_p40 as P40
    from scripts.run_p38b import load_theta
    cls = json.loads((ROOT/'.p38_classical.json').read_text())
    D, dinfo = Q.load_pw4(); d, h2 = Q.make_pw2(D); assert h2 == cls['pw2_hashes'] and sorted(dinfo['keys_read']) == ['pw4_center', 'pw4_cues']
    host = Q.Host(); ntr = len(d['train_center']); th, sha = load_theta(f'IB2_{seed}_start'); assert sha == cls['manifest'][f'IB2_{seed}_start']['sha256']
    opt, prec, st0 = P40.restored_state(host, seed, d['train_center'], d['train_cues']); P0 = host.P(th); r1 = float(max(np.abs(np.asarray(prec[k]) - th[k]).max() for k in th))

    def traj(post):
        P, st, out = P0, st0, {}
        for t in range(T):
            _, ws, us = P40.batch_rows(d, ntr, seed, t); r = host.r_exact(P, ws, us); g = host.grad(P, ws, us, post(r, t), Q.coef(P40.B))
            u, st = opt.update(g, st, P); P = host.optax.apply_updates(P, u)
            if t + 1 in CHECKS:
                out[t + 1] = P
        return out
    ex = traj(lambda r, t: r); Lx = {c: float(host.loss(ex[c], d['dev_center'], d['dev_cues'])) for c in CHECKS}; dd = {c: [] for c in CHECKS}; LL = {c: [] for c in CHECKS}
    for k in range(K_IID):
        Pk = traj(lambda r, t, k=k: P40.iid_post(r, seed, k, t)[0])
        for c in CHECKS:
            dd[c].append(P40.dist(Pk[c], ex[c])); LL[c].append(float(host.loss(Pk[c], d['dev_center'], d['dev_cues'])))
    return {'seed': seed, 'R1_max_abs_diff': r1, 'theta_start_sha256': sha, 'keys_read': dinfo['keys_read'], 'L_exact': Lx, 'd_iid': dd, 'L_iid': LL}


def margins(calib):
    out = {}
    for c in calib:
        s = c['seed']
        for t in CHECKS:
            out[f'{s}_{t}'] = {'delta': 3*float(np.median(c['d_iid'][t])), 'eps': 3*float(np.median(np.abs(np.asarray(c['L_iid'][t]) - c['L_exact'][t])))}
    return out


# ---------------------------------------------------------------- decision

def decide_g4_0(fixtures_ok, n_tests, rejections_at_alpha_star, margin_table):
    expected = {f'{s}_{t}' for s in SEEDS for t in CHECKS}
    ok_margins = set(margin_table) == expected and all(np.isfinite(v['delta']) and np.isfinite(v['eps']) and v['delta'] > 0 for v in margin_table.values())
    if not fixtures_ok or n_tests != N_NULL or not ok_margins or rejections_at_alpha_star is None or rejections_at_alpha_star < 0:
        return 'g4_0_invalid'
    return 'g4_0_rule_fail' if rejections_at_alpha_star > PASS_MAX else 'g4_0_pass'


def run_stage_null(workers):
    from concurrent.futures import ProcessPoolExecutor
    n_chunks = N_NULL//CHUNK; jobs = [(i, CHUNK) for i in range(n_chunks)]; t0 = time.monotonic(); done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for _ in ex.map(null_chunk, jobs, chunksize=1):
            done += 1
            if done % 10 == 0 or done == n_chunks:
                print('NULL', done, '/', n_chunks, round(time.monotonic() - t0), 's', flush=True)


def aggregate_null():
    parts = [json.loads(f.read_text()) for f in sorted(D_NULL.glob('chunk_*.json'))]
    n = sum(p['n'] for p in parts); counts = np.sum([p['counts'] for p in parts], axis=0) if parts else np.zeros(len(ALPHAS), dtype=np.int64)
    return n, {f'{a:g}': int(c) for a, c in zip(ALPHAS, counts)}


def main():
    stage = sys.argv[sys.argv.index('--stage') + 1] if '--stage' in sys.argv else 'all'; workers = int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else 11
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.monotonic(); res = json.loads(F_OUT.read_text()) if F_OUT.exists() else {'spec_commit': SPEC}
    if stage in ('traj', 'all'):
        with ProcessPoolExecutor(max_workers=3) as ex:
            res['calib'] = list(ex.map(calib_seed, SEEDS))
        res['margins'] = margins(res['calib']); F_OUT.write_text(json.dumps(res, indent=1, default=str)); print('TRAJ done', round(time.monotonic() - t0), 's', flush=True)
    if stage in ('null', 'all'):
        run_stage_null(workers)
        n, counts = aggregate_null(); res['null'] = {'n_tests': n, 'rejections': counts}; F_OUT.write_text(json.dumps(res, indent=1, default=str)); print('NULL', n, counts, flush=True)
    if stage in ('power', 'all'):
        cells = [(r, s, rho, i) for i, (r, s, rho) in enumerate((r, s, rho) for r in (.01, .1, .5, .9, .99) for s in (.005, .01, .02, .05) for rho in (0., .6))]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res['power'] = list(ex.map(power_cell, cells))
        F_OUT.write_text(json.dumps(res, indent=1, default=str)); print('POWER done', flush=True)
    if stage in ('final', 'all'):
        fixtures_ok = bool(res.get('calib') and all(c['R1_max_abs_diff'] <= 1e-8 and sorted(c['keys_read']) == ['pw4_center', 'pw4_cues'] for c in res['calib']))
        n, counts = aggregate_null(); res['null'] = {'n_tests': n, 'rejections': counts}
        verdict = decide_g4_0(fixtures_ok, n, counts.get(f'{ALPHA_STAR:g}'), res.get('margins', {}))
        res.update({'fixtures_ok': fixtures_ok, 'verdict': verdict, 'alpha_star': ALPHA_STAR, 'pass_max': PASS_MAX, 'cost_usd': 0., 'wall_seconds_last_stage': time.monotonic() - t0})
        F_OUT.write_text(json.dumps(res, indent=1, default=str))
        import mlflow
        from word_energy.tracking import RunContract, log_contract, tracking_uri
        from scripts import run_p38 as Q
        mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(Q.EXPERIMENT)
        with mlflow.start_run(run_name='g4-0-calibration') as run:
            mlflow.set_tags({'stage': 'pindaan50-g4-0', 'execution_tier': 'classical', 'device_class': 'cpu_gpu_simulator', 'verdict': verdict, 'semcor_read': 'false', 'pw_eval_read': 'false'})
            log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'G4-0 calibration: repaired z* rule null validation (1e8 simulated Markov-chain tests) and fidelity margins from exact + IID trajectories (T=300)',
                         'loss = mean_j A_{S\\j} - A_S', '{-1,+1} spins; r(h=+1)', 'not applicable (simulated chains, IB2 classical trajectories)', 'simulation of two-state Markov chains; exact/IID posterior trajectories',
                         50, 'WikiText-2 FIT pw2 (pw4_* only)', '190k train / 10k dev (P38 split)', 'not applicable', 'null uses Markov chains, not sampler output; tail calibration only to alpha 1e-7; dev only',
                         chain_count=C_CH, burn_in=0, sample_count=N_SMP), {'verdict': verdict})
            mlflow.log_dict(res, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot'); print('RUN', run.info.run_id)
        print('VERDICT', verdict, json.dumps(res['null']), flush=True)


if __name__ == '__main__':
    main()
