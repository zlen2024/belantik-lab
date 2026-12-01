"""Pindaan 46 / P46 (spec frozen in commit fa4d744): minimum PT+CF length (warm, N_SEG) that stays calibrated. Local only (Modal USD 0).
  .venv/Scripts/python scripts/run_p46.py
Arms R 200/1000, M1 100/300, M2 50/200, M3 50/100, all PT+CF (run_p43.pt_cf) from hinton_init.
Set H: P43 targets T1/T2/T3/C0 at the reconstructed P40 seed-17 theta, 20 keys. Set S: 48 random + 6 hard P44 posteriors at the reconstructed P44 theta.
"""
from pathlib import Path
import json, math, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_r5_thrml as R, run_r5b_pt as B, run_z1gpt as G, run_p38 as Q, run_p40 as P40, run_p41 as P41, run_p43 as P43, run_p44 as P44

SPEC = 'fa4d744'
ARMS = {'R': (200, 1000), 'M1': (100, 300), 'M2': (50, 200), 'M3': (50, 100)}; ORDER = ['R', 'M1', 'M2', 'M3']
KEYS = 20; ZBAR_H = 3/math.sqrt(KEYS); Z_H = 3.84; N_RAND = 48; N_S = N_RAND + 6; Z_S = 3.74; ZBAR_S = 3/math.sqrt(N_S)


def sample(theta, w, S, key_path, warm, n, pos=None):
    """PT+CF (hinton init) for r(h=+1 | w, S). key(key_path[0]) folded with key_path[1:]; rng SeedSequence(key_path); CF rng key_path + [7]."""
    jax, _, _ = R._imports(); t0 = time.monotonic(); p = {a: np.asarray(v) for a, v in theta.items()}; lad = G.gadget_ladder(p, w, list(S)); k = len(S)
    key = jax.random.key(key_path[0])
    for x in key_path[1:]:
        key = jax.random.fold_in(key, x)
    rng = np.random.default_rng(np.random.SeedSequence(list(key_path))); cfr = np.random.default_rng(np.random.SeedSequence(list(key_path) + [7]))
    x, L, acc, cfa = P43.pt_cf(lad, k, key, rng, warm, n, cfr)
    f, PP, _, _ = R.classical(p); ex = R.exact_posterior(f, PP, w, list(S)); st = B.stats_fc(x); z = G.score_z(st, ex); Cn, Nn = x.shape
    out = {'w': int(w), 'S': list(S), 'oracle': ex, **st, 'z': z, 'converged': G.converged(st, z), 'tau': Cn*Nn/st['ess'] if st['ess'] > 0 else float('inf'),
           'swap_acc': acc, 'cf_acc': cfa, 'seconds': time.monotonic() - t0}
    if pos is not None:
        Astar, massB = P41.basin_star(lad, k, pos); inB = (L[:, :, 1 + 6*pos:7 + 6*pos].astype(np.float64)@Astar) < 0
        out.update({'frac_B': float(inB.mean()), 'mass_B_exact': massB})
    return out


def reconstruct_p44():
    """theta at the start of every t = 0..7 of the P44 hybrid trajectory of each seed, from the logged gadget means; and max |oracle diff|."""
    from scripts.run_p38b import load_theta
    res = json.loads((ROOT/'.p44_results.json').read_text()); D, dinfo = Q.load_pw4(); d, _ = Q.make_pw2(D); ntr = len(d['train_center']); host = Q.Host()
    th, diff = {}, 0.
    for s in P44.SEEDS:
        rows = [r for r in res['rows'] if r['seed'] == s]; t0, _ = load_theta(f'IB2_{s}_start')
        opt, _, st = P40.restored_state(host, s, d['train_center'], d['train_cues']); Pm = host.P(t0)
        for t in range(P44.T):
            _, ws, us = P44.batch_rows(d, ntr, s, t); rr = sorted([r for r in rows if r['t'] == t], key=lambda r: r['post'])
            assert len(rr) == 3*P44.B and all(int(r['w']) == int(w) for r, w in zip(rr, ws)), 'window mismatch'
            diff = max(diff, float(np.abs(host.r_exact(Pm, ws, us) - np.array([r['oracle'] for r in rr])).max()))
            th[(s, t)] = {a: np.asarray(v, np.float64) for a, v in Pm.items()}
            g = host.grad(Pm, ws, us, np.array([r['mean'] for r in rr]), Q.coef(P44.B)); u, st = opt.update(g, st, Pm); Pm = host.optax.apply_updates(Pm, u)
    return th, diff, res['rows'], dinfo


def select_s(rows44):
    rows = sorted(rows44, key=lambda r: (r['seed'], r['t'], r['post']))
    hard = [r for r in rows if (r['seed'], r['t'], r['w']) in P44.HARD]; rest = [r for r in rows if (r['seed'], r['t'], r['w']) not in P44.HARD]
    assert len(hard) == 6
    idx = np.random.default_rng(np.random.SeedSequence([46])).choice(len(rest), N_RAND, replace=False)
    return [rest[i] for i in sorted(idx)] + hard


def arm_pass(hrows, srows):
    ok_h = {}
    for tg in (0, 1, 2, 3):
        rr = [r for r in hrows if r['target'] == tg]; zs = [r['z'] for r in rr]
        ok_h[tg] = bool(len(rr) == KEYS and abs(np.mean(zs)) <= ZBAR_H and max(abs(z) for z in zs) <= Z_H and all(r['converged'] for r in rr))
    zs = [r['z'] for r in srows]
    ok_s = bool(len(srows) == N_S and all(r['converged'] for r in srows) and max(abs(z) for z in zs) <= Z_S and abs(np.mean(zs)) <= ZBAR_S)
    return bool(all(ok_h.values()) and ok_s), ok_h, ok_s


def decide(fixtures_ok, hrows, srows):
    hk = {(r['arm'], r['target'], r['k']) for r in hrows}; sk = {(r['arm'], r['j']) for r in srows}
    if (not fixtures_ok or len(hrows) != len(ORDER)*4*KEYS or len(hk) != len(hrows) or len(srows) != len(ORDER)*N_S or len(sk) != len(srows)
            or not all(np.isfinite(r['z']) for r in hrows + srows)):
        return 'p46_invalid', {}
    res = {a: arm_pass([r for r in hrows if r['arm'] == a], [r for r in srows if r['arm'] == a]) for a in ORDER}
    passed = {a: v[0] for a, v in res.items()}
    if not passed['R']:
        return 'p46_invalid', passed
    best = 'R'
    for a in ORDER[1:]:
        if not passed[a]:
            break
        best = a
    return ('p46_keep_default' if best == 'R' else f'p46_reduce_{best}'), passed


def main():
    import mlflow
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    t0 = time.monotonic(); keep = ('arm', 'target', 'j', 'k', 'mean', 'oracle', 'z', 'rhat', 'ess', 'converged', 'frac_B', 'cf_acc', 'seconds')
    th40, diff40, rows_t, dinfo = P41.reconstruct(); th44, diff44, rows44, dinfo2 = reconstruct_p44()
    f1 = {'diff_p40': max(diff40[5], diff40[6]), 'diff_p44': diff44, 'keys_read': sorted(set(dinfo['keys_read']) | set(dinfo2['keys_read']))}
    f1['ok'] = bool(f1['diff_p40'] <= 1e-12 and f1['diff_p44'] <= 1e-12 and f1['keys_read'] == ['pw4_center', 'pw4_cues']); print('F1', json.dumps(f1), flush=True)
    tg = P41.targets(rows_t)
    p43 = json.loads((ROOT/'.p43_results.json').read_text()); ref = next(r for r in p43['rows'] if r['target'] == 1 and r['k'] == 0 and r['arm'] == 'CF')
    _, t1, w1, S1, pos1, _ = tg[0]; f2r = sample(th40[t1], w1, S1, (43, 1, 0), P43.WARM, P43.N_SEG)
    f2 = {'mean': f2r['mean'], 'p43_mean': ref['mean'], 'ok': bool(f2r['mean'] == ref['mean'])}; print('F2', json.dumps(f2), flush=True)
    fixtures_ok = f1['ok'] and f2['ok']; S = select_s(rows44); hrows, srows = [], []
    if fixtures_ok:
        for ai, a in enumerate(ORDER):
            warm, n = ARMS[a]
            for target, t, w, Sx, pos, _ in tg:
                for k in range(KEYS):
                    r_ = sample(th40[t], w, Sx, (46, ai, target, k), warm, n, pos) | {'arm': a, 'target': target, 'k': k}; hrows.append(r_)
            print('ARM', a, 'H done', round(time.monotonic() - t0), 's', flush=True)
            for j, row in enumerate(S):
                r_ = sample(th44[(row['seed'], row['t'])], row['w'], row['cues'], (46, ai, 1000 + j), warm, n) | {'arm': a, 'j': j, 'seed': row['seed'], 't': row['t'], 'post': row['post']}
                srows.append(r_)
            ah, sh = [r for r in hrows if r['arm'] == a], [r for r in srows if r['arm'] == a]
            print('ARM', a, json.dumps({'pass': arm_pass(ah, sh)[0], 'H': arm_pass(ah, sh)[1], 'S': arm_pass(ah, sh)[2],
                  'zbar_H': {tgt: round(float(np.mean([r['z'] for r in ah if r['target'] == tgt])), 3) for tgt in (0, 1, 2, 3)},
                  'max_z_S': round(max(abs(r['z']) for r in sh), 2), 'zbar_S': round(float(np.mean([r['z'] for r in sh])), 3),
                  'conv': sum(r['converged'] for r in ah + sh), 'min_ess': round(min(r['ess'] for r in ah + sh)), 'sec_mean': round(float(np.mean([r['seconds'] for r in ah + sh])), 2)}), flush=True)
    verdict, passed = decide(fixtures_ok, hrows, srows)
    summ = {a: {'pass': passed.get(a), 'seconds_mean': float(np.mean([r['seconds'] for r in hrows + srows if r['arm'] == a])) if hrows else None,
                'zbar_H': {tgt: float(np.mean([r['z'] for r in hrows if r['arm'] == a and r['target'] == tgt])) for tgt in (0, 1, 2, 3)} if hrows else None,
                'max_abs_z_H': max((abs(r['z']) for r in hrows if r['arm'] == a), default=None), 'max_abs_z_S': max((abs(r['z']) for r in srows if r['arm'] == a), default=None),
                'zbar_S': float(np.mean([r['z'] for r in srows if r['arm'] == a])) if srows else None,
                'n_conv': sum(r['converged'] for r in hrows + srows if r['arm'] == a), 'min_ess': min((r['ess'] for r in hrows + srows if r['arm'] == a), default=None),
                'max_rhat': max((r['rhat'] for r in hrows + srows if r['arm'] == a), default=None),
                'frac_B_vs_exact': {tgt: [float(np.mean([r['frac_B'] for r in hrows if r['arm'] == a and r['target'] == tgt])), next((r['mass_B_exact'] for r in hrows if r['target'] == tgt), None)]
                                    for tgt in (1, 2, 3)} if hrows else None} for a in ORDER}
    out = {'spec_commit': SPEC, 'F1': f1, 'F2': f2, 'S_selection': [{k: r[k] for k in ('seed', 't', 'post', 'w', 'cues')} for r in S], 'H_rows': hrows, 'S_rows': srows,
           'summary': summ, 'verdict': verdict, 'wall_seconds': time.monotonic() - t0, 'cost_usd_modal': 0.}
    (ROOT/'.p46_results.json').write_text(json.dumps(out, indent=1, default=str))
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(Q.EXPERIMENT)
    with mlflow.start_run(run_name='p46-nseg') as run:
        mlflow.set_tags({'stage': 'pindaan46-p46', 'execution_tier': 'thrml_simulator', 'device_class': 'cpu_gpu_simulator', 'verdict': verdict, 'semcor_read': 'false', 'pw_eval_read': 'false',
                         'host_move': 'cluster-flip MH is a host move, not native Gibbs'})
        log_contract(mlflow, RunContract('thrml_simulator', 'cpu_gpu_simulator', 'P46 minimum PT+CF length (warm, N_SEG) that stays calibrated', 'logP~ = sum b s + sum J s s (gadget)', '{-1,+1} spins; r(h=+1)',
                     'beta = 1; kappa ladder 1,.7,.5,.35,.25', 'PT+CF from hinton init; arms 200/1000, 100/300, 50/200, 50/100', 46, 'reconstructed P40 seed-17 theta and P44 hybrid thetas (pw4_* only)',
                     'H: 4 targets x 20 keys; S: 48 random + 6 hard P44 posteriors', 'gadget k=2 43 spins, k=1 22 spins', 'selection of cheapest passing arm is a multiple choice; not a training validation; CF is a host move',
                     chain_count=32, burn_in=200, sample_count=1000), {'verdict': verdict})
        mlflow.log_dict(out, 'results.json'); mlflow.log_artifact(str(ROOT/'scripts'/'run_p46.py'), 'source_snapshot')
        print('RUN_ID', run.info.run_id)
    print('VERDICT', verdict, json.dumps(passed), json.dumps({a: {k: v[k] for k in ('pass', 'seconds_mean', 'max_abs_z_H', 'max_abs_z_S', 'zbar_S', 'n_conv', 'min_ess')} for a, v in summ.items()}, default=str))


if __name__ == '__main__':
    main()
