"""Pindaan 39 / P38b (spec frozen in commit 317237d): local 2x2 optimizer audit (fresh vs restored Adam x B16 vs B128).
  .venv/Scripts/python scripts/run_p38b.py
Local CPU only (no Modal). Reads pw4_* keys only (run_p38 loaders). Writes .p38b_results.json and MLflow run p38b-optimizer-audit.
"""
from pathlib import Path
import hashlib, io, json, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import run_p38 as Q

SPEC = '317237d'; STREAMS = 4; STEPS = 16; B_BIG, B_SMALL = 128, 16; U0 = 500
ARMS = ('fresh16', 'fresh128', 'restored16', 'restored128')
CUE_KEYS = ('biases', 'internal', 'b')


def stream_batch(n_train, seed, r, t):
    """128 distinct FIT-train rows; the B=16 arm uses the first 16 rows of the same batch."""
    return np.random.default_rng(np.random.SeedSequence([39, seed, r, t])).choice(n_train, B_BIG, replace=False)


def effects(dl):
    """dl[arm] -> array (streams,) for one seed. Paired per-stream contrasts; mean and SE = sd/sqrt(n)."""
    f16, f128, r16, r128 = (np.asarray(dl[a]) for a in ARMS)
    con = {'reset': .5*((f16 - r16) + (f128 - r128)), 'batch': .5*((f16 - f128) + (r16 - r128)), 'interaction': (f16 - r16) - (f128 - r128)}
    return {k: {'mean': float(v.mean()), 'se': float(v.std(ddof=1)/np.sqrt(len(v)))} for k, v in con.items()}


def supported(per_seed, name):
    return all(e[name]['mean'] > 0 and e[name]['mean'] > 2*e[name]['se'] for e in per_seed.values())


def decide(r0_ok, r1_ok, complete, per_seed):
    if not (r0_ok and r1_ok and complete):
        return 'p38b_invalid'
    n = supported(per_seed, 'reset') + supported(per_seed, 'batch')
    return {2: 'p38b_explained', 1: 'p38b_partial', 0: 'p38b_unexplained'}[n]


def load_theta(name):
    blob = (ROOT/'.p38_train'/f'{name}.npz').read_bytes()
    with np.load(io.BytesIO(blob)) as z:
        return {k: np.asarray(z[k], np.float64) for k in z.files}, hashlib.sha256(blob).hexdigest()


def main():
    import mlflow
    from word_energy import ising_selector_b as IBm
    from word_energy.sense_gate_training import CLIP, LR, batches
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    t0 = time.monotonic(); cls = json.loads((ROOT/'.p38_classical.json').read_text()); p38 = json.loads((ROOT/'.p38_results.json').read_text())
    D, dinfo = Q.load_pw4(); d, h2 = Q.make_pw2(D); assert h2 == cls['pw2_hashes'], 'pw2 differs from P38'
    tc, tu, ntr = d['train_center'], d['train_cues'], len(d['train_center'])
    host = Q.Host(); jax, jnp, optax = host.jax, host.jnp, host.optax; F = IBm.make_functions()
    opt = optax.chain(optax.clip_by_global_norm(CLIP), optax.adam(LR))

    @jax.jit
    def step(p, st, c, u):
        v, g = jax.value_and_grad(F['loss'])(p, c, u); up, st = opt.update(g, st, p); return optax.apply_updates(p, up), st, v, up
    Lb = jax.jit(F['loss'])
    out = {'spec_commit': SPEC, 'data': dinfo, 'pw2_hashes': h2, 'seeds': {}}
    for s in Q.SEEDS:
        th, sha = load_theta(f'IB2_{s}_start'); assert sha == cls['manifest'][f'IB2_{s}_start']['sha256']; P0 = host.P(th); L0 = host.loss(P0, d['dev_center'], d['dev_cues'])
        # R0: P38 exact twin (fresh Adam, no clip, P38 minibatches)
        P, st = P0, optax.adam(Q.LR).init(P0); o38 = optax.adam(Q.LR)
        for t in range(Q.T):
            idx = Q.minibatch(ntr, s, t); ws, us, _ = Q.posterior_rows(tc[idx], tu[idx][:, :2]); g = host.grad(P, ws, us, host.r_exact(P, ws, us), Q.coef(Q.B))
            u, st = o38.update(g, st, P); P = optax.apply_updates(P, u)
        r0 = host.loss(P, d['dev_center'], d['dev_cues']) - L0; r0_diff = abs(r0 - p38['dL_exact'][str(s)])
        # R1: rebuild the frozen loop to 500 updates for the restored Adam state
        p = IBm.init_params(s, 2000, 2000, 'IB2'); st_r = opt.init(p); order = batches(ntr, s, U0)
        for k in range(U0):
            p, st_r, _, _ = step(p, st_r, jnp.asarray(tc[order[k]]), jnp.asarray(tu[order[k]]))
        r1 = float(max(np.abs(np.asarray(p[k]) - th[k]).max() for k in th))
        rows = []
        for r in range(STREAMS):
            for arm in ARMS:
                P, st = P0, (opt.init(P0) if arm.startswith('fresh') else st_r); nb = B_SMALL if arm.endswith('16') else B_BIG; onb, unorm, frac0 = 0., [], None
                for t in range(STEPS):
                    idx = stream_batch(ntr, s, r, t)[:nb]; c, u_ = jnp.asarray(tc[idx]), jnp.asarray(tu[idx])
                    P, st, before, up = step(P, st, c, u_); onb += float(Lb(P, c, u_)) - float(before); unorm.append(float(np.sqrt(sum(float((x**2).sum()) for x in up.values()))))
                    if t == 0:
                        frac0 = float(np.mean(np.concatenate([np.abs(np.asarray(up[k])).ravel() for k in CUE_KEYS]) >= .5*LR))
                dl = host.loss(P, d['dev_center'], d['dev_cues']) - L0
                rows.append({'stream': r, 'arm': arm, 'dL_dev': dl, 'onbatch_dL_sum': onb, 'update_norms': unorm, 'frac_cue_ge_half_lr_t0': frac0})
                print(s, r, arm, 'dL_dev %+.5f' % dl, 'onbatch %+.4f' % onb, 'frac0 %.3f' % frac0, flush=True)
        dlm = {a: [x['dL_dev'] for x in rows if x['arm'] == a] for a in ARMS}
        out['seeds'][s] = {'theta_s_sha256': sha, 'L0_dev': L0, 'R0_dL': r0, 'R0_abs_diff': r0_diff, 'R1_max_abs_diff': r1, 'rows': rows, 'effects': effects(dlm)}
        print('SEED', s, 'R0 diff %.2e' % r0_diff, 'R1 %.2e' % r1, json.dumps(out['seeds'][s]['effects']), flush=True)
    S = out['seeds']; r0_ok = all(v['R0_abs_diff'] <= 1e-9 for v in S.values()); r1_ok = all(v['R1_max_abs_diff'] <= 1e-8 for v in S.values())
    complete = all(len(v['rows']) == STREAMS*len(ARMS) and all(np.isfinite(x['dL_dev']) and np.isfinite(x['onbatch_dL_sum']) for x in v['rows']) for v in S.values())
    per_seed = {s: v['effects'] for s, v in S.items()}; verdict = decide(r0_ok, r1_ok, complete, per_seed)
    allrows = [x for v in S.values() for x in v['rows']]
    power = {a: sum(x['dL_dev'] < 0 for x in allrows if x['arm'] == a) for a in ARMS}
    rb = [x['dL_dev'] for x in allrows if x['arm'] == 'restored128']
    pred3 = {'n_neg': sum(v < 0 for v in rb), 'n_pos': sum(v > 0 for v in rb), 'n_abs_lt_2e-3': sum(abs(v) < 2e-3 for v in rb)}
    pred3['mixed_and_small_majority'] = bool(pred3['n_neg'] > 0 and pred3['n_pos'] > 0 and pred3['n_abs_lt_2e-3'] > len(rb)/2)
    out.update({'R0_ok': r0_ok, 'R1_ok': r1_ok, 'complete': complete, 'supported': {k: supported(per_seed, k) for k in ('reset', 'batch')},
                'power_n_neg_of_12': power, 'prediction_restored128': pred3, 'arm_means': {a: float(np.mean([x['dL_dev'] for x in allrows if x['arm'] == a])) for a in ARMS},
                'verdict': verdict, 'wall_seconds': time.monotonic() - t0, 'cost_usd_modal': 0.})
    (ROOT/'.p38b_results.json').write_text(json.dumps(out, indent=1, default=str))
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(Q.EXPERIMENT)
    with mlflow.start_run(run_name='p38b-optimizer-audit') as run:
        mlflow.set_tags({'stage': 'pindaan39-p38b', 'execution_tier': 'classical', 'device_class': 'cpu_gpu_simulator', 'verdict': verdict, 'semcor_read': 'false', 'pw_eval_read': 'false'})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'P38b local 2x2 optimizer audit: fresh vs restored Adam x B16 vs B128 from P38 500-update IB2 checkpoints',
                     'held-out cue CE (IB2 loss), exact', '{-1,+1} h (exact enumeration)', 'n/a (exact)', 'clip 5 + Adam .01, 16 updates; streams SeedSequence([39,seed,r,t])', 39,
                     'WikiText-2 FIT pw2 (pw4_* only)', '190k train / 10k dev (P38 split)', 'vocab 2000 x 2000', 'explains P38 failure only; FIT-dev not independent; no hybrid; local CPU'),
                     {'verdict': verdict})
        mlflow.log_dict(out, 'results.json'); mlflow.log_artifact(str(ROOT/'scripts'/'run_p38b.py'), 'source_snapshot')
        print('RUN', run.info.run_id)
    print('VERDICT', verdict, json.dumps({k: out[k] for k in ('R0_ok', 'R1_ok', 'complete', 'supported', 'power_n_neg_of_12', 'prediction_restored128', 'arm_means')}))


if __name__ == '__main__':
    main()
