"""Pindaan 48c: continue P48 from the saved step state to T = 100 locally (process pool), same keys/sampler/audits/finalisation as modal_p48.
  .venv/Scripts/python scripts/run_p48_local.py [--workers 10]
"""
from pathlib import Path
import gzip, json, os, pickle, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
D_STATE = ROOT/'.p48_state'; F_OUT, F_ROWS, D_TRAIN = ROOT/'.p48_results.json', ROOT/'.p48_rows.json.gz', ROOT/'.p48_train'


def _init_worker():
    os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'
    sys.path.insert(0, str(ROOT))


def window_job(args):
    """One window (3 posteriors), identical to modal_p48.remote_windows for a single window."""
    theta, i, w, c2, seed, t = args
    from scripts import run_p38 as Q, run_p48 as P
    out = []
    for j, S in enumerate(Q.subsets(c2)):
        pi = 3*i + j; r = P.pt_post_fast(theta, w, S, (48, seed, t, pi), n=P.N_SEG, warm=P.WARM); r.update({'seed': seed, 't': t, 'post': pi}); out.append(r)
    return out


def _save(name, obj):
    tmp = D_STATE/(name + '.tmp')
    with open(tmp, 'wb') as fh:
        pickle.dump(obj, fh)
    tmp.replace(D_STATE/name)


def main():
    from concurrent.futures import ProcessPoolExecutor
    from word_energy.ising.exact_training import _imports
    _, _, optax = _imports()                                            # float64 on before unpickling jax state
    from scripts import run_p38 as Q, run_p48 as P, g23_common as C
    from word_energy.sense_gate_training import CLIP, LR
    nw = int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else 10
    t0 = time.monotonic(); host = Q.Host()
    loc = pickle.load(open(D_STATE/'local.pkl', 'rb')); st = pickle.load(open(D_STATE/'step.pkl', 'rb')); assert loc['spec'] == st['spec'] == P.SPEC
    rep, ex = loc['rep'], loc['ex']; D, _ = Q.load_pw4(); d, _ = Q.make_pw2(D); ntr = len(d['train_center'])
    opt = optax.chain(optax.clip_by_global_norm(CLIP), optax.adam(LR)); dirs = P.directions(Q.flat(loc['P0'][17]).size)
    rows, audits, per_post = st['rows'], st['audits'], st['per_post']; Ph = {c: {s: host.P(v) for s, v in m.items()} for c, m in st['Ph'].items()}
    Ps = {s: host.P(v) for s, v in st['Ps'].items()}; sts = dict(st['sts']); st.setdefault('local_steps', [])
    print('LOCAL RESUME from step', st['t_next'], 'workers', nw, flush=True)
    with ProcessPoolExecutor(max_workers=nw, initializer=_init_worker) as pool:
        for t in range(st['t_next'], P.T):
            t1 = time.monotonic(); specs = {s: P.batch_rows(d, ntr, s, t) for s in P.SEEDS}; jobs = []
            for s in P.SEEDS:
                th = {k: np.asarray(v) for k, v in Ps[s].items()}
                jobs += [(th, n_i, int(d['train_center'][i]), [int(x) for x in d['train_cues'][i][:2]], s, t) for n_i, i in enumerate(specs[s][0])]
            new = [x for r in pool.map(window_job, jobs) for x in r]; rows.extend(new); per_post += [x['seconds'] for x in new]
            for s in P.SEEDS:
                _, ws, us = specs[s]; rr = sorted([x for x in new if x['seed'] == s], key=lambda x: x['post'])
                rh = np.array([x['mean'] for x in rr]); se = np.array([x['se'] for x in rr]); r = host.r_exact(Ps[s], ws, us)
                audits.append(Q.audit(host, Ps[s], ws, us, Q.coef(P.B), r, rh, se, dirs) | {'seed': s, 't': t})
                u, sts[s] = opt.update(host.grad(Ps[s], ws, us, rh, Q.coef(P.B)), sts[s], Ps[s]); Ps[s] = host.optax.apply_updates(Ps[s], u)
                if t + 1 in P.CHECKS:
                    Ph.setdefault(t + 1, {})[s] = Ps[s]
            nconv = sum(x['converged'] for x in new); st['local_steps'].append(t)
            print('STEP', t, 'converged', nconv, '/', len(new), 'max|z|', round(float(np.nanmax(np.abs([x['z'] for x in new]))), 2),
                  'max|z_d|', round(max(abs(z) for a in audits[-3:] for z in a['z_d']), 2), 'step_s', round(time.monotonic() - t1, 1), flush=True)
            st.update({'t_next': t + 1, 'Ps': {s: {k: np.asarray(v) for k, v in pp.items()} for s, pp in Ps.items()}, 'sts': dict(sts), 'rows': rows, 'audits': audits,
                       'Ph': {c: {s: {k: np.asarray(v) for k, v in pp.items()} for s, pp in m.items()} for c, m in Ph.items()}, 'per_post': per_post})
            _save('step.pkl', st)
    # finalisation (same as modal_p48)
    complete = all(c in Ph and len(Ph[c]) == len(P.SEEDS) for c in P.CHECKS)
    d_hyb = {c: {s: P.dist(Ph[c][s], ex[s][c]) for s in Ph[c]} for c in Ph}
    dL_hyb = {c: {s: host.loss(Ph[c][s], d['dev_center'], d['dev_cues']) - rep['L0_dev'][s] for s in Ph[c]} for c in Ph}
    fid_pass, fid_per = P.fidelity_ok(d_hyb, rep['d_iid']) if complete else (False, {})
    integrity = P.rows_ok(rows) and complete; fixtures_ok = bool(rep['local_ok'] and st['f4']['ok'])
    verdict = P.decide(fixtures_ok, integrity, True, rows, audits, fid_pass)
    if complete:
        D_TRAIN.mkdir(exist_ok=True)
        for s in P.SEEDS:
            np.savez(D_TRAIN/f'IB2_{s}_hyb_t100.npz', **{k: np.asarray(v) for k, v in Ph[100][s].items()})
    zs = np.array([r['z'] for r in rows], float)
    summ = {'n_rows': len(rows), 'n_converged': sum(r['converged'] for r in rows), 'n_nonfinite_z': int(np.sum(~np.isfinite(zs))),
            'nonconverged': [{k: r[k] for k in ('seed', 't', 'post', 'w', 'cues', 'oracle', 'mean', 'z')} for r in rows if not r['converged']],
            'max_abs_z_finite': float(np.nanmax(np.abs(zs))), 'mean_z_finite': float(np.nanmean(zs)), 'n_abs_z_gt_threshold': int(np.sum(np.abs(zs[np.isfinite(zs)]) > P.Z_POST)),
            'max_rhat': max(r['rhat'] for r in rows), 'min_ess': min(r['ess'] for r in rows), 'max_tau': max(r['tau'] for r in rows),
            'max_abs_zd': max(abs(z) for a in audits for z in a['z_d']), 'min_cos': min((a['cos'] for a in audits if a['g_norm'] >= Q.NORM_FLOOR), default=None),
            'fid_ratio': {c: {s: d_hyb[c][s]/rep['median_d_iid'][c][s] for s in d_hyb[c]} for c in d_hyb}, 'mean_cf_acc': float(np.mean([r['cf_acc'] for r in rows])),
            'modal_steps': [t for t in range(P.T) if t not in st['local_steps']][:200], 'local_steps': st['local_steps']}
    compact = [{k: r[k] for k in ('seed', 't', 'post', 'w', 'cues', 'oracle', 'mean', 'se', 'z', 'rhat', 'ess', 'tau', 'converged', 'cf_acc', 'seconds')} for r in rows]
    with gzip.open(F_ROWS, 'wt') as fh:
        json.dump(compact, fh)
    secs = st['secs']; secs_lost = st['secs_lost']; lost2 = 0.10
    out = {**{k: v for k, v in rep.items()}, 'F4': st['f4'], 'd_hyb': d_hyb, 'dL_hybrid': dL_hyb, 'fidelity': {'pass': fid_pass, 'per_checkpoint': fid_per}, 'audits_hybrid': audits,
           'summary': summ, 'integrity': integrity, 'verdict': verdict, 'retries': st['retries'], 'remote_seconds': secs, 'remote_seconds_lost_retries': secs_lost,
           'cost_usd_upper_modal': C.cost(secs + secs_lost) + lost2, 'cost_usd_upper_cumulative': 4.426144053640582 + lost2 + C.cost(secs + secs_lost),
           'wall_seconds_local_part': time.monotonic() - t0}
    F_OUT.write_text(json.dumps(out, indent=1, default=str))
    import mlflow
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(Q.EXPERIMENT)
    with mlflow.start_run(run_name='p48-long-hybrid') as run:
        mlflow.set_tags({'stage': 'pindaan48-p48', 'execution_tier': 'thrml_simulator', 'device_class': 'remote_simulator+cpu_gpu_simulator', 'verdict': verdict,
                         'semcor_read': 'false', 'pw_eval_read': 'false', 'steps_0_26': 'modal remote_simulator', 'steps_27_99': 'local laptop cpu_gpu_simulator (Pindaan 48c)',
                         'host_move': 'cluster-flip MH is a host move, not native Gibbs'})
        log_contract(mlflow, RunContract('thrml_simulator', 'remote_simulator+cpu_gpu_simulator', 'P48 hybrid IB2 T=100: PT+CF M3 cached sampler vs exact vs 10 IID replicates (steps 0-26 Modal, 27-99 local)',
                     'loss = mean_j A_{S\\j} - A_S; logP~ = sum b s + sum J s s', '{-1,+1} spins; r(h=+1)', 'beta = 1; kappa ladder 1,.7,.5,.35,.25',
                     'gadget PT+CF (fast_pt.pt_cf_cached) 50 warm + 100 segments; IID M=1000 K=10; clip 5 + Adam .01 restored state; T=100 B=16', 48, 'WikiText-2 FIT pw2 (pw4_* only)',
                     '190k train / 10k dev (P38 split)', 'gadget k=2 43 spins, k=1 22 spins', 'one hybrid trajectory per seed; simulator + host CF move; no chip',
                     chain_count=32, burn_in=P.WARM, sample_count=P.N_SEG), {'verdict': verdict})
        mlflow.log_dict(out, 'results.json'); mlflow.log_artifact(str(F_ROWS), 'rows')
        for f_ in ('modal_p48.py', 'run_p48_local.py', 'run_p48.py', 'fast_pt.py'):
            mlflow.log_artifact(str(ROOT/'scripts'/f_), 'source_snapshot')
        print('RUN', run.info.run_id)
    print('VERDICT', verdict, json.dumps({k: v for k, v in summ.items() if k not in ('local_steps', 'modal_steps')}, default=str))


if __name__ == '__main__':
    main()
