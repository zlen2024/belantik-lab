"""Pindaan 49 / P49 (spec frozen in commit 543290f): descriptive extro-sim L4 probe continuing the P48 trajectory from step 27.
  .venv/Scripts/python scripts/xtr_p49.py --local-check     # hand Adam vs optax + one local step through the job function (no cloud)
  .venv/Scripts/python scripts/xtr_p49.py --submit          # one l4 job, self-stop 500 s, hard timeout 560 s (<= USD 0.19)
Same minibatches, keys (key(48) folded with (seed, t, pi)), sampler (fast_pt.pt_cf_cached, warm 50, N_SEG 100) and audits as P48.
The sandbox has no optax: clip_by_global_norm(5) + Adam(.01) is written by hand (checked against optax locally) and an optax stub
providing apply_updates is injected before the project modules import it.
"""
from pathlib import Path
import json, os, pickle, sys, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))

SPEC = '543290f'; T0, T_END = 27, 100; BUDGET_S, TIMEOUT_S = 500., 560; RATE_L4 = 4*0.000013755 + 0.0002331 + 16*0.000002331
CLIP, LR, B1, B2, EPS = 5., .01, .9, .999, 1e-8


def hand_adam(g, mu, nu, count):
    """optax.chain(clip_by_global_norm(CLIP), adam(LR)) for dict pytrees of numpy/jax arrays. Returns (updates, mu, nu, count)."""
    gn = float(np.sqrt(sum(float(np.sum(np.asarray(v, np.float64)**2)) for v in g.values())))
    g = {k: (np.asarray(v, np.float64) if gn < CLIP else np.asarray(v, np.float64)/gn*CLIP) for k, v in g.items()}
    count = count + 1
    mu = {k: B1*np.asarray(mu[k], np.float64) + (1 - B1)*g[k] for k in g}; nu = {k: B2*np.asarray(nu[k], np.float64) + (1 - B2)*g[k]**2 for k in g}
    up = {k: -LR*(mu[k]/(1 - B1**count))/(np.sqrt(nu[k]/(1 - B2**count)) + EPS) for k in g}
    return up, mu, nu, count


def _optax_stub():
    import types, jax
    m = types.ModuleType('optax'); m.apply_updates = lambda p, u: jax.tree_util.tree_map(lambda a, b: a + b, p, u); return m


def continue_job(payload, budget_s=BUDGET_S, force_stub=False):
    """Runs inside the sandbox (or locally for the check). Continues the P48 trajectory step by step until the time budget."""
    t_start = time.monotonic()
    try:
        if force_stub:
            raise ImportError
        import optax  # noqa: F401
        stub = False
    except ImportError:
        sys.modules['optax'] = _optax_stub(); stub = True
    import jax, thrml
    from scripts import run_p38 as Q, run_p48 as P
    host = Q.Host(); dirs = None; out_rows, audits, step_s, info = [], [], [], {}
    info = {'jax': jax.__version__, 'thrml': getattr(thrml, '__version__', '?'), 'devices': [str(d) for d in jax.devices()], 'optax_stub': stub,
            'x64': bool(jax.config.read('jax_enable_x64')), 'import_s': time.monotonic() - t_start}
    Ps = {s: host.P(v) for s, v in payload['Ps'].items()}; adam = payload['adam']; t = payload['t0']; partial = []
    while t < payload['t_end'] and not partial:
        el = time.monotonic() - t_start
        if el + (step_s[-1] if step_s else 0.) > budget_s:
            break
        t1 = time.monotonic(); step_rows = []
        for s in payload['seeds']:
            b = payload['batches'][(s, t)]; th = {k: np.asarray(v) for k, v in Ps[s].items()}
            for n_i, (w, c2) in enumerate(b['wins']):
                for j, S in enumerate(Q.subsets(c2)):
                    if time.monotonic() - t_start > budget_s:          # never run into the hard timeout: return the partial step (no update)
                        partial = step_rows; break
                    pi = 3*n_i + j; r = P.pt_post_fast(th, w, S, (48, s, t, pi), n=P.N_SEG, warm=P.WARM); r.update({'seed': s, 't': t, 'post': pi}); step_rows.append(r)
                if partial:
                    break
            if partial:
                break
            if dirs is None:
                dirs = P.directions(Q.flat(Ps[s]).size)
            rr = sorted([x for x in step_rows if x['seed'] == s], key=lambda x: x['post'])
            rh = np.array([x['mean'] for x in rr]); se = np.array([x['se'] for x in rr]); ws, us = b['ws'], b['us']; r_ex = host.r_exact(Ps[s], ws, us)
            audits.append(Q.audit(host, Ps[s], ws, us, Q.coef(P.B), r_ex, rh, se, dirs) | {'seed': s, 't': t})
            g = host.grad(Ps[s], ws, us, rh, Q.coef(P.B)); a = adam[s]
            up, a['mu'], a['nu'], a['count'] = hand_adam(g, a['mu'], a['nu'], a['count'])
            Ps[s] = host.P({k: np.asarray(Ps[s][k], np.float64) + up[k] for k in Ps[s]})
        out_rows += [{k: r[k] for k in ('seed', 't', 'post', 'w', 'cues', 'oracle', 'mean', 'se', 'z', 'rhat', 'ess', 'tau', 'converged', 'cf_acc', 'seconds')} for r in step_rows]
        step_s.append(time.monotonic() - t1); t += 1
        try:
            extropic_report(step=t, step_s=round(step_s[-1], 1), elapsed=round(time.monotonic() - t_start, 1))  # noqa: F821 (sandbox builtin)
        except NameError:
            pass
        print('STEP', t - 1, 'seconds', round(step_s[-1], 1), 'converged', sum(r['converged'] for r in step_rows), '/', len(step_rows), flush=True)
    keep = ('seed', 't', 'post', 'w', 'cues', 'oracle', 'mean', 'se', 'z', 'rhat', 'ess', 'tau', 'converged', 'cf_acc', 'seconds')
    return {'info': info, 'partial_step_rows': [{k: r[k] for k in keep} for r in partial], 'steps_done': len(step_s), 't_next': t, 'step_seconds': step_s, 'rows': out_rows, 'audits': audits,
            'Ps': {s: {k: np.asarray(v) for k, v in p.items()} for s, p in Ps.items()}, 'adam': adam, 'elapsed_s': time.monotonic() - t_start}


def build_payload():
    from word_energy.ising.exact_training import _imports
    _imports()                                                   # float64 on BEFORE unpickling the saved jax Adam state
    from scripts import run_p38 as Q, run_p48 as P
    st = pickle.load(open(ROOT/'.p48_state'/'step.pkl', 'rb')); assert st['t_next'] == T0, st['t_next']
    D, _ = Q.load_pw4(); d, _ = Q.make_pw2(D); ntr = len(d['train_center']); batches = {}
    for s in P.SEEDS:
        for t in range(T0, T_END):
            idx, ws, us = P.batch_rows(d, ntr, s, t)
            batches[(s, t)] = {'wins': [(int(d['train_center'][i]), [int(x) for x in d['train_cues'][i][:2]]) for i in idx], 'ws': np.asarray(ws), 'us': np.asarray(us)}
    adam = {s: {'mu': {k: np.asarray(v) for k, v in st['sts'][s][1][0].mu.items()}, 'nu': {k: np.asarray(v) for k, v in st['sts'][s][1][0].nu.items()},
                'count': int(st['sts'][s][1][0].count)} for s in P.SEEDS}
    return {'spec': SPEC, 'seeds': list(P.SEEDS), 't0': T0, 't_end': T_END, 'Ps': st['Ps'], 'adam': adam, 'batches': batches}, st


def check_adam(st):
    """hand_adam vs optax on the saved P48 state with a random gradient: max |update diff|."""
    from word_energy.ising.exact_training import _imports
    _, _, optax = _imports()                                     # enables float64 exactly as in the real runs
    opt = optax.chain(optax.clip_by_global_norm(CLIP), optax.adam(LR)); s = 17; p = st['Ps'][s]; rng = np.random.default_rng(49); worst = 0.
    for scale in (1e-3, 10.):                                    # below and above the clip threshold
        g = {k: rng.normal(size=np.shape(v))*scale for k, v in p.items()}
        u_ref, _ = opt.update(g, st['sts'][s], p); a = st['sts'][s][1][0]
        u, _, _, _ = hand_adam(g, a.mu, a.nu, int(a.count)); worst = max(worst, max(float(np.abs(np.asarray(u_ref[k]) - u[k]).max()) for k in p))
    return worst


def main():
    payload, st = build_payload(); adam_diff = check_adam(st); print('ADAM max|diff|', adam_diff, flush=True); assert adam_diff <= 1e-12
    if '--local-check' in sys.argv:
        out = continue_job(payload, budget_s=1., force_stub=True)
        print('LOCAL', json.dumps({'info': out['info'], 'steps': out['steps_done'], 'step_s': out['step_seconds'], 'conv': sum(r['converged'] for r in out['rows']),
              'max_z': max(abs(r['z']) for r in out['rows']), 'max_zd': max(abs(z) for a in out['audits'] for z in a['z_d'])}, default=str), flush=True)
        (ROOT/'.p49_local.json').write_text(json.dumps({'adam_diff': adam_diff, 'out': {k: v for k, v in out.items() if k not in ('Ps', 'adam')}}, default=str))
        return
    if '--submit' in sys.argv:
        import cloudpickle, extro_sim as xtr, scripts, word_energy
        cloudpickle.register_pickle_by_value(scripts); cloudpickle.register_pickle_by_value(word_energy)
        job_fn = xtr.job(tier='l4', timeout_s=TIMEOUT_S)(continue_job)
        t0 = time.monotonic(); job = job_fn.submit(payload); print('JOB', job.id, flush=True)
        try:
            out = job.result(); err = None
        except Exception as e:                                   # record whatever happened; logs are fetched below
            out, err = None, f'{type(e).__name__}: {e}'
        view = job.refresh(); charged = float(view.get('charged_total') or 0.)
        logs = job.logs('stdout'); print(logs[-3000:], flush=True)
        res = {'spec': SPEC, 'job_id': job.id, 'status': view.get('status'), 'charged_total_usd': charged, 'error': err, 'wall_local_s': time.monotonic() - t0,
               'adam_diff': adam_diff}
        if out is not None:
            res.update({k: v for k, v in out.items() if k not in ('Ps', 'adam')})
            rows = out['rows']; res['summary'] = {
                'steps_done': out['steps_done'], 'posteriors': len(rows), 'converged': sum(r['converged'] for r in rows),
                'max_abs_z': max((abs(r['z']) for r in rows if np.isfinite(r['z'])), default=None), 'n_nonfinite_z': sum(not np.isfinite(r['z']) for r in rows),
                'max_abs_zd': max((abs(z) for a in out['audits'] for z in a['z_d']), default=None), 'min_cos': min((a['cos'] for a in out['audits']), default=None),
                'mean_step_s': float(np.mean(out['step_seconds'])) if out['step_seconds'] else None,
                'mean_post_s': float(np.mean([r['seconds'] for r in rows])) if rows else None,
                'usd_per_step': charged/out['steps_done'] if out['steps_done'] else None}
            pickle.dump({'Ps': out['Ps'], 'adam': out['adam'], 't_next': out['t_next']}, open(ROOT/'.p48_state'/'p49_xtr_state.pkl', 'wb'))
        (ROOT/'.p49_results.json').write_text(json.dumps(res, indent=1, default=str))
        import mlflow
        from word_energy.tracking import RunContract, log_contract, tracking_uri
        mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(Q_EXPERIMENT())
        with mlflow.start_run(run_name='p49-extrosim-probe') as run:
            mlflow.set_tags({'stage': 'pindaan49-p49', 'execution_tier': 'thrml_simulator', 'device_class': 'remote_simulator', 'backend': 'extro-sim l4',
                             'semcor_read': 'false', 'pw_eval_read': 'false', 'extro_job_id': job.id, 'status': str(view.get('status'))})
            log_contract(mlflow, RunContract('thrml_simulator', 'remote_simulator', 'P49 descriptive extro-sim L4 probe: continue P48 trajectory from step 27 within USD 0.2',
                         'loss = mean_j A_{S\\j} - A_S; logP~ = sum b s + sum J s s', '{-1,+1} spins; r(h=+1)', 'beta = 1; kappa ladder 1,.7,.5,.35,.25',
                         'gadget PT+CF (fast_pt.pt_cf_cached) 50 warm + 100 segments; hand-written clip 5 + Adam .01', 48, 'WikiText-2 FIT pw2 (pw4_* only)', '190k train / 10k dev (P38 split)',
                         'gadget k=2 43 spins, k=1 22 spins', 'descriptive probe; extro-sim is a remote simulator, not a chip; sandbox jax/thrml versions may differ',
                         chain_count=32, burn_in=50, sample_count=100), {'charged_total_usd': charged})
            mlflow.log_dict(res, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
            print('RUN', run.info.run_id)
        print('P49', json.dumps({k: res.get(k) for k in ('job_id', 'status', 'charged_total_usd', 'error', 'summary', 'info')}, default=str))


def Q_EXPERIMENT():
    from scripts import run_p38 as Q
    return Q.EXPERIMENT


if __name__ == '__main__':
    main()
