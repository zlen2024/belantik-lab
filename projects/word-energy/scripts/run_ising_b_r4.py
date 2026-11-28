"""Pindaan 15 (frozen in 08cc1df): R4 pseudoword teacher-transfer test for IB2-distill.

Usage:
  run_ising_b_r4.py train ARM SEED PW_DATA_RUN   ARM in IB2d0 / M0 / R0 (distill from sense-b-r4-B2-seed{SEED}, then frozen IB recipe)
  run_ising_b_r4.py r4 PW_DATA_RUN [eval-only]   train IB2d0/M0/R0 + IB2s (Pindaan 10 recipe) x seeds 17/29/43, evaluate, decide
Distill at R4 scale: exp-matmul emissions (same maths as ib_emission_logp), 1 restart (key 1000 s), Adam cosine .03 -> .05 x .03, 6000 steps.
  IB2d0: split fit to B2 components; a = (t0+t1)/2; kappa = Pindaan 10 .01 draw; pi = 0.
  M0   : one field per center fitted to the teacher marginal sum_z rho p(c|w,z); a = t; kappa, pi as IB2d0.
  R0   : as IB2d0 with the teacher rotated 90 deg (Pindaan 14 rotate_teacher, r from default_rng(777 + seed)).
Evaluation reproduces Pindaan 9 R4 pairs, null (200 perms) and bootstrap (1000) streams, seed 20261131.
Decision: G = primary(B2); T1 = primary(IB2d0); T2 = paired target-bootstrap LB95 of (IB2d0 - B2) AUC_bal 50:50 > -.03; T3 = not primary(M0).
  not G -> teacher_not_valid; T1 T2 T3 -> ib_transfers_teacher_senses; T1 T2 not T3 -> transfer_not_specific; T1 not T2 -> ib_partial_transfer;
  one part of T1 -> ambiguous; no part -> ib_transfer_fails.   primary(X) = pooled LB95(min-seed AUC - null) > 0 and >= 2/3 seeds > null q97.5.
"""
from pathlib import Path
import json, subprocess, sys, tempfile, time
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.run_ising_corrected_joint import peak_working_set
from scripts.run_ising_b import EXPERIMENT, evaluate, latest_checkpoint, optimise
from scripts.run_ising_b_distill import teacher_targets
from scripts.run_ising_b_rotation import rotate_teacher
from scripts.run_sense_b import UPDATES, load
from scripts.build_pseudoword_training_windows import load_v3b
from scripts.validate_pseudoword_auc import MIN_SUPPORT, N_BOOT, N_PERM, auc, sample_pairs, tv_sim
from scripts.validate_pseudoword_v3b import sample_typed
from word_energy.ising.exact_training import _imports
from word_energy.sense_gate_training import BATCH, CLIP, LR, SEEDS
from word_energy import ising_selector_b as IBm, sense_mixture_b as Bm
from word_energy.star_posterior import pair_products, states
from word_energy.tracking import RunContract, log_contract, sha256_file, tracking_uri

ARMS15 = ('IB2d0', 'M0', 'R0'); SEED = 20261131; FIT_STEPS = 6000; FIT_LR = .03; MARGIN = .03; TYPES = ('bal', 'aa', 'bb')
RUN_LIMIT_S = 7200; MEM_LIMIT = 2*1024**3; TEACHER = 'sense-b-r4-B2-seed{}'; B1W = 'sense-b-r4-B1w-seed{}'


def emission_logp_mm(p):
    """log p_IB(c | t) for p['t'] (N, Z, 6) via max-shifted exp-matmul (exactly ib_emission_logp, memory O(N Z V))."""
    jax, jnp, _ = _imports(); lse = jax.scipy.special.logsumexp
    S = jnp.asarray(states(IBm.D), dtype=jnp.float64); P = jnp.asarray(pair_products(IBm.D), dtype=jnp.float64)
    L = (2.5*jnp.tanh(p['biases']))@S.T + (2*jnp.tanh(p['internal']))@P.T; lq = L - lse(L, axis=1, keepdims=True)
    TS = jnp.einsum('wzd,ud->wzu', p['t'], S); mq = lq.max(1, keepdims=True); mt = TS.max(-1, keepdims=True)
    F = jnp.log(jnp.einsum('vu,wzu->wzv', jnp.exp(lq - mq), jnp.exp(TS - mt))) + mq[:, 0][None, None, :] + mt
    sc = F + p['b'][None, None, :]; return sc - lse(sc, axis=-1, keepdims=True)


def objective(p, lt, w):
    _, jnp, _ = _imports(); return (w*(jnp.exp(lt)*(lt - emission_logp_mm(p))).sum(-1)).sum(-1).mean()


def marginal_targets(b2):
    lt, w = teacher_targets(b2); m = lt.max(1, keepdims=True)
    lm = m + np.log((w[:, :, None]*np.exp(lt - m)).sum(1, keepdims=True)); return lm, np.ones((lt.shape[0], 1))


def fit(lt, w, seed, steps=FIT_STEPS):
    jax, jnp, optax = _imports(); n_c, Z, V = lt.shape; LT, W = jnp.asarray(lt), jnp.asarray(w); k = jax.random.split(jax.random.key(1000*seed), 3)
    p = {'biases': .1*jax.random.normal(k[0], (V, IBm.D), dtype=jnp.float64), 'internal': .1*jax.random.normal(k[1], (V, IBm.D*(IBm.D - 1)//2), dtype=jnp.float64),
         'b': jnp.zeros(V, dtype=jnp.float64), 't': jax.random.normal(k[2], (n_c, Z, IBm.D), dtype=jnp.float64)}
    opt = optax.adam(optax.cosine_decay_schedule(FIT_LR, steps, .05)); st = opt.init(p)

    @jax.jit
    def step(p, st):
        v, g = jax.value_and_grad(objective)(p, LT, W); u, st = opt.update(g, st, p); return optax.apply_updates(p, u), st, v
    for _ in range(steps):
        p, st, v = step(p, st)
    return {k_: np.asarray(x) for k_, x in p.items()}, float(objective(p, LT, W))


def arm_targets(arm, b2, seed):
    if arm == 'IB2d0':
        return teacher_targets(b2)
    if arm == 'R0':
        return teacher_targets(rotate_teacher(b2, 90, seed))
    if arm == 'M0':
        return marginal_targets(b2)
    raise ValueError(arm)


def init_from_fit(fitp, seed, n_c, n_q):
    """IB2 parameters: a = mean of the fitted fields over components; kappa = Pindaan 10 .01 draw; pi = 0."""
    _, jnp, _ = _imports(); t = np.asarray(fitp['t'])
    return {'biases': jnp.asarray(fitp['biases']), 'internal': jnp.asarray(fitp['internal']), 'b': jnp.asarray(fitp['b']), 'a': jnp.asarray(t.mean(1)),
            'kappa': jnp.asarray(np.asarray(IBm.init_params(seed, n_c, n_q, 'IB2')['kappa'])), 'pi': jnp.zeros(n_c, dtype=jnp.float64)}


def train(arm, seed, pw_run):
    if arm not in ARMS15 or seed not in SEEDS:
        raise ValueError('arm or seed outside the frozen set')
    jax, jnp, optax = _imports()
    if jax.default_backend() != 'cpu':
        raise ValueError('CPU required')
    started = time.monotonic(); client = MlflowClient(tracking_uri()); data, cfg, stage, n_c, n_q = load(client, pw_run)
    if stage != 'r4':
        raise ValueError('Pindaan 15 needs the pw3b data run')
    exp = client.get_experiment_by_name(EXPERIMENT); t_run, b2 = latest_checkpoint(client, exp, TEACHER.format(seed), pw_run)
    t_cost = json.loads(Path(client.download_artifacts(t_run, 'results.json')).read_text()).get('elapsed_seconds')
    lt, w = arm_targets(arm, b2, seed); fitp, obj = fit(lt, w, seed); fit_s = time.monotonic() - started
    if peak_working_set() > MEM_LIMIT or fit_s > RUN_LIMIT_S:
        raise RuntimeError('compute budget exceeded during distill fit')
    f = IBm.make_functions(); center, cues = data['train_center'], data['train_cues']; p0 = init_from_fit(fitp, seed, n_c, n_q)
    t1 = time.monotonic(); p, hist = optimise(f, p0, center, cues, seed, t1); ib_s = time.monotonic() - t1
    if peak_working_set() > MEM_LIMIT or time.monotonic() - started > RUN_LIMIT_S:
        raise RuntimeError('compute budget exceeded')
    config = {'arm': arm, 'seed': seed, 'data_run': pw_run, 'stage': stage, 'teacher_run': t_run, 'distill': {'steps': FIT_STEPS, 'lr': FIT_LR, 'restarts': 1,
              'objective': obj, 'components': int(lt.shape[1])}, 'updates': UPDATES, 'batch': BATCH, 'lr': LR, 'clip': CLIP,
              'cost_seconds': {'teacher_training': t_cost, 'distill_fit': fit_s, 'ib_training': ib_s}, 'semcor_read': False,
              'versions': {'jax': jax.__version__, 'optax': optax.__version__, 'numpy': np.__version__}}
    contract = RunContract('classical', 'cpu_gpu_simulator', f'Ising selector B arm {arm} (Pindaan 15 R4, distilled from label-free B2)',
                           'IB: score(c|w,h)=b_c+logsumexp_u[logq_c(u)+(a_w+h kappa_w).u], E_j=-(a+h kappa).u-L_c(u) (lower = more compatible); loss = LOO held-out-cue CE',
                           'selector h in {-1,+1}; leaf spins {-1,+1}^6', 'beta=1 absorbed', 'exact enumeration of 2 x 64 states per cue; distill fit then Adam .01 clip 5',
                           seed, pw_run, 'pw3b 200k PW-TRAIN; teacher B2 parameters only; holdout and SemCor untouched',
                           'star: selector + k leaf blocks of 6 spins', 'classical exact reference; trained with a classical B2 teacher; PW-EVAL is development data')
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f'ising-b-r4-{arm}-seed{seed}') as run:
        mlflow.set_tags({'stage': 'pindaan15-r4', 'arm': arm, 'seed': str(seed), 'data_run': pw_run, 'semcor_read': 'false', 'teacher_run': t_run,
                         'trained_with_classical_teacher': 'true'})
        log_contract(mlflow, contract, config)
        with tempfile.TemporaryDirectory() as t:
            path = Path(t)/'checkpoint.npz'; np.savez_compressed(path, **{k: np.asarray(x) for k, x in p.items()}); sha = sha256_file(path); mlflow.log_artifact(str(path), 'results')
        res = {'checkpoint_sha256': sha, 'cost_seconds': config['cost_seconds'], 'loss_last100_mean': float(np.mean([h[0] for h in hist[-100:]])), 'elapsed_seconds': time.monotonic() - started,
               'peak_working_set_bytes': int(peak_working_set())}
        config.update(result=res, run_complete=True); log_contract(mlflow, contract, config)
        mlflow.log_dict(res, 'results.json'); mlflow.log_dict({'history': hist}, 'history.json')
        for fpath in (Path(__file__), ROOT/'scripts/run_ising_b.py', ROOT/'scripts/run_ising_b_distill.py', ROOT/'word_energy/ising_selector_b.py'):
            mlflow.log_artifact(str(fpath), 'source_snapshot')
        print(json.dumps({'run': run.info.run_id, 'arm': arm, 'seed': seed, 'distill_objective': obj, 'cost': config['cost_seconds']}), flush=True)


def primary(summary_group, key):
    pooled = summary_group[f'{key}_bal']['minus_null_ci95'][0] > 0
    seeds = sum(summary_group[f'{key}:{s}_bal']['above_null'] for s in SEEDS)
    return {'pooled_lb_gt_0': bool(pooled), 'seeds_above_null': int(seeds), 'pass': bool(pooled and seeds >= 2), 'any': bool(pooled or seeds >= 2)}


def decide(G, T1, T2_lb, T3_m0):
    if not G['pass']:
        return 'teacher_not_valid'
    if T1['pass']:
        if T2_lb > -MARGIN:
            return 'ib_transfers_teacher_senses' if not T3_m0['pass'] else 'transfer_not_specific'
        return 'ib_partial_transfer'
    return 'ambiguous' if T1['any'] else 'ib_transfer_fails'


def r4(pw_run, do_train=True):
    if do_train:
        for seed in SEEDS:
            for arm in ARMS15:
                if subprocess.call([sys.executable, str(Path(__file__)), 'train', arm, str(seed), pw_run], cwd=ROOT):
                    raise SystemExit(f'training failed {arm} {seed}')
            if subprocess.call([sys.executable, str(ROOT/'scripts/run_ising_b.py'), 'train', 'IB2', str(seed), pw_run], cwd=ROOT):
                raise SystemExit(f'training failed IB2s {seed}')
    _, jnp, _ = _imports(); mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); exp = client.get_experiment_by_name(EXPERIMENT)
    info, D = load_v3b(client); pw, _, stage, _, _ = load(client, pw_run)
    if stage != 'r4':
        raise ValueError('R4 needs the pw3b data run')
    fB, fI = Bm.make_functions(), IBm.make_functions(); M = {}
    for s in SEEDS:
        M[('B2', s)] = (fB,) + latest_checkpoint(client, exp, TEACHER.format(s), pw_run)
        M[('B1w', s)] = (fB,) + latest_checkpoint(client, exp, B1W.format(s), pw_run)
        M[('IB2s', s)] = (fI,) + latest_checkpoint(client, exp, f'ising-b-r4-IB2-seed{s}', pw_run)
        for a in ARMS15:
            M[(a, s)] = (fI,) + latest_checkpoint(client, exp, f'ising-b-r4-{a}-seed{s}', pw_run)
    SC = ('B2', 'IB2d0', 'M0', 'R0', 'IB2s')
    targets = [(p['a'], 'random', p['stratum'], p['a_word']+'/'+p['b_word']) for p in info['pairs']] + \
              [(c['a'], 'control', c['stratum'], c['word']) for c in info['controls']]
    rng = np.random.default_rng(SEED); per = []; store = {}

    def aucs(P, pairs):
        (same, diff), (aa, bb, ab) = pairs; d = tv_sim(P, ab)
        return {'bal': auc(tv_sim(P, same), tv_sim(P, diff)), 'aa': auc(tv_sim(P, aa), d), 'bb': auc(tv_sim(P, bb), d)}
    for t, kind, stratum, label in targets:                               # same order and RNG use as evaluate_sense_b_r4.py
        ev = np.flatnonzero(D['eval_target'] == t); o = D['eval_origin'][ev]; doc = D['eval_doc'][ev]; sup = [int((o == 0).sum()), int((o == 1).sum())]
        if min(sup) < MIN_SUPPORT:
            per.append({'target': label, 'kind': kind, 'stratum': stratum, 'included': False, 'support': sup}); continue
        pairs = (sample_pairs(o, doc, rng), sample_typed(o, doc, rng)); cen, cq = D['eval_center'][ev], D['eval_cues'][ev]
        Ps = {f'{a}:{s}': evaluate(M[(a, s)][0], M[(a, s)][2], cen, cq)[0] for a in SC for s in SEEDS}
        sc = {k: aucs(P, pairs) for k, P in Ps.items()}; row = {'target': label, 'kind': kind, 'stratum': stratum, 'included': True, 'support': sup}
        for ty in TYPES:
            for a in SC:
                row[f'auc_{a}_{ty}_by_seed'] = [sc[f'{a}:{s}'][ty] for s in SEEDS]; row[f'auc_{a}_{ty}'] = float(np.mean(row[f'auc_{a}_{ty}_by_seed']))
        per.append(row); store[label] = (Ps, o, doc)
    inc = [r for r in per if r['included']]; groups = sorted({(r['kind'], r['stratum']) for r in inc})
    nkeys = list(SC) + [f'{a}:{s}' for a in SC for s in SEEDS]
    prng = np.random.default_rng(SEED); null = {(g, ty, k): [] for g in groups for ty in TYPES for k in nkeys}
    for _ in range(N_PERM):
        vals = {k: [] for k in null}
        for r in inc:
            Ps, o, doc = store[r['target']]; op = prng.permutation(o); pairs = (sample_pairs(op, doc, prng), sample_typed(op, doc, prng))
            if min(len(pairs[0][0]), len(pairs[0][1]), len(pairs[1][0])) == 0:
                continue
            sc = {k: aucs(P, pairs) for k, P in Ps.items()}; g = (r['kind'], r['stratum'])
            for ty in TYPES:
                for a in SC:
                    vals[(g, ty, a)].append(np.mean([sc[f'{a}:{s}'][ty] for s in SEEDS]))
                    for s in SEEDS:
                        vals[(g, ty, f'{a}:{s}')].append(sc[f'{a}:{s}'][ty])
        for k in vals:
            null[k].append(float(np.mean(vals[k])))
    brng = np.random.default_rng(SEED); summary = {}
    for g in groups:
        rs = [r for r in inc if (r['kind'], r['stratum']) == g]; idx = [brng.integers(len(rs), size=len(rs)) for _ in range(N_BOOT)]; out = {'n_targets': len(rs)}
        for ty in TYPES:
            A = {a: np.array([r[f'auc_{a}_{ty}'] for r in rs]) for a in SC}
            for a in SC:
                nm = float(np.mean(null[(g, ty, a)])); b = np.array([A[a][i].mean() for i in idx])
                out[f'{a}_{ty}'] = {'macro_auc': float(A[a].mean()), 'null_mean': nm, 'minus_null_ci95': (np.quantile(b, [.025, .975]) - nm).tolist()}
                for s_i, s in enumerate(SEEDS):
                    m = float(np.mean([r[f'auc_{a}_{ty}_by_seed'][s_i] for r in rs])); q = float(np.quantile(null[(g, ty, f'{a}:{s}')], .975))
                    out[f'{a}:{s}_{ty}'] = {'macro_auc': m, 'null_q975': q, 'above_null': bool(m > q)}
            for a, b_ in (('IB2d0', 'B2'), ('IB2d0', 'M0'), ('IB2d0', 'R0'), ('IB2d0', 'IB2s'), ('M0', 'B2'), ('IB2s', 'B2')):
                dd = np.array([(A[a] - A[b_])[i].mean() for i in idx])
                out[f'{a}-{b_}_{ty}'] = {'mean': float((A[a] - A[b_]).mean()), 'ci95': np.quantile(dd, [.025, .975]).tolist()}
            if ty == 'bal':
                tt, ss = A['B2'] > .6, A['IB2d0'] > .6
                out['targets_auc_gt_.6'] = {'teacher': int(tt.sum()), 'student': int(ss.sum()), 'both': int((tt & ss).sum()), 'student_only': int((ss & ~tt).sum())}
                at, as_ = float(A['B2'].mean()), float(A['IB2d0'].mean()); out['ratio_excess_over_chance'] = (as_ - .5)/(at - .5) if at - .5 > .02 else None
        summary[f'{g[0]}:{g[1]}'] = out
    ref = client.search_runs([exp.experiment_id], "tags.mlflow.runName = 'sense-b-r4-pseudoword' and attributes.status = 'FINISHED'", order_by=['start_time DESC'])[0]
    rsum = json.loads(Path(client.download_artifacts(ref.info.run_id, 'results.json')).read_text())['summary']
    for g in summary:                                                     # identity check: same pairs, null and bootstrap as Pindaan 9 R4
        for key in ('macro_auc', 'null_mean'):
            if abs(summary[g]['B2_bal'][key] - rsum[g]['B2_bal'][key]) > 1e-12:
                raise SystemExit(f'evaluator does not reproduce Pindaan 9 R4 for {g} {key}')
    k = 'random:50:50'; G = primary(summary[k], 'B2'); T1 = primary(summary[k], 'IB2d0'); T2 = summary[k]['IB2d0-B2_bal']['ci95'][0]; T3m = primary(summary[k], 'M0')
    verdict = decide(G, T1, T2, T3m)
    # descriptive: held-out-cue CE on all PW-EVAL windows (article bootstrap)
    ce = {}
    for a in ('B2', 'B1w', 'IB2d0', 'M0', 'IB2s'):
        ce[a] = np.mean([np.concatenate([evaluate(M[(a, s)][0], M[(a, s)][2], D['eval_center'][i:i+20000], D['eval_cues'][i:i+20000])[1]
                                         for i in range(0, len(D['eval_center']), 20000)]) for s in SEEDS], axis=0)
    doc = D['eval_doc']; docs = np.unique(doc); crng = np.random.default_rng(SEED); boots = [docs[crng.integers(len(docs), size=len(docs))] for _ in range(N_BOOT)]
    n_ = np.bincount(doc, minlength=docs.max() + 1); ce_desc = {}
    for a in ('B2', 'B1w', 'M0', 'IB2s'):
        diff = ce[a] - ce['IB2d0']; s_ = np.bincount(doc, weights=diff, minlength=docs.max() + 1)
        ce_desc[f'CE_{a}_minus_IB2d0'] = {'mean': float(diff.mean()), 'ci95': np.quantile([s_[ix].sum()/n_[ix].sum() for ix in boots], [.025, .975]).tolist()}
    ce_desc['CE_means'] = {a: float(v.mean()) for a, v in ce.items()}
    costs = {f'{a}:{s}': json.loads(Path(client.download_artifacts(M[(a, s)][1], 'results.json')).read_text()).get('cost_seconds') for a in ARMS15 for s in SEEDS}
    result = {'pw_data_run': pw_run, 'teacher_valid_G': G, 'T1_student_primary': T1, 'T2_IB2d0_minus_B2_lb95': T2, 'M0_primary': T3m, 'verdict': verdict,
              'summary': summary, 'ce': ce_desc, 'per_target': per, 'checkpoints': {f'{a}:{s}': v[1] for (a, s), v in M.items()}, 'costs_from_params': costs,
              'limits': 'teacher-transfer test only; classical teacher required; merged V3b corpus, 200k training windows; PW-EVAL is development data; classical reference'}
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name='ising-b-r4-pindaan15') as run:
        mlflow.set_tags({'stage': 'pindaan15-r4', 'semcor_read': 'false', 'training': 'none', 'verdict': verdict, 'trained_with_classical_teacher': 'true'})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'Pindaan 15 R4: IB2-distill pseudoword teacher transfer',
                     '1 - TV selector posterior similarity; held-out-cue CE (nats)', 'selector h in {-1,+1}; leaf spins {-1,+1}^6; origin labels {0,1}', 'beta=1 absorbed',
                     'exact enumeration', SEED, pw_run, 'pw3b 200k PW-TRAIN trained / all PW-EVAL scored; holdout and SemCor untouched', 'star selector + leaf blocks',
                     result['limits']), {'verdict': verdict, 'G': G, 'T1': T1, 'T2_lb': T2, 'M0': T3m})
        mlflow.log_dict(result, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id); print(json.dumps({'verdict': verdict, 'G': G, 'T1': T1, 'T2_lb': T2, 'M0': T3m, 'summary_50': summary.get(k), 'ce': ce_desc}, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        train(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif sys.argv[1] == 'r4':
        r4(sys.argv[2], do_train=sys.argv[3:] != ['eval-only'])
