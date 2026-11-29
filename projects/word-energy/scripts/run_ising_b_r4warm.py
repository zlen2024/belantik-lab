"""Pindaan 22 (frozen in 0af9e20): R4-warm, IB2 from scratch with prior warm-up on pw3b, scored with the exact R4 evaluator.

Usage (project root, .venv python):
  run_ising_b_r4warm.py train SEED      IB2s-warm: Pindaan 10 recipe on pw3b with the pi gradient x 0 for updates 1-3000 (prior_schedule)
  run_ising_b_r4warm.py r4              train missing seeds, evaluate IB2s-warm vs logged IB2s and B2 (R4 pairs/null/bootstrap), decide
"""
from pathlib import Path
import json, sys, tempfile, time
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.run_ising_corrected_joint import peak_working_set
from scripts.run_ising_b import EXPERIMENT, evaluate, latest_checkpoint
from scripts.run_ising_b_r4 import primary, SEED, TYPES, TEACHER
from scripts.run_sense_b import load
from scripts.build_pseudoword_training_windows import load_v3b
from scripts.validate_pseudoword_auc import MIN_SUPPORT, N_BOOT, N_PERM, auc, sample_pairs, tv_sim
from scripts.validate_pseudoword_v3b import sample_typed
from word_energy.ising.exact_training import _imports
from word_energy.sense_gate_training import BATCH, CLIP, LR, SEEDS
from word_energy.shared_topics_training import UPDATES
from word_energy.prior_schedule import WARM, optimise_sched, clip_rates
from word_energy import ising_selector_b as IBm, sense_mixture_b as Bm
from word_energy.tracking import RunContract, log_contract, sha256_file, tracking_uri

PW_RUN = 'f65d6702dc5e44618f3780a704514fc6'; R4_RUN = '480712b031e54215bdc4f35ef5ac3bce'; STAGE = 'pindaan22'; TIME_LIMIT = 1800


def run_name(seed):
    return f'ising-b-p22-IB2warm-seed{seed}'


def train(seed):
    import platform
    if seed not in SEEDS:
        raise ValueError('seed outside the frozen set')
    jax, jnp, optax = _imports()
    if jax.default_backend() != 'cpu':
        raise ValueError('CPU required')
    started = time.monotonic(); client = MlflowClient(tracking_uri()); data, cfg, stage, n_c, n_q = load(client, PW_RUN)
    if stage != 'r4':
        raise ValueError('pw3b data run expected')
    p0 = IBm.init_params(seed, n_c, n_q, 'IB2')
    p, hist = optimise_sched(IBm.make_functions(), p0, data['train_center'], data['train_cues'], seed, started, WARM, time_limit=TIME_LIMIT)
    params = {k: np.asarray(v) for k, v in p.items()}; secs = time.monotonic() - started
    contract = RunContract('classical', 'cpu_gpu_simulator', 'Pindaan 22 R4-warm: IB2 from scratch, pi frozen for updates 1-3000',
                           'IB: score(c|w,h)=b_c+logsumexp_u[logq_c(u)+(a_w+h kappa_w).u]; loss = leave-one-out held-out-cue CE',
                           'selector h in {-1,+1}; leaf spins {-1,+1}^6', 'beta=1 absorbed', f'exact enumeration; Adam .01 clip 5; {UPDATES} updates batch 128; pi warm-up {WARM}',
                           seed, PW_RUN, 'r4: pw3b 200k PW-TRAIN windows; holdout and SemCor untouched', 'star: selector + k leaf blocks of 6 spins',
                           'classical exact reference; local CPU')
    env = {'jax': jax.__version__, 'optax': optax.__version__, 'numpy': np.__version__, 'python': platform.python_version(), 'platform': platform.platform()}
    mlflow.set_tracking_uri(tracking_uri()); mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name(seed)) as run:
        mlflow.set_tags({'stage': STAGE, 'arm': 'IB2warm', 'seed': str(seed), 'data_run': PW_RUN, 'semcor_read': 'false', 'device_class': 'cpu_gpu_simulator'})
        with tempfile.TemporaryDirectory() as t:
            path = Path(t)/'checkpoint.npz'; np.savez_compressed(path, **params); sha = sha256_file(path); mlflow.log_artifact(str(path), 'results')
        res = {'checkpoint_sha256': sha, 'loss_first_last': [hist[0][0], hist[-1][0]], 'elapsed_seconds': secs, 'peak_working_set_bytes': int(peak_working_set()), **clip_rates(hist)}
        log_contract(mlflow, contract, {'seed': seed, 'data_run': PW_RUN, 'warm': WARM, 'env': env, 'result': res, 'run_complete': True})
        for i in range(49, len(hist), 50):
            mlflow.log_metrics({'train_loss': hist[i][0], 'grad_norm': hist[i][1]}, step=i + 1)
        mlflow.log_dict(res, 'results.json'); mlflow.log_dict({'history': hist}, 'history.json')
        for fpath in (Path(__file__), ROOT/'word_energy/prior_schedule.py', ROOT/'word_energy/ising_selector_b.py'):
            mlflow.log_artifact(str(fpath), 'source_snapshot')
        print(json.dumps({'run': run.info.run_id, 'seed': seed, 'loss': res['loss_first_last'], 'seconds': round(secs, 1)}), flush=True)


def decide_rule(identity_ok, prim_warm, L, U, m):
    if not identity_ok:
        return 'evaluator_mismatch'
    if not prim_warm['pass']:
        return 'warm_breaks_r4'
    if L > 0 and m >= .02:
        return 'warm_helps_r4'
    if U < 0:
        return 'warm_hurts_r4'
    if L > -.03 and U < .03:
        return 'warm_equivalent_r4'
    return 'warm_r4_inconclusive'


def r4():
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); exp = client.get_experiment_by_name(EXPERIMENT)
    done = {r.data.tags['mlflow.runName'] for r in client.search_runs([exp.experiment_id], f"tags.stage = '{STAGE}' and attributes.status = 'FINISHED'")}
    t0 = time.monotonic()
    for s in SEEDS:
        if run_name(s) not in done:
            train(s)
    train_secs = time.monotonic() - t0
    info, D = load_v3b(client); _, _, stage, _, _ = load(client, PW_RUN)
    fB, fI = Bm.make_functions(), IBm.make_functions(); M = {}
    for s in SEEDS:
        M[('B2', s)] = (fB,) + latest_checkpoint(client, exp, TEACHER.format(s), PW_RUN)
        M[('IB2s', s)] = (fI,) + latest_checkpoint(client, exp, f'ising-b-r4-IB2-seed{s}', PW_RUN)
        M[('IB2w', s)] = (fI,) + latest_checkpoint(client, exp, run_name(s), PW_RUN)
    SC = ('B2', 'IB2s', 'IB2w')
    targets = [(p['a'], 'random', p['stratum'], p['a_word']+'/'+p['b_word']) for p in info['pairs']] + \
              [(c['a'], 'control', c['stratum'], c['word']) for c in info['controls']]
    rng = np.random.default_rng(SEED); per = []; store = {}

    def aucs(P, pairs):
        (same, diff), (aa, bb, ab) = pairs; d = tv_sim(P, ab)
        return {'bal': auc(tv_sim(P, same), tv_sim(P, diff)), 'aa': auc(tv_sim(P, aa), d), 'bb': auc(tv_sim(P, bb), d)}
    for t, kind, stratum, label in targets:                               # same order and RNG use as run_ising_b_r4.r4
        ev = np.flatnonzero(D['eval_target'] == t); o = D['eval_origin'][ev]; doc = D['eval_doc'][ev]; sup = [int((o == 0).sum()), int((o == 1).sum())]
        if min(sup) < MIN_SUPPORT:
            per.append({'target': label, 'kind': kind, 'stratum': stratum, 'included': False, 'support': sup}); continue
        pairs = (sample_pairs(o, doc, rng), sample_typed(o, doc, rng)); cen, cq = D['eval_center'][ev], D['eval_cues'][ev]
        Ps = {f'{a}:{s}': evaluate(M[(a, s)][0], M[(a, s)][2], cen, cq)[0] for a in SC for s in SEEDS}
        sc = {k: aucs(P, pairs) for k, P in Ps.items()}; row = {'target': label, 'id': int(t), 'kind': kind, 'stratum': stratum, 'included': True, 'support': sup}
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
            for a, b_ in (('IB2w', 'IB2s'), ('IB2w', 'B2'), ('IB2s', 'B2')):
                dd = np.array([(A[a] - A[b_])[i].mean() for i in idx])
                out[f'{a}-{b_}_{ty}'] = {'mean': float((A[a] - A[b_]).mean()), 'ci95': np.quantile(dd, [.025, .975]).tolist()}
            if ty == 'bal':
                out['targets_auc_gt_.6'] = {a: int((A[a] > .6).sum()) for a in SC}
        summary[f'{g[0]}:{g[1]}'] = out
    rsum = json.loads(Path(client.download_artifacts(R4_RUN, 'results.json')).read_text())['summary']
    mism = [f'{g} {a} {key}' for g in summary for a in ('B2', 'IB2s') for key in ('macro_auc', 'null_mean')
            if abs(summary[g][f'{a}_bal'][key] - rsum[g][f'{a}_bal'][key]) > 1e-12]
    k = 'random:50:50'; pw = primary(summary[k], 'IB2w'); dw = summary[k]['IB2w-IB2s_bal']
    verdict = decide_rule(not mism, pw, dw['ci95'][0], dw['ci95'][1], dw['mean'])
    ce = {a: np.mean([np.concatenate([evaluate(M[(a, s)][0], M[(a, s)][2], D['eval_center'][i:i+20000], D['eval_cues'][i:i+20000])[1]
                                      for i in range(0, len(D['eval_center']), 20000)]) for s in SEEDS], axis=0) for a in ('IB2s', 'IB2w')}
    doc = D['eval_doc']; docs = np.unique(doc); crng = np.random.default_rng(SEED); boots = [docs[crng.integers(len(docs), size=len(docs))] for _ in range(N_BOOT)]
    n_ = np.bincount(doc, minlength=docs.max() + 1); diff = ce['IB2w'] - ce['IB2s']; s_ = np.bincount(doc, weights=diff, minlength=docs.max() + 1)
    ce_desc = {'CE_IB2w_minus_IB2s': {'mean': float(diff.mean()), 'ci95': np.quantile([s_[ix].sum()/n_[ix].sum() for ix in boots], [.025, .975]).tolist()},
               'CE_means': {a: float(v.mean()) for a, v in ce.items()}}
    sig = lambda x: 1/(1 + np.exp(-x)); rtrue = {p['a']: p['r_train'] for p in info['pairs']}; skew = []
    for r in inc:
        if r['kind'] != 'random':
            continue
        maj = max(rtrue[r['id']], 1 - rtrue[r['id']]); e = {}
        for a in ('IB2s', 'IB2w'):
            by = [float(max(sig(M[(a, s)][2]['pi'][r['id']]), 1 - sig(M[(a, s)][2]['pi'][r['id']])) - maj) for s in SEEDS]; e[a] = {'excess_by_seed': by, 'excess_mean': float(np.mean(by))}
        skew.append({'target': r['target'], 'stratum': r['stratum'], **e})
    skew_sum = {st: {a: {'median_excess': float(np.median([x[a]['excess_mean'] for x in skew if x['stratum'] == st])),
                         'n_seed_excess_gt_.2': int(sum(v > .2 for x in skew if x['stratum'] == st for v in x[a]['excess_by_seed']))} for a in ('IB2s', 'IB2w')}
                for st in ('50:50', '70:30', '90:10')}
    clips = {s: {k_: v for k_, v in json.loads(Path(client.download_artifacts(M[('IB2w', s)][1], 'results.json')).read_text()).items() if k_.startswith('clip') or k_ == 'elapsed_seconds'} for s in SEEDS}
    result = {'verdict': verdict, 'identity_mismatches': mism, 'IB2w_primary_50': pw, 'Dw_50': dw, 'summary': summary, 'ce': ce_desc, 'prior_skew': skew_sum,
              'prior_skew_rows': skew, 'clip_and_time': clips, 'train_wall_seconds': train_secs, 'per_target': per,
              'checkpoints': {f'{a}:{s}': v[1] for (a, s), v in M.items()},
              'limits': 'pw3b pseudoword transfer of a synthetic finding; 15 targets in random:50:50; PW-EVAL is development data; classical reference'}
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name='ising-b-p22-r4warm-decision') as run:
        mlflow.set_tags({'stage': STAGE, 'semcor_read': 'false', 'training': 'none', 'verdict': verdict, 'device_class': 'cpu_gpu_simulator'})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'Pindaan 22 R4-warm decision', '1 - TV selector posterior similarity; held-out-cue CE (nats)',
                     'selector h in {-1,+1}; leaf spins {-1,+1}^6; origin labels {0,1}', 'beta=1 absorbed', 'exact enumeration', SEED, PW_RUN,
                     'pw3b 200k PW-TRAIN trained / all PW-EVAL scored; holdout and SemCor untouched', 'star selector + leaf blocks', result['limits']),
                     {'verdict': verdict})
        mlflow.log_dict(result, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id)
        print(json.dumps({'verdict': verdict, 'identity_mismatches': mism, 'IB2w_primary_50': pw, 'Dw_50': dw,
                          'summary': {g: {kk: v for kk, v in s_.items() if kk.endswith('_bal') and ':' not in kk or kk in ('n_targets', 'targets_auc_gt_.6')} for g, s_ in summary.items()},
                          'ce': ce_desc, 'prior_skew': skew_sum, 'clip_and_time': clips}, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        train(int(sys.argv[2]))
    elif sys.argv[1] == 'r4':
        r4()
