"""Pindaan 9 R4: model B on the V3b pseudoword corpus, against K=2 k-means controls and Du-f (A2).

Usage: evaluate_sense_b_r4.py PW_DATA_RUN [eval-only]
Frozen spec (Pindaan 9 §9.3-9.4, commit c1ec606; operational details below committed before any R4 run):
  training : sense-b-r4-{B2,B1,B1w}-seed{17,29,43} on PW_DATA_RUN (pw3b, 200k PW-TRAIN windows) via run_sense_b.py.
  targets  : V3b random pairs and controls; all PW-EVAL occurrences (merged corpus of run de1e0710).
  readout  : B posterior r(z | a, all cues), similarity 1 - TV.  Du-f: exact 64-state posterior of pw3b-Duf (A2).
  controls : K=2 spherical k-means (kappa 10) with a per-target RNG SeedSequence([20261131, target_id]) independent of
             labels; 'k2_full' = PPMI-SVD and centroids from all merged PW-TRAIN windows; 'k2_exp' = PPMI-SVD and centroids
             from the 200k training subsample only (exposure-matched). Centroid fitting uses windows whose center is the
             target id (unsupervised; no labels).
  pairs    : one draw per target (seed 20261131), bal + aa/bb/ab, reused by every scorer.
  null     : 200 within-target label permutations (seed 20261131), pairs resampled, every scorer rescored.
  bootstrap: 1,000 target resamples within group (seed 20261131).
  B_primary: (pooled) lower 95% bound of mean-over-seeds B2 AUC_bal(50:50) - null > 0, AND (per seed) macro AUC_bal(50:50)
             of that seed > its permutation-null 97.5% quantile in >= 2/3 seeds.
  B_pred   : PW-EVAL held-out-cue CE over ALL PW-EVAL windows, mean of 3 seeds per window; article bootstrap (1,000, seed
             20261131) of CE(B1w) - CE(B2): lower bound > 0. Also reported on target windows only (descriptive).
  descriptive: in-scope cells (70:30 bal, bb; 90:10 bb), B2 - k2_full, B2 - k2_exp, B2 - Duf (paired, target bootstrap),
             component usage and selector-off CE on target windows.
  verdict  : R3 pass (run 0774e3697d4a42f1ac55493b0ea89823) required.
             both B_primary parts true            -> b_separates_senses
             exactly one part true                 -> ambiguous (critic)
             neither                               -> b_fails_on_text (critic; candidate C)
No SemCor or holdout article is read. CPU classical reference; no THRML, Torx or hardware.
"""
from pathlib import Path
import json, subprocess, sys
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.audit_text8_canonical_evaluator import artifact_dir
from scripts.build_pseudoword_fixture import ppmi_vectors
from scripts.build_pseudoword_training_windows import load_v3b
from scripts.evaluate_pseudoword_models import posterior as ising_posterior
from scripts.audit_sense_gate_measurement import latest as latest_ising
from scripts.run_sense_b import eval_model, latest_checkpoint, load
from scripts.validate_pseudoword_auc import KAPPA, MIN_SUPPORT, N_BOOT, N_PERM, auc, ctx, kmeans2, sample_pairs, tv_sim
from scripts.validate_pseudoword_v3b import sample_typed
from word_energy.ising.exact_training import _imports
from word_energy.sense_gate_training import SEEDS
from word_energy.sense_mixture_b import ARMS_B, make_functions
from word_energy.tracking import RunContract, log_contract, tracking_uri

SEED = 20261131; R3_RUN = '0774e3697d4a42f1ac55493b0ea89823'; TYPES = ('bal', 'aa', 'bb'); V = 2000
SCOPE = {('random', '50:50'): ('bal', 'aa', 'bb'), ('random', '70:30'): ('bal', 'bb'), ('random', '90:10'): ('bb',)}


def k2_post(vecs, train_center, train_cues, t, Xe_cues, tid):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, int(tid)]))
    C = kmeans2(ctx(vecs, train_cues[train_center == t]), rng); Xe = ctx(vecs, Xe_cues)
    lg = KAPPA*Xe@C.T; P = np.exp(lg - lg.max(1, keepdims=True)); return P/P.sum(1, keepdims=True)


def aucs(P, pairs):
    (same, diff), (aa, bb, ab) = pairs; d = tv_sim(P, ab)
    return {'bal': auc(tv_sim(P, same), tv_sim(P, diff)), 'aa': auc(tv_sim(P, aa), d), 'bb': auc(tv_sim(P, bb), d)}


def ce_all(f, jnp, p, center, cues, B=2048):
    out = np.empty(len(center))
    for a in range(0, len(center), B):
        d = {'eval_center': center[a:a+B], 'eval_cues': cues[a:a+B]}; out[a:a+B] = eval_model(p, d, f, jnp)[1]
    return out


def main(pw_data_run, do_train=True):
    if do_train:
        for seed in SEEDS:
            for arm in ARMS_B:
                if subprocess.call([sys.executable, str(ROOT/'scripts/run_sense_b.py'), 'train', arm, str(seed), pw_data_run], cwd=ROOT):
                    raise SystemExit(f'training failed {arm} {seed}')
    _, jnp, _ = _imports(); f = make_functions(); mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient()
    exp = client.get_experiment_by_name('word-energy-sense-mechanism-gate')
    r3 = json.loads((artifact_dir(client, R3_RUN)/'results.json').read_text())['gate']
    info, D = load_v3b(client); pw, _, stage, _, _ = load(client, pw_data_run)
    if stage != 'r4':
        raise ValueError('R4 needs the pw3b data run')
    vec_full = ppmi_vectors(D['train_center'], D['train_cues'], V); vec_exp = ppmi_vectors(pw['train_center'], pw['train_cues'], V)
    B = {(a, s): latest_checkpoint(client, exp, f'sense-b-r4-{a}-seed{s}', pw_data_run) for a in ARMS_B for s in SEEDS}
    Duf = {s: latest_ising(client, exp, f'pw3b-Duf-seed{s}') for s in SEEDS}
    targets = [(p['a'], 'random', p['stratum'], p['a_word']+'/'+p['b_word']) for p in info['pairs']] + \
              [(c['a'], 'control', c['stratum'], c['word']) for c in info['controls']]
    rng = np.random.default_rng(SEED); per = []; store = {}
    for t, kind, stratum, label in targets:
        ev = np.flatnonzero(D['eval_target'] == t); o = D['eval_origin'][ev]; doc = D['eval_doc'][ev]; sup = [int((o == 0).sum()), int((o == 1).sum())]
        if min(sup) < MIN_SUPPORT:
            per.append({'target': label, 'kind': kind, 'stratum': stratum, 'included': False, 'support': sup}); continue
        pairs = (sample_pairs(o, doc, rng), sample_typed(o, doc, rng)); cen, cq, kk = D['eval_center'][ev], D['eval_cues'][ev], D['eval_k'][ev]
        Ps = {'k2_full': k2_post(vec_full, D['train_center'], D['train_cues'], t, cq, t),
              'k2_exp': k2_post(vec_exp, pw['train_center'], pw['train_cues'], t, cq, t)}
        row = {'target': label, 'kind': kind, 'stratum': stratum, 'included': True, 'support': sup}
        for (a, s), (rid, p) in B.items():
            post, ce, off = eval_model(p, {'eval_center': cen, 'eval_cues': cq}, f, jnp); Ps[f'{a}:{s}'] = post
            if a == 'B2':
                row[f'usage_dominant_seed{s}'] = float(max(post[:, 0].mean(), post[:, 1].mean()))
                row[f'selector_off_dce_seed{s}'] = float((off - ce).mean())
        for s in SEEDS:
            Ps[f'Duf:{s}'] = ising_posterior(Duf[s][1], cen, cq, kk)
        sc = {k: aucs(P, pairs) for k, P in Ps.items()}
        for ty in TYPES:
            for k in ('k2_full', 'k2_exp'):
                row[f'auc_{k}_{ty}'] = sc[k][ty]
            for a in list(ARMS_B) + ['Duf']:
                row[f'auc_{a}_{ty}_by_seed'] = [sc[f'{a}:{s}'][ty] for s in SEEDS]; row[f'auc_{a}_{ty}'] = float(np.mean(row[f'auc_{a}_{ty}_by_seed']))
        per.append(row); store[label] = (Ps, o, doc)
    inc = [r for r in per if r['included']]; groups = sorted({(r['kind'], r['stratum']) for r in inc})
    nscor = ['k2_full', 'k2_exp', 'B2', 'B1w', 'Duf'] + [f'B2:{s}' for s in SEEDS]
    prng = np.random.default_rng(SEED); null = {(g, ty, k): [] for g in groups for ty in TYPES for k in nscor}
    for _ in range(N_PERM):
        vals = {k: [] for k in null}
        for r in inc:
            Ps, o, doc = store[r['target']]; op = prng.permutation(o); pairs = (sample_pairs(op, doc, prng), sample_typed(op, doc, prng))
            if min(len(pairs[0][0]), len(pairs[0][1]), len(pairs[1][0])) == 0:
                continue
            sc = {k: aucs(P, pairs) for k, P in Ps.items()}; g = (r['kind'], r['stratum'])
            for ty in TYPES:
                for k in ('k2_full', 'k2_exp'):
                    vals[(g, ty, k)].append(sc[k][ty])
                for a in ('B2', 'B1w', 'Duf'):
                    vals[(g, ty, a)].append(np.mean([sc[f'{a}:{s}'][ty] for s in SEEDS]))
                for s in SEEDS:
                    vals[(g, ty, f'B2:{s}')].append(sc[f'B2:{s}'][ty])
        for k in vals:
            null[k].append(float(np.mean(vals[k])))
    brng = np.random.default_rng(SEED); summary = {}
    for g in groups:
        rs = [r for r in inc if (r['kind'], r['stratum']) == g]; idx = [brng.integers(len(rs), size=len(rs)) for _ in range(N_BOOT)]; out = {'n_targets': len(rs)}
        for ty in TYPES:
            A = {k: np.array([r[f'auc_{k}_{ty}'] for r in rs]) for k in ('k2_full', 'k2_exp', 'B2', 'B1', 'B1w', 'Duf')}
            for k in ('k2_full', 'k2_exp', 'B2', 'B1w', 'Duf'):
                nm = float(np.mean(null[(g, ty, k)])); b = np.array([A[k][i].mean() for i in idx])
                out[f'{k}_{ty}'] = {'macro_auc': float(A[k].mean()), 'null_mean': nm, 'minus_null_ci95': (np.quantile(b, [.025, .975]) - nm).tolist()}
            for s_i, s in enumerate(SEEDS):
                m = float(np.mean([r[f'auc_B2_{ty}_by_seed'][s_i] for r in rs]))
                out[f'B2:{s}_{ty}'] = {'macro_auc': m, 'null_q975': float(np.quantile(null[(g, ty, f'B2:{s}')], .975)), 'above_null': bool(m > np.quantile(null[(g, ty, f'B2:{s}')], .975))}
            for a, b_ in (('B2', 'k2_full'), ('B2', 'k2_exp'), ('B2', 'Duf'), ('B2', 'B1w')):
                dd = np.array([(A[a] - A[b_])[i].mean() for i in idx])
                out[f'{a}-{b_}_{ty}'] = {'mean': float((A[a] - A[b_]).mean()), 'ci95': np.quantile(dd, [.025, .975]).tolist()}
            out[f'in_scope_{ty}'] = ty in SCOPE.get(g, ())
            out[f'B1_exact_half_{ty}'] = bool(np.all(np.abs(A['B1'] - .5) < 1e-12))
        out['usage_dominant_mean'] = float(np.mean([np.mean([r[f'usage_dominant_seed{s}'] for s in SEEDS]) for r in rs]))
        out['selector_off_dce_mean'] = float(np.mean([np.mean([r[f'selector_off_dce_seed{s}'] for s in SEEDS]) for r in rs]))
        summary[f'{g[0]}:{g[1]}'] = out
    # B_pred: held-out-cue CE over all PW-EVAL windows, article bootstrap
    ce = {a: np.mean([ce_all(f, jnp, B[(a, s)][1], D['eval_center'], D['eval_cues']) for s in SEEDS], axis=0) for a in ('B2', 'B1w')}
    diff = ce['B1w'] - ce['B2']; doc = D['eval_doc']; docs = np.unique(doc); s_ = np.bincount(doc, weights=diff, minlength=docs.max() + 1); n_ = np.bincount(doc, minlength=docs.max() + 1)
    crng = np.random.default_rng(SEED); bd = [s_[ix].sum()/n_[ix].sum() for ix in (docs[crng.integers(len(docs), size=len(docs))] for _ in range(N_BOOT))]
    tw = D['eval_target'] >= 0
    pred = {'all_windows_mean': float(diff.mean()), 'all_windows_ci95': np.quantile(bd, [.025, .975]).tolist(), 'target_windows_mean': float(diff[tw].mean()),
            'CE_B2': float(ce['B2'].mean()), 'CE_B1w': float(ce['B1w'].mean())}
    pred['B_pred'] = pred['all_windows_ci95'][0] > 0
    k = 'random:50:50'; pooled = summary[k]['B2_bal']['minus_null_ci95'][0] > 0; seeds_ok = sum(summary[k][f'B2:{s}_bal']['above_null'] for s in SEEDS)
    parts = {'pooled_lb_gt_0': bool(pooled), 'seeds_above_null': int(seeds_ok), 'seed_part': seeds_ok >= 2}
    verdict = ('r3_not_passed' if not r3['R3_pass'] else 'b_separates_senses' if pooled and seeds_ok >= 2 else
               'ambiguous' if pooled or seeds_ok >= 2 else 'b_fails_on_text')
    result = {'pw_data_run': pw_data_run, 'r3_gate': r3, 'B_primary': parts, 'B_pred': pred, 'verdict': verdict, 'summary': summary, 'per_target': per,
              'checkpoints': {f'{a}:{s}': rid for (a, s), (rid, _) in B.items()}, 'duf_checkpoints': {str(s): Duf[s][0] for s in SEEDS},
              'limits': 'merged V3b corpus, 200k training windows; PW-EVAL is development data; 90:10 majorities are function words; classical reference'}
    mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='sense-b-r4-pseudoword') as run:
        mlflow.set_tags({'stage': 'pindaan9-r4', 'semcor_read': 'false', 'training': 'none'})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'Pindaan 9 R4: model B pseudoword AUC vs K=2 controls and Du-f',
                     'B: 1 - TV of K-component posterior; held-out-cue CE (nats)', 'categorical components; origin labels {0,1}', 'not applicable', 'exact sum over K',
                     SEED, pw_data_run, 'pw3b 200k PW-TRAIN trained / all PW-EVAL scored; holdout and SemCor untouched', 'no graph', result['limits']),
                     {'verdict': verdict, 'B_primary': parts, 'B_pred': pred['B_pred']})
        mlflow.log_dict(result, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id); print(json.dumps({'verdict': verdict, 'B_primary': parts, 'B_pred': pred, 'summary': summary}, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], do_train=sys.argv[2:] != ['eval-only'])
