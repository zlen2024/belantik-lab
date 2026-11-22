"""Pindaan 8 part A2: pseudoword AUC of Ising6 star posteriors trained on the merged V3b PW-TRAIN corpus.

Usage: evaluate_pseudoword_models.py PW_DATA_RUN

Frozen spec (committed before the pw3b training runs):
  models   : latest FINISHED pw3b-{Du,Duf}-seed{17,29,43} trained on PW_DATA_RUN (built by
             build_pseudoword_training_windows.py from V3b run de1e071003594d52a4f055e71a885cfd).
  posterior: exact 64-state center posterior p(s|ctx) ∝ q_a^ctr(s) Π_c m_c(s), h = g/k (as the trainer), for every
             PW-EVAL occurrence of each V3b target (random pairs and the 9 V3b controls). Similarity 1 - TV.
  zero-g   : sanity check: with g = 0 every occurrence has posterior q_a, so every AUC must equal .5 exactly.
  control  : the V3b MSSG control (PPMI-SVD on all merged PW-TRAIN windows, K=2 k-means, kappa 10), recomputed here
             on the SAME pairs (k-means rng seed 20261129, so values differ slightly from run de1e0710).
  pairs    : seed 20261129, per target: bal (sample_pairs) and typed aa/bb/ab (sample_typed of V3b), cross-article.
  AUC      : per target and seed; the target AUC of an arm is the mean over its 3 seeds.
  null     : 200 within-target label permutations with all pair sets resampled; the same permuted pairs score every
             arm/seed and the control; macro null per (group, type, scorer).
  bootstrap: 1,000 resamples of targets within group (seed 20261129): CI of macro AUC - null mean, and of the paired
             differences Duf - Du and Duf - control.
  scope    : from V3b + V2b (run 1bfefd21): 50:50 bal/aa/bb; 70:30 bal and bb; 90:10 bb only. Other cells descriptive.
  predictions:
    S_primary : random 50:50, lower 95% bound of Duf AUC_bal - null > 0.
    S_skew    : Duf lower bound > 0 for 70:30 bal, 70:30 bb, 90:10 bb (reported cell by cell).
    S_vs_Du   : lower bound of Duf - Du (50:50 bal) > 0 (frequency-hijack removal improves sense separation).
    descriptive: Duf - control per cell; controls (label-random targets) should give AUC ~ .5.
  S_pass = S_primary.
No SemCor or holdout article is read. CPU classical exact enumeration; no THRML, Torx or hardware.
"""
from pathlib import Path
import json, sys
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
from scipy.special import expit, softmax
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.audit_sense_gate_measurement import ising_fields, latest, lnorm
from scripts.build_pseudoword_fixture import ppmi_vectors
from scripts.build_pseudoword_training_windows import load_v3b
from scripts.validate_pseudoword_auc import KAPPA, MIN_SUPPORT, N_BOOT, N_PERM, auc, ctx, kmeans2, sample_pairs, tv_sim
from scripts.validate_pseudoword_v3b import sample_typed
from word_energy.sense_gate_training import SEEDS
from word_energy.star_posterior import unary_logits
from word_energy.tracking import RunContract, log_contract, tracking_uri

SEED = 20261129; ARMS = ('Du', 'Duf'); TYPES = ('bal', 'aa', 'bb')
SCOPE = {('random', '50:50'): ('bal', 'aa', 'bb'), ('random', '70:30'): ('bal', 'bb'), ('random', '90:10'): ('bb',)}


def posterior(p, center, cues, k, zero_g=False):
    lq_ctr = lnorm(unary_logits(p['biases'], p['internal'])); lq_cue = lnorm(unary_logits(p['cue_biases'], p['cue_internal']))
    if zero_g:   # g = 0: every message is exactly 1, so the posterior is the center code itself
        L = lq_ctr[center].copy()
    else:
        g = 6.0*expit(float(p['strength']))*softmax(p['interaction'])
        L = lq_ctr[center] + ising_fields(lq_cue, g, cues, k)
    L -= L.max(1, keepdims=True); P = np.exp(L)
    return P/P.sum(1, keepdims=True)


def aucs(P, pairs):
    (same, diff), (aa, bb, ab) = pairs; d = tv_sim(P, ab)
    return {'bal': auc(tv_sim(P, same), tv_sim(P, diff)), 'aa': auc(tv_sim(P, aa), d), 'bb': auc(tv_sim(P, bb), d)}


def main(pw_data_run):
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); exp = client.get_experiment_by_name('word-energy-sense-mechanism-gate')
    info, D = load_v3b(client); vecs = ppmi_vectors(D['train_center'], D['train_cues'], 2000)
    ckpt = {}
    for arm in ARMS:
        for s in SEEDS:
            name = f'pw3b-{arm}-seed{s}'
            run = client.search_runs([exp.experiment_id], f"tags.mlflow.runName = '{name}' and attributes.status = 'FINISHED'", order_by=['start_time DESC'])[0]
            if run.data.tags.get('data_run') != pw_data_run:
                raise ValueError(f'{name} not trained on {pw_data_run}')
            ckpt[(arm, s)] = latest(client, exp, name)
    targets = [(p['a'], 'random', p['stratum'], p['a_word']+'/'+p['b_word']) for p in info['pairs']] + \
              [(c['a'], 'control', c['stratum'], c['word']) for c in info['controls']]
    rng = np.random.default_rng(SEED); per = []; store = {}; zero_ok = True
    for t, kind, stratum, label in targets:
        ev = np.flatnonzero(D['eval_target'] == t); tr = np.flatnonzero(D['train_target'] == t)
        o = D['eval_origin'][ev]; doc = D['eval_doc'][ev]; sup = [int((o == 0).sum()), int((o == 1).sum())]
        if min(sup) < MIN_SUPPORT:
            per.append({'target': label, 'kind': kind, 'stratum': stratum, 'included': False, 'support': sup}); continue
        pairs = (sample_pairs(o, doc, rng), sample_typed(o, doc, rng))
        cen, cq, kk = D['eval_center'][ev], D['eval_cues'][ev], D['eval_k'][ev]
        Xe = ctx(vecs, cq); C = kmeans2(ctx(vecs, D['train_cues'][tr]), rng)
        lg = KAPPA*Xe@C.T; Pm = np.exp(lg - lg.max(1, keepdims=True)); Pm /= Pm.sum(1, keepdims=True)
        Ps = {'control': Pm}; row = {'target': label, 'kind': kind, 'stratum': stratum, 'included': True, 'support': sup}
        for (arm, s), (rid, p) in ckpt.items():
            Ps[f'{arm}:{s}'] = posterior(p, cen, cq, kk)
            z = aucs(posterior(p, cen, cq, kk, zero_g=True), pairs); zero_ok &= all(abs(v - .5) < 1e-12 for v in z.values())
        sc = {k: aucs(P, pairs) for k, P in Ps.items()}
        for ty in TYPES:
            row[f'auc_control_{ty}'] = sc['control'][ty]
            for arm in ARMS:
                row[f'auc_{arm}_{ty}'] = float(np.mean([sc[f'{arm}:{s}'][ty] for s in SEEDS]))
                row[f'auc_{arm}_{ty}_by_seed'] = [sc[f'{arm}:{s}'][ty] for s in SEEDS]
        per.append(row); store[label] = (Ps, o, doc)
    inc = [r for r in per if r['included']]; groups = sorted({(r['kind'], r['stratum']) for r in inc}); scorers = ('control',) + ARMS
    prng = np.random.default_rng(SEED); null = {(g, ty, sc): [] for g in groups for ty in TYPES for sc in scorers}
    for _ in range(N_PERM):
        vals = {k: [] for k in null}
        for r in inc:
            Ps, o, doc = store[r['target']]; op = prng.permutation(o); pairs = (sample_pairs(op, doc, prng), sample_typed(op, doc, prng))
            if min(len(pairs[0][0]), len(pairs[0][1]), len(pairs[1][0])) == 0:
                continue
            sc = {k: aucs(P, pairs) for k, P in Ps.items()}; g = (r['kind'], r['stratum'])
            for ty in TYPES:
                vals[(g, ty, 'control')].append(sc['control'][ty])
                for arm in ARMS:
                    vals[(g, ty, arm)].append(np.mean([sc[f'{arm}:{s}'][ty] for s in SEEDS]))
        for k in vals:
            null[k].append(float(np.mean(vals[k])))
    brng = np.random.default_rng(SEED); summary = {}
    for g in groups:
        rs = [r for r in inc if (r['kind'], r['stratum']) == g]; idx = [brng.integers(len(rs), size=len(rs)) for _ in range(N_BOOT)]; out = {'n_targets': len(rs)}
        for ty in TYPES:
            A = {sc: np.array([r[f'auc_{sc}_{ty}'] for r in rs]) for sc in scorers}
            for sc in scorers:
                nm = float(np.mean(null[(g, ty, sc)])); b = np.array([A[sc][i].mean() for i in idx])
                out[f'{sc}_{ty}'] = {'macro_auc': float(A[sc].mean()), 'null_mean': nm, 'minus_null_ci95': (np.quantile(b, [.025, .975]) - nm).tolist()}
            for a, bname in (('Duf', 'Du'), ('Duf', 'control'), ('Du', 'control')):
                dd = np.array([(A[a] - A[bname])[i].mean() for i in idx])
                out[f'{a}-{bname}_{ty}'] = {'mean': float((A[a] - A[bname]).mean()), 'ci95': np.quantile(dd, [.025, .975]).tolist()}
            out[f'in_scope_{ty}'] = ty in SCOPE.get(g, ())
        summary[f'{g[0]}:{g[1]}'] = out
    lb = lambda k, key: summary[k][key]['minus_null_ci95'][0] > 0 if k in summary else False
    pred = {'S_primary': lb('random:50:50', 'Duf_bal'),
            'S_skew': {'70:30_bal': lb('random:70:30', 'Duf_bal'), '70:30_bb': lb('random:70:30', 'Duf_bb'), '90:10_bb': lb('random:90:10', 'Duf_bb')},
            'S_vs_Du': 'random:50:50' in summary and summary['random:50:50']['Duf-Du_bal']['ci95'][0] > 0, 'zero_g_sanity': bool(zero_ok)}
    pred['S_pass'] = pred['S_primary'] and pred['zero_g_sanity']
    result = {'pw_data_run': pw_data_run, 'v3b_run': 'de1e071003594d52a4f055e71a885cfd', 'predictions': pred, 'summary': summary,
              'per_target': per, 'checkpoints': {f'{a}:{s}': rid for (a, s), (rid, _) in ckpt.items()},
              'limits': 'merged V3b corpus, 200k training windows; PW-EVAL is development data; 90:10 majorities are function words'}
    mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='duf-a2-pseudoword-auc') as run:
        mlflow.set_tags({'stage': 'pindaan8', 'semcor_read': 'false', 'training': 'none'})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'Pindaan 8 A2: pseudoword AUC of Du / Duf star posteriors vs K=2 k-means control',
                     'similarity = 1 - TV of exact 64-state center posteriors', 'spins {-1,+1}; origin labels {0,1}', 'beta=1 absorbed', 'exact enumeration, no sampler',
                     SEED, pw_data_run, 'pw3b: 200k PW-TRAIN trained / all PW-EVAL target occurrences scored; holdout and SemCor untouched',
                     'star 1 center + 2-4 leaves', result['limits']), {'predictions': pred})
        mlflow.log_dict(result, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id); print(json.dumps({'predictions': pred, 'summary': summary}, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
