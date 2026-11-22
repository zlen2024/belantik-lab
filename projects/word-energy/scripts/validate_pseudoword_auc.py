"""R4a task validation of the pseudoword AUC test (RESEARCH_SUPPORT_PLAN.md §4, §7.1). No Ising/vector model is trained.

Usage: validate_pseudoword_auc.py FIXTURE_RUN

Frozen spec (committed before the first run):
  pairs     : for each target (pseudoword or control) with >= 10 PW-EVAL occurrences of each origin label, sample up to
              400 same-origin and 400 different-origin occurrence pairs from DIFFERENT articles, equal numbers per class
              (balanced), seed 20261125. PW-TRAIN is used only to fit the positive control.
  scorers   : oracle  (posterior = one-hot origin, similarity 1 - TV)          -> expected AUC 1
              blind   (constant posterior; K=1 comparator)                      -> expected AUC .5
              ctx_cos (cosine of mean cue vectors; vectors = PPMI-SVD on MERGED PW-TRAIN windows, 50 d, smoothing .75)
              mssg    (positive control: per target spherical k-means K=2 on PW-TRAIN occurrence context vectors,
                       k-means++ init seed 20261125, 50 iterations, frozen; eval posterior softmax(10*cos to centroids);
                       similarity 1 - TV)
  AUC       : Mann-Whitney, ties = 1/2, per target; macro mean per (kind, stratum).
  null      : 200 permutations of origin labels within each target (label counts preserved), pairs resampled, mssg
              rescored -> null macro AUC. (Within-article permutation would inherit article topic because pairs are
              cross-article, so it is not used.)
  bootstrap : 1,000 resamples of targets within each group (seed 20261125): CI of macro AUC(mssg) - mean null.
  G2 check  : for the oracle, median TV over 200 uniformly sampled (unbalanced) pairs per target, by stratum, to show the
              median statistic's dependence on prevalence (Lean L2).
  validation passes iff
    V1 oracle macro AUC = 1 and blind = .5 in every group;
    V2 controls: mssg macro AUC CI (target bootstrap) contains .5 for every p;
    V3 random pseudowords: lower 95% bound of mssg - null > 0 in all three strata.
  Hard pairs are descriptive. If V3 fails the AUC test cannot be interpreted with this positive control (Astra §4).
"""
from pathlib import Path
import json, sys
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.audit_text8_canonical_evaluator import artifact_dir
from scripts.build_pseudoword_fixture import ppmi_vectors
from word_energy.tracking import RunContract, log_contract, tracking_uri

SEED = 20261125; N_PAIRS = 400; MIN_SUPPORT = 10; N_PERM = 200; N_BOOT = 1000; KAPPA = 10.0


def auc(pos, neg):
    """P(score_same > score_diff) + .5 P(tie)."""
    allv = np.r_[pos, neg]; order = np.argsort(allv, kind='mergesort'); ranks = np.empty(len(allv))
    sv = allv[order]; i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j+1] == sv[i]:
            j += 1
        ranks[order[i:j+1]] = (i + j)/2 + 1; i = j + 1
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg)))


def sample_pairs(origin, doc, rng):
    n = len(origin); same, diff = [], []
    for _ in range(40*N_PAIRS):
        if len(same) >= N_PAIRS and len(diff) >= N_PAIRS:
            break
        i, j = rng.integers(n, size=2)
        if i == j or doc[i] == doc[j]:
            continue
        (same if origin[i] == origin[j] else diff).append((i, j))
    m = min(len(same), len(diff), N_PAIRS)
    return np.array(same[:m]), np.array(diff[:m])


def kmeans2(X, rng, iters=50):
    X = X/np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    c0 = X[rng.integers(len(X))]; d = np.clip(1 - X@c0, 0, None); c1 = X[rng.choice(len(X), p=d/d.sum())] if d.sum() > 0 else X[rng.integers(len(X))]
    C = np.stack([c0, c1])
    for _ in range(iters):
        a = np.argmax(X@C.T, axis=1)
        for k in range(2):
            if np.any(a == k):
                v = X[a == k].sum(0); C[k] = v/max(np.linalg.norm(v), 1e-12)
    return C


def ctx(vecs, cues):
    m = (cues >= 0)[..., None]; v = (vecs[np.maximum(cues, 0)]*m).sum(1)/m.sum(1)
    return v/np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def tv_sim(P, pairs):
    return 1 - .5*np.abs(P[pairs[:, 0]] - P[pairs[:, 1]]).sum(1)


def main(fixture_run):
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); root = artifact_dir(client, fixture_run)
    info = json.loads((root/'fixture.json').read_text())
    with np.load(root/'dataset/pseudoword_windows.npz', allow_pickle=False) as z:
        D = {k: z[k] for k in z.files}
    V = 2000; vecs = ppmi_vectors(D['train_center'], D['train_cues'], V)
    targets = [(p['a'], p['kind'], p['stratum'], p['a_word']+'/'+p['b_word']) for p in info['pairs']] + \
              [(c['a'], 'control', c['stratum'], c['word']) for c in info['controls']]
    rng = np.random.default_rng(SEED); per = []; store = {}
    for t, kind, stratum, label in targets:
        ev = np.flatnonzero(D['eval_target'] == t); tr = np.flatnonzero(D['train_target'] == t)
        o = D['eval_origin'][ev]; doc = D['eval_doc'][ev]
        if min((o == 0).sum(), (o == 1).sum()) < MIN_SUPPORT:
            per.append({'target': label, 'kind': kind, 'stratum': stratum, 'included': False, 'support': [int((o == 0).sum()), int((o == 1).sum())]}); continue
        same, diff = sample_pairs(o, doc, rng)
        Xe = ctx(vecs, D['eval_cues'][ev]); C = kmeans2(ctx(vecs, D['train_cues'][tr]), rng)
        logit = KAPPA*Xe@C.T; Pm = np.exp(logit - logit.max(1, keepdims=True)); Pm /= Pm.sum(1, keepdims=True)
        Po = np.eye(2)[o]; Pb = np.full((len(o), 2), .5)
        sc = {'oracle': (tv_sim(Po, same), tv_sim(Po, diff)), 'blind': (tv_sim(Pb, same), tv_sim(Pb, diff)),
              'ctx_cos': ((Xe[same[:, 0]]*Xe[same[:, 1]]).sum(1), (Xe[diff[:, 0]]*Xe[diff[:, 1]]).sum(1)),
              'mssg': (tv_sim(Pm, same), tv_sim(Pm, diff))}
        row = {'target': label, 'kind': kind, 'stratum': stratum, 'included': True, 'support': [int((o == 0).sum()), int((o == 1).sum())],
               'eval_prevalence': float((o == 0).mean()), 'n_pairs_per_class': int(len(same)), **{f'auc_{k}': auc(*v) for k, v in sc.items()}}
        a = rng.integers(len(o), size=200); b = (a + rng.integers(1, len(o), size=200)) % len(o)
        row['oracle_g2_median_tv'] = float(np.median(1 - tv_sim(Po, np.c_[a, b])))
        per.append(row); store[label] = (Pm, o, doc, same, diff)
    inc = [r for r in per if r['included']]
    groups = sorted({(r['kind'], r['stratum']) for r in inc})
    # permutation null for mssg: shuffle origin within target
    prng = np.random.default_rng(SEED); null = {g: [] for g in groups}
    for _ in range(N_PERM):
        vals = {g: [] for g in groups}
        for r in inc:
            Pm, o, doc, _, _ = store[r['target']]; op = prng.permutation(o)
            s, dff = sample_pairs(op, doc, prng)
            if len(s) and len(dff):
                vals[(r['kind'], r['stratum'])].append(auc(tv_sim(Pm, s), tv_sim(Pm, dff)))
        for g in groups:
            null[g].append(float(np.mean(vals[g])))
    brng = np.random.default_rng(SEED); summary = {}
    for g in groups:
        rs = [r for r in inc if (r['kind'], r['stratum']) == g]; m = np.array([r['auc_mssg'] for r in rs]); nm = float(np.mean(null[g]))
        boot = [float(np.mean(m[brng.integers(len(m), size=len(m))])) for _ in range(N_BOOT)]
        summary[f'{g[0]}:{g[1]}'] = {'n_targets': len(rs), **{f'macro_auc_{k}': float(np.mean([r[f'auc_{k}'] for r in rs])) for k in ('oracle', 'blind', 'ctx_cos', 'mssg')},
                                     'null_mean': nm, 'null_q975': float(np.quantile(null[g], .975)),
                                     'mssg_ci95': np.quantile(boot, [.025, .975]).tolist(), 'mssg_minus_null_ci95': (np.quantile(boot, [.025, .975]) - nm).tolist(),
                                     'oracle_g2_median_tv_mean': float(np.mean([r['oracle_g2_median_tv'] for r in rs])),
                                     'eval_prevalence_mean': float(np.mean([r['eval_prevalence'] for r in rs]))}
    rand = [k for k in summary if k.startswith('random:')]; ctrl = [k for k in summary if k.startswith('control:')]
    checks = {'V1_oracle_and_blind': all(abs(v['macro_auc_oracle'] - 1) < 1e-12 and abs(v['macro_auc_blind'] - .5) < 1e-12 for v in summary.values()),
              'V2_controls_contain_half': all(v['mssg_ci95'][0] <= .5 <= v['mssg_ci95'][1] for k, v in summary.items() if k in ctrl),
              'V3_random_mssg_above_null': len(rand) == 3 and all(summary[k]['mssg_minus_null_ci95'][0] > 0 for k in rand)}
    checks['validated'] = all(checks.values())
    result = {'fixture_run': fixture_run, 'summary': summary, 'checks': checks, 'per_target': per,
              'excluded': [r['target'] for r in per if not r['included']],
              'limits': 'proxy hard pairs (no WordNet/POS); positive control uses PPMI-SVD from merged PW-TRAIN; PW-EVAL is development data'}
    mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='pseudoword-auc-validation') as run:
        mlflow.set_tags({'stage': 'r4a', 'semcor_read': 'false', 'training': 'none'})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'pseudoword AUC task validation (oracle, blind, ctx cosine, MSSG-style k-means)',
                     'similarity = 1 - TV of 2-state posteriors (or cosine)', 'origin labels {0,1}', 'not applicable', 'no sampler',
                     SEED, fixture_run, 'PW-TRAIN fit / PW-EVAL scored; holdout and SemCor untouched', 'no graph', result['limits']),
                     {'checks': checks, 'fixture_run': fixture_run})
        mlflow.log_dict(result, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id); print(json.dumps({'checks': checks, 'summary': summary}, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
