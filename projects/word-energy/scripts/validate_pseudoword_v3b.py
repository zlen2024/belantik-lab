"""V3b: preregistered repair of the pseudoword positive-control check (PSEUDOWORD_V3_CRITIC.md §6).

V3 stays FAILED (run 12450c5e37a9481893b2be0da2ece40f). This script does not change the frozen V3 scripts; it builds a NEW
fixture and validates it in one run. No Ising/vector model is trained. SemCor and the holdout are not read.

Usage: validate_pseudoword_v3b.py

Frozen spec (committed before the first run):
  source    : the same 540 FIT articles as the V3 fixture (fit_articles check of build_pseudoword_fixture).
  split     : articles sorted by sha256('pseudoword-split-v3b:'+title); first 270 = PW-TRAIN, last 270 = PW-EVAL.
              All selection uses PW-TRAIN counts only.
  candidates: ids 30..1999 with PW-TRAIN center count >= 200 (original windows), EXCLUDING every word used in the V3
              fixture 1bc4d785bb8a4ca2a92fbf596a5b59c1 (pairs and controls), so all targets are new.
  random    : up to N_RANDOM = 15 pairs per stratum (50:50, 70:30, 90:10 by PW-TRAIN prevalence of the more frequent
              member a), strata drawn in the order 90:10, 70:30, 50:50, a and b drawn uniformly without word reuse,
              seed 20261126. Exception fixed BEFORE any scoring (dry count on PW-TRAIN only): a 90:10 pair needs a
              majority count >= ~1,140 and all 17 such words were used by V3, so for 90:10 ONLY the majority a may be
              any candidate (V3 words allowed, flagged a_in_v3); the minority b, and both members in the other
              strata, must be new. No hard pairs (they were descriptive only).
  controls  : 3 single words per p in {.5,.7,.9} from the remaining candidates, random label P(0) = p (same seed).
  merge     : b -> a before windows (merged_windows of build_pseudoword_fixture, unchanged window rule).
  scorers   : oracle, blind, ctx_cos, mssg exactly as validate_pseudoword_auc (PPMI-SVD on merged PW-TRAIN, spherical
              k-means K=2, kappa 10); plus probe = logistic regression (sklearn, C=1, max_iter 2000, unweighted) from
              PW-TRAIN occurrence context vectors to origin, posterior on PW-EVAL. probe uses labels: it is a
              DESCRIPTIVE oracle-information ceiling, never a positive control.
  pairs     : per target with >= 10 PW-EVAL occurrences of each origin, cross-article, seed 20261126:
                bal : V3 balanced same/different sampling (sample_pairs of validate_pseudoword_auc, up to 400 each);
                aa, bb, ab : up to 400 each of majority-majority, minority-minority and majority-minority pairs,
                             equal counts (min of the three).
              AUC_bal = AUC(same, diff); AUC_aa = AUC(aa, ab); AUC_bb = AUC(bb, ab). Mann-Whitney, ties 1/2.
  null      : 200 within-target permutations of origin (counts preserved), all pair sets resampled, mssg rescored.
  bootstrap : 1,000 resamples of targets within each group (seed 20261126) for mssg - null (bal, aa, bb) and probe.
  checks    : V1  oracle AUC_bal = AUC_aa = AUC_bb = 1 and blind = .5 in every group.
              V2  controls: mssg AUC_bal target-bootstrap CI contains .5 for every p.
              V3b primary (gating): random 50:50, lower 95% bound of mssg AUC_bal - null > 0.
              V3b skewed (scope, not gating): for random 70:30 and 90:10 report whether the lower bound of
                  mssg - null is > 0 for bal, aa and bb separately.
  decision  : validated = V1 and V2 and V3b primary. Per random stratum the scope is
                'full'           if bal passes;
                'minority_only'  if bal fails but bb passes (later models report AUC_bb there, not AUC_bal);
                'not_measurable' otherwise.
              No stratum is silently dropped. If validated is false the pseudoword AUC cannot be interpreted at all.
  descriptive: sensitivity ratio (mssg - null)/(probe - null) per group and per pair type; per target, fraction of
              PW-TRAIN context-vector variance along the true origin-centroid difference vs along PC1.
"""
from pathlib import Path
import hashlib, json, sys, tempfile
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.audit_text8_canonical_evaluator import artifact_dir
from scripts.build_pseudoword_fixture import STRATA, CONTROL_P, MIN_TRAIN, merged_windows, ppmi_vectors
from scripts.build_sense_gate_windows import SOURCE_RUN, VOCAB_SHA, windows_for
from scripts.build_wikitext2_document_data import FILES, parse
from scripts.validate_pseudoword_auc import KAPPA, MIN_SUPPORT, N_BOOT, N_PAIRS, N_PERM, auc, ctx, kmeans2, sample_pairs, tv_sim
from word_energy.text8_development import sha_array
from word_energy.tracking import RunContract, log_contract, tracking_uri

SEED = 20261126; SPLIT_KEY = 'pseudoword-split-v3b:'; V3_FIXTURE = '1bc4d785bb8a4ca2a92fbf596a5b59c1'; N_RANDOM = 15
SCORERS = ('oracle', 'blind', 'ctx_cos', 'mssg', 'probe'); TYPES = ('bal', 'aa', 'bb')


def fit_articles(client):
    meta = json.loads((artifact_dir(client, SOURCE_RUN)/'config.json').read_text(encoding='utf8'))
    words = meta['vocabulary']
    if hashlib.sha256(json.dumps(words, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest() != VOCAB_SHA:
        raise ValueError('vocabulary hash mismatch')
    key = lambda d: hashlib.sha256(('spin8-holdout-v1:'+d['title']).encode()).hexdigest()
    fit_hashes = set(meta['fit_title_hashes']); fit = [d for d in parse('train') if key(d) in fit_hashes]
    if len(fit) != 540 or any(key(d) in set(meta['holdout_title_hashes']) for d in fit):
        raise ValueError('fit article split mismatch')
    order = sorted(fit, key=lambda d: hashlib.sha256((SPLIT_KEY+d['title']).encode()).hexdigest())
    return words, order[:270], order[270:]


def v3_words(client):
    info = json.loads((artifact_dir(client, V3_FIXTURE)/'fixture.json').read_text())
    return {p['a'] for p in info['pairs']} | {p['b'] for p in info['pairs']} | {c['a'] for c in info['controls']}


def select(counts, rng, exclude):
    allc = [w for w in range(30, len(counts)) if counts[w] >= MIN_TRAIN]
    cand = [w for w in allc if w not in exclude]; used = set(); pairs = []
    def ratio(a, b):
        return max(counts[a], counts[b])/(counts[a] + counts[b])
    for name in ('90:10', '70:30', '50:50'):       # most constrained first
        lo, hi = STRATA[name]; pool_a = allc if name == '90:10' else cand
        got = 0; tries = 0
        while got < N_RANDOM and tries < 200000:
            tries += 1; a = int(rng.choice(pool_a)); b = int(rng.choice(cand))
            if a == b or a in used or b in used or counts[a] < counts[b] or not lo <= ratio(a, b) <= hi:
                continue
            pairs.append({'kind': 'random', 'stratum': name, 'a': a, 'b': b, 'r_train': ratio(a, b), 'a_in_v3': a in exclude})
            used |= {a, b}; got += 1
    free = [w for w in cand if w not in used]; pick = rng.choice(free, size=3*len(CONTROL_P), replace=False)
    controls = [{'kind': 'control', 'stratum': f'p={p}', 'a': int(w), 'p': p} for i, p in enumerate(CONTROL_P) for w in pick[3*i:3*i+3]]
    return pairs, controls, len(cand)


def sample_typed(origin, doc, rng, n=N_PAIRS):
    """Equal numbers of cross-article aa (0,0), bb (1,1) and ab (0,1) pairs."""
    idx = [np.flatnonzero(origin == 0), np.flatnonzero(origin == 1)]
    def draw(A, B):
        out = []
        for _ in range(40*n):
            if len(out) >= n:
                break
            i = A[rng.integers(len(A))]; j = B[rng.integers(len(B))]
            if i != j and doc[i] != doc[j]:
                out.append((i, j))
        return np.array(out, np.int64).reshape(-1, 2)
    aa, bb, ab = draw(idx[0], idx[0]), draw(idx[1], idx[1]), draw(idx[0], idx[1])
    m = min(len(aa), len(bb), len(ab)); return aa[:m], bb[:m], ab[:m]


def sim(name, P, X, pairs):
    if name == 'ctx_cos':
        return (X[pairs[:, 0]]*X[pairs[:, 1]]).sum(1)
    return tv_sim(P, pairs)


def three_aucs(name, P, X, bal, typed):
    (same, diff), (aa, bb, ab) = bal, typed
    d = sim(name, P, X, ab)
    return {'bal': auc(sim(name, P, X, same), sim(name, P, X, diff)), 'aa': auc(sim(name, P, X, aa), d), 'bb': auc(sim(name, P, X, bb), d)}


def variance_fractions(X, o):
    Xc = X - X.mean(0); tot = float((Xc**2).sum())
    dvec = X[o == 1].mean(0) - X[o == 0].mean(0); dvec /= max(np.linalg.norm(dvec), 1e-12)
    pc1 = float(np.linalg.eigvalsh(Xc.T@Xc)[-1])
    return float(((Xc@dvec)**2).sum())/tot, pc1/tot


def main():
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); rng = np.random.default_rng(SEED)
    words, train_docs, eval_docs = fit_articles(client); vocab = {w: i for i, w in enumerate(words)}; stop = set(words[:30])
    c0, _, _, _ = windows_for(train_docs, vocab, stop); counts = np.bincount(c0, minlength=len(words))
    pairs, controls, n_cand = select(counts, rng, v3_words(client))
    merge = {words[p['b']]: words[p['a']] for p in pairs}; origin_of = {p['a'] for p in pairs}; control_p = {c['a']: c['p'] for c in controls}
    D = {}
    for name, docs in (('train', train_docs), ('eval', eval_docs)):
        for f, arr in merged_windows(docs, vocab, words, stop, merge, origin_of, control_p, rng).items():
            D[f'{name}_{f}'] = arr
    vecs = ppmi_vectors(D['train_center'], D['train_cues'], len(words))
    targets = [(p['a'], 'random', p['stratum'], words[p['a']]+'/'+words[p['b']]) for p in pairs] + \
              [(c['a'], 'control', c['stratum'], words[c['a']]) for c in controls]
    srng = np.random.default_rng(SEED); per = []; store = {}
    for t, kind, stratum, label in targets:
        ev = np.flatnonzero(D['eval_target'] == t); tr = np.flatnonzero(D['train_target'] == t)
        o = D['eval_origin'][ev]; doc = D['eval_doc'][ev]; otr = D['train_origin'][tr]
        sup = [int((o == 0).sum()), int((o == 1).sum())]
        if min(sup) < MIN_SUPPORT or min((otr == 0).sum(), (otr == 1).sum()) < 2:
            per.append({'target': label, 'kind': kind, 'stratum': stratum, 'included': False, 'support': sup}); continue
        bal = sample_pairs(o, doc, srng); typed = sample_typed(o, doc, srng)
        Xe = ctx(vecs, D['eval_cues'][ev]); Xt = ctx(vecs, D['train_cues'][tr]); C = kmeans2(Xt, srng)
        logit = KAPPA*Xe@C.T; Pm = np.exp(logit - logit.max(1, keepdims=True)); Pm /= Pm.sum(1, keepdims=True)
        Pp = LogisticRegression(C=1.0, max_iter=2000).fit(Xt, otr).predict_proba(Xe)
        P = {'oracle': np.eye(2)[o], 'blind': np.full((len(o), 2), .5), 'ctx_cos': None, 'mssg': Pm, 'probe': Pp}
        row = {'target': label, 'kind': kind, 'stratum': stratum, 'included': True, 'support': sup,
               'eval_prevalence': float((o == 0).mean()), 'n_bal': int(len(bal[0])), 'n_typed': int(len(typed[0]))}
        for s in SCORERS:
            for ty, v in three_aucs(s, P[s], Xe, bal, typed).items():
                row[f'auc_{s}_{ty}'] = v
        row['var_frac_true_dir'], row['var_frac_pc1'] = variance_fractions(Xt, otr)
        per.append(row); store[label] = (Pm, Xe, o, doc)
    inc = [r for r in per if r['included']]; groups = sorted({(r['kind'], r['stratum']) for r in inc})
    prng = np.random.default_rng(SEED); null = {(g, ty): [] for g in groups for ty in TYPES}
    for _ in range(N_PERM):
        vals = {(g, ty): [] for g in groups for ty in TYPES}
        for r in inc:
            Pm, Xe, o, doc = store[r['target']]; op = prng.permutation(o)
            bal = sample_pairs(op, doc, prng); typed = sample_typed(op, doc, prng)
            if min(len(bal[0]), len(bal[1]), len(typed[0])) == 0:
                continue
            for ty, v in three_aucs('mssg', Pm, Xe, bal, typed).items():
                vals[((r['kind'], r['stratum']), ty)].append(v)
        for k in vals:
            null[k].append(float(np.mean(vals[k])))
    brng = np.random.default_rng(SEED); summary = {}
    for g in groups:
        rs = [r for r in inc if (r['kind'], r['stratum']) == g]; out = {'n_targets': len(rs)}
        for s in SCORERS:
            for ty in TYPES:
                out[f'macro_auc_{s}_{ty}'] = float(np.mean([r[f'auc_{s}_{ty}'] for r in rs]))
        idx = [brng.integers(len(rs), size=len(rs)) for _ in range(N_BOOT)]
        for ty in TYPES:
            nm = float(np.mean(null[(g, ty)])); m = np.array([r[f'auc_mssg_{ty}'] for r in rs]); pr = np.array([r[f'auc_probe_{ty}'] for r in rs])
            boot = np.array([m[i].mean() for i in idx]); pboot = np.array([pr[i].mean() for i in idx])
            out[f'null_mean_{ty}'] = nm; out[f'null_q975_{ty}'] = float(np.quantile(null[(g, ty)], .975))
            out[f'mssg_ci95_{ty}'] = np.quantile(boot, [.025, .975]).tolist()
            out[f'mssg_minus_null_ci95_{ty}'] = (np.quantile(boot, [.025, .975]) - nm).tolist()
            out[f'probe_ci95_{ty}'] = np.quantile(pboot, [.025, .975]).tolist()
            den = out[f'macro_auc_probe_{ty}'] - nm
            out[f'sensitivity_ratio_{ty}'] = float((out[f'macro_auc_mssg_{ty}'] - nm)/den) if abs(den) > 1e-9 else None
        out['eval_prevalence_mean'] = float(np.mean([r['eval_prevalence'] for r in rs]))
        out['var_frac_true_dir_mean'] = float(np.mean([r['var_frac_true_dir'] for r in rs]))
        out['var_frac_pc1_mean'] = float(np.mean([r['var_frac_pc1'] for r in rs]))
        summary[f'{g[0]}:{g[1]}'] = out
    lb = lambda k, ty: summary[k][f'mssg_minus_null_ci95_{ty}'][0] > 0
    ctrl = [k for k in summary if k.startswith('control:')]
    checks = {'V1_oracle_and_blind': all(abs(v[f'macro_auc_oracle_{ty}'] - 1) < 1e-12 and abs(v[f'macro_auc_blind_{ty}'] - .5) < 1e-12
                                         for v in summary.values() for ty in TYPES),
              'V2_controls_contain_half': len(ctrl) == 3 and all(summary[k]['mssg_ci95_bal'][0] <= .5 <= summary[k]['mssg_ci95_bal'][1] for k in ctrl),
              'V3b_primary_50_50': 'random:50:50' in summary and lb('random:50:50', 'bal')}
    checks['validated'] = all(checks.values())
    scope = {}
    for s in STRATA:
        k = f'random:{s}'
        if k not in summary:
            scope[s] = {'scope': 'not_measurable', 'reason': 'no included targets'}; continue
        p = {ty: bool(lb(k, ty)) for ty in TYPES}
        scope[s] = {**{f'{ty}_above_null': p[ty] for ty in TYPES},
                    'scope': 'full' if p['bal'] else 'minority_only' if p['bb'] else 'not_measurable'}
    info = {'source_run': SOURCE_RUN, 'vocabulary_sha256': VOCAB_SHA, 'seed': SEED, 'split_key': SPLIT_KEY, 'excluded_v3_fixture': V3_FIXTURE,
            'n_candidates_after_exclusion': n_cand,
            'pairs': [dict(p, a_word=words[p['a']], b_word=words[p['b']]) for p in pairs], 'controls': [dict(c, word=words[c['a']]) for c in controls],
            'n_windows': {n: int(len(D[f'{n}_center'])) for n in ('train', 'eval')}, 'hashes': {n: sha_array(a) for n, a in D.items()}}
    result = {'fixture': {k: v for k, v in info.items() if k != 'hashes'}, 'summary': summary, 'checks': checks, 'scope': scope, 'per_target': per,
              'excluded': [r['target'] for r in per if not r['included']],
              'limits': 'no POS/WordNet; same 540 fit articles as V3 (re-split); PW-EVAL is development data; probe is labelled (ceiling only)'}
    mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='pseudoword-v3b-validation') as run:
        mlflow.set_tags({'stage': 'r4a', 'semcor_read': 'false', 'training': 'none', 'v3_status': 'failed_unchanged'})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'pseudoword AUC task validation V3b (oracle, blind, ctx cosine, MSSG-style k-means, labelled probe ceiling)',
                     'similarity = 1 - TV of 2-state posteriors (or cosine)', 'origin labels {0,1}', 'not applicable', 'no sampler',
                     SEED, FILES['train'], '270 PW-TRAIN fit / 270 PW-EVAL scored (v3b split); holdout and SemCor untouched', 'no graph', result['limits']),
                     {'checks': checks, 'scope': scope})
        mlflow.log_dict(info, 'fixture.json'); mlflow.log_dict(result, 'results.json')
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'pseudoword_v3b_windows.npz'; np.savez_compressed(p, **D); mlflow.log_artifact(str(p), 'dataset')
        mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id)
        print(json.dumps({'pairs': [(q['stratum'], words[q['a']], words[q['b']], round(q['r_train'], 3)) for q in pairs], 'n_candidates': n_cand,
                          'checks': checks, 'scope': scope, 'summary': summary}, indent=1))


if __name__ == '__main__':
    main()
