"""V2b: preregistered repair of the random-label control check of V3b (PSEUDOWORD_V3B_CRITIC.md §next action).

V2 of run de1e071003594d52a4f055e71a885cfd stays FAILED. Its criterion (3-target bootstrap CI contains .5) ignores
within-target pair-sampling noise and fails a pure-null group ~25% of the time. V2b replaces only that check.
No model is trained. SemCor and the holdout are not read.

Usage: validate_pseudoword_v2b.py

Frozen spec (committed before the first run):
  fixture   : the V3b split and V3b pairs, reproduced by validate_pseudoword_v3b.fit_articles / select with the V3b
              seed, so the b->a merges and therefore all windows and PPMI-SVD vectors are those of V3b.
  controls  : 10 NEW single words per p in {.5,.7,.9}, drawn uniformly (seed 20261127) from V3b candidates (ids
              30..1999, PW-TRAIN count >= 200, not used by V3) that are not V3b pair members or V3b controls.
              Labels: i.i.d. P(label 0) = p per occurrence, from the window builder's rng (seed 20261127).
  scorer    : mssg exactly as V3b (spherical k-means K=2 on PW-TRAIN context vectors, kappa 10, 1 - TV);
              oracle and blind for V1.
  AUC       : AUC_bal from sample_pairs (V3 balanced, cross-article, up to 400 per class), Mann-Whitney.
  null      : per target, 1,000 within-target permutations of the labels with pairs resampled; the macro null of a
              group is the mean over its targets of one permutation draw each (1,000 macro draws).
  V2b       : for every p, the observed macro AUC_bal lies inside the central (1 - .05/3) interval of its macro
              null (quantiles .05/6 and 1 - .05/6). Targets with < 10 PW-EVAL occurrences of a label are excluded
              and listed; a group needs >= 8 included targets, else V2b fails for that group.
  V1c       : oracle macro AUC_bal = 1 and blind = .5 for every control group.
  decision  : validated_v3b_v2b = V1 (run de1e0710, unchanged) and V3b primary (run de1e0710, unchanged) and V1c
              and V2b. If true, the V3b scope table applies, with the critic's fragility labels (90:10 bal and aa
              fragile; probe not a valid bb ceiling at 90:10) reported alongside.
"""
from pathlib import Path
import json, sys
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.build_pseudoword_fixture import CONTROL_P, MIN_TRAIN, merged_windows, ppmi_vectors
from scripts.build_sense_gate_windows import windows_for
from scripts.build_wikitext2_document_data import FILES
from scripts.validate_pseudoword_auc import KAPPA, MIN_SUPPORT, auc, ctx, kmeans2, sample_pairs, tv_sim
import scripts.validate_pseudoword_v3b as V3B
from word_energy.text8_development import sha_array
from word_energy.tracking import RunContract, log_contract, tracking_uri

SEED = 20261127; N_CTRL = 10; N_PERM = 1000; ALPHA = .05/3; MIN_TARGETS = 8; V3B_RUN = 'de1e071003594d52a4f055e71a885cfd'


def main():
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient()
    words, train_docs, eval_docs = V3B.fit_articles(client); vocab = {w: i for i, w in enumerate(words)}; stop = set(words[:30])
    c0, _, _, _ = windows_for(train_docs, vocab, stop); counts = np.bincount(c0, minlength=len(words)); excl = V3B.v3_words(client)
    pairs, v3b_controls, _ = V3B.select(counts, np.random.default_rng(V3B.SEED), excl)
    ref = json.loads(Path(client.download_artifacts(V3B_RUN, 'fixture.json')).read_text())
    if [(p['a'], p['b']) for p in pairs] != [(p['a'], p['b']) for p in ref['pairs']]:
        raise ValueError('V3b pairs not reproduced')
    used = {p['a'] for p in pairs} | {p['b'] for p in pairs} | {c['a'] for c in v3b_controls}
    free = [w for w in range(30, len(counts)) if counts[w] >= MIN_TRAIN and w not in excl and w not in used]
    rng = np.random.default_rng(SEED); pick = rng.choice(free, size=N_CTRL*len(CONTROL_P), replace=False)
    controls = [{'a': int(w), 'p': p, 'word': words[w]} for i, p in enumerate(CONTROL_P) for w in pick[N_CTRL*i:N_CTRL*(i+1)]]
    merge = {words[p['b']]: words[p['a']] for p in pairs}; origin_of = {p['a'] for p in pairs}; control_p = {c['a']: c['p'] for c in controls}
    D = {}
    for name, docs in (('train', train_docs), ('eval', eval_docs)):
        for f, arr in merged_windows(docs, vocab, words, stop, merge, origin_of, control_p, rng).items():
            D[f'{name}_{f}'] = arr
    ref_hash = ref['hashes']
    same_windows = all(sha_array(D[f'{n}_{f}']) == ref_hash[f'{n}_{f}'] for n in ('train', 'eval') for f in ('center', 'cues', 'doc'))
    if not same_windows:
        raise ValueError('windows differ from V3b')
    vecs = ppmi_vectors(D['train_center'], D['train_cues'], len(words))
    srng = np.random.default_rng(SEED); prng = np.random.default_rng(SEED + 1); per = []
    for c in controls:
        ev = np.flatnonzero(D['eval_target'] == c['a']); tr = np.flatnonzero(D['train_target'] == c['a'])
        o = D['eval_origin'][ev]; doc = D['eval_doc'][ev]; sup = [int((o == 0).sum()), int((o == 1).sum())]
        row = {'target': c['word'], 'p': c['p'], 'support': sup, 'included': min(sup) >= MIN_SUPPORT}
        if not row['included']:
            per.append(row); continue
        same, diff = sample_pairs(o, doc, srng)
        Xe = ctx(vecs, D['eval_cues'][ev]); C = kmeans2(ctx(vecs, D['train_cues'][tr]), srng)
        logit = KAPPA*Xe@C.T; Pm = np.exp(logit - logit.max(1, keepdims=True)); Pm /= Pm.sum(1, keepdims=True)
        Po = np.eye(2)[o]; Pb = np.full((len(o), 2), .5)
        row.update(auc_mssg=auc(tv_sim(Pm, same), tv_sim(Pm, diff)), auc_oracle=auc(tv_sim(Po, same), tv_sim(Po, diff)),
                   auc_blind=auc(tv_sim(Pb, same), tv_sim(Pb, diff)), n_pairs=int(len(same)))
        nd = []
        for _ in range(N_PERM):
            s, d = sample_pairs(prng.permutation(o), doc, prng); nd.append(auc(tv_sim(Pm, s), tv_sim(Pm, d)))
        row['null'] = nd; row['null_mean'] = float(np.mean(nd)); row['null_sd'] = float(np.std(nd))
        per.append(row)
    summary = {}; checks = {}
    for p in CONTROL_P:
        rs = [r for r in per if r['p'] == p and r['included']]
        if len(rs) < MIN_TARGETS:
            summary[f'p={p}'] = {'n_targets': len(rs), 'pass': False, 'reason': 'too few targets'}; continue
        obs = float(np.mean([r['auc_mssg'] for r in rs])); macro_null = np.mean([r['null'] for r in rs], axis=0)
        lo, hi = np.quantile(macro_null, [ALPHA/2, 1 - ALPHA/2])
        summary[f'p={p}'] = {'n_targets': len(rs), 'macro_auc_mssg': obs, 'null_interval': [float(lo), float(hi)],
                             'null_mean': float(macro_null.mean()), 'null_sd': float(macro_null.std()),
                             'two_sided_p': float(min(1, 2*min((macro_null <= obs).mean(), (macro_null >= obs).mean()))),
                             'macro_auc_oracle': float(np.mean([r['auc_oracle'] for r in rs])), 'macro_auc_blind': float(np.mean([r['auc_blind'] for r in rs])),
                             'pass': bool(lo <= obs <= hi)}
    checks['V1c_oracle_blind'] = all(abs(v.get('macro_auc_oracle', 0) - 1) < 1e-12 and abs(v.get('macro_auc_blind', 0) - .5) < 1e-12 for v in summary.values())
    checks['V2b_controls_inside_null'] = all(v['pass'] for v in summary.values())
    v3b = json.loads(Path(client.download_artifacts(V3B_RUN, 'results.json')).read_text())['checks']
    checks['V1_from_v3b'] = v3b['V1_oracle_and_blind']; checks['V3b_primary_from_v3b'] = v3b['V3b_primary_50_50']
    checks['validated_v3b_v2b'] = all(checks[k] for k in ('V1c_oracle_blind', 'V2b_controls_inside_null', 'V1_from_v3b', 'V3b_primary_from_v3b'))
    result = {'v3b_run': V3B_RUN, 'controls': controls, 'summary': summary, 'checks': checks,
              'per_target': [{k: v for k, v in r.items() if k != 'null'} for r in per], 'excluded': [r['target'] for r in per if not r['included']],
              'fragility': '90:10 bal and aa fragile (critic 84eeb2e7); probe not a valid bb ceiling at 90:10',
              'limits': 'same 540 fit articles; PW-EVAL is development data; controls are random labels on real words'}
    mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='pseudoword-v2b-controls') as run:
        mlflow.set_tags({'stage': 'r4a', 'semcor_read': 'false', 'training': 'none', 'v2_status': 'failed_unchanged'})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'pseudoword random-label control check V2b (MSSG-style k-means)',
                     'similarity = 1 - TV of 2-state posteriors', 'random labels {0,1}', 'not applicable', 'no sampler',
                     SEED, FILES['train'], 'V3b split: 270 PW-TRAIN fit / 270 PW-EVAL scored; holdout and SemCor untouched', 'no graph', result['limits']),
                     {'checks': checks})
        mlflow.log_dict(result, 'results.json'); mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id); print(json.dumps({'checks': checks, 'summary': summary, 'excluded': result['excluded']}, indent=1))


if __name__ == '__main__':
    main()
