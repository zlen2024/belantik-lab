"""Pindaan 30 / S1 (spec frozen in commit e9bdca6): V4 paired semantic benchmark.

Commands (project root, .venv python):
  build      build the V4 fixture from the 540 FIT articles (PW-TRAIN-only selection), checks V1/V2, pw4 200k train windows; log `s1-v4-fixture`
  identity   evaluator identity check: rescore the V3b fixture with the pinned R4 B2/IB2s checkpoints and compare with R4 (<= 1e-12)
  decide     evaluate trained IB2s/B2/B1w (+ mssg) on all PW-EVAL target occurrences, decide, log `s1-decision`
Training runs on Modal (scripts/modal_s1.py) with the shared frozen loop (optimise_portable: Adam .01, clip 5, 6000 updates, batch 128).
"""
from pathlib import Path
import json, math, sys, tempfile, time
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))

SEED = 20261130; WIN_SEED = 20261128; N_TRAIN = 200_000; PER_TERTILE = 12; N_CONTROLS = 6; PREV = (.40, .60); MIN_ELIGIBLE = 24
MARGIN = .02; ARMS = ('IB2', 'B2', 'B1w'); SEEDS = (17, 29, 43); V3B_RUN = 'de1e071003594d52a4f055e71a885cfd'; R4_RUN = '480712b031e54215bdc4f35ef5ac3bce'
EXPERIMENT = 'word-energy-sense-mechanism-gate'


# ---------------------------------------------------------------- selection (S1.1), PW-TRAIN only

def valid_pairs(counts, cand, prev=PREV):
    out = []
    for i, a in enumerate(cand):
        for b in cand[i + 1:]:
            hi, lo = (a, b) if counts[a] >= counts[b] else (b, a); r = counts[hi]/(counts[hi] + counts[lo])
            if prev[0] <= r <= prev[1]:
                out.append((hi, lo, float(r)))
    return out


def difficulty(vecs, a, b):
    return float(1 - vecs[a]@vecs[b])          # rows are unit-normalised PPMI-SVD vectors


def select_v4(counts, vecs, exclude, rng, min_train=200, per_tertile=PER_TERTILE, n_controls=N_CONTROLS):
    cand = [w for w in range(30, len(counts)) if counts[w] >= min_train and w not in exclude]
    vp = [(a, b, r, difficulty(vecs, a, b)) for a, b, r in valid_pairs(counts, cand)]
    if not vp:
        return [], [], {'n_candidates': len(cand), 'n_valid_pairs': 0}
    q1, q2 = np.quantile([x[3] for x in vp], [1/3, 2/3]); used = set(); pairs = []
    tert = {'sukar': [x for x in vp if x[3] <= q1], 'sederhana': [x for x in vp if q1 < x[3] <= q2], 'mudah': [x for x in vp if x[3] > q2]}
    for name in ('sukar', 'sederhana', 'mudah'):                     # most constrained (low-distinctness) first
        got = 0
        for idx in rng.permutation(len(tert[name])):
            a, b, r, d = tert[name][idx]
            if a in used or b in used:
                continue
            pairs.append({'kind': 'random', 'stratum': '50:50', 'tertile': name, 'a': int(a), 'b': int(b), 'r_train': r, 'difficulty_d': d})
            used |= {a, b}; got += 1
            if got == per_tertile:
                break
    free = [w for w in cand if w not in used]; pick = rng.choice(free, size=n_controls, replace=False)
    controls = [{'kind': 'control', 'stratum': 'p=0.5', 'a': int(w), 'p': .5} for w in pick]
    return pairs, controls, {'n_candidates': len(cand), 'n_valid_pairs': len(vp), 'tertile_cuts': [float(q1), float(q2)],
                             'tertile_pool_sizes': {k: len(v) for k, v in tert.items()}}


def excluded_words(client):
    from scripts.audit_text8_canonical_evaluator import artifact_dir
    out = set()
    for run in ('1bc4d785bb8a4ca2a92fbf596a5b59c1', V3B_RUN):
        info = json.loads((artifact_dir(client, run)/'fixture.json').read_text())
        out |= {p['a'] for p in info['pairs']} | {p['b'] for p in info['pairs']} | {c['a'] for c in info['controls']}
    return out


def build():
    import mlflow
    from mlflow.tracking import MlflowClient
    from scripts.validate_pseudoword_v3b import fit_articles
    from scripts.build_pseudoword_fixture import merged_windows, ppmi_vectors
    from scripts.build_sense_gate_windows import windows_for
    from scripts.validate_pseudoword_auc import MIN_SUPPORT, N_BOOT, sample_pairs, ctx, kmeans2, auc, tv_sim, KAPPA
    from word_energy.text8_development import sha_array
    from word_energy.tracking import RunContract, log_contract, tracking_uri
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); rng = np.random.default_rng(SEED)
    words, train_docs, eval_docs = fit_articles(client); vocab = {w: i for i, w in enumerate(words)}; stop = set(words[:30])
    c0, q0, _, _ = windows_for(train_docs, vocab, stop); counts = np.bincount(c0, minlength=len(words))
    vecs0 = ppmi_vectors(c0, q0, len(words))                          # unmerged PW-TRAIN, used only for difficulty d
    pairs, controls, meta = select_v4(counts, vecs0, excluded_words(client), rng)
    merge = {words[p['b']]: words[p['a']] for p in pairs}; origin_of = {p['a'] for p in pairs}; control_p = {c['a']: c['p'] for c in controls}
    D = {}
    for name, docs in (('train', train_docs), ('eval', eval_docs)):
        for f, arr in merged_windows(docs, vocab, words, stop, merge, origin_of, control_p, rng).items():
            D[f'{name}_{f}'] = arr
    wr = np.random.default_rng(WIN_SEED); tr = np.sort(wr.choice(len(D['train_center']), N_TRAIN, replace=False))
    for f in ('center', 'cues'):
        D[f'pw4_{f}'] = D[f'train_{f}'][tr]
    vecs = ppmi_vectors(D['train_center'], D['train_cues'], len(words))
    targets = [(p['a'], 'random', p['tertile'], words[p['a']] + '/' + words[p['b']]) for p in pairs] + [(c['a'], 'control', 'p=0.5', words[c['a']]) for c in controls]
    srng = np.random.default_rng(SEED); rows = []
    for t, kind, grp, label in targets:
        ev = np.flatnonzero(D['eval_target'] == t); trn = np.flatnonzero(D['train_target'] == t); o = D['eval_origin'][ev]; doc = D['eval_doc'][ev]
        sup = [int((o == 0).sum()), int((o == 1).sum())]
        if min(sup) < MIN_SUPPORT:
            rows.append({'target': label, 'kind': kind, 'group': grp, 'included': False, 'support': sup}); continue
        same, diff = sample_pairs(o, doc, srng); Xe = ctx(vecs, D['eval_cues'][ev]); C = kmeans2(ctx(vecs, D['train_cues'][trn]), srng)
        lg = KAPPA*Xe@C.T; Pm = np.exp(lg - lg.max(1, keepdims=True)); Pm /= Pm.sum(1, keepdims=True)
        O = np.eye(2)[o]; Bl = np.full((len(o), 2), .5)
        rows.append({'target': label, 'kind': kind, 'group': grp, 'included': True, 'support': sup,
                     'auc_oracle': auc(tv_sim(O, same), tv_sim(O, diff)), 'auc_blind': auc(tv_sim(Bl, same), tv_sim(Bl, diff)),
                     'auc_mssg': auc(tv_sim(Pm, same), tv_sim(Pm, diff))})
    inc = [r for r in rows if r['included']]; ctrl = [r for r in inc if r['kind'] == 'control']; brng = np.random.default_rng(SEED)
    cm = np.array([r['auc_mssg'] for r in ctrl]); boot = [cm[brng.integers(len(cm), size=len(cm))].mean() for _ in range(N_BOOT)] if len(cm) else [.5]
    checks = {'V1_oracle_and_blind': all(abs(r['auc_oracle'] - 1) < 1e-12 and abs(r['auc_blind'] - .5) < 1e-12 for r in inc),
              'V2_controls_contain_half': bool(len(ctrl) > 0 and np.quantile(boot, .025) <= .5 <= np.quantile(boot, .975)),
              'n_eligible_random': sum(r['kind'] == 'random' for r in inc)}
    checks['eligible_ok'] = checks['n_eligible_random'] >= MIN_ELIGIBLE
    info = {'seed': SEED, 'pairs': [dict(p, a_word=words[p['a']], b_word=words[p['b']]) for p in pairs], 'controls': [dict(c, word=words[c['a']]) for c in controls],
            'selection': meta, 'checks': checks, 'hashes': {n: sha_array(a) for n, a in D.items()}, 'n_windows': {n: int(len(D[f'{n}_center'])) for n in ('train', 'eval', 'pw4')}}
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name='s1-v4-fixture') as run:
        mlflow.set_tags({'stage': 'pindaan30-s1', 'execution_tier': 'classical', 'device_class': 'cpu_gpu_simulator', 'semcor_read': 'false', 'training': 'none'})
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'S1 V4 pseudoword fixture: new 50:50 pairs in PW-TRAIN difficulty tertiles', 'not applicable',
                     'origin labels {0,1}', 'not applicable', 'no sampler', SEED, '540 FIT articles (v3b split)', 'PW-TRAIN selection only; PW-EVAL scored; holdout and SemCor untouched',
                     'no graph', 'same articles as V3b with new targets'), {'checks': checks})
        mlflow.log_dict(info, 'fixture.json'); mlflow.log_dict({'per_target': rows}, 'validation.json')
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'v4_windows.npz'; np.savez_compressed(p, **D); mlflow.log_artifact(str(p), 'dataset')
        mlflow.log_artifact(str(Path(__file__)), 'source_snapshot'); print('RUN', run.info.run_id)
    print(json.dumps({'selection': meta, 'checks': checks, 'pairs': [(p['tertile'], words[p['a']], words[p['b']], round(p['difficulty_d'], 3)) for p in pairs]}, indent=1))


# ---------------------------------------------------------------- evaluator (R4 scheme, generic)

def evaluate_targets(M, SC, D, targets, seeds=SEEDS):
    """R4 evaluator: per-target pairs (seed 20261131), 200-permutation null, 1000 target bootstrap; M[(scorer, seed)] = (f, run_id, params)."""
    from scripts.run_ising_b import evaluate
    from scripts.run_ising_b_r4 import SEED as RSEED, TYPES
    from scripts.validate_pseudoword_auc import MIN_SUPPORT, N_BOOT, N_PERM, auc, sample_pairs, tv_sim
    from scripts.validate_pseudoword_v3b import sample_typed
    rng = np.random.default_rng(RSEED); per = []; store = {}

    def aucs(P, pairs):
        (same, diff), (aa, bb, ab) = pairs; d = tv_sim(P, ab)
        return {'bal': auc(tv_sim(P, same), tv_sim(P, diff)), 'aa': auc(tv_sim(P, aa), d), 'bb': auc(tv_sim(P, bb), d)}
    for t, kind, stratum, label in targets:
        ev = np.flatnonzero(D['eval_target'] == t); o = D['eval_origin'][ev]; doc = D['eval_doc'][ev]; sup = [int((o == 0).sum()), int((o == 1).sum())]
        if min(sup) < MIN_SUPPORT:
            per.append({'target': label, 'kind': kind, 'stratum': stratum, 'included': False, 'support': sup}); continue
        pairs = (sample_pairs(o, doc, rng), sample_typed(o, doc, rng)); cen, cq = D['eval_center'][ev], D['eval_cues'][ev]
        Ps = {f'{a}:{s}': evaluate(M[(a, s)][0], M[(a, s)][2], cen, cq)[0] for a in SC for s in seeds}
        sc = {k: aucs(P, pairs) for k, P in Ps.items()}; row = {'target': label, 'kind': kind, 'stratum': stratum, 'included': True, 'support': sup}
        for ty in TYPES:
            for a in SC:
                row[f'auc_{a}_{ty}_by_seed'] = [sc[f'{a}:{s}'][ty] for s in seeds]; row[f'auc_{a}_{ty}'] = float(np.mean(row[f'auc_{a}_{ty}_by_seed']))
        per.append(row); store[label] = (Ps, o, doc)
    inc = [r for r in per if r['included']]; groups = sorted({(r['kind'], r['stratum']) for r in inc})
    nkeys = list(SC) + [f'{a}:{s}' for a in SC for s in seeds]; prng = np.random.default_rng(RSEED); null = {(g, ty, k): [] for g in groups for ty in TYPES for k in nkeys}
    for _ in range(N_PERM):
        vals = {k: [] for k in null}
        for r in inc:
            Ps, o, doc = store[r['target']]; op = prng.permutation(o); pairs = (sample_pairs(op, doc, prng), sample_typed(op, doc, prng))
            if min(len(pairs[0][0]), len(pairs[0][1]), len(pairs[1][0])) == 0:
                continue
            sc = {k: aucs(P, pairs) for k, P in Ps.items()}; g = (r['kind'], r['stratum'])
            for ty in TYPES:
                for a in SC:
                    vals[(g, ty, a)].append(np.mean([sc[f'{a}:{s}'][ty] for s in seeds]))
                    for s in seeds:
                        vals[(g, ty, f'{a}:{s}')].append(sc[f'{a}:{s}'][ty])
        for k in vals:
            null[k].append(float(np.mean(vals[k])))
    brng = np.random.default_rng(RSEED); summary = {}
    for g in groups:
        rs = [r for r in inc if (r['kind'], r['stratum']) == g]; idx = [brng.integers(len(rs), size=len(rs)) for _ in range(N_BOOT)]; out = {'n_targets': len(rs)}
        for ty in TYPES:
            A = {a: np.array([r[f'auc_{a}_{ty}'] for r in rs]) for a in SC}
            for a in SC:
                nm = float(np.mean(null[(g, ty, a)])); b = np.array([A[a][i].mean() for i in idx])
                out[f'{a}_{ty}'] = {'macro_auc': float(A[a].mean()), 'null_mean': nm, 'minus_null_ci95': (np.quantile(b, [.025, .975]) - nm).tolist()}
                for s_i, s in enumerate(seeds):
                    m = float(np.mean([r[f'auc_{a}_{ty}_by_seed'][s_i] for r in rs])); q = float(np.quantile(null[(g, ty, f'{a}:{s}')], .975))
                    out[f'{a}:{s}_{ty}'] = {'macro_auc': m, 'null_q975': q, 'above_null': bool(m > q)}
            for a, b_ in [(x, y) for x in SC for y in SC if x != y]:
                dd = np.array([(A[a] - A[b_])[i].mean() for i in idx]); out[f'{a}-{b_}_{ty}'] = {'mean': float((A[a] - A[b_]).mean()), 'ci95': np.quantile(dd, [.025, .975]).tolist()}
        summary[f'{g[0]}:{g[1]}'] = out
    return per, summary


def identity():
    """Rescore V3b with pinned R4 B2/IB2s checkpoints through evaluate_targets; compare with R4 (<= 1e-12)."""
    from mlflow.tracking import MlflowClient
    from word_energy.tracking import tracking_uri
    from word_energy import ising_selector_b as IBm, sense_mixture_b as Bm
    from scripts.run_ising_b_r4warm import load_eval, pinned, identity_check, PW_RUN
    from scripts.run_ising_b_r4 import TEACHER
    client = MlflowClient(tracking_uri()); info, D = load_eval(client); rec = json.loads(Path(client.download_artifacts(R4_RUN, 'results.json')).read_text())
    M = {}
    for s in SEEDS:
        M[('B2', s)] = (Bm.make_functions(),) + pinned(client, rec['checkpoints'][f'B2:{s}'], TEACHER.format(s), PW_RUN)
        M[('IB2s', s)] = (IBm.make_functions(),) + pinned(client, rec['checkpoints'][f'IB2s:{s}'], f'ising-b-r4-IB2-seed{s}', PW_RUN)
    targets = [(p['a'], 'random', p['stratum'], p['a_word'] + '/' + p['b_word']) for p in info['pairs']] + [(c['a'], 'control', c['stratum'], c['word']) for c in info['controls']]
    _, summary = evaluate_targets(M, ('B2', 'IB2s'), D, targets); bad = identity_check(summary, rec['summary'])
    out = {'identical': not bad, 'mismatches': bad[:10]}; Path(ROOT/'.s1_identity.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out))


# ---------------------------------------------------------------- decision (S1.4)

def primary(group, key):
    pooled = group[f'{key}_bal']['minus_null_ci95'][0] > 0; seeds = sum(group[f'{key}:{s}_bal']['above_null'] for s in SEEDS)
    return {'pooled_lb_gt_0': bool(pooled), 'seeds_above_null': int(seeds), 'pass': bool(pooled and seeds >= 2)}


def paired_delta(rows, a='IB2', b='B2', n_boot=1000, seed=20261131):
    d = np.array([r[f'auc_{a}_bal'] - r[f'auc_{b}_bal'] for r in rows]); rng = np.random.default_rng(seed)
    boot = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(n_boot)]
    return float(d.mean()), np.quantile(boot, [.025, .975]).tolist()


def decide_rule(valid, n_eligible, prim_ib, prim_b2, mean, ci, margin=MARGIN):
    if not valid or n_eligible < MIN_ELIGIBLE or not all(math.isfinite(x) for x in [mean, *ci]):
        return 'benchmark_invalid'
    if not (prim_ib['pass'] and prim_b2['pass']):
        return 'models_not_above_null'
    lo, hi = ci
    if lo > 0 and mean >= margin:
        return 'ib_advantage'
    if hi < 0 and mean <= -margin:
        return 'b2_advantage'
    if -margin <= lo and hi <= margin:
        return 'ib_b2_equivalent'
    return 'ib_b2_inconclusive'


if __name__ == '__main__':
    {'build': build, 'identity': identity}[sys.argv[1]]()
