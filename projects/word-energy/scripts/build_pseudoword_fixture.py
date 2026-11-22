"""R4a pseudoword fixture (RESEARCH_SUPPORT_PLAN.md §4, §7.4 step 3): known-answer polysemy on real WikiText.

Frozen spec (committed before the first run):
  source    : the 540 FIT articles of 3387fc4fb99646f1b7aacd518f39bf10 (same check as build_sense_gate_windows);
              holdout articles are never tokenised; SemCor is not read.
  split     : articles sorted by sha256('pseudoword-split-v1:'+title); first 270 = PW-TRAIN, last 270 = PW-EVAL.
              All selection uses PW-TRAIN counts only.
  candidates: vocabulary ids 30..1999 (not the 30 most frequent) with PW-TRAIN center count >= 200 in the
              ORIGINAL (unmerged) windows.
  strata    : prevalence r = c_a/(c_a+c_b) of the more frequent member a, in [.45,.55], [.65,.75] or [.85,.95].
  random    : 10 pairs per stratum, drawn uniformly without word reuse, seed 20261125.
  hard      : 5 pairs per stratum, greedy highest cosine of PPMI-SVD word vectors (PW-TRAIN original windows,
              context smoothing 0.75, 50 dims, U*sqrt(S)), disjoint from all other selected words. This is a
              distributional proxy for semantically similar pairs (no WordNet in this environment).
  controls  : 3 single words per prevalence p in {.5,.7,.9}, disjoint, PW-TRAIN count >= 200; each occurrence gets a
              random label with P(label 0) = p (seed 20261125). Any context-based scorer should give AUC ~ .5.
  merge     : in every paragraph token, member b is replaced by member a BEFORE windows are built (so spelling cannot
              leak the origin). Vocabulary size stays 2,000; b's id becomes unused. Window rule identical to
              build_sense_gate_windows (paragraph, +-8, nearest first, 4 cues, >= 2 unique cues, not stop, != center).
  output    : all windows of both halves (center, cues, k, article index) plus, for target windows, the target id,
              origin label (0 = a / 1 = b, or random label for controls) and target kind.
"""
from pathlib import Path
import hashlib, json, sys, tempfile
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.audit_text8_canonical_evaluator import artifact_dir
from scripts.build_sense_gate_windows import OFFSETS, SOURCE_RUN, VOCAB_SHA, windows_for
from scripts.build_wikitext2_document_data import FILES, TOK, parse
from word_energy.text8_development import sha_array
from word_energy.tracking import RunContract, log_contract, tracking_uri

SEED = 20261125; MIN_TRAIN = 200; DIM = 50
STRATA = {'50:50': (.45, .55), '70:30': (.65, .75), '90:10': (.85, .95)}
N_RANDOM, N_HARD, CONTROL_P = 10, 5, (.5, .7, .9)


def fit_articles(client):
    meta = json.loads((artifact_dir(client, SOURCE_RUN)/'config.json').read_text(encoding='utf8'))
    words = meta['vocabulary']
    if hashlib.sha256(json.dumps(words, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest() != VOCAB_SHA:
        raise ValueError('vocabulary hash mismatch')
    key = lambda d: hashlib.sha256(('spin8-holdout-v1:'+d['title']).encode()).hexdigest()
    fit_hashes = set(meta['fit_title_hashes']); fit = [d for d in parse('train') if key(d) in fit_hashes]
    if len(fit) != 540 or any(key(d) in set(meta['holdout_title_hashes']) for d in fit):
        raise ValueError('fit article split mismatch')
    order = sorted(fit, key=lambda d: hashlib.sha256(('pseudoword-split-v1:'+d['title']).encode()).hexdigest())
    return words, order[:270], order[270:]


def ppmi_vectors(center, cues, V, dim=DIM, smooth=.75):
    C = np.zeros((V, V))
    for col in range(cues.shape[1]):
        m = cues[:, col] >= 0
        np.add.at(C, (center[m], cues[m, col]), 1.0)
    row = C.sum(1, keepdims=True); colp = C.sum(0)**smooth; colp = colp/colp.sum()
    with np.errstate(divide='ignore', invalid='ignore'):
        pmi = np.log((C/np.maximum(row, 1))/np.maximum(colp, 1e-300)[None])
    P = np.where(np.isfinite(pmi) & (pmi > 0), pmi, 0.0)
    U, s, _ = np.linalg.svd(P, full_matrices=False)
    W = U[:, :dim]*np.sqrt(s[:dim]); n = np.linalg.norm(W, axis=1, keepdims=True)
    return W/np.maximum(n, 1e-12)


def select(counts, vecs, rng):
    cand = [w for w in range(30, len(counts)) if counts[w] >= MIN_TRAIN]; used = set(); pairs = []
    def ratio(a, b):
        return max(counts[a], counts[b])/(counts[a] + counts[b])
    for name, (lo, hi) in STRATA.items():          # hard pairs first so random pairs stay disjoint
        options = [(float(vecs[a]@vecs[b]), a, b) for i, a in enumerate(cand) for b in cand[i+1:] if lo <= ratio(a, b) <= hi]
        options.sort(reverse=True); got = 0
        for cos, a, b in options:
            if got == N_HARD:
                break
            if a in used or b in used:
                continue
            hi_w, lo_w = (a, b) if counts[a] >= counts[b] else (b, a)
            pairs.append({'kind': 'hard', 'stratum': name, 'a': hi_w, 'b': lo_w, 'cos': cos, 'r_train': ratio(a, b)}); used |= {a, b}; got += 1
    for name, (lo, hi) in STRATA.items():
        got = 0; tries = 0
        while got < N_RANDOM and tries < 200000:
            tries += 1; a, b = rng.choice(cand, size=2, replace=False)
            if a in used or b in used or not lo <= ratio(a, b) <= hi:
                continue
            hi_w, lo_w = (a, b) if counts[a] >= counts[b] else (b, a)
            pairs.append({'kind': 'random', 'stratum': name, 'a': int(hi_w), 'b': int(lo_w), 'cos': float(vecs[a]@vecs[b]), 'r_train': ratio(a, b)})
            used |= {int(a), int(b)}; got += 1
    controls = []
    free = [w for w in cand if w not in used]; pick = rng.choice(free, size=3*len(CONTROL_P), replace=False)
    for i, p in enumerate(CONTROL_P):
        for w in pick[3*i:3*i+3]:
            controls.append({'kind': 'control', 'stratum': f'p={p}', 'a': int(w), 'p': p})
    return pairs, controls


def merged_windows(docs, vocab, words, stop, merge, origin_of, control_p, rng):
    """windows_for with b->a merging and origin tracking for target centers."""
    center, cues, k, doc, target, origin = [], [], [], [], [], []
    for di, d in enumerate(docs):
        for row in d['rows']:
            raw = TOK.findall(row.lower()); toks = [merge.get(t, t) for t in raw]
            for i, w in enumerate(toks):
                if w not in vocab:
                    continue
                cs = []
                for off in OFFSETS:
                    j = i + off
                    if 0 <= j < len(toks) and toks[j] in vocab and toks[j] not in stop and toks[j] != w:
                        cs.append(vocab[toks[j]])
                cs = cs[:4]
                if len(set(cs)) < 2:
                    continue
                cid = vocab[w]; center.append(cid); cues.append(cs + [-1]*(4-len(cs))); k.append(len(cs)); doc.append(di)
                if cid in origin_of:
                    target.append(cid); origin.append(int(raw[i] != words[cid]))
                elif cid in control_p:
                    target.append(cid); origin.append(int(rng.random() >= control_p[cid]))
                else:
                    target.append(-1); origin.append(-1)
    return {n: np.array(v, np.int64) for n, v in (('center', center), ('cues', cues), ('k', k), ('doc', doc), ('target', target), ('origin', origin))}


def main():
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient(); rng = np.random.default_rng(SEED)
    words, train_docs, eval_docs = fit_articles(client); vocab = {w: i for i, w in enumerate(words)}; stop = set(words[:30])
    c0, q0, _, _ = windows_for(train_docs, vocab, stop)
    counts = np.bincount(c0, minlength=len(words)); vecs = ppmi_vectors(c0, q0, len(words))
    pairs, controls = select(counts, vecs, rng)
    merge = {words[p['b']]: words[p['a']] for p in pairs}; origin_of = {p['a'] for p in pairs}
    control_p = {c['a']: c['p'] for c in controls}
    data = {}
    for name, docs in (('train', train_docs), ('eval', eval_docs)):
        for f, arr in merged_windows(docs, vocab, words, stop, merge, origin_of, control_p, rng).items():
            data[f'{name}_{f}'] = arr
    support = {}
    for t in [p['a'] for p in pairs] + [c['a'] for c in controls]:
        for name in ('train', 'eval'):
            o = data[f'{name}_origin'][data[f'{name}_target'] == t]
            support[f'{words[t]}:{name}'] = [int((o == 0).sum()), int((o == 1).sum())]
    info = {'source_run': SOURCE_RUN, 'vocabulary_sha256': VOCAB_SHA, 'seed': SEED, 'articles': [len(train_docs), len(eval_docs)],
            'pairs': [dict(p, a_word=words[p['a']], b_word=words[p['b']]) for p in pairs],
            'controls': [dict(c, word=words[c['a']]) for c in controls], 'support': support,
            'n_windows': {n: int(len(data[f'{n}_center'])) for n in ('train', 'eval')},
            'hashes': {n: sha_array(a) for n, a in data.items()},
            'limits': 'no POS matching and no WordNet: hard pairs are a distributional proxy; paragraph windows; fit articles only'}
    mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='pseudoword-fixture-data') as run:
        mlflow.set_tag('model_family', 'pseudoword_fixture')
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'pseudoword_fixture', 'no model', 'token IDs', 'not applicable',
                     'seeded pair selection and label assignment', SEED, FILES['train'], '270 PW-TRAIN / 270 PW-EVAL fit articles; holdout and SemCor untouched',
                     'no graph', info['limits']), {k: v for k, v in info.items() if k not in ('hashes', 'support')})
        mlflow.log_dict(info, 'fixture.json')
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'pseudoword_windows.npz'; np.savez_compressed(p, **data); mlflow.log_artifact(str(p), 'dataset')
            p = Path(d)/'ppmi_vectors_original_train.npy'; np.save(p, vecs); mlflow.log_artifact(str(p), 'dataset')
        mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id); print(json.dumps({'pairs': [(q['stratum'], q['kind'], words[q['a']], words[q['b']], round(q['r_train'], 3)) for q in pairs],
                                                         'controls': [(c['stratum'], words[c['a']]) for c in controls], 'n_windows': info['n_windows']}))


if __name__ == '__main__':
    main()
