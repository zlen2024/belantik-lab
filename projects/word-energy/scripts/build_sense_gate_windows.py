"""Stage 2 data (Pindaan 6): fit-only WikiText window dataset for the sense mechanism gate.

Uses only the 540 FIT articles of data run 3387fc4fb99646f1b7aacd518f39bf10 (same title-hash split,
same 2,000-word vocabulary, sha 49d34305...). Holdout articles are never tokenised here.
Cue rule as SemCor `collect`: within one paragraph, positions -8..+8 ordered by (|d|, d>0),
keep alphabetic in-vocabulary tokens that are not among the 30 most frequent words and differ
from the center word, take the first 4, require >= 2 unique cues. Every vocabulary token is a
candidate center. Windows are sampled without replacement into disjoint TRAIN (200,000) and
GATE (20,000) sets; gates are label-free and computed on GATE windows only.
"""
from pathlib import Path
import hashlib, json, sys, tempfile
import mlflow, numpy as np
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.audit_text8_canonical_evaluator import artifact_dir
from scripts.build_wikitext2_document_data import FILES, TOK, parse
from word_energy.text8_development import sha_array
from word_energy.tracking import RunContract, log_contract, tracking_uri

SOURCE_RUN = '3387fc4fb99646f1b7aacd518f39bf10'
VOCAB_SHA = '49d34305ba735823dbaacdbcc86732ba6284a80715c16c20c88092a5b50f46a6'
N_TRAIN, N_GATE, SEED = 200_000, 20_000, 20261123
OFFSETS = sorted((d for d in range(-8, 9) if d), key=lambda d: (abs(d), d > 0))


def windows_for(docs, vocab, stop):
    center, cues, k, doc_id = [], [], [], []
    for di, d in enumerate(docs):
        for row in d['rows']:
            words = TOK.findall(row.lower())
            for i, w in enumerate(words):
                if w not in vocab:
                    continue
                cs = []
                for off in OFFSETS:
                    j = i + off
                    if 0 <= j < len(words) and words[j] in vocab and words[j] not in stop and words[j] != w:
                        cs.append(vocab[words[j]])
                cs = cs[:4]
                if len(set(cs)) < 2:
                    continue
                center.append(vocab[w]); cues.append(cs + [-1]*(4-len(cs))); k.append(len(cs)); doc_id.append(di)
    return (np.array(center, np.int64), np.array(cues, np.int64), np.array(k, np.int64), np.array(doc_id, np.int64))


def main():
    mlflow.set_tracking_uri(tracking_uri()); client = MlflowClient()
    meta = json.loads((artifact_dir(client, SOURCE_RUN)/'config.json').read_text(encoding='utf8'))
    words = meta['vocabulary']
    if hashlib.sha256(json.dumps(words, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest() != VOCAB_SHA:
        raise ValueError('vocabulary hash mismatch')
    docs = parse('train')
    key = lambda d: hashlib.sha256(('spin8-holdout-v1:'+d['title']).encode()).hexdigest()
    fit_hashes = set(meta['fit_title_hashes']); fit = [d for d in docs if key(d) in fit_hashes]
    if len(fit) != 540 or any(key(d) in set(meta['holdout_title_hashes']) for d in fit):
        raise ValueError('fit article split mismatch')
    vocab = {w: i for i, w in enumerate(words)}; stop = set(words[:30])
    center, cues, k, doc_id = windows_for(fit, vocab, stop)
    rng = np.random.default_rng(SEED); pick = rng.choice(len(center), size=N_TRAIN+N_GATE, replace=False)
    tr, gt = pick[:N_TRAIN], pick[N_TRAIN:]
    data = {f'{name}_{field}': arr[idx] for name, idx in (('train', tr), ('gate', gt))
            for field, arr in (('center', center), ('cues', cues), ('k', k), ('doc', doc_id))}
    data['pool_center_counts'] = np.bincount(center, minlength=len(words))
    info = {'source_run': SOURCE_RUN, 'source_sha256': FILES['train'], 'vocabulary_sha256': VOCAB_SHA, 'fit_articles': len(fit),
            'holdout_articles_tokenised': 0, 'pool_windows': int(len(center)), 'n_train': N_TRAIN, 'n_gate': N_GATE, 'seed': SEED,
            'k_counts_train': {str(x): int(np.sum(data['train_k'] == x)) for x in (2, 3, 4)},
            'centers_never_in_pool': int(np.sum(data['pool_center_counts'] == 0)),
            'hashes': {name: sha_array(arr) for name, arr in data.items()},
            'limits': 'fit articles only; paragraph-level cue window (SemCor uses sentences); WikiText vs SemCor domain shift; no sense labels'}
    mlflow.set_experiment('word-energy-sense-mechanism-gate')
    with mlflow.start_run(run_name='stage2-fit-windows') as run:
        mlflow.set_tag('model_family', 'sense_gate_windows')
        log_contract(mlflow, RunContract('classical', 'cpu_gpu_simulator', 'sense_gate_windows', 'no model', 'token IDs', 'not applicable',
                     'seeded window sampling without replacement', SEED, FILES['train'], 'source-run fit articles only; holdout untouched',
                     'no graph', info['limits']), info)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'windows.npz'; np.savez_compressed(p, **data); mlflow.log_artifact(str(p), 'dataset')
        mlflow.log_artifact(str(Path(__file__)), 'source_snapshot')
        print('RUN', run.info.run_id, json.dumps({k: v for k, v in info.items() if k != 'hashes'}), flush=True)


if __name__ == '__main__':
    main()
