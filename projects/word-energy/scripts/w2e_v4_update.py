"""Update the published v4: new default checkpoint with a Google News block, old one kept as model-base.

`python w2e_v4_update.py` rebuilds the local folder; `--publish` commits it and verifies the Hub copy.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w2e_v4_release import OUT, REPO, ROOT, RUN, chart, sha

NEW = ROOT / 'experiments/w2e/v5_gnews'
BASE_SHA = 'b7157f91e4842a9252e3faeeb862eaebd05971dd057d3e872984cec146185c95'
FILES = ('README.md', 'benchmark.csv', 'benchmark.png', 'config.json', 'graph.json', 'model-base.safetensors',
         'model.safetensors', 'requirements.txt', 'vocab.json', 'w2e.py')


def readme(result, hist, old, final):
    nine = '\n'.join(
        f"| {r['benchmark']} | {result['scores'][r['benchmark']]['v5r']:.2f} | {r['v4']:.2f} | "
        f"{result['scores'][r['benchmark']]['gnews_cosine']:.2f} | {r['sgns']:.2f} | {r['gaussian_best']:.2f} |"
        for r in old)
    sets = (('final_simverb', 'SimVerb-test'), ('final_mturk771', 'MTurk-771'), ('final_rw', 'Rare Word'))
    held = '\n'.join(
        f"| {label} ({final['sets'][k]['n']:,}) | {result['scores'][k]['v5r']:.2f} | "
        f"{final['sets'][k]['score']['v4']:.2f} | {result['scores'][k]['gnews_cosine']:.2f} |" for k, label in sets)
    return f"""---
language: en
tags:
- word-embedding
- energy-based-model
- ising
- thrml
- safetensors
---

# Word2Energy v4

A standalone Ising word embedding with 149,459 word types and 900 unary spin fields per word (J = 0, |h| <= 0.5).

| Checkpoint | Contents (spins) | Historical MRR@10 | Hits/60 |
|---|---|---:|---:|
| `model.safetensors` (default) | 300 v3 + 300 v2 Wide + 300 Google News word2vec | {hist['v4_gnews']['MRR10']:.5f} | {hist['v4_gnews']['hits']} |
| `model-base.safetensors` | 450 v3 + 450 v2 Wide, no Google News | {hist['v4_base']['MRR10']:.5f} | {hist['v4_base']['hits']} |

For reference on the same reused 60-word synonym panel: Word2Energy v3 0.28553 (33 hits), Word2Vec 300 local 0.18157 (20 hits). For synonym retrieval, compare with v3 before choosing v4.

## Word similarity and relatedness (exploratory)

100 x Spearman correlation. **These nine sets had been seen before either checkpoint was built, so they are not an independent test.** The default checkpoint was chosen among 15 configurations on MTurk-287 only.

| Benchmark | v4 default | v4 base | Google News cosine 300D | Word2Vec 300 (WikiText-103) | Gaussian best |
|---|---:|---:|---:|---:|---:|
{nine}

The default checkpoint is higher than the local Word2Vec and the paper's Gaussian embeddings on all nine by point estimate. Read this with care:

- Most of the gain comes from the Google News vectors, which were trained on about 100 billion words. Compare the Google News cosine column.
- MC (30 pairs) is a tie with Word2Vec.
- Word2Vec 300 is trained on WikiText-103, and the Gaussian values ([Vilnis and McCallum, 2015](https://arxiv.org/abs/1412.6623), 50 dimensions) are copied from the paper. Corpora and capacity differ.

## Other sets

The base checkpoint was scored once on these sets, held out at the time. The default checkpoint was built afterwards, so its numbers here are not a held-out test. Pairs overlapping the nine older benchmarks or v3 training pairs were removed.

| Set (pairs) | v4 default | v4 base | Google News cosine |
|---|---:|---:|---:|
{held}

## Size and retrieval chart

![Historical synonym retrieval benchmark](benchmark.png)

[Numeric values, payload calculations and source notes](benchmark.csv). The horizontal axis is stored inference payload in MiB, not measured energy or runtime memory. Training sources and vocabulary coverage differ across models.

## Usage

```sh
pip install -r requirements.txt
python w2e.py verify
python w2e.py nearest music
python w2e.py compare bank money
python w2e.py --checkpoint model-base.safetensors nearest music
```

The score is the exact log Bhattacharyya overlap of two unary Ising distributions. Larger values (closer to zero) indicate greater overlap. No other model or vector file is required for inference.

## Scope

All evaluation is closed-form classical computation. No THRML simulation or chip execution was run for v4. The included degree-zero graph is an ideal placement of 900 independent spins; physical capacity, bias precision, isolation, readout and latency are open.

## Data and attribution

- v3 block: [Word2Energy v3](https://huggingface.co/nel020513/word2energy-v3), which uses the Apache-2.0 [Qwen2.5-7B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ) teacher (weights not included), Gupta and Jaggi's [RoBERTa2Static embeddings](https://zenodo.org/records/5055755) (CC BY 3.0, modified), and [jake-anto/wiktionary](https://huggingface.co/datasets/jake-anto/wiktionary) (CC BY-SA 4.0).
- v2 Wide block: [Word2Energy v2](https://huggingface.co/nel020513/word2energy-v2), derived from Word2Vec-trained representations of [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext).
- Google News block (default checkpoint): pretrained `GoogleNews-vectors-negative300` from the [word2vec project](https://code.google.com/archive/p/word2vec/) (Mikolov et al., 2013), modified by normalization, rotation and ridge completion of {149459 - result['coverage']:,} missing words. The word2vec code is Apache-2.0; we could not confirm the licence terms stated for the pretrained vectors themselves. Check them before redistributing or using the default checkpoint commercially.
- Evaluation sets are not redistributed here.

This is a research checkpoint release. The underlying source licenses remain applicable. No additional blanket license is asserted for the composite weights.
"""


def build():
    result = json.loads((NEW / 'result.json').read_text())
    hist = json.loads((NEW / 'historical60.json').read_text())
    old = json.loads((RUN / 'old_benchmarks.json').read_text())
    final = json.loads((RUN / 'final.json').read_text())
    if (OUT / 'model-base.safetensors').exists() or sha(OUT / 'model.safetensors') != BASE_SHA:
        raise SystemExit('Folder is not the published v4; refusing to rebuild')
    source = NEW / 'v5r_fields.npz'
    if sha(source) != result['v5r_fields_sha256']:
        raise ValueError('fields changed')
    fields = np.load(source)['fields'].astype(np.float32)
    ids = load_file(str(OUT / 'model.safetensors'))['ids']
    shutil.copyfile(OUT / 'model.safetensors', OUT / 'model-base.safetensors')
    save_file({'fields': np.ascontiguousarray(fields), 'ids': ids}, str(OUT / 'model.safetensors'))
    config = json.loads((OUT / 'config.json').read_text())
    base = config['checkpoints']['model.safetensors']
    config['checkpoints'] = {
        'model.safetensors': {
            'sha256': sha(OUT / 'model.safetensors'), 'source_npz_sha256': sha(source),
            'historical_mrr10': hist['v4_gnews']['MRR10'], 'historical_hits_at10': hist['v4_gnews']['hits'],
            'historical_anchors': 60,
            'description': 'v3 + v2 Wide + Google News word2vec, 300 spins each; chosen on MTurk-287',
            'max_abs_field': float(np.abs(fields).max())},
        'model-base.safetensors': base}
    (OUT / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8', newline='\n')
    chart(hist['v4_gnews']['MRR10'])
    (OUT / 'README.md').write_text(readme(result, hist, old, final), encoding='utf-8', newline='\n')
    (OUT / 'SHA256SUMS').write_text(''.join(f'{sha(OUT / n)}  {n}\n' for n in sorted(FILES)), encoding='ascii', newline='\n')
    print('BUILT', OUT)


def publish():
    from huggingface_hub import CommitOperationAdd, HfApi
    for line in (OUT / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ')
        if sha(OUT / name) != digest:
            raise ValueError(f'manifest mismatch: {name}')
    record = json.loads((OUT / 'PUBLISHED.json').read_text())
    api = HfApi(token=True)
    if api.whoami()['name'] != REPO.split('/')[0]:
        raise ValueError('Wrong account')
    info = api.model_info(REPO)
    if info.sha != record['revision']:
        raise ValueError('Unexpected remote modification')
    allowed = {*FILES, 'SHA256SUMS'}
    commit = api.create_commit(
        repo_id=REPO, parent_commit=info.sha,
        commit_message='v4: add Google News block as default checkpoint, keep previous one as model-base',
        operations=[CommitOperationAdd(path_in_repo=n, path_or_fileobj=OUT / n) for n in sorted(allowed)])
    remote = {f.rfilename: f for f in api.model_info(REPO, revision=commit.oid, files_metadata=True).siblings
              if f.rfilename != '.gitattributes'}
    if set(remote) != allowed:
        raise ValueError('Remote file list mismatch')
    for name, r in remote.items():
        path = OUT / name
        if r.size != path.stat().st_size:
            raise ValueError(f'size mismatch: {name}')
        if r.lfs is not None:
            if r.lfs.sha256 != sha(path):
                raise ValueError(f'hash mismatch: {name}')
        elif r.blob_id != hashlib.sha1(f'blob {r.size}\0'.encode() + path.read_bytes()).hexdigest():
            raise ValueError(f'blob mismatch: {name}')
    record.update(previous_revision=record['revision'], revision=commit.oid, files=sorted(allowed))
    (OUT / 'PUBLISHED.json').write_text(json.dumps(record, indent=2))
    print('PUBLISHED', json.dumps(record))


if __name__ == '__main__':
    publish() if '--publish' in sys.argv else build()
