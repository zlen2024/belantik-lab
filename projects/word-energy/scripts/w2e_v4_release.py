"""Build hf_release/word2energy-v4 in the v3 format; `--publish` uploads and verifies it."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
REL = ROOT / 'hf_release'
OUT = REL / 'word2energy-v4'
RUN = ROOT / 'experiments/w2e/v4_e1b'
REPO = 'nel020513/word2energy-v4'
FILES = ('README.md', 'benchmark.csv', 'benchmark.png', 'config.json', 'graph.json',
         'model.safetensors', 'requirements.txt', 'vocab.json', 'w2e.py')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def chart(mrr):
    """The v3 size/performance chart with one added v4 point."""
    code = (ROOT / 'scripts/w2e_release_chart.py').read_text(encoding='utf-8')
    edits = [
        ("ROOT=Path(__file__).resolve().parents[1]/'hf_release'", f'ROOT=Path({str(OUT)!r})'),
        ("]\ncolors=", f" ('Word2Energy v4',{mrr!r},UNARY,'Word2Energy','W2E_V4_FINAL_RESULT.md','149459 x 900 float32 fields'),\n]\ncolors="),
        ("'Qwen 7B RRF':(-10,11),", "'Qwen 7B RRF':(-10,11),'Word2Energy v4':(-14,34),"),
        ("if label in ('v2 Wide',", "if label in ('Word2Energy v4','v2 Wide',"),
    ]
    for old, new in edits:
        if code.count(old) != 1:
            raise ValueError(f'chart script changed: {old}')
        code = code.replace(old, new)
    exec(compile(code, 'chart', 'exec'), {'__file__': str(ROOT / 'scripts/w2e_release_chart.py')})


def readme(final, old, hist):
    s, mean, gap = final['sets'], final['mean_score'], final['mean_v4_minus']
    arms = [('Word2Energy v4', 'v4'), ('Word2Energy v3', 'v3'), ('v2 Wide', 'v2_wide'),
            ('Word2Vec 300 (WikiText-103)', 'sgns300'), ('Classical cosine control', 'cosine_sgns')]
    final_rows = '\n'.join(
        f"| {n} | {s['final_simverb']['score'][k]:.2f} | {s['final_mturk771']['score'][k]:.2f} | "
        f"{s['final_rw']['score'][k]:.2f} | {mean[k]:.2f} |" for n, k in arms)
    old_rows = '\n'.join(
        f"| {r['benchmark']} | {r['v4']:.2f} | {r['v3']:.2f} | {r['sgns']:.2f} | {r['gaussian_best']:.2f} |"
        for r in old)
    ci = lambda k: f"{gap[k]['point']:+.2f} (95% CI {gap[k]['ci95'][0]:.2f} to {gap[k]['ci95'][1]:.2f})"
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

A teacher-free Ising word embedding with 149,459 word types and 900 unary spin fields per word. v4 combines two earlier checkpoints without new training: the v3 fields (lexical-substitution distillation) are projected to 450 spins, the v2 Wide fields (corpus-derived) are projected to 450 spins and scaled by 0.5, and each block is rotated by a fixed random orthogonal matrix. v4 is stronger on word relatedness than v3 and weaker than v3 on the historical synonym retrieval panel.

| Model | Historical MRR@10 | Hits/60 |
|---|---:|---:|
| Word2Vec 300 reference | 0.18157 | 20 |
| Word2Energy v2 default | 0.20079 | 22 |
| Word2Energy v3 | {hist['v3']['MRR10']:.5f} | {hist['v3']['hits']} |
| **Word2Energy v4** | **{hist['v4']['MRR10']:.5f}** | **{hist['v4']['hits']}** |

The 60-word panel is reused development evidence. For synonym retrieval, compare with v3 before choosing v4.

## Held-out similarity and relatedness

100 x Spearman correlation. The configuration was chosen on SimVerb-500-dev and MTurk-287; these three sets were scored once. Pairs overlapping the nine older benchmarks or v3 training pairs were removed, so the numbers are not comparable with published full-set scores.

| Model | SimVerb-test (2,079) | MTurk-771 (544) | Rare Word (1,156) | Mean |
|---|---:|---:|---:|---:|
{final_rows}

Mean difference, v4 minus v3: {ci('v3')}; minus v2 Wide: {ci('v2_wide')}; minus Word2Vec: {ci('sgns300')}; minus the classical cosine control: {ci('cosine_sgns')}. Intervals are paired bootstraps over word pairs and may be too narrow because pairs share words. Most of the gain over v2 Wide comes from SimVerb.

The classical cosine control replaces the v2 Wide block with Word2Vec vectors and uses cosine similarity. It is close to v4, so these results show a benefit from combining two representations, not an advantage specific to Ising models.

## Older benchmarks (exploratory)

These nine sets had been seen before v4 was designed. Gaussian values are the best 50-dimensional configuration per set from [Vilnis and McCallum (2015)](https://arxiv.org/abs/1412.6623), trained on a different corpus and copied from the paper.

| Benchmark | v4 | v3 | Word2Vec 300 | Gaussian best |
|---|---:|---:|---:|---:|
{old_rows}

## Size and retrieval chart

![Historical synonym retrieval benchmark](benchmark.png)

[Numeric values, payload calculations and source notes](benchmark.csv). The horizontal axis is stored inference payload in MiB, not measured energy or runtime memory. Training sources and vocabulary coverage differ across models.

## Usage

```sh
pip install -r requirements.txt
python w2e.py verify
python w2e.py nearest music
python w2e.py compare bank money
```

The score is the exact log Bhattacharyya overlap of two unary Ising distributions. Larger values (closer to zero) indicate greater overlap. No teacher or other model is required for inference. The standalone CLI uses ordinary CPU computations.

## Scope

All v4 evaluation is closed-form classical computation. No THRML simulation or chip execution was run for v4. The included degree-zero graph is an ideal placement of 900 independent spins; physical capacity, bias precision, isolation, readout and latency are open.

## Data and attribution

- v3 lineage: [Word2Energy v3](https://huggingface.co/nel020513/word2energy-v3), which uses the Apache-2.0 [Qwen2.5-7B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ) teacher (weights not included), Gupta and Jaggi's [RoBERTa2Static embeddings](https://zenodo.org/records/5055755) (CC BY 3.0, modified), and [jake-anto/wiktionary](https://huggingface.co/datasets/jake-anto/wiktionary) (CC BY-SA 4.0).
- v2 Wide lineage: [Word2Energy v2](https://huggingface.co/nel020513/word2energy-v2), derived from Word2Vec-trained representations of [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext).
- Evaluation sets are not redistributed here.

This is a research checkpoint release. The underlying source licenses remain applicable. No additional blanket license is asserted for the composite weights.
"""


def build():
    if OUT.exists():
        raise SystemExit(f'Refusing to overwrite {OUT}')
    final = json.loads((RUN / 'final.json').read_text())
    old = json.loads((RUN / 'old_benchmarks.json').read_text())
    hist = json.loads((RUN / 'historical60.json').read_text())
    dev = json.loads((RUN / 'dev.json').read_text())
    source = RUN / 'selected_fields.npz'
    if sha(source) != dev['selected_fields_sha256']:
        raise ValueError('v4 fields changed')
    v3 = REL / 'word2energy-v3'
    fields = np.load(source)['fields'].astype(np.float32)
    ids = load_file(str(v3 / 'model.safetensors'))['ids']
    OUT.mkdir()
    for name in ('vocab.json', 'graph.json', 'w2e.py', 'requirements.txt'):
        shutil.copyfile(v3 / name, OUT / name)
    save_file({'fields': np.ascontiguousarray(fields), 'ids': ids}, str(OUT / 'model.safetensors'))
    config = json.loads((v3 / 'config.json').read_text())
    config['version'] = 'v4'
    config['checkpoints'] = {'model.safetensors': {
        'sha256': sha(OUT / 'model.safetensors'), 'source_npz_sha256': sha(source),
        'historical_mrr10': hist['v4']['MRR10'], 'historical_hits_at10': hist['v4']['hits'], 'historical_anchors': 60,
        'description': 'v3 (450 spins) + 0.5 x v2 Wide (450 spins), projected and rotated; chosen on development sets',
        'max_abs_field': float(np.abs(fields).max())}}
    (OUT / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8', newline='\n')
    chart(hist['v4']['MRR10'])
    (OUT / 'README.md').write_text(readme(final, old, hist), encoding='utf-8', newline='\n')
    (OUT / 'SHA256SUMS').write_text(''.join(f'{sha(OUT / n)}  {n}\n' for n in sorted(FILES)), encoding='ascii', newline='\n')
    print('BUILT', OUT)


def publish():
    from huggingface_hub import HfApi
    for line in (OUT / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ')
        if sha(OUT / name) != digest:
            raise ValueError(f'manifest mismatch: {name}')
    allowed = {*FILES, 'SHA256SUMS'}
    api = HfApi(token=True)
    if api.whoami()['name'] != REPO.split('/')[0]:
        raise ValueError('Wrong account')
    if not api.repo_exists(REPO):
        api.create_repo(REPO, private=False)
    elif [f for f in api.list_repo_files(REPO) if f != '.gitattributes']:
        # an interrupted first upload leaves an empty repo, which is safe to fill
        raise ValueError('Repository already has files; refusing to overwrite')
    commit = api.upload_folder(repo_id=REPO, folder_path=OUT, allow_patterns=sorted(allowed),
                               commit_message='Word2Energy v4: verified Ising checkpoint and standalone runtime')
    info = api.model_info(REPO, revision=commit.oid, files_metadata=True)
    remote = {f.rfilename: f for f in info.siblings if f.rfilename != '.gitattributes'}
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
    record = {'repo': REPO, 'revision': commit.oid, 'url': f'https://huggingface.co/{REPO}',
              'verification': 'all files, sizes and hashes verified', 'files': sorted(allowed)}
    (OUT / 'PUBLISHED.json').write_text(json.dumps(record, indent=2))
    print('PUBLISHED', json.dumps(record))


if __name__ == '__main__':
    publish() if '--publish' in sys.argv else build()
