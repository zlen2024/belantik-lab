---
language: en
tags:
- word-embedding
- energy-based-model
- ising
- thrml
- safetensors
---

# Word2Energy v2

Word2Energy v2 contains two research checkpoints using 900 independent Ising spins per word and 149,459 English word types. The main checkpoint adds lexical supervision to the earlier corpus-trained energy representation.

| Checkpoint | MRR@10 | Hits/60 |
|---|---:|---:|
| `model-wide.safetensors` (E1-D Wide) | 0.18272 | 22 |
| `model.safetensors` (Wikilex, default) | 0.20079 | 22 |
| Word2Vec 300 reference | 0.18157 | 20 |

These measurements use the same repeatedly consulted 60-word development panel. The Wide checkpoint is exploratory. The default is selected on lexical validation, and its improvement on the small historical panel is uncertain. Related terms and inflections can appear among neighbors.

## Usage

```sh
pip install -r requirements.txt
python w2e.py verify
python w2e.py nearest music
python w2e.py --checkpoint model-wide.safetensors nearest rock
python w2e.py compare bank money
```

The score is the log Bhattacharyya overlap of two unary Ising distributions. Higher (closer to zero) means greater overlap. Inputs are dimensionless spin fields with beta = 1. The CLI uses exact partition calculations on an ordinary CPU and requires neither a teacher nor external assets. `config.json` records checkpoint hashes, and `vocab.json` is ordered by checkpoint row.

## Research scope

Training used classical exact optimization. A small post-training THRML CPU simulation checked a single pair against exact energy affinity. The included ideal graph has 900 occupied vertices of degree zero. Real-device field precision, isolation of unused sites, physical capacity, sampling-based retrieval and performance have not been established. No physical Z1 measurement is reported.

## Data and provenance

- Corpus: WikiText-103, [dataset](https://huggingface.co/datasets/Salesforce/wikitext), with Wikipedia source attribution and licensing as documented by the dataset. The earlier ensemble is derived from Word2Vec-trained corpus representations.
- Default checkpoint lexical supervision: [jake-anto/wiktionary](https://huggingface.co/datasets/jake-anto/wiktionary), pinned revision `4952b37aa5e8259eccd4b06a60c45a4d316efcaa`, CC BY-SA 4.0. Source terms and notices remain applicable to source material.
- Research records: [Belantik Lab](https://github.com/zlen2024/belantik-lab/tree/sense-mechanism-gate/projects/word-energy/notes). The training split, validation selection and limitations are documented in `W2E_E1_DIRECT_RESULT.md` and `W2E_WIKILEX_RESULT.md`.

This is a research checkpoint release. The underlying source licenses remain applicable. No additional blanket license is asserted for the composite weights.
