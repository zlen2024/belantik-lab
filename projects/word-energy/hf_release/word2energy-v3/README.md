---
language: en
tags:
- word-embedding
- energy-based-model
- ising
- knowledge-distillation
- thrml
- safetensors
---

# Word2Energy v3

A teacher-free Ising word embedding with 149,459 word types and 900 unary spin fields per word, distilled from target-aware Qwen2.5-7B lexical-substitution rankings. The student initializes from RoBERTa2Static hybrid vectors and learns a shared rank-128 residual map; the distributed weights compile the learned map into per-word fields.

| Model | Historical MRR@10 | Hits/60 |
|---|---:|---:|
| Word2Vec 300 reference | 0.18157 | 20 |
| Word2Energy v2 default | 0.20079 | 22 |
| Compiled RoBERTa2Static control | 0.26993 | 33 |
| **Word2Energy v3** | **0.28553** | **33** |
| Qwen 7B rank-fusion teacher | 0.42391 | 40 |

The historical 60-word panel is reused development evidence. The paired historical gain over the compiled static control is +0.01560 (95% CI −0.04554 to +0.09731). On 512 lexical validation anchors MRR@10 rose from 0.19744 to 0.24722. One seed and 4,096 FIT anchor words were used; epoch 6 was selected on validation. The teacher retains a substantial advantage. External pretraining overlap cannot be ruled out. The student was trained on FIT-only generated rankings, not the historical gold.

## Benchmark comparison

![Historical synonym retrieval benchmark](benchmark.png)

[Numeric values, payload calculations and source notes](benchmark.csv). The horizontal axis is the stored inference weight/vector payload in MiB, including the Qwen AWQ weights and static RRF tail. It is not measured energy or runtime memory. The panel is reused development evidence; training sources and vocabulary coverage differ across models. Google News Word2Vec has 52.7% candidate OOV.

## Usage

```sh
pip install -r requirements.txt
python w2e.py verify
python w2e.py nearest music
python w2e.py compare bank money
```

The score is the exact log Bhattacharyya overlap of two unary Ising distributions. Larger values (closer to zero) indicate greater overlap. No Qwen model, RoBERTa vectors or residual map is required for inference. The standalone CLI uses ordinary CPU computations. `config.json` records the source and released checkpoint hashes.

## Simulator scope

Training is classical exact energy optimization on a GPU. A local THRML CPU check for bank–money had exact score −0.00664836 and sampled score −0.00490824 (chain SE 0.00313806). The included degree-zero graph is an ideal placement of 900 independent spins. Physical backend capacity, bias precision, isolation, host readout, latency and full-vocabulary sampled retrieval are open. No chip execution or hardware speed claim is made.

## Data and attribution

- Qwen teacher: [Qwen/Qwen2.5-7B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ), revision `b25037543e9394b818fdfca67ab2a00ecc7dd641`, Apache-2.0. Teacher weights are not included.
- Initial vectors: Prakhar Gupta and Martin Jaggi, [Obtaining Better Static Word Embeddings Using Contextual Embedding Models](https://aclanthology.org/2021.acl-long.408/), RoBERTa2Static [released embeddings](https://zenodo.org/records/5055755), release CC BY 3.0. The student modifies these representations through normalization, FIT-only ridge completion for missing types, and supervised residual projection. Original source attribution is retained. [CC BY 3.0 license](https://creativecommons.org/licenses/by/3.0/).
- FIT anchor selection uses [jake-anto/wiktionary](https://huggingface.co/datasets/jake-anto/wiktionary), revision `4952b37aa5e8259eccd4b06a60c45a4d316efcaa`, CC BY-SA 4.0. Masked FIT context windows originate from [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext).
- [Belantik Lab research records](https://github.com/zlen2024/belantik-lab/tree/sense-mechanism-gate/projects/word-energy/notes), including `W2E_QWEN_DISTILL_RESULT.md` and `W2E_LEXSUB_TEACHER_RESULT.md`.

This is a research checkpoint release. The underlying source licenses remain applicable. No additional blanket license is asserted for the composite weights.
