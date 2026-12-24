---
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
| `model.safetensors` (default) | 300 v3 + 300 v2 Wide + 300 Google News word2vec | 0.24620 | 32 |
| `model-base.safetensors` | 450 v3 + 450 v2 Wide, no Google News | 0.25675 | 31 |

For reference on the same reused 60-word synonym panel: Word2Energy v3 0.28553 (33 hits), Word2Vec 300 local 0.18157 (20 hits). For synonym retrieval, compare with v3 before choosing v4.

## Word similarity and relatedness (exploratory)

100 x Spearman correlation. **These nine sets had been seen before either checkpoint was built, so they are not an independent test.** The default checkpoint was chosen among 15 configurations on MTurk-287 only.

| Benchmark | v4 default | v4 base | Google News cosine 300D | Word2Vec 300 (WikiText-103) | Gaussian best |
|---|---:|---:|---:|---:|---:|
| SimLex | 43.20 | 40.83 | 44.06 | 36.28 | 32.23 |
| WordSim | 72.76 | 66.37 | 69.47 | 69.35 | 65.49 |
| WordSim-S | 79.98 | 74.75 | 77.61 | 75.97 | 76.15 |
| WordSim-R | 66.15 | 57.83 | 62.49 | 62.42 | 58.96 |
| MEN | 78.03 | 73.59 | 76.24 | 70.89 | 71.31 |
| MC | 78.89 | 77.91 | 78.80 | 78.65 | 70.41 |
| RG | 78.37 | 73.89 | 76.01 | 73.53 | 77.00 |
| YP | 55.52 | 54.33 | 56.95 | 46.83 | 42.55 |
| Rel-122 | 68.79 | 67.31 | 68.88 | 59.61 | 53.74 |

The default checkpoint is higher than the local Word2Vec and the paper's Gaussian embeddings on all nine by point estimate. Read this with care:

- Most of the gain comes from the Google News vectors, which were trained on about 100 billion words. Compare the Google News cosine column.
- MC (30 pairs) is a tie with Word2Vec.
- Word2Vec 300 is trained on WikiText-103, and the Gaussian values ([Vilnis and McCallum, 2015](https://arxiv.org/abs/1412.6623), 50 dimensions) are copied from the paper. Corpora and capacity differ.

## Mean word-similarity score against model size

![Mean of nine similarity benchmarks against inference weight payload](mean9.png)

[Per-benchmark values and means](mean9.csv). The score is the unweighted mean of the nine sets above, which had been seen before these checkpoints were built (exploratory). The default checkpoint is 1.25 points above Google News cosine and contains Google News information itself. The Gaussian line takes the best paper variant separately on each benchmark, so it is not a single model. The vertical axis starts at 40.

## Other sets

The base checkpoint was scored once on these sets, held out at the time. The default checkpoint was built afterwards, so its numbers here are not a held-out test. Pairs overlapping the nine older benchmarks or v3 training pairs were removed.

| Set (pairs) | v4 default | v4 base | Google News cosine |
|---|---:|---:|---:|
| SimVerb-test (2,079) | 37.29 | 32.20 | 40.33 |
| MTurk-771 (544) | 65.44 | 61.85 | 63.31 |
| Rare Word (1,156) | 48.97 | 39.82 | 50.33 |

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
- Google News block (default checkpoint): pretrained `GoogleNews-vectors-negative300` from the [word2vec project](https://code.google.com/archive/p/word2vec/) (Mikolov et al., 2013), modified by normalization, rotation and ridge completion of 27,024 missing words. The word2vec code is Apache-2.0; we could not confirm the licence terms stated for the pretrained vectors themselves. Check them before redistributing or using the default checkpoint commercially.
- Evaluation sets are not redistributed here.

This is a research checkpoint release. The underlying source licenses remain applicable. No additional blanket license is asserted for the composite weights.
