---
language:
- en
tags:
- word-embedding
- energy-based-model
- ising
- thrml
- jax
- safetensors
datasets:
- Salesforce/wikitext
---

# Word2Energy v1

**Ising Energy Landscapes as Word Representations for Energy-Efficient Probabilistic Hardware**

Word2Energy assigns each of 150,000 English word types a probability distribution over binary spins. The CLI uses [THRML](https://github.com/Extropic-AI/thrml) to sample a word's Ising graph on CPU. You can compare two words, search the full vocabulary, or export a single word's learned parameters.

This checkpoint was trained with classical exact partition ratios. THRML is used here for simulated inference. Physical Z1 compatibility, speed and energy savings remain untested. This research release uses a standalone Python loader. It does not require Transformers or a hosted inference endpoint.

## Quick start

Use Python 3.13 on a 64-bit system. Copy the model ID shown at the top of this page in place of `OWNER/word2energy-v1`. For private access, log in to an account with read access. If you already have this folder, start at the environment setup.

```sh
python -m pip install -U huggingface_hub
hf auth login
hf download OWNER/word2energy-v1 --local-dir word2energy-v1
cd word2energy-v1
```

### Windows PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe w2e.py verify
.\.venv\Scripts\python.exe w2e.py compare king queen
.\.venv\Scripts\python.exe w2e.py nearest king --top 10
```

### Linux or macOS with compatible CPU wheels

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python w2e.py verify
python w2e.py compare king queen
python w2e.py nearest king --top 10
```

Windows CPU is the reference platform. Wheel availability on other platforms may differ. See the [Hugging Face CLI guide](https://huggingface.co/docs/huggingface_hub/en/guides/cli) for authentication and snapshot downloads. Use `hf download OWNER/word2energy-v1 --revision COMMIT_SHA --local-dir word2energy-v1` to reproduce a specific snapshot.

## Read the results

- `verify` checks SHA-256 for the weights and vocabulary, checks the pair graph and compares 512 sampled word representations against the analytic selector probabilities. The RMSE threshold of 0.04 is a smoke check. It does not certify mixing for every word.
- `compare king queen` returns a distance and an overlap. Smaller distance means closer distributions. An overlap of 1 corresponds to identical distributions. It is not a probability that two words are synonyms.
- `nearest king --top 10` samples 150,000 word graphs, excludes the query and ranks 149,999 candidates. Progress goes to stderr. Standard output is JSON, so `python w2e.py nearest cat --top 10 > cat.json` saves the result. The command accepts 1–100 neighbours.
- `export bank bank.npz` saves the learned fields and couplings for one word without running the sampler. Choose a new filename each time. For export alone, NumPy and Safetensors suffice.
- `python run_fixture_thrml.py` checks a separate 14-spin pair fixture against 16,384 enumerated states. The reference results are in `fixture_thrml_result.json`.

A reference CPU run for `king` returned **prince, munster, pretender, queen, darnley, harclay, crown, thelburg, coenwulf, amalric**. The estimated distance between *king* and *queen* was 1.3573. Names and associations can rank highly. Sampling and library versions can change close rankings.

## How it works

Each word has 128 visible spins, 21 hidden selectors and 126 selector-to-visible couplings. Each selector controls a disjoint group of six visible spins. Two visible spins have no neighbours. Spins take values −1 and +1 at β = 1. The word energy is dimensionless.

```text
E(v,s) = − sum_i h_i v_i − sum_b a_b s_b − sum_b sum_j J_bj s_b v_(6b+j)
P(v,s) = exp(−E(v,s)) / Z
```

THRML alternates the two colour blocks using Gibbs sampling. The CLI uses one chain per word, eight warm-up sweeps, 32 samples, seed 1818 folded with the vocabulary ID, and batches of 512. It estimates selector probabilities by averaging their conditional probabilities given the sampled leaves. The host enumerates the 64 visible states conditional on each selector value and mixes them using these estimates. The two free spins are solved analytically.

For each module the overlap is the sum of square roots of corresponding probability products. The distance is the negative sum of the log overlaps across 21 modules and both free spins. This is equivalent to ranking by Hellinger distance for normalized distributions. The host ranks candidates and discards each batch. No precomputed vocabulary probability cache is required.

The two-word graph in `pair_graph.json` is a separate research export with 298 spins and 380 edges. It adds 128 signed cross-word couplings. The CLI compares two single-word distributions and does not jointly sample that graph. Its ideal-grid coordinates do not certify a physical backend.

## Python API

```python
from energy_embedding import EnergyEmbedding
import numpy as np

model = EnergyEmbedding(".")
params = model.parameters("bank")
print(params["visible_bias"].shape)        # (128,)
print(params["selector_bias"].shape)       # (21,)
print(params["selector_coupling"].shape)   # (21, 6)
print(model.energy("bank", np.ones(149, dtype=np.int8)))
pair = model.pair_ising("bank", "money")
print(len(pair["edges"]))                  # 380
```

## Training and evidence

The training data came from the [WikiText-103 training split](https://huggingface.co/datasets/Salesforce/wikitext), derived from Wikipedia contributors' articles. See Merity, Xiong, Bradbury and Socher, [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843). The training stream contained 79,770,058 in-vocabulary tokens. The skip-gram-style recipe used a random window up to five, five negatives per positive, SGD, seed 17, five passes and a 4% sample of candidate pairs. It processed 69,644,288 directed positives.

The original classical readout was evaluated on a fixed 60-anchor WordNet development panel. The table reports that evaluation. The sampled CLI was checked separately on example words.

| Model | MRR@10 | Anchors with a synonym in top 10 |
|---|---:|---:|
| Word2Energy v1, 128 + selectors | 0.12115 | 13/60 |
| Independent 128-spin control | 0.12076 | 14/60 |
| Local Word2Vec 300 reference | 0.18157 | 20/60 |

The panel was used during development. Training exposure and compute differ across recipes. One seed and this small panel do not establish a selector advantage, parity with Word2Vec or general word-sense disambiguation. Fixed word types have no sentence input. Expect associations, corpus biases and noisy rare-word neighbours.

## Files and provenance

The FP32 weights occupy 165,000,988 bytes. `model.safetensors` contains visible fields, selector fields, selector couplings, the shared pair couplings and a scalar training bias. `vocab.json` fixes the row order. `config.json` records the original checkpoint and exported weight hashes. `SHA256SUMS` lists file digests for this snapshot. Only inference artifacts are included. No optimizer state, training corpus, WordNet labels, access tokens or retrieval index are required.

The project owner has not granted a redistribution license for this checkpoint or the accompanying code. Keep this copy private pending rights review. Consult the upstream sources for their respective terms.

## Troubleshooting

A checksum mismatch usually means that the weights were downloaded incompletely or a Git LFS pointer was copied. Download the complete snapshot using `hf download`. An unknown word needs a vocabulary entry. Try a single lowercase English token. The first command in a new process includes JAX compilation. Use `compare` for a quick pair check before scanning the full vocabulary.

