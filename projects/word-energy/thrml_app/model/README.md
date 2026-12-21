---
language:
- en
tags:
- energy-based-model
- ising
- word-embedding
- thrml
datasets:
- Salesforce/wikitext
---

# Word2Energy v1 — selector embedding

Research checkpoint for representing words as dimensionless Ising energy functions. This artifact includes intrinsic energy parameters for 150,000 word types, a vocabulary and a reproducible pair-program graph. The learned embedding API can be used independently from synonym retrieval.

Each word has 128 visible binary spins, 21 hidden selector spins and 126 trainable selector-leaf couplings. The pair program adds 128 fixed signed visible-visible couplings. The logical pair graph has 298 spins, 380 edges, two colour blocks and maximum degree six. Spins use {-1,+1}; beta = 1. The graph coordinates were verified against an ideal Z1 offset graph. Physical Z1 execution, calibration and backend format have yet to be established.

## Files

- `model.safetensors` — float32 visible bias, selector bias, selector-leaf coupling and shared pair coupling. The contrastive scalar bias is included for reproducibility.
- `vocab.json` — ordered word IDs.
- `config.json` — architecture, provenance and hashes.
- `pair_graph.json` — logical spin order, edges, colours and ideal-grid coordinates.
- `fixture_14spin.json` — known-answer 14-p-bit program with exact spin and edge moments for backend comparison.
- `run_fixture_thrml.py` — optional local THRML verification of the fixture (requires THRML and JAX).
- `energy_embedding.py` — standalone NumPy/Safetensors loader.
- `requirements.txt` — loader dependencies.

```python
from energy_embedding import EnergyEmbedding
import numpy as np

model = EnergyEmbedding(".")
params = model.parameters("bank")
energy = model.energy("bank", np.ones(149, dtype=np.int8))
program = model.pair_ising("bank", "money")
```

## Training and evaluation

The v1 checkpoint was trained with classical exact partition ratios on the WikiText-103 training split, using skip-gram-style contrastive learning with five negatives. It used one seed (17), approximately 79.77 million in-vocabulary training tokens and 69.64 million directed positive pairs across five passes. The original selector achieved MRR@10 .12115 on a fixed 60-anchor WordNet development panel, compared with .18157 for a separate locally trained Word2Vec 300 baseline. The panel and the single-seed experiment limit the generality of these measurements. Later THRML simulation experiments operate on the same architecture and are separate checkpoint research.

The data is derived from WikiText-103 (Merity, Xiong, Bradbury and Socher, 2016), sourced from [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext), based on Wikipedia contributors' articles. The dataset's card identifies CC BY-SA and GFDL-related licensing metadata. This draft includes no corpus text or synonym labels. The weight redistribution license remains to be confirmed by the project owner before publication.

This is a local release candidate. Its pair-program representation is a research interchange schema, with no verified Z1 firmware import compatibility.

The local THRML fixture (32 chains, 128 warm-up sweeps, 2,048 samples per chain) achieved spin-mean RMSE .00357 and edge-mean RMSE .00461 against exact enumeration of 16,384 states.
