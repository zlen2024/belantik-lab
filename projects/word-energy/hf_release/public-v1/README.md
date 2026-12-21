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

Word2Energy represents English words as Ising energy landscapes. This research checkpoint covers 150,000 word types.

## Run inference with THRML

This release includes the weights, vocabulary, graph and a standalone CPU inference CLI. Use Python 3.13 in a fresh virtual environment. From a terminal with that environment active, run the following commands.

```sh
python -m pip install -U huggingface_hub
hf download nel020513/word2energy-v1 --local-dir word2energy-v1
cd word2energy-v1
python -m pip install -r requirements.txt
python w2e.py verify
python w2e.py compare king queen
python w2e.py nearest king --top 10
```

The CLI reads `vocab.json` to map a word to its row in `model.safetensors`. Keep both files together with `config.json` and `pair_graph.json`. The checkpoint contains FP32 parameters and occupies 165,000,988 bytes. The verification command checks the weight and vocabulary hashes, graph structure and a small sample of selector probabilities.

The THRML simulator samples one 149-spin graph per word on CPU. The host calculates distribution overlap and ranks neighbours. A smaller distance indicates more overlap. A reference comparison of *king* and *queen* gave a distance of about 1.357. A full search scans 149,999 other words and can return associations and names as well as synonyms. The first call includes JAX compilation.

## Rerun the benchmarks

Run the following commands inside the downloaded model folder after the installation above. For reproducibility, record the Hub revision, CPU, operating system and Python version. To pin a future download, add `--revision COMMIT_SHA` to the `hf download` command.

### 1. Synonym retrieval on 60 queries

Use the original [Princeton WordNet 3.0 database archive](https://wordnetcode.princeton.edu/3.0/WNdb-3.0.tar.gz) under the [WordNet terms](https://wordnet.princeton.edu/license-and-commercial-use). Save the archive as `WNdb-3.0.tar.gz` next to `benchmark.py`. Leave it compressed. The benchmark reads it locally and verifies its SHA-256 digest. The archive and synonym labels are not bundled.

```sh
python benchmark.py --mode exact --wordnet WNdb-3.0.tar.gz > exact.json
python benchmark.py --mode thrml --wordnet WNdb-3.0.tar.gz > thrml.json
python benchmark.py --mode exact --eqx word2energy-v1.eqx --wordnet WNdb-3.0.tar.gz > eqx.json
```

Open the two JSON files and compare `summary` and `per_query`. Progress messages go to the terminal. The benchmark prints each query's top ten, reciprocal rank and recall. The original v1 score uses exact marginal probabilities. The THRML row is a separate CPU inference check on the same weights.

The Equinox checkpoint contains the same arrays as the Safetensors file. The benchmark loads the Equinox arrays and verifies them against Safetensors before ranking. The exact Equinox run reproduced MRR@10 0.121151. To load the checkpoint in Python, use `from equinox_export import load_eqx` followed by `weights = load_eqx("word2energy-v1.eqx")`. Keep `equinox_export.py` and the vocabulary with the checkpoint. The Equinox format alone does not establish compatibility with physical Z1.

| Reference run | MRR@10 | Hit@10 | Recall@10 |
|---|---:|---:|---:|
| Exact CPU | 0.121151 | 13/60 (21.67%) | 0.072751 |
| THRML CPU, seed 1818 | 0.122540 | 13/60 (21.67%) | 0.072751 |

The sampled run used one chain per word, eight warm-up sweeps and 32 samples. For *like*, the first matching synonym moved from fourth to third place. The other 59 reciprocal ranks matched. Treat the small difference as a single-seed observation. This is a development panel, and the results do not establish a general advantage for either method.

**Scoring.** The 60 fixed vocabulary IDs cover three frequency groups of 20. References are single alphabetic lemmas from shared WordNet synsets across parts of speech and senses. Of 476 query–synonym pairs, 434 are in the vocabulary. Each query ranks 149,999 candidates, excluding itself. Larger distribution overlap ranks first. Ties go to the lower vocabulary ID.

- **MRR@10** averages the reciprocal rank of the first matching synonym, with zero for a miss.
- **Hit@10** is the fraction of queries with at least one match in the top ten.
- **Recall@10** averages the fraction of each query's in-vocabulary synonyms found in the top ten.

### 2. Single-query latency without a retrieval cache

```sh
python w2e.py nearest king --top 10
python w2e.py nearest cat --top 10
```

Run each command three times on an idle machine and report each word's median `inference_seconds`. Report `startup_seconds` separately. Startup includes loading, SHA checks, JAX compilation and the sampler smoke test. Inference includes the vocabulary scan, host scoring and ranking. Each search should report 149,999 candidates. The 60-query benchmark shares candidate computation across queries, so dividing its `ranking_seconds` by 60 would understate single-query latency.

### 3. Ising program and sampler accuracy

Run `python w2e.py export bank bank.npz` to extract one word's biases and couplings. Use a new output file. For a smaller backend test, run `python run_fixture_thrml.py`. It compares sampled spin and edge means with the exact values in `fixture_14spin.json`. The reference CPU run gave spin RMSE 0.00357 and edge RMSE 0.00461.

The separate two-word program has 298 spins and 380 edges. To inspect its parameters and idealized coordinates, run this from the downloaded directory.

```python
from energy_embedding import EnergyEmbedding

model = EnergyEmbedding(".")
pair = model.pair_ising("bank", "money")
print(pair["bias"].shape, pair["weights"].shape)
```

The CLI compares single-word distributions. The paired graph is provided for backend experiments. Measurements here use classical CPU calculations and the THRML CPU simulator. Physical Z1 execution has yet to be verified.

## Dataset credit

Word2Energy v1 uses [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext), introduced by Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher. WikiText draws on articles written by Wikipedia contributors. See the dataset page for attribution and licensing information.
