# Word2Energy v3: Gaussian paper benchmark comparison

Exploratory evaluation; one frozen released checkpoint. Scores are 100 × Spearman rho, higher is better. Paper values are transcribed from Vilnis and McCallum (2015), Figure 5; Gaussian best is selected separately per benchmark and is not one fixed configuration. Paper models were not run locally.

| Benchmark | W2E v3 | Local SGNS 300 | Paper SG 50 | Paper Gaussian best 50 | Matched pairs / total |
|---|---:|---:|---:|---:|---:|
| SimLex | 38.52 | 36.28 | 29.39 | 32.23 | 996/999 |
| WordSim | 38.83 | 69.35 | 59.89 | 65.49 | 353/353 |
| WordSim-S | 52.13 | 75.97 | 69.86 | 76.15 | 203/203 |
| WordSim-R | 24.94 | 62.42 | 53.03 | 58.96 | 252/252 |
| MEN | 51.97 | 70.89 | 70.27 | 71.31 | 3000/3000 |
| MC | 67.92 | 78.65 | 63.96 | 70.41 | 30/30 |
| RG | 61.34 | 73.53 | 70.01 | 77.00 | 65/65 |
| YP | 40.69 | 46.83 | 39.34 | 42.55 | 126/130 |
| Rel-122 | 48.19 | 59.61 | 49.14 | 53.74 | 100/122 |

W2E uses exact log Bhattacharyya affinity of 900 unary Ising spins; local SGNS uses cosine of 300-dimensional input vectors. Both local results use exactly the same in-vocabulary pairs in each row. Lowercase, trim, exclude OOV; no phrase composition. Results are classical CPU inference, not THRML or physical-chip measurements.

These are not controlled architecture comparisons: W2E v3 builds on RoBERTa2Static and Qwen lexical-supervision distillation; local SGNS is trained on WikiText-103, and the paper uses a different older corpus and 50-dimensional models. External pretraining or lexical-teacher exposure to benchmark words or labels cannot be excluded. Dataset provenance, sources, hashes, checkpoint hashes and full coverage are in results.json. Small MC and RG samples are especially uncertain. Different OOV handling and dataset editions may change published scores.

Lexical entailment (the Baroni F1/AP task) has NOT been evaluated. W2E affinity is symmetric, so this readout by itself cannot express direction. A separate directed scoring rule and official dataset/protocol would be required; no test-set threshold tuning.

Command: `.venv/Scripts/python.exe scripts/benchmark_gaussian_comparison.py` (from project root).

Paper: https://arxiv.org/pdf/1412.6623 ; datasets: https://github.com/andrefs/punuy-datasets and https://www.cl.cam.ac.uk/~fh295/simlex.html.
