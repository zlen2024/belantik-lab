# Goal: the coupled-spin word model should win the nine word-similarity sets (27 December 2026 phase)
**User's request:** continue the research, Opus plans, a swarm works on it, test with the same nine sets used for Word2Energy v4 (SimLex, WordSim, WordSim-S, WordSim-R, MEN, MC, RG, YP, Rel-122), continue until the model wins all of them.

100 x Spearman, full sets, from `hf_release/word2energy-v4/README.md`:

| | SimLex | WordSim | WS-S | WS-R | MEN | MC | RG | YP | Rel-122 | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| Word2Vec 300 local (WikiText-103) | 36.28 | 69.35 | 75.97 | 62.42 | 70.89 | 78.65 | 73.53 | 46.83 | 59.61 | 63.72 |
| Gaussian, best per set (paper) | 32.23 | 65.49 | 76.15 | 58.96 | 71.31 | 70.41 | 77.00 | 42.55 | 53.74 | 60.87 |
| Google News cosine 300D | 44.06 | 69.47 | 77.61 | 62.49 | 76.24 | 78.80 | 76.01 | 56.95 | 68.88 | 67.83 |
| v4 (J = 0, 900 free spins, fields copied) | 43.20 | 72.76 | 79.98 | 66.15 | 78.03 | 78.89 | 78.37 | 55.52 | 68.79 | 69.08 |

**Levels.** L1 (what v4 achieved): beat local Word2Vec 300 and Gaussian on all nine. L2: mean above v4. L3: beat v4 and Google News on all nine.

**Now** (`experiments/w2e/bench9_v1/start.json`; only pairs inside the 5,000-word vocabulary, e.g. MC 6, RG 7, YP 8 pairs, so not comparable with the table above): spin THRML D = 48 mean 62.7; PCA-48 61.5; Word2Vec D = 48 on the same teacher pairs 65.1; teacher 69.9; local Word2Vec 300 on the same pairs 61.8. Coverage by vocabulary: 5,000 words 398/999 SimLex, 866/3,000 MEN; 30,000 words 975 and 2,641; 144 of 2,123 benchmark words are outside the first 30,000.

**Honesty constraints.** All nine sets were seen earlier in this project, so any win is exploratory. Nobody may tune on them: choose settings on `data/similarity_v4/clean/dev_mturk287.tsv` and `dev_simverb.tsv` and on teacher fidelity only. The nine are scored once for the frozen final arms. Couplings must work: final gradient from THRML samples, coupling-off and no-chain controls. The teacher's own score and PCA at the same dimension are always reported, and if they win that is said.
