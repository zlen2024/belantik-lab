# S3 — frozen context-profile readout diagnostic

[Inferens] S2 hybrid and exact both lose nominal MRR after the longer continuation. The trained score uses signed cross-couplings while current lexical retrieval uses log Bhattacharyya of standalone visible distributions. Similar context-response profiles could encode lexical similarity even when standalone marginals differ. This is a readout experiment with frozen embeddings.

- Keep v1, S1 hybrid, S2 hybrid checkpoints unchanged. Use the same fixed development WordNet panel and candidate universe for the comparison.
- Select 64 landmarks from train-only count array with seed 1805, 16 per quartile of frequency among IDs with count ≥20, without replacement. The quartiles are sorted by count and stable ID order. No gold or anchor identity influences landmark selection.
- Compute each word's 64 exact pair scores to the landmarks. Subtract its mean and L2-normalize the profile (cosine of centered responses). Zero-norm profiles receive score zero. The global logit bias and shared constant cancel when centered.
- Compare MRR@10, Hit@10, Recall@10 against each checkpoint's frozen log-Bhattacharyya metrics. Use paired cluster bootstrap. Word2Vec .18157 remains the benchmark. Results are exploratory development measurements and will require independent evaluation before model selection claims.
- GPU Modal may compute profiles only. No gold, panel or labels leave the local machine. No training or checkpoint changes.

## Independent critique of S2 (GPT-6.2-sol, medium)

[Ukur] Critic verified the completed S2 MLflow records and artifact metrics. Exact and hybrid MRR agree closely, but relative parameter-trajectory discrepancy .459 limits a stronger gradient-fidelity claim. The batch change from 2048 to 64 creates 32 times as many global bias updates per pair budget. The row updates are sums, so this factor does not directly apply to the per-occurrence row learning rate. Sampling shuffles inside million-token chunks, and the 4.19m continuation reaches around 30% of a usual original pass. Protocol and exposure are plausible competitors to readout mismatch.

[Lean] The critic checked a counterexample to monotonicity between signed pair score and marginal Bhattacharyya similarity. For positive x,y with x²+y²=1 and x≠y, and c<0, the statement is 2xy<1 and 1+c(x²−y²)² < 1−c(x²−y²)². The identical and flipped one-spin marginal scores can therefore order differently. Lean 4.36.0, pinned Mathlib, `lake env lean --stdin` exit 0, axioms `propext`, `Classical.choice`, `Quot.sound`. The critic used targeted Log.Basic, Tactic.Linarith and Tactic.Ring imports. This mathematical example is limited to a single independent spin.

[Inferens] The critic recommended one fixed context-profile readout using train-only landmarks. S3 adopts that diagnostic on the three recorded hybrid/initial checkpoints. This does not establish that a better synonym readout exists. It tests that prediction cheaply before another training run.

## Result

[Ukur] Modal app ap-oDcD3xzpN88FIJHFfiIJeK, call fc-01MA3J5E5FBJ6FR490CE0ADK6D, computed the three profile tables. V1 79.32 s including compilation, S1 2.10 s, S2 1.70 s. WordNet ranking ran locally. MRR@10 centered cosine was .054233 (v1), .054444 (S1), and .042983 (S2), compared with .121151, .125575 and .100926 for Bhattacharyya. Paired delta CIs against BC were [−.13094,−.01609], [−.13542,−.02103], [−.11454,−.01485] respectively. All are negative. MLflow 58c8fdd5abe841088e15b869341d2e55. [Results](../experiments/w2e/corpus103/context_profiles_s1805/evaluation.json).

[Inferens] The fixed 64-landmark context profile is a failed readout for this panel. Keep Bhattacharyya and do not tune landmarks on these results. The broad objective–readout mismatch remains possible, but this specific prediction did not hold. The next bounded cheap control is exact continuation with the original batch 2048, balanced exposure across the full training corpus and fixed 4.19m budget, comparing against the prefix-only batch-64 exact arm. Consider a THRML match only after establishing whether the training recipe can improve the lexical metric. The target .18157 remains unmet.
