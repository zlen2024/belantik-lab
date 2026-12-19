# Gauge-invariant joint-energy readout — fixed A0 experiment

A0 frozen checkpoint MRR .1602778, Hit 16/60 with raw joint BC; local Word2Vec .18156746, Hit 20/60. Astra 6.3 HIGH reviewed the experiment.

Hypothesis: each selector spin can be relabelled h→−h by negating its bias and all six couplings without changing the visible distribution or signed training objective. Raw joint BC depends on that arbitrary coordinate label. For each independent six-leaf selector block, compute B_same = BC(p,q) and B_flip = BC(p,Rq), where R flips only the selector value; define the new score as sum of log max(B_same,B_flip) over 21 blocks plus the unchanged two free-spin log-affinities. This is gauge-invariant under independent selector relabellings in either word. The pointwise score lies between raw joint and visible affinity; this need not preserve ranking. It is a new readout, evaluated independently from the historical readout.

Freeze A0 seed17 final SHA 417c33a0059cd751fb44489fab76f4d1e86333d7666c914ffe8c68818d1e0a64. No retraining, no tuning, no alternative gauge rules, one score. Same 60 historical development anchors and 150k candidates, exclude self, tie by ID. Reproduce raw joint top10 exactly against recorded A0 joint result before measuring new ranks. Compare MRR@10, Hit@10 and Recall@10 to raw A0 and Word2Vec, paired cluster central 95% intervals 20k draws seed1807. Development win requires MRR >.18156746031746032 and ≥20/60 Hit; confidence interval vs Word2Vec must be positive before claiming evidence of superiority even on this panel. Final independent evaluation remains necessary.

Fixture: compare affinity to brute enumeration of selector flips, symmetries, normalized distributions and pointwise bounds; test random hidden gauge transformations on both words. Check actual float32 rankings with a tolerance for numerical bounds; any raw parity mismatch investigated before evaluation. Classical exact readout, same Ising block topology; no claim of physical-chip inference. Local CPU, one checkpoint, no cloud needed unless compute unexpectedly long.

[Lean] Astra used pinned Lean 4.36.0 / Mathlib fc4f59e, `lake env lean --stdin`, targeted import `Mathlib.Analysis.SpecialFunctions.Log.Basic`, exit 0. For finite real vectors x,y,u,v define D=Σ(xᵢuᵢ+yᵢvᵢ), A=max(D(x,y,u,v),D(x,y,v,u)). `gauge` proves A unchanged by swapping either x/y or u/v. `align_opt` proves that Σ max(sᵢ,fᵢ) is the greatest value among sums selecting either sᵢ or fᵢ independently for each index. Both report propext, Classical.choice, Quot.sound. With 64 visible states and 21 blocks these specialize to the alignment rule. These are arithmetic proofs; code parity and performance are evaluated separately.

Fallback proposed by Astra if gauge fails its development gate: one matched fresh 13,107,200-positive pass from A0 at LR .02, full-corpus generator, fresh seed and negatives, signed control vs joint BC objective, matched intercept and same pair order. Primary raw joint score. This requires a separate frozen continuation protocol and no peer objective for that contrast.

## Result

[Ukur] CPU fixture passed with raw parity error 0, independent relabel max error 1.78e-15, partition error 8.88e-15 and pointwise upper-bound numerical discrepancy 3.66e-15. Frozen raw top10 exactly matched all 60 anchors. Gauge readout MRR .158056, 16/60 hits, Recall .09196 vs raw .160278 and 16/60. Delta vs raw −.002222 [−.027249,+.029167], vs Word2Vec −.023512 [−.094674,+.047571]. Development win false. MLflow 9c5a7b25942348a6a27df0d5ec99bdf7. [Result](../experiments/w2e/gauge_affinity_v1/evaluation.json)

[Inferens] Removing selector-label ambiguity is mathematically justified, but there is no gain on this panel. Retain raw joint as the comparator for the matched fresh-pass fallback.
