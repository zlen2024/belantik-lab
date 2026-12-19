# Joint energy objective — fresh full-corpus pass

Freeze after A0 gauge readout failed. Astra 6.3 prescribed a matched fresh-pass fallback. The previous 4× repeated 1.05M-subset continuation had limited center coverage (27,352) and deteriorated even under original signed objective. This trial tests the combined full-corpus fresh exposure recipe and the objective contrast.

All arms start frozen A0 final SHA 417c33a0059cd751fb44489fab76f4d1e86333d7666c914ffe8c68818d1e0a64. Prepare one new full WT103 train-only pass using existing `scale_independent.batches`, fresh seed 1811, subsampling .001 and 4% directed candidate pair thinning. Generate five fresh negatives at unigram^.75, then sample exactly 13,107,200 events uniformly without replacement from full pool and use a single fixed shuffle. Preserve observed positive context, including false negatives and self if existing generator yields them; report counts. Source SHA 295ca5d31b739e9c780ef356deef21c478ed50faf8817c17cf8051ee0c3cfee3. No evaluation labels are allowed in training. Save manifest, hashes, exposure and frequency strata before optimizer.

- F0 original tied signed partition score.
- F1 tied joint log Bhattacharyya objective, same exact Ising architecture, optimizer and exposure.

Both use fresh train-only intercept calibration on all 2048×6 first batch logits to mean sigmoid 1/6, SGD .02, batch 2048, no repeated pass. Use one L4 per arm, hard timeout 20 min per job, 26,214,400 positives combined. Exact training first, prior fixture covers joint score, gradients and token scatter; check finite parameters, bias, loss and manifest. Save final only, untouched A0 retained.

Rank raw joint (primary) and visible BC (secondary) on fixed 60 development anchors, 150k candidates, exclude self, ties by ID. A0 raw joint .160278/16; Word2Vec .181567/20. Use existing paired 20k cluster draws seed1807 .025/.975. Report F1−F0 and both vs A0 and W2V. A development win requires primary MRR >.181567 and ≥20 hits; scientifically supported advantage requires positive lower CI and later independent evaluation. If neither improves at least .01 over A0 with no hit decline, stop recipe. If one improves the predeclared A0 margin but falls short of W2V, record promising signal and recommend a separately reviewed follow-up with fresh seeds (no additional training under this protocol). No blind final opened and no THRML claim from these exact runs.

## Result

[Ukur] Modal app ap-nJPWPjV56PCKLhDs7osQd7, F0 fc-01MA890MZTFRJXEWPX23YKGX9P, F1 fc-01MA890NK1K11ZR7DCX01S6X0B. Full pass pool 13,934,592; selected 13,107,200 positives per arm, 136,288 unique centers, 136,430 unique contexts, median four. 44,609 positive self-pairs and 61,076 positive/negative collisions were retained. Pair SHA 451603dd12e434862239a1e723c12722d70381f480a4112eeafca34d67cf1fd9. Compute phases 29.14 s and 29.50 s, NVIDIA L4. Training and ranking both finished.

| Arm | Joint MRR@10 | Joint Hit | Visible MRR@10 | Visible Hit |
|---|---:|---:|---:|---:|
| A0 frozen | .160278 | 16/60 | .126944 | 13/60 |
| F0 signed | .130437 | 15/60 | .137083 | 13/60 |
| F1 joint BC | .099927 | 14/60 | .100992 | 13/60 |
| Word2Vec | .181567 | 20/60 | — | — |

[Ukur] F1−F0 joint −.030509 [−.072917,+.024468], F0−A0 joint −.029841 [−.078723,+.002937], F1−A0 −.060351 [−.113119,−.012151]. Both fail the advancement gate. F0's visible improvement is nominal and secondary. MLflow 8ed8332fa9fc4219b63b72813569a62a. Checkpoints and hashes preserved at Modal volume /joint_fresh_pass_v1/F0 and F1. [Results](../experiments/w2e/joint_fresh_pass_v1/evaluation.json)

[Inferens] Broader exposure alone has not recovered joint MRR after continuation. The paired objective comparison is inconclusive, and the joint-objective arm underperforms its own frozen baseline on this panel. Do not scale this recipe unchanged. A0 remains the best observed joint score. No blind evaluation and no physical-chip result.

## Astra 6.3 post-result critique

[Inferens] The matched initialization, manifest SHA, objective contrast and evaluator checks support the comparison. F1 still learns observed word association through symmetric nonpositive BC plus an intercept. It does not directly learn lexical substitutability. F0 visible MRR increases nominally while joint declines. The result stops this continuation recipe; the single seed and intervals limit claims about general objective inferiority.

Next proposed branch: listwise knowledge transfer from the existing train-only Word2Vec300 and A0. Mine candidate sets without development labels, using fixed counts of teacher cosine neighbors, A0 hard candidates and random words. On each deduplicated list, use an equally weighted mixture of temperature-calibrated teacher predictions; calibrate using train-only entropy. Train a tied Ising student with raw joint BC and KL loss, compare student alone with A0, Word2Vec and the uncompressed mixture. This is a knowledge-transfer research claim, with energy-only student inference. It requires a distinct protocol and acceptance of the teacher-based training approach. Independent Word2Energy superiority from scratch would remain a separate question.
