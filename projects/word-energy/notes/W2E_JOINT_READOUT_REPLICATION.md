# Joint-affinity fixed replication — v1 and THRML S1

Freeze after objective-alignment results and before any v1/S1 joint scores are computed. Astra reviewed the failed O0/O1/O2 gate. O0 retained signed objective and suffered strong deterioration; O1−O0 joint +.00759 [-.03898,+.06458], O2−O1 +.03062 [-.00503,+.07801]. Repeated narrow exposure and positive-target shift remain competitors.

One bounded diagnostic: existing v1 and THRML S1 checkpoints, exactly the joint log BC readout already defined in objective_alignment.py. No training, new weights, gauge transformation, alternative readout or new data. Same 60 development anchors, 150k candidates, exclude self, tie by token ID. Compare with recorded visible-BC per-anchor MRR and hit count and frozen Word2Vec reference (20,000 paired cluster bootstrap draws, seed1807, .025/.975). Replay visible top10 on a subset if needed; previous v1/S1 results are frozen. The two checkpoints are related and the panel is reused, so positive ΔMRR with no hit drop on both serves only as descriptive replication. Independent train seeds and final panel would still be needed. Stop after the two comparisons.

## Result

| Checkpoint | Visible MRR / Hit | Joint MRR / Hit | Joint minus visible, 95% paired CI |
|---|---:|---:|---|
| v1 | .12115 / 13 | .15250 / 14 | +.03135 [−.01829,+.07781] |
| THRML S1 | .12558 / 14 | .14556 / 14 | +.01998 [−.02401,+.05473] |
| A0 (prior experiment) | .12694 / 13 | .16028 / 16 | +.03333 [−.01046,+.06586] |

[Ukur] Fixed descriptive rule passes on v1 and S1. Each paired interval includes zero, so the data do not establish a reliable improvement or superiority over Word2Vec. A0 joint remains best point estimate. S1 joint is exact readout of weights trained partly using THRML; THRML joint score measurement itself is untested. MLflow 2fedc7b588b24932af469a2b9439dd33. [Results](../experiments/w2e/objective_alignment_v1/joint_replication.json)

[Inferens] The selector-inclusive readout shows consistent positive point estimates on related checkpoints. Preserve both readout definitions. This bounded diagnostic ends here. No further training or readout sweep was run.
