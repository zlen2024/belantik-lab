# Word2Energy Plan A — result and decision (18 Disember 2026)

## Preregistration and verification

[Ukur] Astra 6.3 HIGH rated roadmap 7.3 → 9.2 → 9.6/10 after revisions. Frozen pre-run commit df37927. Exact fixture passed up to 1.08e-14 in D256, repeated-token scatter error ≤1.78e-15. [Roadmap](plan.md) · [Freeze](W2E_PLAN_A_FREEZE.md)

[Ukur] Modal app ap-tKmFlEtnboHLsShKZpfDdj, training calls A0 fc-01MA4HB8MY5DCDB88D56GYGY0Z, A1 fc-01MA4HB988JPBT59K23A7AVG82, A2 fc-01MA4HB9VR5JWB7GSNCYTAH1ZB. All arms completed seed17 with 65,536,000 directed positive pairs and 327,680,000 negative pairs each, 196,608,000 positives combined. Manifest SHA 77e5edf19b74e959bece348294f09c67488ad7320a5c52b26e1c78030a9f05ea. Per-pass unique centers 136,029–136,408, median center count 4. A0 and A1 shared the exact initial parameter hash. A1 and A2 had 82,500,001 parameters, A0 41,250,001. L4 arm wall times 161.06, 77.07 and 289.47 s respectively (training including checkpointing, different runtime/compute; no physical-chip performance claim). [Manifest and outputs](../experiments/w2e/plan_a_v1/seed17/)

## Results

| Arm | MRR 4.19M | MRR 13.1M | MRR final | Final Hit | Final Recall | Final online CE |
|---|---:|---:|---:|---:|---:|---:|
| A0 tied128 | .00750 | .00000 | **.126944** | 13/60 | .08483 | 2.34864 |
| A1 untied128 Q-only | .01667 | .00556 | .060159 | 9/60 | .04121 | 2.33384 |
| A2 tied256 | .00238 | .01042 | .116429 | 13/60 | .07708 | 2.33848 |
| Local Word2Vec d300 | — | — | .181567 | 20/60 | .10555 | — |
| THRML S1 (historical) | — | — | .125575 | 14/60 | .07460 | — |

[Ukur] A1−A0 final −.066786, central paired 95% CI [−.144250,−.013540]. A2−A0 −.010516 [−.077341,+.050000]. A0−v1 +.005794 [−.046988,+.066123]. A0−Word2Vec −.054623 [−.117321,+.016439]. These are cluster bootstrap intervals conditional on the single seed17, not population inference over model-training seeds. Gate A3 failed because neither A1 nor A2 improved final point-estimate MRR or Hit count versus A0. [Evaluation](../experiments/w2e/plan_a_v1/seed17/evaluation.json)

MLflow: A0 7ff4a08069974c64ba35a242c985bb23, A1 d77d9bfdb019485b863489c76e17c186, A2 28176e5c88df461bb6ee6c10e06707f8.

## Post-result critic and one repair

[Inferens] Astra independently reviewed code and records. Lower training CE for A1 is insufficient for better synonym retrieval. Q-only may discard information stored in K. The bounded repair used exactly equal averaging of Q and K log-BC, fixed checkpoint, no training and no readout sweep. [Repair protocol and Lean](W2E_PLAN_A_REPAIR.md)

[Ukur] Repair MRR .104491, 12/60 Hit, Recall .06750. ΔMRR vs untied Q-only +.044332 [+.003654,+.105032]; vs A0 −.022454 [−.083156,+.032813]; vs Word2Vec −.077077 [−.146702,−.003265]. Local replay of the Q-only readout matches remote top10 for all 60 anchors. MLflow 22cdd3fa370946bd86ad467b2c5e178a. [Repair data](../experiments/w2e/plan_a_v1/seed17/repair.json)

[Inferens] The combined readout has evidence of recovery of some role-specific signal, but it fails the A0 advancement gate. The approved Plan A branch ends here. No confirmatory seeds, D512 training, THRML conversion of a weaker variant or final panel evaluation were triggered. A0 is the strongest point-estimate exact Word2Energy checkpoint in this development series. S1 remains the best measured THRML-trained candidate. The local target .18157, stretch .50 and 55/60 Hit remain unmet.

## Preservation

[Ukur] All three final checkpoints downloaded to local A0/A1/A2 directories and checked against remote SHA-256. Original v1 and S1 are unchanged. A0 final SHA 417c33a0059cd751fb44489fab76f4d1e86333d7666c914ffe8c68818d1e0a64. A1 final SHA 7128d3da1d8da7e5c74ee4df4ef842b554547280d370faa5fe0815161613c0f5. A2 final SHA 48dc42aee9daef89c917563d8931060167ae8ec3c49c054342fadb679b7bf098. All remain in Modal volume word2energy-wt103-scale under /plan_a_v1/seed17/<arm>/final.npz. No SemCor, PW-EVAL or blind final panel opened.

Next proposal: investigate whether the training objective and intrinsic similarity need to be more directly aligned, with a prespecified small comparison against the retained A0. That requires a new reviewed protocol.
