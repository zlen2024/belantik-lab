# Word2Energy objective alignment pilot — result

Frozen commit 8307fb1. Modal app ap-2uXNh7tIru4YlCwio8ItkL. Training call O0 fc-01MA7YCKHMACZ928W6FB5VWQ0F, O1 fc-01MA7YCM4WJ9PWKV71MXCAJX85, O2 fc-01MA7YCMV8SD5JZYV5NDDSVJW3. [Protocol](W2E_OBJECTIVE_ALIGNMENT_PROTOCOL.md)

[Ukur] All three completed 4,194,304 additional positives and five negatives per positive on NVIDIA L4, exact gradients. Shared-context PPMI generator used 5,856,295 eligible events with 1,195,016 positive-weight edges. Selected 1,048,576 events, 27,352 unique centers, 22,671 observed targets and 38,156 shared-context peers. Largest observed target count 17,317 vs peer 1,073. Median corpus count 5,610 vs 586. False-negative collisions 6,155 vs 968. Shared-context policy changes the distribution of positive target frequency and hub concentration as well as relationship. Pair SHA 8b35eb725ca569ec75814bee074f500e40e49ad1e239413ea5dd980cccd28c8b. [Manifest](../experiments/w2e/objective_alignment_v1/manifest.json)

| Model | Joint MRR@10 | Joint Hit@10 | Visible MRR@10 | Visible Hit@10 |
|---|---:|---:|---:|---:|
| A0 frozen, 65.536M historical training | **.16028** | **16/60** | .12694 | 13/60 |
| O0 signed continuation | .08167 | 9/60 | .09738 | 8/60 |
| O1 BC observed neighbor | .08926 | 13/60 | .09639 | 10/60 |
| O2 BC shared-context peer | .11988 | 14/60 | .11917 | 15/60 |
| Local Word2Vec 300 | .18157 | 20/60 | — | — |

[Ukur] A0 joint minus its visible readout +.03333 (paired central 95% [-.01046,+.06586]). A0 joint minus W2V −.02129 [-.10101,+.05797]. A0 joint Recall@10 .10585. Same weights, different readout. A0 visible top-10 parity matched original Plan A on all 60 anchors.

[Ukur] O2−O1 joint +.03062 [-.00503,+.07801]; O2−A0 joint −.04040 [-.11762,+.03614]. All new arms fail the frozen advancement gate (both ≥.01 improvement over O0 and A0 joint MRR and no decline in Hit). No further training by this protocol. Training phases 11.55, 12.09 and 12.16 s for O0/O1/O2, before ranking. [Results](../experiments/w2e/objective_alignment_v1/evaluation.json)

[Inferens] Joint affinity includes both visible and selector states. Its higher A0 point estimate is a promising readout observation, and the interval still includes zero. The new objective and peer policy did not improve the retained A0 checkpoint. Center exposure is concentrated in only 27,352 out of 150k words, and four repeats of the same subset plus fixed negatives may make continuation too narrow. O2's point estimate is encouraging relative to O1, but does not isolate semantic similarity from changed target distribution. Retain A0 unchanged with both readouts clearly recorded. S1 remains the best historical THRML-trained checkpoint under the previously measured visible readout. New joint readout is classical exact and has a thermodynamic moment/partition route, yet THRML or Z1 inference has not been validated.

[Ukur] MLflow 5f6d8ecef6f140c1bc39cbfd0f569d8f. Final new checkpoints on Modal volume word2energy-wt103-scale at /objective_alignment_v1/O0/final.npz, O1 and O2; SHA in each done.json. A0 best checkpoint already local via Git LFS. No new blind panel, SemCor, PW-EVAL or physical chip touched.

Post-result Astra recommended one fixed readout replication before further training. It completed on v1 (.15250) and S1 (.14556) with both showing higher MRR and no Hit decline under the joint readout. The intervals each include zero. [Replication](W2E_JOINT_READOUT_REPLICATION.md)

Possible next research question: Can a broad, uniformly distributed full-corpus peer-pair stream, with refreshed negatives and an explicit target-frequency matched control, learn the joint geometry without degrading the existing distribution? A separate reviewed protocol is needed. Current targets .18157, .50, 55/60 remain unmet.
