# Word2Energy D1 — joint-energy teacher transfer result

Date 2026-12-20. Frozen protocol `W2E_JOINT_DISTILL_PROTOCOL.md`, commit `a109fda`. Modal app `ap-cCZLpc716prpzoRk0wR90r`. The development gate is **FAIL**. D1 is complete; no further D1 hyperparameter selection on this panel.

## Purpose and experiment

[Inferens] If Word2Vec and A0 contain complementary semantic information, a student trained on their train-only neighborhood distributions might retain it in the same 128-visible + 21-selector Ising energy representation. The student starts at A0, uses 96 neighbors per query and learns the equally weighted teacher mixture through a listwise KL objective. Word2Vec is only used during training. Fixed four-pass recipe; one seed. The 60 historical development anchors were scored only after training and their gold data stayed local.

[Ukur] Classical exact training on Modal NVIDIA L4, JAX 0.12.0.1. Mining took 111.31 s, training 19.05 s (combined measured stages = 130.35 s). These are job-reported timings excluding staging, remote startup and scoring; actual billed cost was not measured. The mining probe had recall@32 = 1.0 against CPU oracle for each teacher. 149,459 common words, 541 unmatched rows bitwise unchanged. Mean top-32 overlap = 0.6874 of 32; listwise temperatures A0 = .02689064 and W2V = .02361967. Both entropy calibrations attained ln16. Max candidate exposure 4,102, median 64, minimum 14. Initial score error 0.0. 597,836 query exposures, 57,392,256 pair scores.

[Ukur] Train KL by pass 4.769, 4.552, 4.374, 4.219; mean field-vector movement .02980, max .56649. Near-zero frequency of clipping. Finite weights and all identity checks passed. This establishes an optimization signal, with substantial target mismatch remaining.

## Frozen development comparison

| Readout | MRR@10 | Hit@10 (60 anchors) |
|---|---:|---:|
| A0 baseline, joint | .16027778 | 16 |
| Word2Vec d300 | .18156746 | 20 |
| Full vocab teacher mixture | .17416005 | 23 |
| D1 standalone joint | .15488095 | 16 |
| D1 visible-only | .10001984 | 13 |

[Ukur] Baseline MRR replay for both A0 and Word2Vec matched exactly on all 60 anchors. Cluster-paired central 95% intervals (47 clusters, 20,000 draws): D1−A0 −.005397 [−.016812, +.010962]; D1−Word2Vec −.026687 [−.098388, +.053200]; D1−mixture −.019279 [−.042232, +.004661]. D1 fails the prespecified MRR > .18156746 and ≥20 hits gate. It also fails the point-estimate improvement over A0. A reliable population decline is not established by these intervals. This reused development panel is not an independent test.

[Inferens] The teacher mixture retrieves a larger number of anchors while placing correct neighbors later on average. The decreased KL could not translate into a retrieval improvement in four passes. The extremely small A0/W2V top-32 overlap and limited mean movement are plausible reasons for incomplete transfer; the experimental design does not isolate either mechanism. The mixture itself has lower MRR than Word2Vec, so returning its ranking exactly would not satisfy the chosen MRR target. D1 does not disprove all energy embeddings or all distillation methods.

## Teacher-free checkpoint and Z1 scope

[Ukur] `experiments/w2e/joint_distill_v1/student.npz` contains `fields` (150,000 x 275), `bias` and `lam`; no Word2Vec vectors or neighbor candidates. SHA-256 `85f64f67eecdf25fcecbeb34a0df190b53e3634bd660fbce25a410be2f6da4b8`. `joint_embedding.py` loads the checkpoint, vocabulary and one-word graph. `scripts/w2e_distill_standalone.py` validated exact top-10 parity for bank, music, spring and rock against the independent full-vocabulary joint scorer, checked the checkpoint hash and program midpoint. See `standalone_fixture.json` for illustrative neighbors, including poor bank neighbors. The download CLI had a Windows success-symbol encoding error after transferring the file; independent SHA verification succeeded.

[Ukur] Ideal Z1 offset topology certificate in `word_graph.json`: 149 sites, 126 intended edges, max degree 6, two colors, bounding span 80 x 35. All unintended edges among used sites absent under the modeled offsets. `program(left)` and `program(left,right)` return biases, couplings, coordinates and coloring for one word and the average of two words. The joint score is `log Z((theta_a+theta_b)/2) - .5*(log Z(theta_a)+log Z(theta_b))`. The same parameters support teacher-free classical readout and standalone Ising programs.

[Ukur] Post hoc actual THRML CPU thermodynamic integration on the full 149-spin graph, fixed pair bank/money, 16 quadrature points, 8 chains per point, 128 warmup and 512 samples. Exact joint score −2.708621, sampled estimate −2.695698 (chain SE .020613, excludes quadrature error). See `thrml_readout_fixture.json`, independently logged in MLflow. This is a one-pair simulator feasibility check, without W2V or teacher files at inference. It does not validate exact 150k ranking by sampling or a physical Z1 backend.

[Inferens] The 149-spin distribution is compatible with the ideal degree-six bipartite pattern. Physical placement, allowed chip shape, programmable biases and couplings, effective temperature, calibration, reprogramming and readout costs must be confirmed with the backend. Joint readout uses three partition estimates; the denominator terms can be cached. Neither speed nor accuracy on a physical Z1 has been measured. D1 training is classical exact and the isolated readout fixture is THRML sampling.

## Records

- MLflow classical run `16ce113bc5fc4c7f961705dc7b4b4db2`.
- MLflow THRML fixture `5a3c82b2c7ea4e63bff7c966ae28c2af`.
- Modal mining `fc-01MA8FN35VZ3QM773GGPCAKQHM`; training `fc-01MA8FS42X5N94PWVZ6DSEJ9ES`; ranking `fc-01MA8FTAZQK2HHS88M00RYQ307`, `fc-01MA8FTBP2JPFTAK7ZXKNXNHVW`.
- Artifacts `experiments/w2e/joint_distill_v1/{manifest,done,evaluation,student_rankings,teacher_rankings,standalone_fixture,thrml_readout_fixture,word_graph}.json`.
- Full teacher candidates remain in Modal volume `/joint_distill_v1/mining/lists.npz` SHA `df743c66c83c74b48a4b2786a14f4ca4d4285da8db57c310f0a536e15c2c581c`. Student uses no candidates at inference. No HF upload, physical backend run or blind final evaluation.

## Independent Astra review and next hypothesis

[Inferens, Astra] The frozen transfer recipe should stop. The mixture's greater hits but worse MRR is consistent with broad coverage and weaker early ranks. A distinct candidate is to encode independently trained Word2Vec models into independent Ising p-bit blocks with fields `atanh(sin(2 c x_i))`, where each input coordinate belongs to a normalized vector and c=.25 is fixed. For two fields the joint log Bhattacharyya affinity is the sum of `log cos(c(x_i-y_i))`. For small c this approximates scaled cosine ranking. An ensemble of independent blocks may give complementary evidence with no teacher needed to score after export. Compare the identical trained cosine ensemble with its Ising encoding to isolate any encoding error. This is teacher-derived encoding, not improvement from de novo energy learning. A larger graph and backend placement would need a fresh topology check.

[Inferens, Terra] Preserve A0 as best standalone energy model measured so far and D1 as a negative transfer result. Before a fresh training run, test the analytic mapping and its ranking fidelity on predeclared non-gold fixtures, then choose a fixed evaluation protocol for the ensemble hypothesis. Do not tune on these 60 anchors. No additional experiment was started.

