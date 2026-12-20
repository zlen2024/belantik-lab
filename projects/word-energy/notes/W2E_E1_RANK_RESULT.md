# E1-R — masked-frame listwise energy ranking result

20 December 2026. Frozen protocol `W2E_E1_RANK_PROTOCOL.md`, commit `924ef42`. **MRR improves; .50 target fails; hit count declines.** Model remains a teacher-derived initial embedding followed by corpus-only direct Ising field updates. Both full-vocabulary standalone and fixed-list readout evaluated separately.

## Experiment and mathematical verification

[Inferens, Astra 6.3 HIGH] Shared left-and-right frames are a more direct proxy for substitution than independent neighboring marginals. Masked-frame evidence requires two shared frames and strong direction-specific context, penalizes observed coordination heuristically, selects one separated pseudo-positive. This is corpus evidence, not labeled synonymy; related words, inflections, proper names and antonyms can still appear. No WordNet supervision, no training on panel gold or selecting the 42 gold-covered anchors.

[Lean] `cd theory; lake env lean W2EE1Rank.lean` exit 0. `WordEnergy.E1Rank.listwise_direction` proves the finite nonempty listwise log-softmax directional derivative under arbitrary differentiable logits. Axioms `propext`, `Classical.choice`, `Quot.sound`; no `sorryAx`. With logits `z_j=(S_j+m*[j != p])/tau`, derivative wrt S_j is `(softmax(z)_j−1[j=p])/tau`, m=tau=.005. The previously checked `W2EE1Direct.lean` gives exact spin field endpoint derivative `.5[tanh((a+b)/2)−tanh(a)]` and stable log-affinity. `W2EIsingEnsemble.lean` verifies ideal Z1 offset isolation. Local JAX exact and quadratic manual gradient checks versus autodiff with repeated IDs and padding passed; sparse profile toy checked shared-feature matching and abstention. Lean checks mathematical propositions, not quality of pseudo-labels or physical execution.

[Ukur] Frozen Wide start SHA `5ee264060976549d6b848ebc544b113752ef3763fc9a701fc8703eded168ebe1`; W2 diverse 128 candidate SHA `3226b8174459f8571ec6ec87896135078035aea3d06e492548210dd629c15815`. Original WT103 train.txt SHA `47846968d0b6633b3605933e42b646f6da544f441b8dcb7788eae04dc9a1175d`, same FIT/proxy hash-line split. Only corpus pseudo-labels, exact or quadratic matched optimizer, 900 independent fields. Per-step .015 and cumulative .12 radius from Wide; fields outside existing eligible mask bitwise unchanged. Exact and quadratic selected by macro MRR of independent FIT/proxy frame positives, before historical dev ranking.

## Evidence and training outcomes

| Quantity | FIT | Held-back proxy |
|---|---:|---:|
| Tokens | 64,276,184 | 16,038,870 |
| Valid frame events | 61,770,119 | 15,412,761 |
| Distinct retained frame features | 3,045,172 | 921,283 |
| Qualifying pseudo-positive queries | 35,356 | 18,906 |
| Legacy candidate positive | 14,889 | 8,216 |
| Novel candidate positive | 20,467 | 10,690 |
| Mean shared frames at positive | 28.68 | 18.27 |

[Ukur] 14,184 queries qualified in both folds; only 34.91% positive ID agreement. Pseudo-label signal therefore has limited repeatability. Preparation 166.51s, exact training 27.00s, L4; no actual billed cost measured. All 12 exact and control steps accepted. Exact FIT loss 9.08215→3.06754. Exact proxy legacy MRR .39760→.55992; novel MRR 0→.09833; equally weighted macro .19880→.32912. Both strata have ≥100, so macro selection valid under frozen rule. Eligible-probe E1 top10 retention .99238 at Wide start, .71191 at step12. Mean displacement .03387, max .12000002 (float32 allowance), global max bias .16524. Exact and control selected step12 and last same. Selection SHA `8d44216b665dd71bb0dad20ee14496d0758eebdc156a96516695fe88a31d0321` frozen before gold ranking.

## Historical development outcome (60 anchors)

| Model / readout | MRR@10 | Hit@10 |
|---|---:|---:|
| Word2Vec single seed17 (historical) | .18156746 | 20 |
| Wide full vocabulary | .18272487 | 22 |
| Wide fixed W2 list | .18272487 | 22 |
| **E1-R exact full vocabulary** | **.19124339** | 20 |
| E1-R exact fixed W2 list | .19142857 | 20 |
| Quadratic optimizer full | .19124339 | 20 |
| Quadratic optimizer fixed | .19142857 | 20 |

[Ukur] Exact full gain over Wide +.00851852, paired 95% CI [−.040741,+.069977]; fixed-list gain +.00870370, CI [−.040622,+.070069]. Same 47 clusters, 20k draws. Full Recall@10 .11275805. More correct rankings early on average despite two fewer covered anchors in top10. Selected and last both step12. Controls identical aggregate outcomes; no Ising-specific benefit inferred. .5 failed in both scopes. Fixed reranking uses historical frozen corpus-derived list and falls back on original E1-64 when ineligible; this is separate from autonomous full-vocabulary scoring. Both Wide baseline scopes matched historical .18272487. All labels stayed local for evaluation, only anchor IDs sent to rank jobs. Checkpoint ranking GPU/CPU parity passed three fixed train-ID probes per scored checkpoint.

[Inferens, Astra post-result critic] Stop this frozen corpus-only experiment. The modest gain cannot establish a reliable population improvement; matched quadratic control gave same result. Positive agreement 34.9% and novel proxy MRR .098 show instability and weak evidence. The full/fixed scores are nearly equal: using the larger candidate list alone is not solving ordering. E1-R is highest point-MRR observed but Wide still has better hit count, preserve both references. To pursue .50 materially, the next distinct hypothesis could use independent licensed or freshly collected lexical-substitution judgments disjoint from historical anchors/gold, including topical peers and antonyms as hard negatives. Train shared feature-to-field mapping so supervision transfers to excluded words, and compile resulting fields for teacher-free inference. This changes supervision and must have a separately frozen protocol; WordNet remains evaluation-only in corpus-only program. No new supervision source was opened and no new experiment started.

## Records and constraints

- Modal `ap-VErdAqoT1CvlZ8piYHPZC7`; preparation `fc-01MA9969P95M6AB635NPN7VTVA`, exact `fc-01MA99C0DVWFR31QQACAJ4F0CH`, quad `fc-01MA99C145TVFEAW47X7J100EB`; ranking Wide `fc-01MA99DW4DQXQB0PEB6XPSG5QF`, exact `fc-01MA99DWQF2DMM3DVB44NC54H0`, quad `fc-01MA99DXAPCAM18SFJT7XDYNWY`.
- MLflow classical `c91d66a41b864a67a61fd7af6090b315`. Artifacts `experiments/w2e/e1_rank_v1/`, remote volume `/e1_rank_v1/` preserves frame profiles, pseudo-labels, both exact and control checkpoints. No SemCor, holdout, PW-EVAL, HF upload, physical device or push.

## Standalone and Z1 verification

[Ukur] Local exact selected checkpoint `exact_selected.npz` SHA `b2cda48a19e00d39c10a9c11c8b7129b65b840fa092f08893fad6f893fc7f5e2`, keys `ids`, `fields`, shape 149459×900, finite, max drift .12000002, max absolute field .16523761. Teacher-independent runtime uses only fields and frozen ordered vocabulary. Same 900 spin stride-five ideal offset lattice, 146×146 span, used degree 0 and no couplings. Full independent Gibbs block. Actual Z1 programmable bias resolution, physical layout and readout still need backend measurement.

[Ukur] Post hoc fixed bank/money pair THRML CPU, 8 chains, 1,024 samples per integration point, 8 points. Exact log-affinity −.13374241; sampled −.13109367 (chain SE .00399478, quadrature error excluded). This verifies one teacher-free simulator readout from trained fields rather than full-vocabulary sampling or real-chip execution. MLflow `9803f43a29f9487bae995a81eed9aeb1`, artifact `exact_selected_standalone.json` includes examples and full checkpoint identity.
