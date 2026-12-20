# E1-D — Direct energy field refinement result

20 Disember 2026. Frozen protocol `W2E_E1_DIRECT_PROTOCOL.md`, commit `93889ac`. **Primary gate fail; prespecified exploratory wide exact arm crosses user target.**

## Study and verification

[Inferens, Astra 6.3 HIGH] E1 already carries semantic geometry. Rather than raw co-occurrence, fit positional-context similarity for words that may substitute one another, tilt the initial E1 score distribution and make a bounded update of the fields. To avoid choosing from historical gold, compare two fixed context recipes with a shared held-back training proxy. Retain the matched quadratic controls because the independent-field energies approximate squared distance near zero.

[Lean, Astra + Terra] `cd theory; lake env lean W2EE1Direct.lean` exit 0. `logZ_deriv`, `score_left_deriv`, `boltzmann_mean_tanh`, `score_right_deriv`, `stable_identity` all have only `propext`, `Classical.choice`, `Quot.sound`. For E=-h*s, beta=1, the derivative of log Z is tanh(h). The joint log-BC derivative for the left field is `(tanh((a+b)/2)-tanh(a))/2`; right is analogous. Stable formula `-.5*sum(log1p((sinh((a-b)/2)/cosh((a+b)/2))²))` is algebraically exact. Earlier `W2EIsingEnsemble.lean` proved stride-five isolation for the ideal Z1 offsets. These proofs do not establish optimization generalization, numerical rounding or physical-chip execution.

[Ukur] JAX float64 fixture: stable score error 4.16e-17, gradient error 2.78e-17; exact and quadratic repeated-ID accumulation with padding both passed. The field model trains directly through the analytic Ising partition/moment gradient. Classical optimization, no teacher vector during refinement. Initial E1 was Word2Vec-ensemble derived.

## Training evidence

[Ukur] Corpus unchanged SHA `47846968d0b6633b3605933e42b646f6da544f441b8dcb7788eae04dc9a1175d`. Hash-line train-only split FIT 64,276,184 tokens / 666,393 lines; proxy 16,038,870 tokens / 165,942 lines. Eligible FIT queries adjacent 44,542; wide 57,153; common proxy 16,845. Initial top64 lists exact recall 1.0 (min and mean) on all 32 fixed full-vocab probes. Mining 30.93s, corpus counts 72.31s, target creation 16.78s. Four parallel L4 jobs with 14.04–14.69s training stage each (adj 14.41, wide 14.04, adj_quad 13.93, wide_quad 14.69); billing amount not measured. 

[Ukur] All accepted alpha=1. Mean field L2 movement ~.00050–.000525, max .015. All noneligible rows bitwise unchanged. New field max .165238, unchanged from E1. Mean top-10 retention among 512 train-ID probes 99.65% adj, 99.69% wide and matched controls. FIT and held-back KL:

| Arm | FIT initial | FIT after | Held-back before | Held-back after |
|---|---:|---:|---:|---:|
| adj exact | .02044186 | .01285608 | .01990805 | .01397177 |
| wide exact | .01328466 | .00869558 | .01990805 | .01498431 |
| adj quadratic | .02037995 | .01281315 | .01990805 | .01398021 |
| wide quadratic | .01323512 | .00866179 | .01990805 | .01499431 |

[Ukur] Before historical dev ranking, the exact selection was **adj** and control **adj_quad**. `selection.json` SHA `ac604ea09ac935dc72932081fd2ac62d8da046534a6bb673e02e2e8c9a2b7790`. Held-back proxy derived from a subset of E1's original pretraining corpus, so not independent pretraining data.

## Historical development result (60 anchors)

| Arm | MRR@10 | Hit@10 |
|---|---:|---:|
| Word2Vec d300 seed17 | .18156746 | 20 |
| E1 initial independent fields | .18105820 | 21 |
| adj exact (primary) | .17457672 | 22 |
| **wide exact (exploratory)** | **.18272487** | **22** |
| adj quadratic control | .17457672 | 22 |
| wide quadratic control | .18272487 | 22 |

[Ukur] Wide exact minus Word2Vec +.00115741, paired central 95% CI [-.00934193,+.00971897]; wide minus E1 +.00166667, CI [0,+.00625] (47 clusters, 20k draws). Its Recall@10 .10498027 versus historical Word2Vec .10554845. Wide satisfies point-estimate MRR and hit target; primary adj does not. Matched quadratic controls have the same aggregate MRR/hit outcomes. The experiment therefore demonstrates that the prespecified wider positional-context refinement can cross the user target in the reused development panel. It does not identify an advantage from the exact Ising gradient over the local quadratic approximation; it has no independent generalization evidence. Gold was never uploaded to Modal.

[Inferens, Astra post-result critic] Stop this frozen experiment. Retain adj as the primary result and wide as a candidate with its matched quadratic control. The context proxy favored adjacent even though wide performed better on synonym ranks. The small positive dev difference has a CI including zero. A separately frozen independent comparison can test if it generalizes; repeated tuning on these 60 words would make such a claim weaker.

## Standalone model and topology

[Ukur] Both downloaded checkpoints exact SHA verified; `adj_student.npz` `2ced3cd951f7c93a577bb5f0942f70a9c09037fb82b5e9f213ee0389f1323d3f`; `wide_student.npz` `5ee264060976549d6b848ebc544b113752ef3763fc9a701fc8703eded168ebe1`. Both contain only `ids`, `fields`, 149459×900, all finite. Exact readout uses those fields and frozen vocab only, 900 independent spins, ideal degree0, 146×146 placement at stride five. New parameters continue to satisfy the same Ising program shape. The entire physical layout, range/resolution of field programming and isolation of unused sites are backend requirements to verify. No physical chip run.

[Ukur] THRML CPU post hoc fixture on wide's full 900-spin program for bank/money, 8 chains, 8 integration nodes, 1,024 samples per point, warmup32. Exact log-BC −.11921371 and sampled estimate −.11709092 (chain SE .00381426, quadrature error excluded). Mean score agreement for this one example, no full-vocab sampled retrieval test. Standalone `spring` top three summer/autumn/winter. `music` top list includes musical/jazz; rock-related words include punk and grunge. File `standalone_fixture.json` contains all examples.

## Records and decision

- Modal `ap-kenBZOfqxj29gpxDYvGCuI`; mining `fc-01MA8JH6XCXKDR04R9JNGNYVYK`, counts `fc-01MA8JH7GB3MXER2H2PMTWRNDW`. Training adj `fc-01MA8JMDJHWX20J2BS9QGTN25B`, wide `fc-01MA8JME565YYV6SGVFTEGRK77`, adj_quad `fc-01MA8JMEP7ABHDGMBHFC2G2WR7`, wide_quad `fc-01MA8JMFEBY8S3M3G69K27DWQN`.
- Local MLflow classical `28eeee2e2fe14f94acdfab0499fbccef`; THRML `0d307a3c0a924f95bc25275334d04d34`. Artifacts and rankings in `experiments/w2e/e1_direct_v1/`, remote volume `/e1_direct_v1/` preserves both controls and candidates/target hashes. No push, HF upload or real-chip run.
- Next bounded research action: freeze wide and matched wide_quad alongside E1 and Word2Vec; evaluate on an independently specified synonym panel (no training or parameter selection from its labels). Historical engineering point target reached, confirmatory goal remains open.
