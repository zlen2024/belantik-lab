# W2 — scaling E1-D Wide field training

20 December 2026. Frozen protocol `W2E_E1_SCALE_PROTOCOL.md`, commit `5b5618e`. Result **no improvement**. E1-D Wide remains the highest measured standalone energy-field point estimate on the historical development panel (.18272487). User stretch .50 remains open.

## Changes and validation

[Inferens, Astra 6.3 HIGH] Test additional exposure with the existing Wide target before spending on a new model. Add a wider training candidate list with real shared-context matches beyond original E1 nearest neighbors, alongside matched quadratic controls. Continue from the dev-selected Wide checkpoint so W2 is explicitly exploratory relative to this panel. Choose training checkpoints on the original adjacent held-back proxy before scoring historical gold.

[Ukur] FIT/proxy counts and ID/hash artifacts from E1-D reused. Starting Wide SHA `5ee264060976549d6b848ebc544b113752ef3763fc9a701fc8703eded168ebe1`. Four exact/quadratic arms, 57,153 eligible FIT words, 16,845 held-back queries, same 149,459 vocabulary and 900 fields. Up to 12 projected full-batch updates, .015 per-step and .06 cumulative L2 trust radius from Wide. All noneligible rows checked bitwise unchanged. Local exact score, endpoint gradient, repeated ID scatter, padding, row projection tests passed. Prior Lean `W2EE1Direct.lean` (exit 0, standard axioms only) verifies the exact log-BC identity and derivatives used unchanged in this training. `W2EIsingEnsemble.lean` proves ideal offset isolation for stride-five graph.

[Ukur] Exact sparse context mining: supported 66,379 words, 57,153 query rows; 128 distinct candidates per query, mean 47.997 novel context candidates, no query without a novel candidate. Mean target mass on these novel neighbors .196088; total mass outside original 64 .211772. Preparation measured 198.26 s. Dataset hash `3226b8174459f8571ec6ec87896135078035aea3d06e492548210dd629c15815`. All four L4 training stages took 25.08–26.25s each, excluding job startup and ranking. Actual billing amount not measured.

## Training outcomes

| Arm | Accepted additional updates | FIT KL initial → last | Proxy KL initial → last | Retained top10 (eligible probes) |
|---|---:|---:|---:|---:|
| legacy exact | 12 | .008696 → .001658 | .014984 → .011412 | .96582 |
| legacy quadratic | 12 | .008657 → .001652 | .014984 → .011408 | .96543 |
| diverse exact | 5 | 1.765517 → 1.487591 | .014984 → .048422 | .90137 |
| diverse quadratic | 5 | 1.767042 → 1.488568 | .014984 → .048566 | .90137 |

[Ukur] Legacy fit KL reduced about 81% and proxy KL about 24%; all 12 full-scale updates accepted. Diverse accepted steps 1–3 at full, step 4 at .5, step 5 at .25. At step 6 no candidate met .90 retention. Diverse proxy preferred step zero, thus selected original Wide unchanged. Both primary choices legacy/legacy_quad selected step12. Selection saved before ranking, SHA `25cb7b89b1405cb82588c7b99854037cbeb687b0c2ad783532aa875709f1cb6a`. Legacy max drift .041229 and global max field .165238; diverse last max drift .056250. Proxy sees only the old candidate list and measures retention of old structure, not novel retrieval accuracy.

## Historical development outcomes

| Model | MRR@10 | Hit@10 | Status |
|---|---:|---:|---|
| Word2Vec d300 | .18156746 | 20 | reference |
| E1-D Wide start | .18272487 | 22 | retained best |
| legacy exact selected/last | .17573413 | 22 | primary, step12 |
| legacy quadratic selected | .17573413 | 22 | matched control |
| diverse exact selected | .18272487 | 22 | step0 unchanged |
| diverse exact last | .17140873 | 22 | exploratory step5 |
| diverse quadratic selected | .18272487 | 22 | step0 unchanged |

[Ukur] Legacy − Wide −.00699074, paired central 95% CI [−.030030,+.004728]; diverse last − Wide −.01131614, CI [−.030324,+.005589]. Same 47 clusters and 20,000 draws as previous. No new exact arm improved Wide's point estimate. All selected controls gave identical aggregate semantic metrics. Neither decline is established as a reliable population effect. No independent panel was accessed.

[Inferens, Astra] Stop W2. Far better optimization of the old proxy was not accompanied by improved synonym ranking. Candidate expansion supplied potentially new information, but the aggressive target and old-proxy retention guard conflict. More steps under the same objective are unlikely to solve the issue. Equal quadratic controls do not establish an Ising-specific benefit.

## Candidate coverage ceiling — separate post hoc diagnostic

[Ukur] Per Astra recommendation, freeze exact Wide top1024 and existing diverse candidate lists on same 60 dev anchors (`W2E_E1_SCALE_COVERAGE_PROTOCOL.md`). Modal receives anchor IDs only; local gold checked after list SHA `57fa544cfe1a3e3e565c9683683d2c02b70e57bbe7a92789e0db6befa1d8b3fb` recorded. For each list, count anchors with at least one gold synonym anywhere. If each covered anchor's correct result were moved to rank 1, MRR@10 = count/60: an oracle ceiling for reranking that fixed list, not a learned model score.

| Candidate list | Gold-covered anchors | Oracle max MRR@10 |
|---|---:|---:|
| Wide top10 | 22/60 | .3667 |
| Wide top64 | 31/60 | .5167 |
| Wide top256 | 35/60 | .5833 |
| Wide top1024 | 39/60 | .6500 |
| Diverse 128 (59 eligible + E1-64 fallback) | **42/60** | **.7000** |

[Ukur] Diverse alone covers 42 of 59 eligible anchors; the one fallback anchor adds no hit. 11 additional anchors versus Wide/E1 top64. Mean gold recall .310 for combined diverse list, .189 for Wide top64. This diagnostic measures the available candidate set, not trainability or independent generalization. Lists contain one or more correct synonyms for 42/60, but the current widened energy objective did not learn to rank them at the top. MRR .50 on 42 covered anchors would require average reciprocal rank about .714 among those covered. A fixed-list reranker on Wide top10 cannot reach .50 even ideally.

[Inferens, Terra] The best information per cost now is a newly frozen candidate-ranking experiment whose train-only target can distinguish novel supported candidates from topical associates and antonyms, and whose held-back metric actually includes novel candidates. Preserve a matched classical control and independent evaluation rather than continuing the old 64-list proxy. A future contrastive Ising training objective or a candidate-local physical scorer still needs its own hardware and mathematical audit. This result does not imply the oracle ceiling is achievable.

## Standalone and physical scope

[Ukur] Downloaded legacy selected checkpoint SHA `593a59c1c6859626d003a50c499604b17ff21bffa79be880f7bf61eacde57e97`, keys `ids`, `fields`, shape 149459×900, finite, hash checked. Same ideal degree-zero lattice support, span 146×146, max field .165238, no teacher needed for inference. No real-chip backend run. Held E1-D Wide baseline remains available separately.

[Ukur] THRML CPU fixed bank/money pair on the selected scaled checkpoint: exact score −.11931852, sampled estimate −.11713905 (chain SE .00382873, excludes quadrature error), 8 chains, 1,024 samples per integration point, 8 integration nodes. Ising bias-only one-block sampler agrees on this example. This is not validation of full-vocabulary sampled ranking or physical chip readout.

## Records

- Modal W2 `ap-2r1z7uHjhUOKodG2sqRKW1`, prepare `fc-01MA92XVE9K6R68S654K9ZCJ91`, legacy `fc-01MA92XW1HSR1A4ZG0FY9PEY7K`, legacy_quad `fc-01MA92XX7WQ5Z8J8E05J61VWAR`, diverse `fc-01MA9342MR98NHPV7QHE2HEKDC`, diverse_quad `fc-01MA93439DXRA8GYTE5WA4T26Z`. Coverage app `ap-qwrAUWl2wnaJDNWhBS6QNH`.
- MLflow classical `719135cf84a5447b979e29358ab91e35`; THRML `0369c013ecc549aeaafe6b3e8fdf210a`; coverage `3a18362325854fb7a4ded7b7a2b472ca`.
- Local artifacts `experiments/w2e/e1_scale_v1/`; remote all selected/last and candidate data `/e1_scale_v1/` in volume `word2energy-wt103-scale`. No push, HF upload, protected test data or physical device run.

