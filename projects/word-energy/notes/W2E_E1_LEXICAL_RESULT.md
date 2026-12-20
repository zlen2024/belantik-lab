# E1-L — lexical-supervised shared Ising map result

20 December 2026. Frozen `W2E_E1_LEXICAL_PROTOCOL.md` commit `06a39fa`, numerical erratum `48a7bff`. **Historical MRR target .50 fails; lexical validation improves modestly, historical dev does not.** E1-R corpus-only remains the best point estimate among genuinely trained arms for the historical panel (.19124339); shuffled-label control happens to score .19375, which is not a legitimate supervised-model improvement.

## Split and leakage audit

[Ukur] Two existing development sources, CoInCo and SWORDS. Both CC-BY-3.0-US; source attribution bundled `experiments/w2e/lexical_v1/attribution.txt`, source hashes manifest. Official CoInCo resource https://www.ims.uni-stuttgart.de/forschung/ressourcen/korpora/coinco/ confirms license; SWORDS development attribution https://aclanthology.org/2021.naacl-main.345/. Neither official test split used. Labels are contextual substitution judgments. CoInCo implicit false never treated as explicit negative. Shared provenance of two corpora handled by max-vote support and same document grouping, no duplicated source votes summed.

[Ukur] Local-only historical panel identity exclusion: 512 unique original anchors + all original gold lemmas, expanded via observed surface/lemma and conservative inflection family links to 1,509 excluded vocabulary rows. Twenty source doc proxies, four designated validation by deterministic hash, sixteen FIT; zero exact normalized-context hashes crossing source split. Reserve validation positive endpoint families (413). FIT 1,896 anchors, 5,219 positives, 39,182 symmetric weak-positive veto pairs and 3,350 explicit negative pairs. Validation 150 anchors, 336 positive pairs. Checks zero FIT/validation endpoint overlap and excluded historical endpoint overlap. All remote FIT candidates and basis endpoints allowed. `stage_sha256=9fd70d960e56e425d642af018b552531cd63e5c694b80ec27fe5175f33565217`. Only permitted numeric lexical labels and masks uploaded, no historic gold pairs, context text or protected data. Unlabeled original corpus exposure and latent semantic overlap are not ruled out; this is label/known-source isolation rather than a universal absence of overlap. Validation is developmental, independent of historical panel judgments.

## Model, formula, training

[Inferens, Astra 6.3 HIGH] Restricted shared map can transfer information to unseen lexical identities without fitting per-word fields from excluded labels. PCA64 basis on FIT positive endpoints, shared residual (h−μ)UBUᵀ, spectral B≤.35, residual L2 ≤.18, |field|≤.50, compile final 900 fields. True positive ranking loss, matched quadratic and shuffled label control. Direct field inference requires only compiled weight table.

[Lean] `cd theory; lake env lean W2EE1Lexical.lean` exit 0: `radial_cap`, `field_bound` depend on propext, Classical.choice, Quot.sound with one warning for unused nonnegative binder, no sorryAx. Previous exact `W2EE1Rank.lean` finite-list derivative and `W2EE1Direct.lean` log-BC and gradient proofs used unchanged, plus ideal lattice isolation in `W2EIsingEnsemble.lean`. Map identity at B0 and directional derivative fixture error 3.23e-11. The mathematical checks support the encoded claims, not actual generalization or device precision.

[Ukur] Candidate prep 5,219 rows ×33, 3,979 distinct PCA FIT positive endpoints, explained variance top64 .51589, zero excluded FIT endpoints; anchor-level 1,082 explicit, 15,168 legacy, 14,296 novel, 30,126 random negatives. Prep measured 3.88s. Frozen artifact SHA `c3096ea9311bccc3b80f96aac538c56b5412879f71fd120afaf5c2e8e9dd77f3`.

[Ukur] First app failed with nonfinite gradient before first update; radial norm at B zero had undefined derivative. Replaced with sqrt(max(sum(delta²),R²)) preserving exactly the radial mapping for finite fields, tested zero-map gradient and resumed existing fixed prep. No model selection or historical score observed before repair. Retry all three arms completed 24 updates, training stage ~44–45s each (billing not measured). Exact loss 11.07783→10.60597, spectral cap reached step2, maximum numerical norm .3500021. True exact and quadratic selected step4 on independent lexical validation; shuffled selected step12. All selections before historical scoring, SHA `9ee0acac8f6e052dc4a1789cfae4a21e4bf4686abaa68c9031e906973c933594`.

## Outcomes

| Model | Independent lexical validation MRR@10 (150) | Historical full MRR@10 (60) | Historical hit@10 |
|---|---:|---:|---:|
| E1-R start | .15910847 | .19124339 | 20 |
| E1-L exact selected | .17112963 | .19069444 | 20 |
| E1-L exact last | .17105556 | .19069444 | 20 |
| E1-L quadratic selected | .17112963 | .19069444 | 20 |
| E1-L shuffled selected | .16648677 | .19375000 | 21 |

[Ukur] True-label validation improves +.01202 and shuffled +.00738; true and quadratic exact readout results identical. Historical exact selected − E1-R −.00054894, paired cluster 95% CI [−.006525,+.008027]. Shuffled − E1-R +.00250661 CI [−.003191,+.009980]. Fixed-list exact .19087963 (20 hits), baseline .19142857, shuffle .19393519. None achieve .50. No gain attributable to Ising-specific exact objective or robust lexical labels shown by historical panel. The arbitrary shuffled result is a negative control, not a candidate to promote. Validation aggregate supports a small signal but not strong evidence of generalization.

[Inferens, Astra post-result critic] Spectral cap already saturated after two steps, so one controlled paired cap ablation is warranted before purchasing/expanding lexical data or network size. Fixed 24-step endpoints, .35/.70 spectral caps, true and 5 paired shuffle seeds, same 150 validation anchors, no further historical scoring; advance only if interaction lower 95% >0 and higher-cap true model beats E1-R validation. Protocol `W2E_E1_LEXICAL_CAP_PROTOCOL.md`. .50 remains unresolved and .70 oracle list coverage is not model skill.

## Records

- Original failed Modal app `ap-MvjGvfqCeXi1QAnwkXtGAV`, prep `fc-01MA9AHSKQ8GJ89FJ8Y8A5RCXW`; retry `ap-NZY9SlRSfAnMVbTYt8Dn88`, exact `fc-01MA9ANDVAWC09CKW282ZY8C37`, quad `fc-01MA9ANEMXXPRQZP0906KNRMEM`, shuffled `fc-01MA9ANF81DFNQ81N3P2HSM34G`. Classical MLflow `e507776f2d614e909161fdd690d30246`. Artifacts `experiments/w2e/lexical_v1/`, remote volume `/e1_lexical_v1/` all compiled and shared map checkpoints.
- No WordNet gold pairs exported, no SemCor, holdout, official test, PW-EVAL, physical chip, HF upload or push.


## Standalone and THRML

[Ukur] Downloaded true exact validation-selected fields SHA `dc03b8b85329558f6716d6f3fba33a0012ab8c0d34ae927f2445fa2f045d5b0d`, only `ids,fields`; 149459×900, finite; max L2 residual .137054 and abs bias .171386. Original fit PCA/shared map is compiled into each token field, so no external teacher or neural map at inference. Same ideal 900-spin zero-degree stride-five layout, span 146×146. Full physical addressing, field range/resolution, unused-site isolation and readout remain backend requirements. THRML CPU one-block bank/money example (8 chains, 8 integration nodes, 1,024 samples per point) exact log score −.13173587, estimated −.12891101, chain SE .00404154; quadrature error excluded. One-pair simulator check only, no physical chip. MLflow `ac3040c9cd5b47d3a77f149ca0990d40`.

## Follow-up mechanism test: spectral cap .35 versus .70

[Ukur] Frozen `W2E_E1_LEXICAL_CAP_PROTOCOL.md`, commit `0637435`. Reused same source+lexical family split, negatives, PCA64, gradient and row trust radius .18. 12 Modal L4 jobs (2 true arms plus 5 paired shuffled seeds per cap), fixed 24-step endpoints. Validation only; historical WordNet panel closed throughout this ablation. Paired connected components from validation synonym IDs, 96 clusters across 150 anchors, 20k cluster/paired-shuffle bootstrap draws. Results:

| Spectral cap | True validation MRR | Mean shuffled validation MRR | True−shuffled |
|---|---:|---:|---:|
| .35 | .17105556 | .16489259 | .00616296 |
| .70 | .17857937 | .16734656 | .01123280 |

[Ukur] True .70 exceeds E1-R validation .15910847, but interaction `(true−shuffled) .70 − (true−shuffled) .35` = +.00506984, 95% CI [−.00091091,+.01248187]. Gate demands lower bound >0 and higher cap true beating E1-R, so **advance false**. True .35 FIT loss at final update 10.605975 and mean displacement .067119; true .70 10.200596 and .125137. Only one of 64 singular values near cap in each true arm; raw residual limit reached by 0% of fields at .35 and 12.52% at .70. A higher norm allows greater movement and yields a suggestive pattern on lexical validation, but a reliable true-label-specific cap interaction is not established. No historical score produced for the ablation (deliberate gate). Both true models and all learned map parameters saved remotely. Modal `ap-C6pY1oyCoB0R64cXTGta1P`; MLflow `240a005bbc404a97bf1fa0ebaa9c3a6f`; artifacts `experiments/w2e/lexical_v1/cap_ablation/` including all per-anchor RR, masks and interaction statistics.

[Inferens] E1-L with a shared low-rank transform and this small contextual supervision dataset has not achieved meaningful evidence of historical synonym improvement. Do not keep increasing the spectral cap or optimizing the current labels until a favorable historical number appears. A separately specified higher-quality/larger lexical source and training objective that explicitly distinguishes substitutions, antonyms and related words is a possible new direction, ideally with a genuinely independent evaluation. Current goal .50 remains open.
