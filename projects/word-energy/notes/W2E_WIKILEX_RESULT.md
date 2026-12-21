# Wikilex V1 — larger lexical-supervision result

20 December 2026. **Historical MRR@10 .200787037, new point-estimate record for a genuinely trained Word2Energy checkpoint. Target .50 not met.** The paired historical uncertainty includes zero.

## Data and leakage

[Ukur] Astra 6.3 HIGH investigated candidate lexical datasets. PPDB 2.0 uses WordNet-derived features in its scoring, so it was excluded because the historical benchmark uses WordNet. Selected English Wiktionary extracted structured data, CC BY-SA 4.0, pinned HF revision 4952b37aa5e8259eccd4b06a60c45a4d316efcaa. Source https://huggingface.co/datasets/jake-anto/wiktionary ; PPDB primary paper https://aclanthology.org/P15-2070.pdf . Downloaded three English parquet tables with verified SHA-256. Attribution and split manifest in experiments/w2e/wikilex_v1/.

[Ukur] 713,310 raw synonym records, 53,658 raw antonym records. Clean same-POS vocabulary pairs with non-form/alt senses, raw synonym family veto, conflicting relations removed and reciprocal positive preference. 104,066 eligible directed positive pairs among 15,271 FIT anchors, 7,507 antonym and 10,505 relative pairs. This is 19.94× the 5,219 directed positives in E1-L; the objective actually uses up to eight positives per anchor, resulting in 56,038 active positives. Validation: 512 independently family-reserved anchors, 979 gold pairs. Historical exclusion 9,106 vocabulary rows, historical + previous validation exclusion 10,778. Largest alias/inflection family 6,693, a substantial conservative exclusion. Zero FIT/validation endpoint overlap, zero FIT/validation family overlap, zero historical label endpoint overlap, zero previous lexical FIT family overlap with validation. All PCA, positive, and negative endpoints permitted by fit mask. Negative candidates veto raw synonym families and same-family terms. Labels-only NPZ SHA 6ebce65f7e6fcb1913caf9501b7f364f418b8e0796729131102ed180bb1ccc4c; fixed list SHA e28a0498753ec4bcdb3db7ae4064f4f6b1a64d9d5f43aa57676c023d8fc4f602.

[Inferens] Identity isolation guards direct lexical-label leakage. It cannot rule out dictionary copying, unobserved lexical variants, semantic exposure in WikiText pretraining, or the repeated use of the historical WordNet panel (including its prior influence on the initial model). The new validation split is family-separated within one source. It measures a different distribution from the 60 historical anchors. The historical comparison remains developmental.

## Model and verification

[Inferens, Astra 6.3 HIGH] Multi-positive any-hit objective plus weighted per-positive contrastive term; hard antonym and relative negatives. Shared residual PCA192 map with linear and GELU branches, zero initial output, per-word residual L2 cap .28, field absolute cap .50. Compile map into the existing unary Ising landscape. Exact log Bhattacharyya score; matched quadratic objective with the same exact inference and shuffled supervision controls. Six epochs across three seeds per arm. AdamW .001, batch 256.

[Lean] cd theory; lake env lean W2EWikilex.lean, exit 0. any_hit_direction: derivative of log(A+B)-log(A) with positive differentiable partition sums A,B. per_positive_direction: derivative of log(exp(z)+B)-z. Both #print axioms [propext, Classical.choice, Quot.sound], no sorryAx. The proof is about the encoded scalar derivative, not training code or semantic generalization. Existing W2EIsingEnsemble.lean stride_no_neighbor applies unchanged to the zero-edge lattice. Numerical zero-map identity and gradient directional errors exact 3.16e-10, quadratic 1.90e-10.

[Ukur] Modal L4 prep 50.29 s and nine training jobs 61.24–65.28 s each (worker execution time; billing not measured), all successful. App ap-jwzREyQLcmE3dMyXIFkNMw. Primary selected with fresh validation only, prior to historical ranking. Selection SHA fc53e561b58d5e4d42a52bd8698cbe3eacb85b6f23fbf4a14288a7f7c1a5d752. Three exact seeds and two selected controls ranked against the full 149,459 vocabulary, plus fixed shortlist. CPU vs GPU three-probe exact ranking parity passed for each ranked model.

## Results

| Arm | Fresh validation MRR@10 | Historical full MRR@10 | Hit@10 (60) |
|---|---:|---:|---:|
| E1-R baseline | .054090 | .191243 | 20 |
| Wikilex exact seed 17 (selected) | .061582 | **.200787** | **22** |
| exact seed 29 | .057566 | .199947 | 22 |
| exact seed 43 | .058248 | .195668 | 21 |
| quadratic seed 17 (selected) | .061604 | .200787 | 22 |
| shuffled selected (epoch 0) | .054090 | .191243 | 20 |

[Ukur] True-label all seeds select epoch6; mean exact validation .059132 and all exceed initial .054090. All shuffled seeds select epoch0, and trained epoch6 scores .048063/.050775/.050529. Quadratic controls track the exact objective closely. Selected exact historical improvement over E1-R +.009544, 20k paired 47-cluster bootstrap CI [-.019527,+.032028]; fixed-shortlist MRR .203056 (23 hits), delta +.011627 CI [-.017013,+.033995]. Word2Vec local reference .18157, absolute gap +.019217. Historical target .50 remains open.

[Inferens] The larger labeled source and ranking objective deliver a reproducible positive pattern on fresh validation and three historical point estimates, but the small panel cannot establish reliable improvement over E1-R. The equivalent quadratic performance gives no evidence of an Ising-specific training advantage. A substantially stronger change in learned semantic distinction is needed to approach .50; simply repeating larger runs on this same historical panel is weak evidence.

## Standalone fields and hardware boundary

[Ukur] Downloaded validation-selected exact checkpoint, SHA f7d1cee84b4f6171ed2bb798dd93ffe18382b6feaf7cd80e537f871c516a49a8, keys ids,fields only, 149459×900, max residual .28000006 (float32 tolerance), max field .14946328. Exact field inference requires no teacher or residual neural map. Graph verified degree0, span146×146 on ideal isolated stride-five layout. One-pair THRML CPU bank–money check: exact -.084067748, sampled -.083234371, estimated chain SE .003489583, 8 chains, 1024 samples and eight integration points. No claim about full-vocabulary sample-based retrieval performance or physical chip. Programming bias precision, isolation and physical topology and host readout remain to be confirmed.

[Ukur] MLflow e3de84a8f1ae4b3f9f287cec04df3463. Artifacts, per-anchor rankings, history, SHA selection and standalone check under experiments/w2e/wikilex_v1/; remote /wikilex_v1/ contains compiled checkpoints and map parameters. Local checkpoint exact_selected.npz. Protocol notes/W2E_WIKILEX_PROTOCOL.md. No SemCor, holdout, PW-EVAL or physical hardware used. No commit/push or HF publication.
