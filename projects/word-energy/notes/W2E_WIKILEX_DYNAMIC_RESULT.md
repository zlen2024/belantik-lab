# Wikilex dynamic hard negatives — keputusan

**Gate gagal. V1 .200787 kekal model utama.** Enam latihan Modal lengkap, dynamic hard negatives menghasilkan calon yang nyata lebih sukar tetapi validation tidak naik. Scope sejarah 60-anchor tidak dibuka. Sasaran .50 belum dicapai. Protokol sebelum hasil `W2E_WIKILEX_DYNAMIC_PROTOCOL.md`, SHA256 bb7bd2dd7df18e4adf688a9c22274b10d330e0161ab3310c3c3cc6844b23d17f.

## Eksperimen dan pemisahan

[Inferens, Astra 6.3 HIGH] Hipotesis: fixed negatives dalam V1 tidak mendedahkan model kepada errors semasa retrieval seluruh vocabulary. Kekalkan recipe V1 dan refresh 8 daripada 32 negatives selepas epoch1,3. Hard arm memilih ranking tertinggi yang eligible dari FIT fields, random control replays frequency-bin counts daripada hard arm bagi seed dan refresh yang sama. Tiga seed 17,29,43, paired V1 fixed baseline. JAX exact log BC, PCA192 residual, .28 cap, .50 field clip, AdamW .001 clip1 batch256, 6 epoch, 900 unary fields.

[Ukur] E1-R initial SHA b2cda48a19e00d39c10a9c11c8b7129b65b840fa092f08893fad6f893fc7f5e2, label stage SHA 6ebce65f7e6fcb1913caf9501b7f364f418b8e0796729131102ed180bb1ccc4c, frozen list SHA e28a0498753ec4bcdb3db7ae4064f4f6b1a64d9d5f43aa57676c023d8fc4f602. FIT 15,271 anchors, 136,042 eligible vocab rows. Hard and random paths verify original positives, distinct candidates, all FIT identities and family split on each refresh. Bans include original 40 candidate slots, weak raw synonym family pairs, every known fit positive, target family and all previous refreshed IDs. Reserve first24 negatives and all positives, preserve same optimizer batch order. Compact FIT field tensors used for gradients and mining. Validation snapshots 0/1/3/6 only evaluated after all gradients; candidates eval_allowed only. No historical panel labels used in mining, train or gate. Historical and reused validation are both developmental; dictionary coverage incomplete, so unlabelled synonyms among negatives cannot be excluded universally. No SemCor, holdout, PW-EVAL.

## Matematik dan retrieval audit

[Lean] `cd theory; lake env lean W2EWikilexDynamic.lean`, Lean4.36.0, exit0. `prune_safe` states S≤cQ, Q≤Qbound+ε, c≥0 and c(Qbound+ε)<threshold imply S<threshold. `summed_bound` aggregates finite coordinate inequalities. `log1p_lower` proves u/(1+u)≤log(1+u), u≥0. Axioms for all three propext, Classical.choice, Quot.sound, no sorryAx; two formatting linter warnings only. Full curvature identity not formalized here. Analytic real-valued argument: Q=−||a−b||²/8, r=max abs field, S=log BC≤sech²(r)Q from logcosh second derivative ≥sech²(r) on [−r,r]. Pruning implication checked under that real upper-bound hypothesis. Engineering floating guards (2e−4 max squared norm+1e−6, score guard 3e−6) and GPU arithmetic are empirically checked, not Lean-proven. Fixture 500 random bounded pairs satisfied Q≤S≤sech²(.5)Q, small full-rank audit 100%, random bins matched, directional gradient 3.16e-10 exact. Existing project Ising field and loss proofs remain applicable.

[Ukur] Each mining refresh selects 122,168 negatives (15,271×8). Six hard refreshes total 733,008 candidate picks. All 91,626 anchor-refresh rows met analytic-bound-based numerical pruning condition; 0 fallback rows. Per refresh 64 full GPU exact query audits (384 total), three independent full float64 CPU ranking queries (18 total). All top8 sets matched. Computational time per refresh ~34.6–43.1 s. Random controls replayed hard bin demands with 100% matching, no bin fallback; 142 incidental overlaps out of 733,008 picks. Hard mean affinity at refresh1 ~−.0531 vs random ~−.0877; refresh3 ~−.0482 vs random ~−.0801. Random score from its own trajectory, hard reference from its matched hard trajectory. Confirms hardness manipulation rather than failure to mine. Exact rank audits sampled FIT queries, not a categorical proof of numerical correctness for every query.

## Keputusan validation

[Ukur] Modal L4 app ap-Y7y3SHnP6q3fUG1eCdP05X, all six workers complete. Hard workers ~150–157 s, random ~33–74 s; billing not measured. Fixed epoch6 MRR@10 on 512 lexical validation anchors, mean three seeds:

| Model | Seed17 | Seed29 | Seed43 | Mean |
|---|---:|---:|---:|---:|
| Wikilex V1 fixed | .061582 | .057566 | .058248 | .059132 |
| Dynamic hard | .060217 | .058352 | .057247 | .058605 |
| Frequency-matched random refresh | .061492 | .057566 | .058305 | .059121 |

[Ukur] Hard−V1 −.000527, paired family cluster CI95 [−.003573,+.002330]. Hard−random −.000516 [−.003570,+.002346]. 461 connected family clusters, 20k draws. Gate requires both lower95>0. Failed. Selection SHA 7b1372926f2e8220a350f4a6fca27792230f97c8c98922e9a1c70ac4ac42f344. All arms choose epoch6; seed17 highest validation in both. Historical scoring skipped by frozen gate; historical best remains V1 .200787 (22/60); no new score against .50.

[Ukur] Hard FIT loss final ~6.677–6.692 vs random 6.262–6.275 and V1 ~6.264–6.277, expected from more difficult candidates. Mean hard field drift .27810–.27851, maximum .28000006, max validation hub appearances 10–12. Small positive and negative paired CIs compatible with near-neutral effect.

[Inferens, Astra post-run] Manipulation succeeded but transfer did not. Weakens the hypothesis that fixed negatives alone restrict synonym generalization in this setup. Unlabeled synonyms among very hard negatives and insufficient input information are plausible competing explanations. Results from rank/capacity, Context32 and dynamic mining suggest altering the objective/negative schedule on existing field features has limited payoff. They do not prove an inherent ceiling at 900 spins.

[Inferens, Astra] Next scientifically distinct direction: learn a masked-language substitution teacher from scratch using only WikiText FIT. Mask excluded lexical families before teacher training, target identity removed for each context used to estimate eligible substitute distributions. Freeze teacher before extracting unlabeled context features of excluded words; learn shared map from substitute-distribution information to 900 Ising fields using V1 lexical supervision and exact affinity. Compare V1 plus matched shuffled substitute-distribution control on 3 seeds, same gate before historical ranking. Teacher and encoder needed only during training/compilation; exported runtime uses fields alone. This is a proposed new information source, not a claim that .50 is achievable. No further run in this protocol.

## Standalone and Z1

[Ukur] Selected hard seed17 epoch6 SHA 7b12d8579fa365f269144200de56ed37d7ef79b0bc01e6e02b6e53784c464304, 149459×900 finite field-only (ids/fields), max drift .28000006, field max .14399260. Local `experiments/w2e/wikilex_dynamic_v1/exact_selected.npz` preserved separately from V1. Ideal isolated stride-five graph 900 spin degree0, 146×146 span, existing Lean stride_no_neighbor applies. No teacher required at inference. THRML CPU fixed bank–money pair exact −.08364411, sampled −.08261731, chain SE .00344875 (8 chains, 1024 samples per each of 8 integration nodes). Consistent one-pair simulator fixture. Physical Z1 programmable field range and precision, unused-site isolation, addressing and host readout remain open.

[Ukur] MLflow training 41bd438fbbfa4b8c91ccba05c0e77f81; THRML fixture 9bac17eb785145f7be6ff76ef7a8eb03. Local histories, selection, metrics and checkpoint in `experiments/w2e/wikilex_dynamic_v1/`, complete refresh NPZs and all map weights/checkpoints on Modal volume `/wikilex_dynamic_v1/`. No commit/push/HF publication.
