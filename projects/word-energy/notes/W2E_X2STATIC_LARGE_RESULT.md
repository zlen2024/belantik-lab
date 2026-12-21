# X2Static 24-layer — keputusan scaling teacher

**Gate .50 gagal, tiada distillation Word2Energy baharu.** RoBERTa12 kekal highest historical teacher point estimate (.269927). RoBERTa24 dan BERT24 meningkatkan sedikit lexical development MRR tetapi historical MRR menurun. Semua teacher adalah conventional static vector release, bukan model Ising atau hardware.

## Reka bentuk

[Inferens, Astra GPT-6.3 HIGH] Appendix B, Table 6 Gupta & Jaggi ACL2021 https://aclanthology.org/2021.acl-long.408.pdf#page=13 menunjukkan RoBERTa24-paragraph avg word-similarity correlation .6268 vs RoBERTa12 .6291. BERT24-sentence lebih tinggi SimLex-999 .5675 vs RoBERTa24 paragraph .5476. Oleh itu RoBERTa24-paragraph ialah direct scale comparison, BERT24-sentence challenger berbeza source architecture dan context granularity. Metrik paper Spearman dan tidak setara dengan MRR projek.

[Ukur] Beku protokol sebelum hasil `W2E_X2STATIC_LARGE_PROTOCOL.md`, SHA 316577579ab820ea57a6853cc55d0487d61b9f77ad45c44fe48fa543fdde4506. Original X2Static release CC BY 3.0 https://zenodo.org/records/5055755, kedua-dua 750,000×1024. RoBERTa24 para 3,104,061,773 bytes, MD5 de50e98bb84455ad797b7a646e3b2155, SHA256 66075d904287967a97b053fa00656caa01e609c54a090a0b57b04d18e0f38535. BERT24 sent 3,104,241,207 bytes, MD5 838601e37ff46b58b082aeb27edbda1c, SHA256 015bf84e30c439371d44fff2e758323670d25aab949a3b8e76f1164a08c0d42b. Parallel four byte-range download checked HTTP206 range semantics; both exact lengths and MD5 verified. Used previously verified class-allowlisted legacy loader. No new model pretraining.

[Ukur] Same numeric screen input SHA 8fd8f158873723a15c6a6a6a8c98b2155e14fe9c93718df2f2a845eb7b28174d. Same frozen E1-R, FIT family mask, exact surface matching and L2 normalization, OOV completion via FIT-only ridge λ=.001. Native ranking covered candidates only, uncovered query RR zero. Hybrid full eval-eligible vocabulary. Gold labels local and excluded from parameter fitting. Both teacher identities and validation selection frozen before historical scoring of both fixed arms. Historical and lexical validation reused development; external pretraining overlap cannot be fully ruled out. No SemCor, PW-EVAL or holdout. 

## Measured result

[Ukur] Native coverage RoBERTa24 143,245/149,459, BERT24 143,251/149,459. Native FIT 129,878 and 129,884 respectively; eval candidates 132,511 / 132,517 out of 138,681. Both cover all 512 validation anchors, 978/979 validation positive pairs and 511/512 anchors with native gold. Native candidates excluded only when missing. Hybrid fills 6,214 and 6,208 rows respectively.

| Teacher | Lexical validation hybrid MRR@10 (512) | Historical full MRR@10 (60) | Historical hit@10 |
|---|---:|---:|---:|
| Word2Energy Wikilex V1 | .059132 | .200787 | 22 |
| RoBERTa12 paragraph | .197442 | **.269927** | 33 |
| RoBERTa24 paragraph | **.205204** | .234557 | 36 |
| BERT24 sentence | .204778 | .259160 | 37 |

[Ukur] RoBERTa24-native .206913 / 214 hits lexical, hybrid .205204 / 211. BERT24-native .206979 / 209, hybrid .204778 / 206. Relative to RoBERTa12 lexical hybrid, paired mean Δ +.007762 CI95 [−.004982,+.021062] and +.007336 [−.011270,+.026478], 461 family clusters, 20k draws. Both large teachers clearly exceed V1 lexical reference lower95 (+.116818 and +.116090), but improvement over RoBERTa12 uncertain. Frozen validation winner RoBERTa24, selection SHA 50d53d2dc3e3e43c7033f9e2d399369cc62af0de15e9d9e3abb496855030743d. Vector SHA RoBERTa24 75c731d4f47baf069232ad87c444e5b3abae9975878a206ab226f66b7b0000df, BERT24 724709d797df79918027adffc25ba0a8906d14b5921bcbc4df75674c9f18515d.

[Ukur] Historical native/hybrid equal per model on MRR; relative to RoBERTa12 paired Δ RoBERTa24 −.035370 CI95 [−.065135,+.000579], BERT24 −.010767 [−.053321,+.040806], 47 clusters, 20k draws. Hit count increases but reciprocal rank falls. Both historical <.50, distill_gate false and distill_selected null. No actual teacher projection/student training or model promotion. Target requires improving rank of existing hits as well as finding additional synonyms.

[Inferens] Larger parent encoder does not reliably improve retrieval here, consistent with paper's modest 24-layer lexical-similarity changes. The two larger teachers have more anchors with a gold in top10 than RoBERTa12 but tend to place first gold further down. It is not evidence that a 24-layer teacher is useless or all lexical substitution will fail. A bounded next experiment is to test target-aware contextual lexical-substitution scoring from RoBERTa-large directly (with candidate coverage and target identity signal), as suggested by Zhou et al. https://aclanthology.org/P19-1328/ and Arefyev et al. https://aclanthology.org/2020.coling-main.107/. This must freeze a separate objective and development gate because directional context-conditioned score is not the same symmetric static retrieval score.

## Lean and prospective Z1 mapping

[Lean] `cd theory; lake env lean W2EX2StaticLarge.lean`, pinned 4.36.0, exit0 after syntax/triangle lemma repair. `compressed_cosine_error` states if original=r*compressed+discarded, |compressed|≤1, |discarded|≤δ, then error≤|1−r|+δ. `rank_margin` states a−b>2ε preserves ordering when both approximate scores within ε. Both standard axioms propext, Classical.choice, Quot.sound; no sorryAx. This proves arithmetic error and margin conditions, not projection distribution, numerical rounding or generic rank preservation. Synthetic 1300×1024 test, SVD basis FIT 1100, 900 output, mean retained squared norm .978978, original cosine vs projected cosine top10 overlap .879167 (24 held queries), projected cosine vs exact log-BC overlap 1.0. Supports distinguishing compression loss from unary energy readout loss. 900 unary independent spin ideal stride-five graph degree0 span146×146, max synthetic |field| .128218. No actual teacher-to-Word2Energy compile because gate failed. No physical Z1 claim; no THRML run on teacher-only screen.

## Records

[Ukur] Modal app ap-DQCEwXY8avLjMstk3P57SK; RoBERTa24 worker 188.53s, BERT24 534.67s including network download, exact billing not measured. Both original released models and completed vectors available `/x2static_large_v1/` in Modal volume. Local per-anchor ranks, metrics, masks, mapping fixture in `experiments/w2e/x2static_large_v1/`. MLflow f533e8a3a69144af9018b54c998d6e37. No commit, push or HF upload.
