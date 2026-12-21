# Word2Energy — Qwen 7B lexical-substitution distillation

[Ukur] Pengguna meluluskan penggunaan teacher Qwen7B walaupun skor teacher .423909 berada di bawah gate .50 yang asal. Protokol baharu `W2E_QWEN_DISTILL_PROTOCOL.md` menggunakan 4096 target FIT secara deterministik, seed 48311, ranking RRF sama dengan teacher terpilih. Rekod asal disimpan dan verdict lama kekal.

## Data dan latihan

[Ukur] 4096 target unik, semua FIT-eligible, 0 pertindihan keluarga dengan lexical validation. Candidate mask FIT juga tiada pertindihan keluarga validation. Teacher output 8192 prompt, JSON sah 4093/4096 bagi kedua-dua bare dan context, 383338 output token. Semua 4096 ranking RRF mempunyai 10 calon unik yang FIT-eligible, dan training lists disahkan 4096 × 58. Positif top10 guru, sehingga 32 hard negatives daripada static list, 16 random FIT negatives serta fallback jika hard tidak cukup. Veto keluarga lemah, positif Wikilex dan positif teacher daripada negatives. FIT teacher output SHA `c06817828afb8ab1442d7ad9f0dbeb1a0a735ce5a1f6f81cbcaf1d14d7089371`. Historical dan validation teacher rankings tidak digunakan sebagai label latihan. Pretraining Qwen/RoBERTa luaran tidak dapat diaudit sepenuhnya. Panel historical merupakan reused dev.

[Ukur] Student adalah shared residual rank-128 map daripada normalized RoBERTa2Static vectors kepada normalized 768-coordinate vector × .5, padding 132 medan sifar menjadi 900 unary Ising fields. Loss rank-discounted teacher cross entropy pada exact log-BC affinity dengan tau .005; Adam, lr .001, 12 epoch, seed 17. Checkpoint dipilih lexical validation sahaja (epoch 6). Inference checkpoint mengandungi `ids` dan `fields`; teacher dan residual map tidak diperlukan untuk retrieval. Training berlangsung secara classical exact gradient di GPU, bukan hardware.

## Keputusan

| Epoch | Lexical validation MRR@10 | Hits/512 |
|---|---:|---:|
| 0 (static compiled) | .197442 | 187 |
| 1 | .207748 | 190 |
| 3 | .238659 | 201 |
| 6 (selected) | .247221 | 201 |
| 12 | .241260 | 194 |

| Model | Historical MRR@10 | Hits/60 |
|---|---:|---:|
| Word2Vec300 | .181570 | — |
| Word2Energy Wikilex V1 | .200787 | 22 |
| RoBERTa2Static compiled control | .269927 | 33 |
| Word2Energy Qwen-distilled | **.285529** | **33** |
| Qwen7B teacher RRF | .423909 | 40 |

[Ukur] Δ selected vs compiled static +.015602, paired family bootstrap CI95 [−.045538,+.097312], 47 clusters, 20k draws. Validation meningkat +.049778. Historical gain belum pasti secara statistik, dan bilangan hit kekal 33. Student mengatasi Word2Energy V1 secara deskriptif (+.084742), tetapi masih jauh daripada teacher (gap .138380) dan target .50 (gap .214471). Teacher knowledge yang dipindahkan hanya sebahagian. Single seed, 4096 anchor, fungsi affinity simetri dan map rank-128 memberi batas eksperimen.

[Lean] `cd theory; lake env lean W2EQwenDistill.lean`, exit 0; `midpoint_mass` dan `midpoint_symmetric` bergantung kepada propext, Classical.choice, Quot.sound. Algebra geometric mean unnormalized spin masses = midpoint field, dan score simetri. `W2EIsingEnsemble.lean` exit 0, termasuk `stride_no_neighbor` untuk ideal Z1 lattice; `W2EX2StaticTeacher.lean` dan `W2ELexSubTeacher.lean` exit 0. Fixture numeric finite-difference gradient error 1.56e-10; reference enumeration log-BC error 8.74e-16. Proof meliputi pernyataan matematik yang dikod, hardware programming/mixing tidak disahkan.

[Ukur] Modal teacher app ap-NcemEQD5ZAxWMmwrCTEebv, 893.56 s; training app ap-eemBF6owsMy5KQGltO4ZBx, 62.84 s untuk train + validation. Checkpoint SHA `e5c727a12ccd97037ecdff7c8e80d87b361878564f251f6845d2332d3045a9fc`. Artifacts remote `/qwen_distill_v1/` dan local `experiments/w2e/qwen_distill_v1/`. Actual charge belum diukur. 

## Standalone dan THRML

[Ukur] Checkpoint local hash disahkan, hanya `ids` dan `fields`, shape [149459,900], field maksimum .10811836. Contoh `music` menghasilkan musical, sound, musicians, concert, songs, orchestra, melody, band, soundtrack, entertainment. `rock` menghasilkan stone di ranking pertama, tetapi beberapa jiran tidak relevan. Graph berdegree 0, ideal span146×146, 900 occupied spin; isolation daripada unused sites dan ketepatan program bias hardware belum disahkan.

[Ukur] Probe THRML bank-money: exact −.00664836, sampled −.00490824, chain SE .00313806. Beza .00174011 ≈ .55 SE, sepadan dalam ketidakpastian satu probe. Ini simulator CPU local (8 chains, 1024 samples, 32 warmup, 8 integration nodes); tiada inference penuh atas chip.

[Ukur] MLflow training `bd3d16a16d524fd1addf39d5181202c5`, THRML fixture `a6c9d00855234711b76fb2140fe824c8`. Tiada push atau penerbitan HF. 

[Ukur] Paired lexical validation Δ +.049778, CI95 [.025252,.074492] (461 family clusters, 20k bootstrap draws). Resipi checkpoint selection menggunakan validation yang sama, jadi interval deskriptif selepas pemilihan. Keputusan: signal transfer pada validation, gain historical masih tidak pasti.
