# Keputusan R0: audit retrieval pada checkpoint beku (8 Disember 2026)

Pradaftar: `W2E_R0_PREREG.md` (dibekukan sebelum ranking; manifest SHA `baa8731b…`, panel SHA `1af73573…`). Tiada latihan, tiada SemCor/holdout/GATE/PW-EVAL/`eval_*`, CPU tempatan, tier `classical`. H1 asal kekal INCONCLUSIVE dan H2 asal STOP. MLflow run `e0ef1fa432f945319fffa7e31571a803` (experiment `word-energy-w2e`, tag `w2e_key=r0_audit`). Opus tidak dirujuk (tiada halangan).

## Verdict: audit sinonim **INCONCLUSIVE** [Ukur]
Cabang: INCONCLUSIVE → diagnostik dilengkapkan; **CLI `similar` tidak dibina** (bukan GO) dan **R1 tidak dimulakan** (tiada kegagalan jelas pada kedua-dua similarity dan neighbor prediction).

Sebab: (1) **liputan gold asal 25.9%** (<80%; 284 daripada 1,095 gold bagi anchor in-vocab; panel 60 anchor 29.0%); (2) selang melintasi margin. 15 checkpoint (5 arm × 3 seed) lengkap, tiada yang hilang. Panel: 60 anchor (20 per tertil frekuensi) daripada 111 anchor layak, SWORDS v1.1 dev (CC-BY-3.0-US); 39 kluster bootstrap.

## Sinonim: MRR@10 / Hit@10 (purata 3 seed, 60 anchor) [Ukur]
| Readout | MRR@10 | Hit@10 |
|---|---|---|
| unigram (frekuensi) | 0.0042 | 0.017 |
| PPMI-cosine (100k pasangan) | 0.0056 | 0.017 |
| B Hellinger | 0.0023 | 0.017 |
| B raw G | 0.0083 | 0.011 |
| B_signed Hellinger / raw | 0.0023 / 0.0028 | 0.011 / 0.017 |
| J0K11 Hellinger / raw | **0.0196** / 0.0169 | 0.056 / 0.067 |
| SGNS u6 cosine / raw | 0.0122 / 0.0021 | 0.050 / 0.011 |
| sb11 cosine / raw | 0.0086 / 0.0106 | 0.039 / 0.039 |

Beza berpasangan (bootstrap kluster, L95/U95): Hellinger−raw (B) −0.0060 [−0.0174, +0.0015] (gate perlu L95≥+0.03: **gagal**); Hellinger (B)−SGNS u6 cosine −0.0100 [−0.0202, −0.0027] (L95 ≥ −0.03 secara literal **lulus**). **Tafsiran:** parity dengan SGNS tidak bermakna kerana semua arm berada di lantai (MRR 0.002–0.02, sebanding unigram 0.004 dan PPMI 0.006): audit ini tidak membezakan model. Tiada bukti Hellinger membaiki raw G. Contoh demo (bank, rock, spring, music) memberi jiran tidak berkait bagi B dan SGNS (cth. bank → basin, gulf, base bagi B).

## Neighbor prediction (dev 771,760 pasangan, macro-dokumen; T tersimpan) [Ukur]
| Model | CE | MRR@10 calibrated | MRR@10 raw G |
|---|---|---|---|
| unigram | 5.9337 | 0.1587 | n/a |
| count (α=800, deskriptif) | 5.8116 | 0.1735 | n/a |
| B | 5.8652 | 0.1637 | 0.0045 |
| B_signed | 5.8522 | 0.1676 | 0.0020 |
| J0K11 | 5.8456 | 0.1645 | 0.0100 |
| SGNS u6 | 5.8265 | 0.1724 | 0.0050 |
| sgns_sb11 | **5.7956** | **0.1766** | 0.0299 |

CE sepadan rekod latihan (semakan parity lulus). Urutan MRR mengikut CE; B ketinggalan SGNS u6 (0.0087) dan model kiraan (0.0098); sb11 terbaik. Raw G (tanpa `log f_pair`) hampir tiada kuasa ramalan: pasangan yang dibuang demi frekuensi menjadi hampir semua isyarat. Had: dev sama dengan pemilihan lr/T; ini diagnostik, bukan ujian buta.

## Apa yang dibenarkan dan disekat
- Dibenarkan [Inferens]: pada skala 100k pasangan ini, tiada arm (termasuk SGNS) menghasilkan jiran sinonim yang boleh dipercayai; B Hellinger tidak lebih baik daripada raw G atau SGNS.
- **Disekat/belum diuji:** audit sinonim sah (inventori type-level dengan liputan ≥80% di bawah V=2,000, tiada thesaurus berlesen tempatan; SWORDS ialah penggantian kontekstual dan tidak sepenuhnya bebas daripada analisis terdahulu); polysemy; cip; kesetaraan umum dengan Word2Vec; CLI `similar`.
- Jejak anchor: ranking per anchor bagi seed 17 (termasuk kegagalan) dalam `experiments/w2e/r0/anchor_rankings_seed17.json`; MRR per anchor (purata seed) dalam `r0_results.json`.

## Command
`.venv/Scripts/python.exe scripts/w2e_r0.py freeze | rank | anchors`; ujian `.venv/Scripts/python.exe tests/run_w2e_tests.py` (27 ujian lulus, 5 baharu `tests/test_w2e_r0.py`); log: `word_energy.w2e.tracklog.log_r0`.

## Satu tindakan terhad yang masih bernilai
Sebelum pradaftar R1, tentukan sama ada sumber sinonim/similarity berlesen (cth. WordNet atau SimLex-999, perlu kebenaran muat turun dan semakan terma) boleh dipasang; tanpa panel layak dan tanpa prestasi di atas lantai, R1 (100k lawan 800k) tidak akan dapat diukur pada endpoint sinonim. R1 neighbor-prediction sahaja ialah pilihan, tetapi bukan jawapan kepada soalan Word2Vec.
