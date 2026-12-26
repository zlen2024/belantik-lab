# Track A: guru untuk 30,168 perkataan (26 Disember 2026)
**Keputusan: kekalkan guru lalai (gnews 1, v3 1, wide .7; rank 300, kuasa .5). Beberapa sel nampak lebih baik sehingga 1.5 SE, tetapi kelebihan itu hilang apabila pemilihan "terbaik daripada grid" diperbetulkan. Tanpa v3, guru hilang 2.9 mata, hampir semuanya pada SimVerb.**

Semua nombor **exact** (closed-form: Gram matrix + eigendecomposition, tiada student, tiada sampling). Skor = 100 × Spearman, DEV sahaja: MTurk-287 (236/239 pasangan ada dalam vocabulary) dan SimVerb-dev (376/380). Purata = purata dua set. SE = paired bootstrap 10,000 atas pasangan, seed 0.
**Istilah.** *Rank* = bilangan arah PCA yang disimpan. *Kuasa p* = berat arah s^p; p = 1 ialah PCA biasa, p kecil lebih rata. *raw* = campuran penuh 1,968 dimensi tanpa PCA. *OOB (out-of-bag)* = pilih sel terbaik pada pasangan yang dicabut, kemudian nilai pada pasangan yang tidak dicabut.

SE skor mutlak guru lalai: MTurk 4.1, SimVerb 4.8, purata 3.1. Guru yang dibina semula sepadan dengan `teacher_default.npz` (beza cosine ≤ 7e-5).
## 1. Berat (g / v3 / wide): MTurk / SimVerb / purata
| Berat | raw | rank 300, p .5 | beza p .5 lawan lalai ± SE |
|---|---|---|---|
| **1 / 1 / .7 (lalai)** | 66.9 / 41.9 / 54.4 | 64.0 / 42.6 / **53.3** | 0 |
| 1 / 1 / .4 | 66.2 / 42.6 / 54.4 | 63.6 / 44.2 / 53.9 | +.6 ± .5 |
| 1 / 1 / 1 | 67.2 / 40.5 / 53.9 | 64.7 / 40.5 / 52.6 | −.7 ± .6 |
| 1 / 1.5 / .7 | 64.3 / 42.2 / 53.3 | 64.0 / 44.8 / 54.4 | +1.1 ± .9 |
| 1 / 1.5 / 1 (susulan) | 65.1 / 41.5 / 53.3 | 64.4 / 43.2 / 53.8 | +.4 ± .8 |
| 1 / .5 / .7 | 68.4 / 39.6 / 54.0 | 64.1 / 39.8 / 51.9 | −1.4 ± 1.0 |
| 1 / 1 / 0 | 65.6 / 42.9 / 54.3 | 63.1 / 44.4 / 53.7 | +.4 ± .7 |
| 0 / 1 / .7 | 61.3 / 39.4 / 50.3 | 62.2 / 41.4 / 51.8 | −1.5 ± 1.5 |
| 1 / 0 / .4 | 66.8 / 38.2 / 52.5 | 60.6 / 38.8 / 49.7 | −3.6 ± 1.5 |
| **1 / 0 / .7 (tanpa v3)** | 67.7 / 37.5 / 52.6 | 63.1 / 37.8 / 50.5 | **−2.9 ± 1.3** |
| 1 / 0 / 1 | 67.3 / 35.9 / 51.6 | 64.3 / 37.5 / 50.9 | −2.4 ± 1.3 |
| gnews / v3 / wide sahaja (purata) | 51.6 / 47.4 / 44.2 | 49.2 / 53.1 / 40.4 | −4.1 ± 1.6 / −.2 ± 1.9 / −12.9 ± 2.4 |
| v4 (fields, rujukan) | 66.8 / 36.0 / 51.4 | – | −1.9 ± 1.4 |
## 2. Ratakan spektrum: purata DEV (rank 300, p .5 = lalai)
| Rank | lalai p .25 | .5 | .75 | 1 | tanpa v3 p .25 | .5 | .75 | 1 |
|---|---|---|---|---|---|---|---|---|
| 200 | 51.2 | 52.5 | 53.6 | 53.2 | 48.2 | 49.7 | 50.8 | 51.6 |
| **300** | 51.8 | **53.3** | 54.2 | 53.8 | 48.5 | 50.5 | 51.8 | 52.6 |
| 400 | 51.9 | 53.4 | 54.3 | 54.0 | 48.6 | 50.6 | 52.3 | 52.7 |
| 500 | 51.2 | 52.9 | 54.1 | 54.0 | 47.5 | 49.8 | 51.8 | 52.6 |

Susulan selepas melihat jadual 1 dan 2, rank 300, p .75 / 1: 1/1/.4 = 54.4 / 53.8; 1/1.5/.7 = 54.4 / 52.6; 1/1.5/1 = 54.1 / 52.8.
- p .25 lebih buruk (−1.5 ± .6). p .5, .75 dan 1 hampir seri; p tinggi menolong MTurk, p rendah menolong SimVerb.
- Rank 300, 400 dan 500 seri. Tiada sebab melebihi 300.
## 3. Adakah apa-apa mengalahkan lalai?
| Calon rank ≤ 300 | beza | SE | CI95 | beza / SE |
|---|---|---|---|---|
| 1/1/.4, p .75 (susulan) | +1.13 | .75 | −.35 hingga 2.55 | 1.50 |
| 1/1/.7, p .75 | +.86 | .60 | −.33 hingga 2.04 | 1.42 |
| 1/1.5/.7, p .5 | +1.09 | .90 | −.67 hingga 2.84 | 1.21 |
| 1/1/.4, p .5 | +.59 | .53 | −.46 hingga 1.59 | 1.13 |
| **Pilih terbaik daripada grid, nilai OOB** (1,000 resample) | **−.42** (rank ≤ 300); −.47 (semua) | – | – | – |

Secara literal, empat sel ini melepasi syarat "> 1 SE". Namun 64 sel guru diuji pada DEV yang sama, semua CI merangkumi 0, dan OOB negatif. Saya menganggapnya kesan pemilihan, jadi lalai kekal. [inferens]
## 4. Kehilangan tanpa v3
- Tetapan sama (300, .5): **−2.87 ± 1.27**, CI95 −5.32 hingga −.36. SimVerb −4.8 ± 1.3; MTurk −.9 ± 2.2 (seri).
- Jika p untuk guru tanpa v3 dipilih semula (p 1, rank 300: 67.4 / 37.8 / 52.6), jurang kepada lalai hanya −.7 ± 1.4, tetapi SimVerb masih −4.8 ± 1.7.
- Tiada pasangan DEV menjadi positif latihan v3 (Qwen 0, Wikilex 0; negatif Qwen 1 dan 3). Jadi manfaat v3 pada DEV bukan hafalan pasangan. Ini **tidak** membersihkan sembilan set: 46 SimLex dan 47 MEN masih terdedah.
## 5. PCA terbaik pada D yang sama (berat lalai; D 96–192 × 4 kuasa)
| D | p .25 | .5 | .75 | 1 | terbaik: MTurk / SimVerb | beza lawan guru lalai | tanpa v3, terbaik |
|---|---|---|---|---|---|---|---|
| 96 | 51.0 | 51.8 | **52.0** | 51.4 | 64.4 / 39.7 | −1.3 ± 1.5 | 48.7 (p 1) |
| 144 | 50.0 | 51.2 | **52.0** | 51.8 | 63.5 / 40.5 | −1.3 ± 1.3 | 50.4 (p 1) |
| 192 | 51.2 | 52.5 | **53.3** | 53.0 | 63.9 / 42.7 | −.0 ± 1.1 | 51.2 (p 1) |

D 144 tidak lebih baik daripada 96 (.0 ± .8); D 192 lawan 96 = +1.3 ± 1.0. Kawalan akhir untuk D 96: **PCA-96, p .75 (52.0)**.
## Cadangan (satu)
**Guna `experiments/w2e/sim9_v1/runs/teacher_default.npz` tanpa perubahan**: berat (1, 1, .7), rank 300, p .5. Lengan sensitiviti: `.tmp/tracks5/A/teacher_nov3.npz`, (1, 0, .7), rank 300, p .5, float16, 30,168 × 300. `teacher.npz` tidak dibuat kerana guru tidak ditukar.
- sha256 lalai: `e1a6f12877382b0b09cb97e0bac31c674986eb890f2e88ec696b99f570a48f04`
- sha256 tanpa v3: `cefc59060d6b7ea530292de1bbdb04f604f9832d062f1a878c34f51f237baf0f`
## Risiko
- Skor guru bukan skor student. Kesan p pada student (Track D) mungkin berbeza; tiada student dilatih di sini.
- Lalai sendiri dipilih pada DEV yang sama (PLAN), jadi 53.3 dan setiap "terbaik" di atas sedikit optimistik.
- Bootstrap atas pasangan mengabaikan perkataan yang berkongsi pasangan, jadi SE mungkin terlalu kecil.
- Kelebihan lalai atas v4 pada DEV (+1.9 ± 1.4) belum pasti: v4 lebih tinggi pada MTurk (+2.8 ± 1.9), lebih rendah pada SimVerb (−6.6 ± 2.0).
- Sembilan set dan fail `final_*` tidak diskor atau dibuka. Skrip dan log: `.tmp/tracks5/A/{teach,teach2,boot,check}.py`, `*.log`, `boot.json`.
