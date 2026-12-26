# Track D: resipi pada V = 5,000 (27 Disember 2026)
**Keputusan satu baris:** kekalkan resipi lalai (lr .4, b 2, s .7, tau 2, separuh .5, K 1.25, D 96), kerana tiada perubahan menang > 1 mata DEV. **Selepas kawalan ditala dengan adil, kelebihan rantai turun daripada +11.0 kepada +1.9 (CI menyentuh 0), dan kelebihan atas Word2Vec ialah +.4 (seri).**

Semua nombor **exact** (momen formula), kecuali satu baris surrogate. Bukan THRML, bukan chip. Guru: g + v3 + .7 wide, PCA-300 kuasa .5. 4.67M pasangan. Semua 612 pasangan DEV dan pasangan sembilan set dalam vocabulary (2,132) tidak pernah dilatih. Sembilan set tidak diskor.

**Istilah.** *DEV* = purata Spearman × 100 bagi MTurk-287 (236) dan SimVerb-dev (376). *Fidelity* = Spearman student lawan sasaran guru pada pasangan yang tidak dilatih. *Siling sasaran* = had atas kebarangkalian yang diminta daripada hub.

## Kaedah
Saringan pada seed 0: spin 21 tetapan, Word2Vec 21, K = 0 26 (kawalan mendapat bajet sama atau lebih). Finalis dilatih semula pada seed baharu 1, 2, 3, supaya seed saringan tidak memihak. Selang ialah bootstrap berpasangan 5,000 kali atas pasangan DEV, skor dipurata 3 seed.

## Finalis (seed 1, 2, 3)
| Student | Tetapan | MTurk / SimVerb / **DEV** | setiap seed | fidelity |
|---|---|---|---|---|
| **Spin lalai, D 96** | lr .4, b 2, s .7, separuh .5 | 67.4 / 40.4 / **53.9** | 53.6, 54.4, 53.7 | .387 |
| Spin calon, D 96 | lr .8, b 2, s 1.2, separuh .3 | 64.4 / 43.8 / **54.1** | 55.4, 53.8, 53.2 | .471 |
| Spin lalai, D 144 | lr .4 | 68.5 / 40.8 / **54.7** | 54.5, 55.8, 53.7 | .405 |
| Spin calon, D 144 | lr .8, s 1.2, separuh .3 | 65.1 / 42.1 / **53.6** | 53.6, 54.7, 52.6 | .508 |
| K = 0 lalai | lr .4 | 58.9 / 26.9 / **42.9** | 43.3, 42.7, 42.8 | .202 |
| **K = 0 ditala** | lr 1.6, s 1.8, separuh .3, **siling .5** | 67.8 / 36.2 / **52.0** | 51.8, 52.5, 51.7 | .346 |
| Word2Vec, lr sahaja ditala | lr .2 | 63.4 / 43.5 / **53.5** | 53.0, 53.5, 54.0 | .432 |
| Word2Vec ditala penuh | lr .2, b 1.5, separuh .3 | 63.8 / 42.1 / **52.9** | 51.8, 53.1, 53.9 | .500 |
| Word2Vec ditala penuh, D 144 | sama | 62.9 / 42.6 / **52.7** | 52.6, 53.1, 52.5 | .537 |
| PCA-96 kuasa .5 | tiada latihan | 62.9 / 43.3 / **53.1** | – | .708 |
| Sasaran PCA-300 / guru mentah | – | 53.0 / 53.9 | – | 1 / .820 |

## Adakah kelebihan kekal? (beza DEV, CI95)
| Beza | purata | MTurk | SimVerb |
|---|---|---|---|
| Spin lalai − K = 0 lalai | **+11.0 [+7.0, +15.0]** | +8.5 | +13.5 |
| Spin lalai − K = 0 ditala | **+1.9 [−.3, +4.0]** | −.4 [−3.0, +2.1] | +4.2 [+.8, +7.6] |
| Spin calon − K = 0 ditala | **+2.1 [−.9, +5.0]** | −3.4 [−8.0, +.9] | +7.6 [+3.4, +11.7] |
| Spin lalai − Word2Vec (lr sahaja) | **+.4 [−1.5, +2.6]** | +4.0 [+.8, +7.5] | −3.1 [−5.5, −.8] |
| Spin lalai − Word2Vec ditala penuh | +1.0 [−1.0, +3.1] | +3.6 [+.4, +7.2] | −1.7 [−4.1, +.8] |
| Spin lalai − PCA-96 | +.8 [−2.5, +4.3] | +4.5 | −2.8 |
| D 144 − D 96, lalai | +.7 [−.4, +1.9] | +1.1 | +.4 |
| D 144 − D 96, calon | −.5 [−2.0, +1.1] | +.7 | −1.7 |

1. **Rantai: tidak terbukti pada DEV purata.** Ia masih menang pada SimVerb dan setiap seed (spin terendah 53.6 lawan K = 0 tertinggi 52.5). Fidelity juga lebih tinggi (.387 lawan .346).
2. **Punca jurang lama ialah sasaran mustahil, bukan lr.** Tanpa rantai, satu wheel 3 dimensi paling tinggi memberi P(hub) = .52 (dikira terus: 3·log(1 + tanh 1) − log 5), tetapi sasaran meminta hampir 1. Menala lr sahaja: 43.3 paling baik (seed 0, lr .4 hingga 6.4). Siling .5 sahaja: 49.2; siling .5 + s 1.8 + separuh .3: 53.4 (seed 0). s 1.8 tanpa siling: 43.5 (seed 1).
   Tafsiran: kerja utama rantai ialah menguatkan bukti supaya hub boleh mencapai sasaran tinggi. Menukar sasaran memberi sebahagian besar kesan itu tanpa rantai.
3. **Spin lawan Word2Vec: seri.** Spin menang MTurk, kalah SimVerb. Fidelity Word2Vec lebih tinggi. Jangan tulis "spin mengalahkan Word2Vec".
4. **D 144: seri.** Kos 1.5×, jadi kekal D 96.

## Saringan (seed 0, DEV; SE satu skor 5–6 mata)
| Spin, asas lr .8 = 54.3 | DEV | K = 0, asas lr 1.6 = 43.3 | DEV | Word2Vec, asas lr .2 = 52.6 | DEV |
|---|---|---|---|---|---|
| lr .2 / .4 / 1.6 | 53.4 / 54.1 / 54.7 | lr .4 / 3.2 / 6.4 | 42.7 / 39.9 / 30.6 | lr .05 / .4 / .8 | 50.2 / 52.7 / meletup |
| b 1 / 3 | 52.4 / 53.1 | b 1 / 3 | 34.0 / 47.7 | b 1 / 3 | 52.1 / 47.8 |
| s 1.2 | 53.9 | s 1.2 | 44.0 | s 1.2 | 52.6 |
| tau 1 / 4 | 54.3 / 54.5 | tau 1 / 4 | 33.0 / 39.3 | tau 1 / 4 | 53.0 / 53.3 |
| separuh .3 / .7 | 54.8 / 54.4 | separuh .3 / .7 | 44.7 / 37.7 | separuh .3 / .7 | 54.6 / 51.7 |
| K 1.0 / 1.5 | 54.0 / 54.2 | siling .35 / .5 | 46.6 / 49.2 | offset 0 / −3 | 48.4 / 52.3 |
| separuh .3 dengan s 1.2 / 1.8 / 2.5 | 55.2 / 52.1 / 50.5 | siling .5, separuh .3, s 1.2 / 1.8 / 2.5 / 3.5 | 50.7 / 53.4 / 52.8 / 50.5 | separuh .3 dengan b 1.5 / s 1.2 / s 1.8 | 54.8 / 54.6 / 54.6 |

Spin rata di sekitar lalai. Surrogate calon (LSB 2^−17, seed 1): 54.3, fidelity .441; exact seed sama 55.4, .472.

## Cadangan (satu)
**D 96, K 1.25, lr .4 (integer: LSB 2^−18), b 2, s .7, tau 2, separuh .5.** Dalam run akhir, **tambah lengan K = 0 ditala: lr 1.6, b 2, s 1.8, tau 2, separuh .3, sasaran .5 × p**. Tanpa lengan itu, gate G1 hanya mengalahkan kawalan yang lemah.

## Risiko
- **Syarat berhenti PLAN seksyen 6 (K 1.25 − K 0 < 3 mata DEV):** jika hanya lr K = 0 ditala, lulus (kira-kira +11). Jika sasaran K = 0 juga ditala, **gagal (+1.9)**. Perlu keputusan perancang sebelum bayar.
- Calon menaikkan fidelity (.387 → .471) tetapi DEV seri (+.2 [−1.7, +2.0]) dan MTurk turun 3.0 [.1, 6.1]. Jika fidelity dijadikan kriteria utama, ia pilihan kedua.
- Resipi dipilih pada DEV yang sama dengan bootstrap; hanya seed yang baharu. CI tidak mengambil kira pemilihan tetapan atau perkataan yang dikongsi antara pasangan, jadi CI sebenar lebih lebar.
- Hanya V = 5,000 dan 4.67M pasangan. lr optimum boleh berubah pada V = 30,000. K = 0 ditala belum diuji dengan sampel THRML.
- Kod: `.tmp/tracks5/D/drec.py`, `ana.py`; semua run: `res.jsonl`.
