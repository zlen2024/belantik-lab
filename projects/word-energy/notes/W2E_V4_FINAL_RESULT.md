# Word2Energy v4: keputusan final (23 December 2026)

**Verdict mengikut kriteria beku: PASS.** Set final dibuka sekali, selepas persetujuan pengguna. CPU klasik, closed form; bukan THRML atau cip fizikal. MLflow run `b30c6b0acedf46db8fb13f274f029cc6`; `experiments/w2e/v4_e1b/final.json`. Skrip mengesahkan skor dev semua arm sebelum membaca set final.

## Model

900 unary spin, J=0: v3 diprojek ke 450 spin + 0.5 × v2-wide diprojek ke 450 spin, setiap blok di-rotate. Tiada latihan atau teacher baharu. `experiments/w2e/v4_e1b/selected_fields.npz`.

## [Ukur] 100 × Spearman pada set final

| Arm | SimVerb-test (2079) | MTurk-771 (544) | RW (1156) | Purata | v4 − arm, purata (CI95) |
|---|---:|---:|---:|---:|---|
| **v4** | 32.20 | 61.85 | 39.82 | 44.62 | |
| v3 | 28.37 | 40.14 | 24.09 | 30.87 | +13.76 [11.17, 16.36] |
| v2-wide | 26.70 | 60.47 | 37.95 | 41.71 | +2.92 [1.02, 4.77] |
| SGNS 300D | 26.83 | 58.96 | 37.67 | 41.15 | +3.47 [1.52, 5.37] |
| random projection | 30.89 | 62.30 | 40.13 | 44.44 | +0.18 [−0.61, 0.97] |
| cosine SGNS klasik | 32.38 | 60.79 | 39.47 | 44.21 | +0.41 [0.05, 0.79] |
| sum 1800 spin | 32.33 | 61.64 | 39.53 | 44.50 | +0.12 [−0.06, 0.31] |

Kriteria: (i) v4 − v3 pada MTurk-771 = +21.71 [15.98, 27.59]; (ii) v4 ≥ v3 pada SimVerb-test dan RW; (iii) purata v4 − v2-wide CI di atas 0.

## Had tafsiran

- [Ukur] Kelebihan atas v2-wide datang terutamanya daripada SimVerb (+5.49 [3.65, 7.33]). Pada MTurk-771 (+1.38) dan RW (+1.87), CI merangkumi 0.
- [Ukur] Random projection setanding dengan SVD. Kawalan cosine klasik berbeza hanya +0.41. [Inferens] Gain datang daripada menggabungkan dua representasi; tiada bukti kelebihan khusus Ising yang bermakna.
- Bootstrap mengikut pasangan; pasangan berkongsi perkataan, jadi CI mungkin terlalu sempit.
- RW hanya 1156/1822 dalam vocab. Pretraining luaran tidak diaudit. Lesen MTurk dan RW tidak dinyatakan.
- Set final kini sudah dilihat; perubahan v4 seterusnya perlukan set baharu.

## Sembilan benchmark lama (exploratory, sudah dilihat)

| Benchmark | v4 | v3 | SGNS | Gaussian terbaik |
|---|---:|---:|---:|---:|
| SimLex | 40.83 | 38.52 | 36.28 | 32.23 |
| WordSim | 66.37 | 38.83 | 69.35 | 65.49 |
| WordSim-S | 74.75 | 52.13 | 75.97 | 76.15 |
| WordSim-R | 57.83 | 24.94 | 62.42 | 58.96 |
| MEN | 73.59 | 51.97 | 70.89 | 71.31 |
| MC | 77.91 | 67.92 | 78.65 | 70.41 |
| RG | 73.89 | 61.34 | 73.53 | 77.00 |
| YP | 54.33 | 40.69 | 46.83 | 42.55 |
| Rel-122 | 67.31 | 48.19 | 59.61 | 53.74 |

v4 naik berbanding v3 pada 9/9, melepasi Gaussian terbaik pada 6/9 dan SGNS pada 5/9. Matlamat mengatasi kesemuanya **belum dicapai**; pada keluarga WordSim, v2-wide sahaja lebih tinggi daripada v4.

## Belum dibuat

Fixture exact lawan THRML, semakan precision field, isolation dan execution Z1, pembungkusan checkpoint/model card. Tiada commit, push atau publish.
