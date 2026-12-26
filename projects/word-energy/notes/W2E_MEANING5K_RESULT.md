# Keputusan: persamaan makna pada 5,000 perkataan

26 Disember 2026. [Protokol beku](../experiments/w2e/meaning_v2/PROTOCOL.md) (`6a1ad25`), diskor sekali. Embedding daripada [W2E_VOCAB5K_RESULT.md](W2E_VOCAB5K_RESULT.md), tiada latihan semula. Simulator, bukan chip.

**Verdict: semua syarat lulus. Embedding daripada sampel spin menyimpan persamaan penggunaan perkataan hampir setanding Word2Vec, dan rantai spin memberi sebahagian besar kelebihannya berbanding tanpa rantai. Dengan cara membaca yang adil, Word2Vec sedikit lebih baik. Kesamaan makna sebenar (SimLex) lemah bagi kedua-dua model.**

Spearman selepas kekerapan dibuang, purata 3 seed, D = 48. Cara A = tengah + konteks, purata ditolak (utama). Cara B = vektor tengah sahaja.

| Ukuran (pasangan) | Cara | Word2Vec | Tepat K = 1.25 | **Sampel K = 1.25** | Sampel K = 0 | J = 0 / dikocok |
|---|---|---|---|---|---|---|
| Usage (12.5 juta) | A | .692 | .694 | **.674** | .528 | .000 / .012 |
| Usage | B | .645 | .728 | **.681** | .559 | .000 / .013 |
| MEN, perkaitan (899) | A | .539 | .523 | **.508** | .367 | −.048 / −.010 |
| MEN | B | .504 | .501 | **.471** | .360 | −.009 / −.019 |
| WordSim (178) | A | .492 | .460 | **.405** | .299 | −.007 / −.017 |
| SimLex, kesamaan (398) | A | .182 | .171 | **.176** | .161 | .052 / .037 |

| Syarat (cara A) | Keputusan [95% CI] | Lulus |
|---|---|---|
| N1 usage > 0 dan > kawalan | .674 lawan .000 / .012 | ya |
| N2 sampel / Word2Vec ≥ .90 | .974 [.972, .976] | ya |
| N3 rantai membantu usage | +.145 [.140, .151], setiap seed > 0 | ya |
| N4 MEN > 0 | .508 | ya |

**Lawan Word2Vec** (verdict beku: "tidak konsisten atau tidak dapat dibezakan" bagi usage dan MEN):
- Usage: A −.018 [−.019, −.017] (kalah tipis); B +.036 [.033, .039] (menang). Arah bertukar mengikut cara membaca.
- MEN: A −.031 [−.059, −.005]; B −.033 [−.069, .001]. Kedua-duanya condong kepada Word2Vec.
- WordSim: A −.087 [−.162, −.016]. SimLex: −.006 [−.049, .038], tidak dapat dibezakan.
Jadi ringkasan jujur ialah "dekat, tetapi sedikit di belakang Word2Vec pada penilaian manusia".

Rantai juga membantu MEN: +.141 [.081, .212], setiap seed > 0 (tidak dapat dibuktikan pada 118 pasangan dalam meaning_v1). Pada SimLex kesannya tidak pasti.

## Had
- Cosine dikira oleh CPU, bukan spin.
- Selang meliputi perkataan, bukan seed. Kawalan 1 seed.
- SimLex rendah juga bagi rujukan kiraan (.244), jadi konteks tetingkap 5 pada corpus ini sukar membezakan kesamaan daripada perkaitan.
- lr Word2Vec dipilih untuk tugasan jiran, bukan makna.
- Jiran terdekat baik bagi `music`, `team`, `red`, tetapi lemah bagi `car`, `money`, `happy` dalam kedua-dua model.

## Pembetulan selepas kritikan bebas (26 Disember 2026)
Sumber: `notes/scale3_tracks/TRACK_F.md`. Nombor dan verdict beku tidak berubah.
- Tanpa rantai, usage sudah .528 daripada .674. Baca kesan rantai sebagai **tambahan .145 berbanding K = 0**, bukan sebagai sumber sebahagian besar makna.
