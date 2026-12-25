# Matlamat: graf scalable untuk melatih SGNS

Dibekukan 25 Disember 2026, sebelum ujian graf. Sambungan kepada [W2E_SPIN_SGNS_RESULT.md](W2E_SPIN_SGNS_RESULT.md). Arahan pengguna: kaji, kritik (Opus 5.6), ulang sehingga matlamat tercapai.

D = dimensi embedding. "Graf" = graf spin yang disampel untuk satu pasangan perkataan.

| Syarat | Maksud | Ambang |
|---|---|---|
| G1 Degree | jiran maksimum | ≤ 16 dan tidak naik bila D naik; dua warna |
| G2 Saiz | spin dan edge | linear dalam D |
| G3 Z1 ideal | susunan disemak `certificate` (tiada edge lebih atau kurang) | D = 8, 64, 256 |
| G4 Pencampuran | integrated autocorrelation time | D = 64 ≤ 2× D = 8 |
| G5 Estimator | gradient daripada sampel THRML sahaja, lawan tepat, sampel setiap spin tetap | slope 1 ± .03 pada D = 8 dan 64 |
| G6 Belajar (tepat) | gain AUC / gain Word2Vec, TEST baharu | ≥ .90, had bawah ≥ .85 |
| G7 Belajar (sampel) | gain sampel / gain tepat | ≥ .90, had bawah ≥ .85 |
| G8 Scale | G7 diulang pada D = 32 | ≥ .90 |

Kawalan coupling dimatikan mesti |gain| ≤ .01. Setiap laporan menyatakan kerja mana dibuat oleh spin dan kerja mana oleh host CPU. Tiada dakwaan kelajuan, tenaga atau chip sebenar.
