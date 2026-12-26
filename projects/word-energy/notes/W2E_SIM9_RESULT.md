# Keputusan sembilan benchmark: 30,168 perkataan, D = 96 (27 Disember 2026)
Protokol beku `9c63fd5`, hakim dibuka sekali (`experiments/w2e/sim9_v1/result.json`). Simulator THRML, bukan chip. Exploratory: sembilan set pernah dilihat dalam projek.
> Pandangan kedua dengan resipi baharu: [W2E_SIM9_SECOND_LOOK.md](W2E_SIM9_SECOND_LOOK.md).

**Ringkas: tidak menang semua.** Model spin mengatasi Gaussian pada 9/9 dan Word2Vec 300 tempatan pada 7/9, tetapi angkanya di bawah v4 pada 6/9. Satu jadual carian di CPU menggantikan rantai dan mendapat skor lebih tinggi.

100 × Spearman, purata seed:

| Model | SimLex | WordSim | WS-S | WS-R | MEN | MC | RG | YP | Rel-122 | Purata |
|---|---|---|---|---|---|---|---|---|---|---|
| **Spin, sampel THRML** | 45.2 | 71.9 | 77.9 | 66.3 | 75.6 | 77.3 | 79.8 | 46.2 | 68.5 | **67.6** |
| Tanpa rantai ditala, THRML | 43.3 | 67.4 | 74.0 | 61.5 | 73.8 | 67.5 | 74.8 | 46.2 | 67.5 | 64.0 |
| Spin, tepat | 44.9 | 72.1 | 78.2 | 66.6 | 75.8 | 77.9 | 80.7 | 46.0 | 68.1 | 67.8 |
| Jadual carian host, tepat | 46.0 | 74.1 | 79.5 | 68.1 | 76.9 | 82.8 | 82.3 | 48.9 | 68.7 | 69.7 |
| Word2Vec, pasangan sama | 47.2 | 74.3 | 79.4 | 68.1 | 77.5 | 82.1 | 82.5 | 51.4 | 67.8 | 70.0 |
| PCA-96 guru (kuasa .5) | 45.8 | 73.7 | 79.5 | 67.0 | 80.5 | 88.1 | 87.0 | 60.2 | 65.9 | 72.0 |
| Guru | 50.3 | 74.9 | 80.7 | 67.4 | 81.6 | 85.8 | 84.6 | 63.9 | 68.1 | 73.0 |
| v4 (terbitan) | 43.2 | 72.8 | 80.0 | 66.2 | 78.0 | 78.9 | 78.4 | 55.6 | 68.8 | 69.1 |
| Google News (terbitan) | 44.1 | 69.5 | 77.6 | 62.5 | 76.3 | 78.8 | 76.0 | 57.0 | 68.9 | 67.8 |
| Word2Vec 300 tempatan | 36.3 | 69.4 | 76.0 | 62.4 | 70.9 | 78.7 | 73.5 | 46.8 | 59.6 | 63.7 |

## Syarat
| Syarat | Keputusan [95% CI pasangan] | |
|---|---|---|
| G0 semakan pepijat (MEN) | J = 0: .8; dikocok: −1.4 | lulus |
| G1a rantai lawan tanpa rantai ditala | +3.6 [1.7, 6.1]; seed terendah 67.1 > tertinggi 64.4 | lulus |
| G1b rantai lawan jadual carian | −1.9 [−3.4, −.8]; rantai lebih rendah pada 9/9 set | **gagal, arah terbalik** |
| G2 sampel / tepat | .997 [.98, 1.02] | lulus |
| L1 titik > Word2Vec tempatan dan Gaussian, 9/9 | 7/9 (MC, YP lebih rendah) dan 9/9 | **gagal** |
| L2 purata lawan v4 ditolak purata (69.8) | −2.2 [−4.6, .2] | **tidak dapat ditentukan** |
| L3 titik > v4 dan Google News (cara baca lebih kuat), 9/9 | 1/9 lawan v4 (SimLex sahaja), 4/9 lawan Google News; 3/9 lawan v4 terbitan | **gagal** |

- Beza yang jelas: menang atas Word2Vec tempatan pada SimLex dan MEN; kalah kepada v4 pada MEN (−2.5) dan YP (−9.4).
- Lawan Word2Vec pada pasangan yang sama: −2.4 [−4.1, −1.0], kalah.
- J = 0 tidak boleh belajar mengikut binaan, jadi G0 bukan bukti bahawa coupling berguna. Lengan jadual carian juga memakai coupling dalam wheel; yang boleh diganti ialah rantai antara hub.
- Jadual carian diuji dengan kiraan tepat sahaja, bukan sampel THRML.
- Tanpa pasangan Qwen dan Wiktionary: spin 66.2, v4 67.2. Tanpa v3 dalam guru (1 seed, tepat): 64.8.

## Had
Makna datang daripada guru. 171 perkataan ditambah ke vocabulary kerana ia ada dalam senarai ujian. CPU menetapkan sasaran, menjumlah hub, mengemas kini jadual dan mengira cosine. CI tidak meliputi variasi seed. Kos Modal dianggar USD 2.21 daripada had USD 5; bil belum disemak.

## Pembetulan daripada critic Opus (`scale5_tracks/CRITIC_RESULT.md`)
- G1a membandingkan dua resipi (K, lr, s, bahagian jiran dan siling berubah serentak), jadi ia tidak mengasingkan coupling. Kawalan ditala pada 5,000 perkataan sahaja. Tanpa MC bezanya +2.8.
- Kedua-dua kekalahan L1 (MC, YP) ialah seri mengikut CI.
- "28M pasangan" bermaksud 27.8M dicabut dan 25.0M dilatih. J = 0 dan guru dikocok memakai 4.67M pasangan dan mula rawak yang sama.
- Punca utama jurang dengan PCA-96: sasaran s = .7 terlalu tajam dan latihan belum cukup. D = 96 bukan had utama (guru ke PCA-96 hanya 1.1 mata). Ini diukur pada DEV, satu seed.
