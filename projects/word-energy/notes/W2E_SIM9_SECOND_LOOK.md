# Pandangan kedua pada sembilan benchmark: sasaran lebih lembut (27 Disember 2026)
**Exploratory.** Resipi ini dipilih selepas sembilan set dibuka kali pertama, jadi hasilnya lebih lemah sebagai bukti daripada [v1](W2E_SIM9_RESULT.md). Kedua-duanya diterbitkan bersebelahan. Protokol beku `960e1ea`, syarat masuk `48dd047`, hakim dibuka sekali (`experiments/w2e/sim9_v2/result.json`). Simulator THRML, bukan chip.

**Ringkas:** titik model spin kini di atas Word2Vec 300 tempatan dan Gaussian pada 9/9 set. Beza puratanya dengan v4 **tidak dapat ditentukan** (+.01 [−2.16, 2.22]). Ia belum mengatasi v4 dan Google News pada semua set, dan rantai masih boleh diganti oleh jadual carian CPU.

Perubahan daripada v1: sasaran s .7 → 1.2, LSB 2^-18 → 2^-17, seed 1, 2, 3. Graf, data dan peraturan sama.

100 × Spearman, purata 3 seed:

| Model | SimLex | WordSim | WS-S | WS-R | MEN | MC | RG | YP | Rel-122 | Purata |
|---|---|---|---|---|---|---|---|---|---|---|
| **Spin baharu, sampel THRML** | 47.3 | 74.1 | 79.4 | 68.1 | 77.3 | 80.2 | 79.5 | 51.9 | 70.1 | **69.8** |
| Spin v1, sampel THRML | 45.2 | 71.9 | 77.9 | 66.3 | 75.6 | 77.3 | 79.8 | 46.2 | 68.5 | 67.6 |
| Spin baharu, tepat | 47.8 | 74.6 | 80.1 | 68.2 | 77.8 | 81.6 | 82.5 | 52.3 | 69.7 | 70.5 |
| Jadual carian host, tepat | 48.2 | 74.9 | 80.2 | 68.7 | 78.4 | 84.4 | 84.0 | 53.2 | 69.8 | 71.3 |
| Tanpa rantai, tepat | 44.1 | 68.9 | 75.9 | 62.5 | 74.5 | 68.8 | 76.8 | 47.9 | 68.4 | 65.3 |
| Word2Vec, pasangan sama | 47.8 | 73.8 | 78.9 | 67.3 | 78.2 | 84.2 | 82.7 | 55.5 | 68.1 | 70.7 |
| PCA-96 guru (kuasa .5) | 45.8 | 73.7 | 79.5 | 67.0 | 80.5 | 88.1 | 87.0 | 60.2 | 65.9 | 72.0 |
| Guru | 50.3 | 74.9 | 80.7 | 67.4 | 81.6 | 85.8 | 84.6 | 63.9 | 68.1 | 73.0 |
| v4 (terbitan) | 43.2 | 72.8 | 80.0 | 66.2 | 78.0 | 78.9 | 78.4 | 55.6 | 68.8 | 69.1 |
| v4, ditolak purata | 44.0 | 72.9 | 79.8 | 66.7 | 78.6 | 80.4 | 80.7 | 56.1 | 68.8 | 69.8 |
| Google News (terbitan) | 44.1 | 69.5 | 77.6 | 62.5 | 76.3 | 78.8 | 76.0 | 57.0 | 68.9 | 67.8 |
| Google News, ditolak purata | 45.4 | 68.9 | 77.1 | 62.2 | 77.5 | 81.4 | 78.7 | 58.3 | 69.7 | 68.8 |
| Word2Vec 300 tempatan | 36.3 | 69.4 | 76.0 | 62.4 | 70.9 | 78.7 | 73.5 | 46.8 | 59.6 | 63.7 |
| Gaussian (paper) | 32.2 | 65.5 | 76.2 | 59.0 | 71.3 | 70.4 | 77.0 | 42.6 | 53.7 | 60.9 |

| Gate | Keputusan [95% CI pasangan] | |
|---|---|---|
| Syarat masuk: THRML / tepat pada DEV | .98 [.97, 1.00] | lulus |
| S1 baharu − v1 | +2.16 [1.11, 3.33]; seed terendah 69.2 > tertinggi 68.4 | lulus |
| S2 THRML / tepat | .989 [.97, 1.01] | lulus |
| S3 = L1 titik > Word2Vec tempatan dan Gaussian | 9/9 dan 9/9 | **lulus** |
| S4 = L2 purata lawan v4 ditolak purata | +.01 [−2.16, 2.22] | **tidak dapat ditentukan**; CI atas perkataan [−4.27, 3.73] |
| S5 = L3 titik > v4 dan Google News, cara baca lebih kuat | 4/9 dan 6/9; kedua-duanya serentak 4/9 (SimLex, WordSim, WS-R, Rel-122) | **gagal** |
| S6 rantai − jadual carian / rantai − tanpa rantai | −.78 [−1.73, .01] / +5.20 [2.66, 8.36] | **tiada dakwaan "rantai diperlukan"** |

## Had
- S3 ialah syarat **titik**. Lawan Word2Vec tempatan (cara baca terbitan), CI melepasi sifar hanya pada 4/9 set (SimLex, WordSim, MEN, Rel-122). Gaussian ialah angka paper, jadi tiada CI berpasangan.
- Pada subset 30k perkataan kerap sahaja, 8/9 lawan Word2Vec tempatan (YP lebih rendah). Tanpa pasangan Qwen dan Wiktionary, 8/9 lawan titik Gaussian, tetapi titik Gaussian itu untuk set penuh.
- Lawan v4 ditolak purata: lebih tinggi pada SimLex dan lebih rendah pada MEN mengikut CI pasangan sahaja. CI atas perkataan merangkumi 0 ([−.56, 7.57] dan [−2.80, .21]).
- Lawan Word2Vec pada pasangan yang sama: −.93 [−2.56, .63], tidak lebih baik.
- Tafsiran, bukan ukuran: kenaikan 2.2 mata mungkin datang daripada resipi, sebab lookup turut naik (69.7 → 71.3). Sasaran, saiz langkah dan seed berubah serentak.
- +5.20 atas "tanpa rantai" membandingkan dua resipi (K, s, lr, bahagian jiran, siling), bukan coupling semata-mata.
- S3 juga dilepasi oleh v4, guru, PCA-96, Word2Vec pasangan sama dan lookup. Jadi S3 lebih menguji guru daripada spin.
- **Penyelewengan:** `scale5_tracks/PLAN.md` bahagian 6 melarang run kedua pada sembilan set. Pandangan kedua melanggar pelan itu, walaupun syaratnya dibekukan sebelum skor. Ukuran yang memilih resipi (persetujuan guru) juga dipilih kerana ia berkorelasi dengan sembilan set.
- Lengan lookup dan tanpa rantai ialah versi tepat, bukan THRML.
- Guru mengandungi Google News, v3 dan v2-wide, jadi ini distillation. Guru dan PCA-96 masih lebih tinggi. CI tidak meliputi variasi seed.
- Sembilan set kini telah dibuka dua kali dalam fasa ini. Ia tidak patut dipakai lagi untuk memilih resipi.
- Kos Modal fasa dianggar USD 3.64 daripada had USD 5; bil belum disemak.

Dibetulkan selepas semakan Opus: [PLAN2.md](scale5_tracks/PLAN2.md).
