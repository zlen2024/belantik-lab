# Keputusan R: pada perkataan sebenar, ayat memilih lembah yang lebih sesuai (U .542; kebetulan .50). Host yang memilih, dan konteks sahaja tanpa perkataan jauh lebih baik (.642 jadual spin, .689 PCA)

26 Disember 2026. TEST dibuka sekali: 300 perkataan sebenar baharu, 4,800 ayat, 3 seed, tiada label manusia. Artikel skor sama seperti panel pseudo-word. Simulator THRML, bukan chip. Protokol beku `1df8569`: [PROTOCOL_R.md](../experiments/w2e/context_rows_v1/PROTOCOL_R.md).

**Ujian.** Separuh kiri ayat memilih lembah; separuh kanan ayat yang sama menilainya. U = berapa kerap lembah itu lebih sesuai dengan separuh kanan sebenar berbanding separuh kanan ayat lain bagi perkataan yang sama.

| Gate beku | TEST | |
|---|---|---|
| R1 U − .5 ≥ .03 | +.042 [.036, .048] | lulus |
| R2 lawan bahagian jauh artikel sama | +.012 [.005, .019] | lulus |
| R3 lawan kluster rawak | +.033 [.027, .040] | lulus |
| R4 landscape bertukar (≥ 50% perkataan) | 92–95% perkataan | lulus |
| R5 lawan penambahan ×4, jadual spin (berasingan) | **−.092** [−.101, −.084] | **gagal** |

| Kaedah (U − .5) | Dekat | Jauh, artikel sama |
|---|---|---|
| Konteks PCA-48 sahaja, tanpa perkataan | **.189** | .121 |
| Penambahan PCA-48 ×1 / ×4 | .136 / .180 | .089 / .119 |
| Konteks jadual spin sahaja | .142 | .098 |
| Penambahan jadual spin ×1 / ×4 | .097 / .135 | .069 / .095 |
| Dua vector PCA-48 / jadual spin | .079 / .060 | .054 / .044 |
| **Dua lembah, sampel THRML** | **.042** | .031 |
| Dua lembah, tepat | .043 | .030 |
| Baris K = 0 pada jadual K = 1.25, tepat | .034 | .024 |
| Kluster rawak, sampel | .009 | .005 |

**Bacaan**
1. Kesan pada perkataan sebenar wujud, datang daripada makna yang ditemui dan bukan sebarang dua baris, tetapi **kecil**.
2. Kira-kira .031 daripada .042 kekal dengan konteks jauh: kebanyakannya boleh diterangkan oleh topik artikel.
3. Sampel/tepat .976 (latihan sahaja). Rantai dalam latihan baris: +.009 [.007, .012].
4. Model kalah kepada semua lawan yang memakai konteks. Tafsiran: dua lembah hanya membawa satu pilihan antara dua, manakala konteks sahaja dan penambahan membawa vector penuh. Tetapi dua vector biasa, dengan had yang sama, juga lebih baik.
5. Ukuran U memihak kepada kaedah yang menyalin konteks. Ia bukan ujian makna perkataan mengikut penilaian manusia.

**Belum diuji.** Penilaian manusia; pilihan lembah oleh spin; k selain 2; chip fizikal.
**Kos.** 6 lengan Modal T4, anggaran USD 0.16; bil belum disemak.
