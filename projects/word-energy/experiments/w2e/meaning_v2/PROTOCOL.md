# Protokol: persamaan makna pada 5,000 perkataan

26 Disember 2026. Dibekukan dengan commit yang mula-mula mengandungi fail ini, sebelum mana-mana embedding V = 5,000 diskor dengan ukuran ini. Tiada latihan baharu, tiada Modal.

**Embedding:** fail yang sama seperti `sgns_vocab5k_v1/test_result.json` (D = 48, 3 seed; kawalan 1 seed). lr dipilih untuk tugasan jiran, bukan makna. Cosine dikira oleh CPU, bukan spin.

**Dua cara membaca, kedua-duanya dibekukan:**
- **A (adil, utama):** vektor tengah + konteks, purata semua perkataan ditolak. Dalam meaning_v1, kelebihan model spin hilang dengan cara ini.
- **B:** vektor tengah sahaja (cara beku meaning_v1).

**Ukuran:** Spearman selepas kesan kekerapan dibuang.
- **Usage:** 12,497,500 pasangan lawan cosine PPMI daripada 13,051 artikel yang tidak pernah dilatih atau diuji.
- **MEN:** 899 pasangan, perkaitan mengikut manusia. **WordSim:** 178. **SimLex-999:** 398 pasangan, kesamaan makna sebenar (paling dekat dengan sinonim).
Bootstrap atas perkataan (1,000 bagi usage, 4,000 bagi set manusia), berpasangan. Nilai lengan = purata 3 seed.

**Syarat (cara A):**
- N1 ada makna: usage sampel K = 1.25 had bawah > 0, dan bezanya daripada setiap kawalan had bawah > 0.
- N2 setara: sampel / Word2Vec bagi usage ≥ .90, had bawah ≥ .85.
- N3 rantai membantu: usage sampel K = 1.25 − K = 0 had bawah > 0 dan setiap seed > 0.
- N4 manusia: MEN sampel K = 1.25 had bawah > 0.
**Verdict lawan Word2Vec**, bagi usage dan MEN: "menang" hanya jika CI beza > 0 dengan **kedua-dua** cara A dan B; "kalah" jika CI beza < 0 dengan kedua-duanya; jika tidak, "tidak konsisten atau tidak dapat dibezakan". SimLex dan WordSim dilaporkan tanpa syarat. Diskor sekali.

**Contoh jiran (bukan bukti), seed 0, cara A:** music, war, river, team, king, church, film, doctor, money, red, car, happy.

**Sudah dilihat:** hanya rujukan lawan manusia: MEN .699, WordSim .702, SimLex .244.
