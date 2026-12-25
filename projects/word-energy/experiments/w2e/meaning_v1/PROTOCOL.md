# Protokol: adakah embedding daripada sampel spin menyimpan persamaan makna?

26 Disember 2026. Dibekukan dengan commit yang mula-mula mengandungi fail ini, sebelum mana-mana embedding terlatih diskor dengan ukuran ini. Tiada latihan baharu; tiada Modal.

**Embedding:** fail sedia ada dalam sgns_chain_v1/runs/many, 3 seed, lr sama seperti test_final.py di sana (dipilih pada DEV lama untuk tugasan jiran, bukan untuk makna). Persamaan = cosine vektor perkataan tengah `emb[0]`. Cara yang sama bagi semua lengan. Cosine ini dikira oleh CPU, bukan oleh spin.

**Ukuran:** Spearman selepas kesan kekerapan perkataan dibuang (log f_a + log f_b dan |log f_a − log f_b|, dalam rank).
- **Usage (utama):** 499,500 pasangan, lawan cosine PPMI daripada 1,550 artikel WikiText-103 yang tidak pernah dipakai dalam kajian SGNS ini. Ini persamaan *penggunaan*, bukan penilaian manusia. Ia berkorelasi .65 (.45–.80) dengan MEN.
- **MEN (sokongan):** penilaian manusia, hanya 118 pasangan yang dilindungi vocabulary. Kuasanya rendah.
Selang 95%: bootstrap atas **perkataan**, 2,000 ulangan, berpasangan antara lengan. Nilai lengan = purata 3 seed.

**Syarat (usage, D = 48 kecuali dinyatakan):**
- M1 ada makna: sampel K = 1 mempunyai had bawah > 0; dan pada D = 24, sampel K = 1 tolak setiap kawalan (konteks dikocok, J = 0) had bawah > 0.
- M2 setara Word2Vec: sampel K = 1 / Word2Vec ≥ .90 dengan had bawah ≥ .80. Tanpa mengira lulus atau gagal: jika CI beza (sampel − Word2Vec) seluruhnya < 0, tulis "kalah"; seluruhnya > 0, tulis "menang"; jika tidak, "tidak dapat dibezakan".
- M3 rantai membantu makna: sampel K = 1 − sampel K = 0 had bawah > 0 dan setiap seed > 0.
- M4 manusia: MEN bagi sampel K = 1 had bawah > 0.
D = 24, nilai mentah tanpa pembuangan kekerapan, dan lengan gradient tepat dilaporkan sebagai sokongan. Diskor sekali.

**Contoh jiran (bukan bukti):** music, war, river, team, king, church, north, film; 5 jiran terdekat, seed 0, D = 48. Senarai ini ditetapkan sekarang; perkataan di luar vocabulary dilangkau.

**Sudah dilihat:** korelasi rujukan PPMI dengan MEN sahaja. Set SimLex (44 pasangan) dan WordSim (37) tidak digunakan kerana terlalu kecil.
