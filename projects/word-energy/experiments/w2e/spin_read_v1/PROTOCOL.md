# Protokol: spin memberi skor, persamaan dan jiran terdekat; host hanya membilang

26 Disember 2026. Dibekukan dengan commit yang mula-mula mengandungi fail ini, sebelum TEST-3 dibina dan sebelum seed 1 dan 2 dibaca dengan cara ini. Tiada latihan baharu, tiada Modal.

**Soalan:** bolehkah formula P(y) dan cosine yang masih dikira oleh host digantikan dengan kiraan spin THRML, pada model 5,000 perkataan yang sudah dilatih daripada sampel (`sgns_vocab5k_v1`, K = 1.25, seed 0–2)?

**Program baca:** tapak Z1 ideal yang sama (D = 48). Hub dan relay dimatikan; 240 spin, 288 edge aktif (48 kumpulan bebas). a = +.9, b = −.9; s-a, t-a, s-b, t-b = .9; s-c = +1.171, t-c = −1.171. Skor = kiraan b − kiraan a. Warm-up 16. Rantai **tidak** digunakan semasa membaca; manfaatnya datang daripada latihan.

**Persamaan:** vektor = tengah + konteks, purata ditolak, panjang disamakan (.8√48), dikira sekali bagi setiap perkataan oleh host. Persamaan dua perkataan = skor di atas dengan satu perkataan pada s dan satu pada t.

**Jiran terdekat:** 256 sweep bagi semua 5,000 calon; 100 terbaik dibaca semula 8,192 sweep pada skala .5; host menyusun kiraan.

**Ujian dan syarat:**
- R1 skor: TEST-3 = 300 artikel terakhir dalam susunan hash TRAIN, tidak pernah dilatih atau dijadikan DEV/TEST (ia hanya menyumbang kepada kiraan rujukan usage meaning_v2). 40,000 pasangan sebenar, 4 negatif, 1,024 sweep. Gain bacaan spin / gain formula host ≥ .95, had bawah ≥ .90, setiap seed ≥ .90 (bootstrap artikel).
- R2 persamaan: 100,000 pasangan perkataan rawak, 1,024 sweep. Spearman usage (kekerapan dibuang) bacaan spin / cosine ≥ .95 dengan had bawah ≥ .90 (bootstrap perkataan); dan MEN bacaan spin had bawah > 0. Rujukan ini sudah digunakan dalam meaning_v2, jadi R2 menguji kesetiaan bacaan, bukan makna baharu.
- R3 jiran: 50 perkataan carian baharu, recall@10 lawan cosine, purata 3 seed ≥ .60, had bawah ≥ .50 (bootstrap perkataan carian).
- Kawalan: semua coupling 0, seed 0, 256 sweep: |gain| ≤ .01.
Word2Vec pada pasangan TEST-3 yang sama dilaporkan. Diskor sekali.

**Sudah dilihat (DEV, seed 0):** nisbah skor .90 (256 sweep) dan 1.00 (1,024); Spearman dengan cosine .982; recall@10 .735 pada 26 perkataan; kawalan .001.

**Had yang diketahui:** jika host sendiri membilang bit, ia membaca 96 spin setiap sweep, jauh lebih banyak kerja daripada 48 pendaraban. Jimat hanya jika cip mempunyai pembilang; tidak diketahui bagi Z1. Spin **tanpa** coupling yang dibandingkan s lawan t oleh host memerlukan lebih sedikit sampel (Track B).
