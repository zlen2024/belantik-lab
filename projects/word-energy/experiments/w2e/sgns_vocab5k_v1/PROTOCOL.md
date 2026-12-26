# Protokol: 5,000 perkataan, latihan daripada sampel THRML dengan kiraan integer sahaja

26 Disember 2026. Dibekukan dengan commit yang mula-mula mengandungi fail ini, sebelum mana-mana lengan sampel dilatih dan sebelum TEST di-tokenise.

**Soalan:** adakah rantai wheel masih belajar daripada sampel spin apabila vocabulary 5× lebih besar, data 8× lebih banyak, dan host tidak lagi mendarab ralat atau learning rate?

**Model:** D = 48, 16 wheel (c = 3), satu relay setiap pautan, J = 1, K = 1.25. 271 spin, 414 edge, degree maksimum 8, dua warna. Coupling tetap; hanya field dilatih: 2 × 5,000 × 48 = 480,000 parameter (int32, 1.92 MB).

**Peraturan ("reads"):** fasa bebas dengan warm-up 512; host membaca setiap hub 8 kali, 128 sweep sekali. Bagi setiap bacaan yang tidak sama dengan label, host menambah atau menolak beza kiraan spin (hub dikunci +1 tolak −1) pada jadual. LSB 2^-14; sampel dikunci 512 menurun ke 32 dengan separuhan, menggantikan lr. K = 0: warm-up 8, bacaan setiap 8 sweep. Host masih memilih pasangan, menulis field, menukar program fasa, menambah integer, dan mengira P(y) tepat semasa menilai.

**Data:** 12,000 artikel WikiText-103 (manifest_split.json, manifest_tokens.json), V = 5,000, 4,792,320 positif, 5 negatif, batch 1024. Semua lengan menerima pasangan dan permulaan rawak yang sama bagi seed yang sama. DEV: 100 artikel. TEST: 300 artikel simpanan, belum di-tokenise.

**Lengan (seed 0–2):** Word2Vec lr {.07, .1, .14}; tepat K = 1.25 dan K = 0, lr {.2, .28, .4}; sampel K = 1.25 dan K = 0 dengan satu tetapan di atas. lr dipilih pada DEV (purata 3 seed). Kawalan sampel K = 1.25, seed 0, tetapan sama: J = 0 dan konteks dikocok.

**Syarat (gain = AUC − .5; bootstrap artikel; penyebut ≥ .03):**
- V1: sampel / tepat ≥ .90, had bawah ≥ .85, setiap seed ≥ .80.
- V2: sampel K = 1.25 tolak sampel K = 0: had bawah > 0 dan setiap seed > 0.
- V3: tepat / Word2Vec ≥ .90, had bawah ≥ .85, setiap seed ≥ .80.
- Kawalan: |gain| ≤ .01.
Sampel / Word2Vec dilaporkan, bukan syarat. TEST diskor sekali; semua keputusan dilaporkan.

**Sudah dilihat pada DEV, seed 0:** Word2Vec .1024; tepat K = 1.25 .0950; model noise (bukan THRML) .090 bagi K = 1.25 dan .059 bagi K = 0. Track C: tepat / Word2Vec .922. Jangkaan sampel / Word2Vec ≈ .87.
**Semakan sampler (THRML, D = 48, 10 ulangan):** slope gradient 1.004 ± .001; slope P(y) .948 ± .010, jadi hub sedikit kurang panas; bias P(y) −.003.

**Had:** simulator, bukan chip. Enjin THRML dengan conditional sampler dan RNG sendiri. Tetapan dipilih pada DEV yang sama. Kawalan satu seed.
