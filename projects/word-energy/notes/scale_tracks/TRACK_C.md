# Track C: topologi

26 Disember 2026. Skrip dan log: `.tmp/tracks/C/`. DEV v1 lama sahaja. Semua "gain" = AUC − .5, 600k positif.

**Verdict: berjaya untuk gradient tepat, belum diuji dengan sampel THRML.** Rantai wheel sudah cukup; ia cuma perlu K lebih kuat (K = 1, bukan .5). Dengan K = 1, purata ralat oleh host boleh dibuang, dan coupling antara wheel jelas penting. Harganya: fasa bebas perlu lebih banyak sweep.

Istilah: *host sharing* = CPU mempurata semua hub dan memberi satu ralat kepada semua wheel. *Ralat sendiri* = setiap wheel hanya memakai P(y_b=+1) − label miliknya; ini gradient tepat bagi loss −log P(semua y_b = label). *tau* = bilangan sweep bagi satu sampel hub yang setara bebas. L = bilangan edge antara dua hub (L = 2 ialah satu relay).

## 1. Pembelajaran tepat [exact, seed 0/1/2]

D = 32, c = 4 dimensi setiap wheel, lr .28 (Word2Vec lr .2):

| Graf | Host sharing | Gain seed 0/1/2 | Purata | / Word2Vec |
|---|---|---|---|---|
| Word2Vec | – | .0656 .0637 .0645 | .0646 | 1 |
| K = 0 | tidak | .0559 .0532 .0531 | .0541 | .84 |
| rantai K = .5 | tidak | .0601 .0579 .0573 | .0584 | .90 |
| ladder K = .5 | tidak | .0611 .0593 .0589 | .0598 | .93 |
| **rantai K = 1** | **tidak** | .0633 .0624 .0622 | **.0626** | **.97** |
| K = 0 | ya | .0623 .0619 .0614 | .0619 | .96 |
| rantai K = .5 (sekarang) | ya | .0647 .0653 .0632 | .0644 | 1.00 |
| ladder K = .5 | ya | .0658 .0653 .0639 | .0650 | 1.01 |

- Tanpa host sharing, K = 1 menambah **+.0085** (16%) atas K = 0, positif pada setiap seed. Dengan host sharing, K = .5 hanya menambah +.0025.
- Rantai K = 1 tanpa host sharing (.0626) hampir seri dengan K = 0 + host sharing (.0619). Jadi coupling boleh menggantikan kerja host; ia tidak jelas mengatasinya.
- Skor daripada **satu hub** sahaja pada K = 1: .0642/.0626/.0623, sama baik dengan purata hub. Pada K = 0 + host sharing, satu hub hanya .0283–.0395.

D = 24, c = 3 (wheel W3, graf yang disyorkan), lr .28 sahaja untuk wheel:

| Graf, ralat sendiri | Gain seed 0/1/2 | Purata |
|---|---|---|
| K = 0 | .0487 .0466 .0483 | .0479 |
| K = .75 | .0570 .0577 .0574 | .0574 |
| **K = 1** | .0592 .0599 .0595 | **.0595** |
| Word2Vec (lr .14, terbaik daripada .14/.2/.28) | .0646 .0651 .0636 | .0644 |

K = 1 lawan K = 0: **+.0117** (24%). Nisbah kepada Word2Vec .92; lr wheel c = 3 belum ditala.

Seed 0 sahaja, ralat sendiri, D = 32, lr .28/.4 kecuali dinyatakan:

| Graf | Gain terbaik |
|---|---|
| ladder K = .75 / 1 | .0632 / .0651 |
| tiub lebar 4, K = .5 | .0656 |
| lapisan bipartite 2-2, K = .5 | .0614 |
| jiran jarak 1 dan 3, K = .3 / .5 | .0603 / .0639 |
| rantai K = 1.5 (lr .2) | .0635 |
| wheel bertindih (setiap dimensi pada dua hub), K = 0, lr .4 | .0547 (K = 0 biasa .0561) |
| wheel bertindih, K = .5, lr .4 | .0615 (rantai K = .5 biasa .0606) |
| loss satu hub dikunci (`marg`), K = .5 / 1 | .0633 / .0573 |

Wheel bertindih tidak membantu dengan jelas, dan ia menggandakan gadget.

## 2. Tau hub, graf penuh dengan gadget dan relay

[Sampler Gibbs dua warna sendiri, BUKAN THRML; embedding terlatih seed 0; 64 pasangan, kecuali † 96; satu run setiap baris]

| Graf | L | tau hub | tau P̄ |
|---|---|---|---|
| D = 32, K = 0 | – | 6 | 7 |
| D = 32, rantai K = .5 | 3 / 2 | 25 / 16 | 43 / 27 |
| D = 32, rantai K = 1 | 3† / 2 / 1 | 137 / 71 / 41 | 225 / 116 / 67 |
| D = 32, ladder K = .5 | 3 / 2 | 54 / 33 | 105 / 64 |
| D = 32, ladder K = .75 | 2 | 213 | 309 |
| D = 32, tiub 4, K = .5 | 2 | 79 | 136 |
| **D = 24, c = 3, rantai K = 1** | 2 | **58** | 96 |
| D = 24, c = 3, rantai K = .75 | 2 | 26 | 46 |

Skala dengan D (c = 4, L = 2, ralat sendiri, seed 0):

| D | 16 | 32 | 64 | 128 |
|---|---|---|---|---|
| rantai K = 1, tau hub | 54 | 71 | 90 | 98 |
| gain | .0603 | .0633 | .0640 | .0667 |
| ladder K = .5, tau hub | 21 | 33 | 41 | 46 |
| gain | .0599 | .0611 | .0626 | .0652 |

- Pertumbuhan tau mengecil: rantai 64 → 128 hanya +8%. Nisbah 128/16 ialah 1.8 (ladder 2.2). Ini konsisten dengan tau terhad, bukan bukti.
- tau P̄ masih naik (rantai 75 → 116 → 158 → 186), jadi purata hub bercampur lebih perlahan daripada satu hub.
- Relay mahal: L = 3 → 2 mengurangkan tau kira-kira separuh pada K = 1.
- Dalam semua graf, coupling lebih kuat bermakna gain lebih tinggi dan tau lebih besar. Ladder dan tiub tidak menunjukkan kelebihan yang jelas atas rantai dengan K lebih besar.

## 3. Noise fasa bebas [surrogate: n cabutan bebas semua hub; momen tepat], D = 32, lr .28

| Graf | n = 1, seed 0 | n = 4, seed 0/1/2 | n = 4 / tepat |
|---|---|---|---|
| rantai K = 1, ralat sendiri | .0517 | .0607 .0589 .0593 | .95 |
| K = 0, ralat sendiri | .0488 | – .0511 .0532 | .98 (2 seed) |
| rantai K = .5, host sharing | .0593 | – .0622 .0634 | .98 (2 seed) |

K = 1 tanpa host memerlukan kira-kira 4 sampel bebas. Pada n = 4 ia .92 daripada Word2Vec, **sebelum** noise momen dimasukkan. Margin untuk G7 nipis.

## 4. Degree, dua warna dan susunan Z1 ideal

- **c = 3, L = 2:** v = (6, 2), `periodic_c3_L2.json`. `periodic.verify` dijalankan semula: D = 24 (135 spin, 206 edge), 66 (373/570), 258 (1,461/2,234). Degree maksimum 8, dua warna. K tidak mengubah susunan.
- c = 4, L = 3 (graf sekarang) juga tersusun, tetapi tau 137 pada K = 1.
- c = 4, L = 2 tidak dijumpai dalam 288 s (carian terdahulu, `runs/per_4_2.txt`).
- Grid 2D / ladder c = 4, L = 2 dan 3: tidak dijumpai dalam 110 s setiap satu dan setiap percubaan (37 pasangan shift dicuba setiap carian). Pencari baharu itu juga gagal pada kes mudah c = 1, dan belum disahkan pada kes yang diketahui boleh. Jadi kegagalan ini **bukan** bukti ladder mustahil.

## 5. Resipi untuk diuji

Rantai terbuka W3: c = 3, L = 2, K = 1, J = 1, α = 1.2, f daripada `rw.field_f(M, 1.)`, **ralat sendiri** (`rw.own_grad`), lr .28 (cuba .2 dan .4), D = 24. Coupling setiap edge relay = atanh(√tanh 1) ≈ 1.34.
- Fasa bebas: warm-up 192, 384 sampel (kira-kira 4 × tau P̄). Fasa terkunci: 1024/128 seperti sekarang.
- `sampled_grad` kini memakai purata hub. Ia perlu versi yang memakai kiraan setiap hub.
- Kos: sweep setiap pasangan naik dari kira-kira 1,760 ke 2,140 (jadual 1024/512/128) jika hub −1 kekal 512, iaitu kira-kira 1.2×. Fasa bebas melibatkan lebih banyak spin, jadi kos masa sebenar lebih tinggi; belum diukur.
- Ramalan [inferens]: gain ≈ .95 daripada tepat sebelum noise momen. Aku tidak meramalkan ia pasti lulus .90 terhadap Word2Vec.

Jika G7 lebih penting daripada membuang host: kekalkan host sharing dengan K = .5. Ia lebih tahan noise dan gainnya lebih tinggi, tetapi K hanya menyumbang sedikit.

## 6. Risiko dan had

- Tiada run THRML dalam track ini. Bias warm-up pada K = 1 belum diukur.
- Host masih mendarab ralat setiap wheel dengan beza momen, menetapkan semula field setiap pasangan dan mengemas kini jadual. Yang dibuang hanyalah purata merentas wheel.
- J = 0 tidak dijalankan semula di sini (gradient menjadi sifar mengikut formula). Konteks dikocok tidak diuji.
- D = 24, c = 3 hanya satu lr. DEV lama sudah banyak kali dilihat, dan graf dipilih padanya.
- Wheel 5–6 dimensi, rim terlatih, annealing K dan wheel of wheels tidak diuji. Tau D > 32 bagi c = 3 juga tidak diukur.

## 7. Apa yang menyangkal

1. Latihan THRML resipi di atas, D = 24, memberi < .90 daripada gradient tepat: tau K = 1 terlalu mahal.
2. K = 1 tidak mengatasi K = 0 (kedua-dua ralat sendiri) pada DEV baharu, mana-mana seed: dakwaan "satu graf" gugur.
3. tau hub c = 3 pada D = 258 melebihi 2 × D = 24: bukan graf scalable mengikut G4.
