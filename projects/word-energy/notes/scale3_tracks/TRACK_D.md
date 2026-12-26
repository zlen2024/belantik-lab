# Track D: skala vocabulary dengan pasangan daripada guru

26 Disember 2026. Garis DISTILL. Kod dan log: `.tmp/tracks3/D/` (`lib.py`, `run.py`, `staged.py`, `staged2.py`, `ref.py`, `log.jsonl`). Tiada Modal, TEST atau benchmark manusia dibuka. **Tiada latihan sampel THRML di sini.** Simulator, bukan chip.

**Verdict: 240–480 positif setiap perkataan sudah mencukupi, dan angka itu tidak membesar antara V = 2,000 dan 20,000. Pilih perkataan tengah secara seragam dan latih semua serentak. Teras beku lebih teruk pada jiran terdekat dan tidak lebih murah. Kos bukan halangan; mutu ialah halangan: jurang spin dengan Word2Vec melebar apabila V naik.**

## Kaedah dan istilah
- Guru: Google News 300D, ditolak purata dan dinormalkan. Perkataan V pertama; 4,997 daripada 5,000 dan 19,810 daripada 20,000 ada dalam guru.
- Positif: perkataan tengah w, kemudian v daripada softmax(cos/τ), τ = .1, atas 50 jiran terdekat (~23 jiran berkesan pada V = 2,000). 5 negatif daripada (taburan konteks)^.75. Blok 500 baris untuk mengira jiran.
- D = 48, K = 1.25, batch 1024, D/c = 16 wheel. *n* = positif setiap perkataan tengah. "Tepat" = gradient tepat; "surrogate" = momen tepat + noise kiraan 8 bacaan.
- **r10**: pertindihan 10 jiran terdekat pelajar dengan 10 jiran guru (1,500 perkataan; cosine atas h dan g bercantum, dikira host). **hold**: AUC − .5 bagi 10% pasangan guru yang tidak pernah dilatih, lawan perkataan rawak, skor P(y). **DEV**: gain corpus.
- Seed 0 kecuali dinyatakan. Tiga seed (V = 5,000, n = 240): r10 .5086 / .5119 / .5075, hold .4656 / .4652 / .4661, DEV .0413 / .0403 / .0424. Beza r10 di bawah ~.005 atau DEV di bawah ~.002 tidak bermakna.

## 1. Berapa positif setiap perkataan? [tepat, lr .8]
| V | n | Positif | r10 | hold | DEV | Word2Vec, n sama, lr .2: r10 / hold / DEV |
|---|---|---|---|---|---|---|
| 2,000 | 60 | .12M | .458 | .394 | .023 | tiada (lr .8 dan 1.6 mencapah) |
| 2,000 | 120 | .25M | .513 | .431 | .028 | tiada (mencapah) |
| 2,000 | 240 | .49M | .553 | .450 | .032 | tiada (mencapah) |
| 2,000 | 480 | .94M | .571 | .458 | .036 | .624 / .460 / .039 |
| 2,000 | 960 | 1.9M | .580 | .463 | .037 | .637 / .463 / .041 |
| 2,000 | 1,920 | 3.9M | .571 | .465 | .038 | .634 / .464 / .041 |
| 5,000 | 120 | .6M | .479 | .451 | .037 | .476 / .427 / .033 |
| 5,000 | 240 | 1.2M | .509 | .466 | .041 | .547 / .467 / .042 |
| 5,000 | 480 | 2.4M | .523 | .473 | .044 | .582 / .477 / .046 |
| 5,000 | 960 | 4.8M | .511 | .476 | .045 | .604 / .480 / .049 |
| 20,000 | 240 | 4.8M | .435 | .481 | .040 | .490 / .485 / .038 |
| 20,000 | 480 | 9.6M | .441 | .486 | .043 | .520 / .490 / .044 |

- r10 pada n = 240 ialah 97%, 97% dan 99% daripada n = 480 bagi V = 2,000, 5,000, 20,000. Selepas 480, r10 spin mendatar; Word2Vec masih naik pada V = 5,000.
- **Nisbah r10 spin / Word2Vec pada n = 480: .92, .90, .85.** Data tambahan tidak menutupnya. Sebabnya tidak diuji; D atau bentuk skor ialah calon.
- V = 50,000 [ekstrapolasi, dua titik, satu seed]: n ≈ 240–480 (mungkin sehingga 960), r10 ≈ .39 ± .04.

## 2. Rujukan
| Model | V | r10 | hold | Spearman dengan guru | DEV |
|---|---|---|---|---|---|
| PCA 48D guru | 5,000 / 20,000 | .548 / .482 | .492 / .496 | .936 / .941 | .069 / .077 |
| Spin tepat, n = 480 | 5,000 / 20,000 | .523 / .441 | .473 / .486 | .860 / .870 | .044 / .043 |
| Spin dari corpus, 4.8M [tepat] | 5,000 | .094 | .289 | .542 | **.096** |

- **PCA mengalahkan pelajar spin pada semua ukuran.** Word2Vec pelajar melebihi PCA pada r10 sahaja, tetapi r10 pelajar memakai dua jadual (96 nombor) lawan 48 bagi PCA; PCA 96D tidak diuji.
- **Pasangan guru sahaja memberi separuh gain corpus DEV** berbanding latihan corpus. Untuk mengekalkan DEV, campurkan pasangan corpus (Track lain).
- J = 0: gradient tepat ialah sifar mengikut formula (log R = 0); tidak dijalankan. Guru sendiri: r10 = 1 mengikut takrif.

## 3. Pensampelan perkataan tengah [tepat, V = 5,000, n = 240]
| Pusat ∝ kiraan^α | lr | r10 semua | r10 rank 0–999 | r10 rank ≥ 2,000 | DEV |
|---|---|---|---|---|---|
| **α = 0, seragam** | .8 | **.509** | .538 | **.490** | **.041** |
| α = .5 | .8 | .493 | **.561** | .460 | .038 |
| α = 1, corpus | .8 | .386 | .473 | .347 | .029 |
| α = 1, corpus | .3 | .339 | .435 | .295 | .028 |

Seragam menang; kekerapan corpus lebih teruk walaupun bagi perkataan kerap. Punca yang mungkin [inferens]: perlanggaran (di bawah). α juga menukar taburan negatif, dan subsampling corpus tidak diuji.

## 4. Latihan berperingkat: teras beku, kemudian perkataan baharu [tepat]
"Teras sahaja": perkataan baharu belajar daripada pasangan dengan teras sahaja. "Campur": jiran boleh juga perkataan baharu lain. Separuh positif melatih h, separuh g. n teras = 480.

| Cara | V (teras) | Jumlah positif | r10 semua | r10 perkataan baharu | hold | DEV |
|---|---|---|---|---|---|---|
| Serentak, n = 240 | 5,000 | 1.2M | **.509** | **.490** | .466 | .041 |
| Serentak, n = 480 | 5,000 | 2.4M | **.523** | **.504** | .473 | .044 |
| Teras sahaja, n = 240 | 5,000 (2,000) | 1.7M | .414 | .358 | .465 | .044 |
| Teras sahaja, n = 480 | 5,000 (2,000) | 2.4M | .422 | .371 | .467 | .044 |
| Teras sahaja n = 480, kemudian serentak 60 positif setiap perkataan, lr .3 | 5,000 (2,000) | 2.7M | .456 | .416 | .472 | .045 |
| Campur, n = 240 | 5,000 (2,000) | 1.7M | .469 | .453 | .470 | .045 |
| Campur, n = 480 | 5,000 (2,000) | 2.4M | .477 | .465 | .471 | .045 |
| Serentak, n = 240 | 20,000 | 4.8M | **.435** | **.420** | .481 | .040 |
| Teras sahaja, n = 240 | 20,000 (5,000) | 6.0M | .325 | .284 | .477 | .047 |
| Campur, n = 240 | 20,000 (5,000) | 6.0M | .398 | .388 | .485 | **.047** |

- **Tidak setara pada r10.** Pada bajet sama (2.4M), teras sahaja kehilangan 19% dan campur 9%. lr .4 dan 1.6 tidak menolong teras sahaja (.412, .409).
- **Setara atau lebih baik pada hold dan DEV**: campur V = 20,000 memberi DEV .047 lawan .043 bagi serentak n = 480. Jadi kesimpulan bergantung pada ukuran.
- **Tiada penjimatan jika teras perlu dilatih juga.** Kos setiap positif sama, dan satu pasangan hanya mengemas kini satu baris positif, bukan dua. Jika teras 5,000 sudah ada, tambahan 15,000 perkataan ialah 3.6M lawan 4.8M: 25% lebih murah.
- Kegunaan sebenar: menambah perkataan kemudian tanpa mengubah yang lama, atau membahagi "teras sahaja" kepada banyak container (perkataan baharu bebas antara satu sama lain).

## 5. Batch, perlanggaran dan LSB
| Batch (V = 5,000, n = 240, tepat, lr .8) | 256 | 1,024 | 4,096 | 16,384 |
|---|---|---|---|---|
| r10 / DEV | .494 / .037 | .509 / .041 | .507 / .038 | .497 / .037 |

| Kemunculan maksimum satu baris dalam satu batch (tengah / konteks) | 1,024 | 4,096 | 16,384 |
|---|---|---|---|
| V = 5,000 seragam | 3 / 10 | 6 / 24 | 11 / 86 |
| V = 20,000 seragam | 2 / 5 | 4 / 14 | 6 / 38 |
| V = 20,000 ikut corpus | 82 / 35 | 343 / 118 | 1,347 / 487 |

- Dengan pusat seragam, batch 1,024–4,096 selamat. Batch besar tidak mempercepat sampler (Track E lama: T4 sudah tepu), jadi kekalkan 1,024.
- lr tepat .8 lebih baik daripada .3 dan 1.6 pada n = 240. lr corpus lama ialah .2–.4.

| Peraturan integer [surrogate, V = 2,000, 8 bacaan, S 512 → 32] | r10 | hold | DEV |
|---|---|---|---|
| Tepat, n = 240 | .553 | .450 | .032 |
| LSB 2^-14, n = 240 | .529 | .434 | .029 |
| **LSB 2^-13, n = 240** | **.538** | **.443** | **.032** |
| LSB 2^-12, n = 240 | .523 | .440 | .033 |
| LSB 2^-14, n = 960 (tepat .580) | .570 | .459 | .036 |

LSB 2^-13 pada n ≈ 240; 2^-14 cukup pada n ≈ 960. Pada n = 480, 2^-13 ialah interpolasi. Surrogate pada V = 5,000 dan 20,000 tidak diuji.

## 6. Kos Modal (USD setiap run berantai K = 1.25, satu seed)
Asas terukur: D = 48, 4.79M positif = 1,264–1,287 s pada T4; ~USD .27 termasuk permulaan, iaitu **.056 setiap 1M positif**. V tidak menukar kos setiap positif. Hanya n = 960 pada V = 5,000 (4.8M) ialah titik yang diukur; **semua sel lain ekstrapolasi linear**. D = 96 dianggap 2× (dua kali spin, warm-up sama), belum diukur; jika sweep perlu digandakan, 4×.

| V | n | Positif | D = 48 | Jam T4 | D = 96 | Jam T4 |
|---|---|---|---|---|---|---|
| 5,000 | 240 / 480 | 1.2M / 2.4M | .07 / .14 | .1 / .2 | .13 / .27 | .2 / .4 |
| 20,000 | 240 / 480 | 4.8M / 9.6M | .27 / .54 | .4 / .7 | .54 / 1.1 | .7 / 1.4 |
| 50,000 | 240 / 480 | 12M / 24M | .67 / 1.35 | .9 / 1.8 | 1.35 / 2.7 | 1.8 / 3.6 |

- Satu run K = 0 ialah ~.26× run berantai (335 lawan 1,275 s). Set 3 seed berantai + 3 seed K = 0 + J = 0 + kocok ≈ 5.7×: V = 20,000, n = 480, D = 48 ≈ **USD 3.1**; V = 50,000 ≈ USD 7.7.
- V = 50,000, n = 480, D = 96 melebihi timeout 3 jam; perlu sambung daripada fail part. Fail guru sekarang hanya 30,000 perkataan, dan uint16 mengehadkan pipeline kepada 65,534.

## Resipi disyorkan
**V = 20,000; D = 48; K = 1.25; semua perkataan serentak; pusat seragam; v daripada top-50 guru, τ = .1; 5 negatif, kuasa .75; n = 480 (9.6M positif); batch 1,024; 8 bacaan hub; S 512 → 32; LSB 2^-13.** ~USD .54 setiap run. Jalankan V = 5,000, n = 480 dahulu (~USD .14) sebagai semakan. Kawalan: Word2Vec pasangan sama (lr .1, .2), PCA 48D dan 96D, J = 0, K = 0.

**Kerja host:** mengira jiran guru sekali, melukis pasangan, menulis field, menukar fasa, membilang spin, menambah integer, dan mengira cosine/P(y) semasa menilai.

## Risiko
- Semua mutu di sini daripada gradient tepat atau surrogate. Slope P(y) hub pada field yang dilatih oleh guru (lr lebih besar, |field| maksimum 3.3) belum diukur dengan THRML.
- lr dan LSB dipilih pada ukuran yang sama dilaporkan; satu seed kecuali satu titik. Grid Word2Vec kecil, jadi ia mungkin lebih kuat lagi.
- r10 turun dengan V sebahagiannya kerana tugas lebih sukar; bandingkan nisbah, bukan nilai.
- τ dan top-50 tidak ditala. n yang diperlukan mungkin berubah dengannya.

## Apa yang akan membatalkannya
1. Pada V = 20,000, n = 960 menaikkan r10 spin > 5% berbanding n = 480.
2. Run THRML V = 5,000, n = 480 mendapat r10 atau hold < 90% daripada tepat (.523, .473).
3. Pusat corpus dengan subsampling biasa mengalahkan seragam.
4. Teras beku dengan n teras lebih besar menyamai serentak pada r10.
