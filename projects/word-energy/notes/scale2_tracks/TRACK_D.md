# Track D: skala dimensi D dan graf hub

26 Disember 2026. Claude Opus 5.6. FIT dan DEV lama v1 sahaja. Simulator, bukan chip. Gain = AUC − .5. "Tepat" = gradient ralat hub sendiri yang dikira tepat; "surrogate" = P(y) diganti purata n cabutan hub bebas, momen tepat. Tiada latihan THRML penuh dijalankan.

**Verdict: rantai K = 1 tepu kerana setiap hub hanya berkongsi bukti dengan kira-kira 5 wheel, walau berapa besar D. K lebih kuat membuka had itu dalam gradient tepat, tetapi hub bercampur lebih perlahan. Tiada bentuk graf yang jelas mengatasi rantai. Cadangan: kekalkan rantai L = 2; K = 1 pada bajet sekarang, K = 1.25 hanya sebagai calon jika fasa bebas digandakan. Susunan padat bersijil 14.5× lebih kecil pada D = 288.**

## 1. Adakah gain terus naik dengan D? [tepat, 600k positif, lr terbaik dalam grid]
| D | rantai K = 1 | K = 1.25 | K = 1.5 | K = 2 | hub tegar (K → ∞) | Word2Vec |
|---|---|---|---|---|---|---|
| 24 (2 seed) | .0590 | – | .0597* | .0623* | .0638 | .0634 |
| 48 (2 seed) | .0615 | – | – | – | .0662 | .0658 |
| 96 | .0640* | .0646 | .0654 | .0666 | .0668 | .0662 |
| 192 | .0647* | – | .0673* | – | .0685* | .0675* |
| 288 | .0649* | .0669* | .0677 | .0691 | .0686* | .0675* |

`*` = seed 0 sahaja; lain-lain purata seed 0 dan 1. Beza < .002 pada satu seed ialah seri. Grid lr: K = 1 {.14, .2, .28, .4}; tegar {.1, .14, .2}; Word2Vec {.07, .1, .14}; K = 1.5 dan 2 kebanyakannya .2 sahaja, jadi mungkin kurang ditala. D = 24 dan 48: lr terbaik Word2Vec (.14) dan tegar (.2) berada di hujung grid.
- "Hub tegar" = satu hub untuk semua wheel, iaitu had perkongsian penuh. Ia bukan graf yang boleh dibina (degree 6M).
- Rantai K = 1 naik .0009 sahaja dari D = 96 ke 288 dan kekal kira-kira .96 daripada Word2Vec.

**Panjang korelasi hub [tepat, transfer matrix].** ξ dalam hub; n_eff = Σ cov / var, bilangan wheel yang berkongsi bukti.

| K | ξ (dengan field f) | n_eff rantai panjang, tanpa bukti |
|---|---|---|
| .5 / .75 | 1.0 / 1.6 | 2.1 / 3.4 |
| 1 | 2.7 | 5.5 |
| 1.25 | 4.5 | 9.0 |
| 1.5 | 7.3 | 14.6 |
| 2 | 18.8 | 37.6 |

Pada embedding terlatih K = 1 (96 pasangan): n_eff = 3.8 / 5.1 / 5.4 / 5.5 bagi D = 24 / 96 / 192 / 288. Jadi ia tepu, sepadan dengan formula.

## 2. Had data atau had graf? Kedua-duanya [tepat, seed 0]
| Positif | D = 24 W2V / K = 1 | D = 96 W2V / K = 1 | D = 288 W2V / K = 1 |
|---|---|---|---|
| 600k, 10% pasangan FIT pertama | – | .0385 / .0350 | .0394 / .0346 |
| 600k | .0632 / .0588 | .0666 / .0640 | .0675 / .0649 |
| 2.4M | .0763 / .0692 | .0786 / .0732 | .0786 / .0735 |

- Word2Vec juga hampir rata selepas D = 96, pada kedua-dua bajet. 4× pasangan menaikkannya .012, jauh lebih besar daripada 3× D (.001). Siling itu ialah had data dan bajet, bukan D.
- Jurang K = 1 kepada Word2Vec **membesar** dengan data: .0026 → .0054 (D = 96). Itu had graf. Pada 2.4M, D = 96: K = 1.5 .0766, K = 2 .0772, tegar .0787.
- 2.4M memakai satu lr setiap lengan, dipilih daripada run 600k.

## 3. Bentuk graf lain, D = 96 (32 hub)
Gain tepat = seed 0, lr terbaik daripada .2 / .28. tau dan noise [THRML, seed 0, embedding lr .2 graf itu sendiri kecuali †]: tau daripada varians tetingkap 512 sweep, jadi nilai melebihi ~200 terlalu rendah. L = bilangan langkah setiap pautan (L = 2: satu relay; L = 1: terus).

| Graf | Gain tepat | tau, L = 2 | tau, L = 1 | noise P(y) 512 sweep, L = 2 / 1 | degree |
|---|---|---|---|---|---|
| rantai K = 1 † | .0640 | 79 | 37 | .142 / .099 | 8 |
| rantai K = 1.25 † | .0653 | 150 | 83 | .196 / .146 | 8 |
| rantai K = 1.5 | .0657 | 246 | 162 | .252 / .204 | 8 |
| rantai K = 2 | .0666 | > 470 | > 470 | .346 / .345 | 8 |
| pautan langkau .6, .6 | .0658 | 255 | tidak dua warna | .256 / – | 10 |
| langkau 1, .4 | .0663 | 336 | tidak dua warna | .293 / – | 10 |
| ladder .7 | .0647 | 180 | 93 | .216 / .155 | 9 |
| ladder 1 | .0663 | > 280 | > 420 | .266 / .325 | 9 |
| grid lebar 4, .5 | .0617 | 78 | 41 | .143 / .104 | 10 |
| grid lebar 4, .7 | .0658 | – | 252 | – / .255 | 10 |
| pokok cabang 3, K = 1 | .0580 | 141 | 67 | .192 / .132 | 10 |
| pokok cabang 8, K = .7 | .0520 | 77 | 22 | .139 / .074 | 15 |

(† embedding lr .28.) Pokok K lebih kuat: cabang 3, K = 1.5 .0601; cabang 8, K = 1 .0594.
- Rantai, langkau dan ladder berada pada keluk gain–tau yang hampir sama. Grid .5 dan pokok lebih teruk daripada rantai pada tau yang sama.
- Pautan terus (L = 1) memotong tau kira-kira separuh bagi K ≤ 1.25. Rantai L = 1, K = 1.25 mempunyai tau rantai sekarang (83 lawan 79). **Tetapi susunan Z1 untuknya tidak dijumpai** (bahagian 5).
- Graded K (K berubah sepanjang rantai) tidak diuji.

**Surrogate noise hub, D = 96, lr .28; n = sweep / tau (L = 2)**

| Sampel bebas | K = 1 (seed 0, 1) | K = 1.25 | K = 1.5, lr .2 |
|---|---|---|---|
| 512 | n = 6: .0627, .0621 | n = 3: .0625, .0626 | n = 2: .0616 (seed 0) |
| 1024 | n = 13: .0634, .0625 | n = 7: .0643, .0638 | n = 4: .0640 (seed 0) |

Pada 512, K = 1.25 tidak membantu. Pada 1024, ia lebih tinggi pada kedua-dua seed (+.0009, +.0013), tetapi kesannya kecil dan hanya dua seed. D = 288, K = 1, n = 6: .0640 (tepat .0648).

## 4. Warm-up dan sampel [THRML, L = 2, tetingkap 512 sweep, seed 0]
Slope P(y) ± ralat piawai (atas pasangan); bias P(y) dalam kurungan.

| Warm-up | D = 96, K = 1 (1,024 pasangan) | D = 288, K = 1 (768) | D = 96, K = 1.25 (768) | D = 96, K = 1.5 (768) |
|---|---|---|---|---|
| 0 | .77 ± .05 (−.009) | .76 ± .05 (−.014) | .64 ± .08 (−.021) | .36 ± .13 (−.021) |
| 128 | .92 ± .04 (+.001) | .92 ± .03 (−.003) | .81 ± .07 (−.012) | .46 ± .12 (−.021) |
| 256 | .985 ± .046 (+.000) | .973 ± .023 (+.001) | .90 ± .07 (−.009) | .52 ± .12 (−.020) |
| 512 | 1.00 ± .04 (−.000) | 1.01 ± .03 (+.003) | .95 ± .07 (−.005) | .64 ± .13 (−.015) |

tau K = 1 hampir tidak berubah: 79 (D = 96) dan 81 (D = 288). Jadi 256 masih memadai bagi K = 1 dalam ketepatan ini. K = 1.25 perlukan 512; K = 1.5 perlukan lebih daripada 512. D = 192 tidak diukur, hanya diinterpolasi.

## 5. Susunan Z1 ideal (grid ideal, bukan run chip)
Sel satu wheel + satu relay, luas 64 site, v1 = (1, 7), baris disusun dengan v2 = (10, 6), laluan serpentine. Pautan di hujung baris memakai 8 langkah (7 relay) dengan K berkesan sama. `certificate` lulus bagi semua: site unik, tiada edge lebih atau kurang, dua warna, degree maksimum 8.

| D | Diagonal sekarang | Padat | Lebih kecil | Site dipakai | Pautan belok |
|---|---|---|---|---|---|
| 24 | 50 × 30 = 1,500 | 22 × 33 = 726 | 2.1× | 141 | 1 |
| 48 | 98 × 46 = 4,508 | 40 × 38 = 1,520 | 3.0× | 289 | 3 |
| 96 | 194 × 78 = 15,132 | 44 × 66 = 2,904 | 5.2× | 561 | 3 |
| 192 | 386 × 142 = 54,812 | 80 × 70 = 5,600 | 9.8× | 1,129 | 7 |
| 288 | 578 × 206 = 119,068 | 69 × 119 = 8,211 | 14.5× | 1,667 | 6 |

- Kos belokan [THRML, D = 288, K = 1, 512 pasangan]: tau naik ke ~185 pada hub di belokan (~90 jauh daripadanya), purata 99 lawan 81. Slope P(y) .949 ± .042 pada warm-up 256 dan .995 ± .038 pada 512. Guna 512 bagi susunan padat.
- **L = 1:** tiada sel satu wheel sah dijumpai (luas 60–110). Bagi sel dua wheel, carian sampai luas 132 tidak menjumpai apa-apa, tetapi bajet setiap cubaan terhad. Ini bukan bukti mustahil.
- **Grid / ladder, L = 2 pada kedua-dua arah:** tiada sel satu wheel sampai luas 70, iaitu semua lattice L = 2. L = 3 pada kedua-dua arah boleh (luas 96), tetapi tau L = 3 tidak diukur. Sel berbilang wheel tidak dicari.
- Koordinat: `.tmp/tracks2/D/board_M{8,16,32,64,96}.json`.

## 6. Resipi
Graf: rantai W3, c = 3, L = 2, J = 1, susunan padat; pautan k = atanh(tanh(K)^(1/L)). lr .28, 600k positif, batch 256, on/off 1024/512 (warm-up 32/32).

| D | K | Fasa bebas (warm-up / sampel) | Status |
|---|---|---|---|
| 96, 192, 288 | 1 | 256 / 512 pada diagonal; 512 / 512 pada susunan padat | **utama** |
| 96 (kemudian 288) | 1.25 | 512 / 1024 | calon; uji dengan THRML dahulu |

- Jika hanya satu D boleh dilatih, pilih D = 96. Untuk gain lebih besar, tambah pasangan dahulu, dan beri Word2Vec serta lengan tepat pasangan yang sama.
- Kos kemas kini spin setiap pasangan lawan jadual sekarang: 512 / 512 = 1.14×; 512 / 1024 = 1.40× [kiraan]. Kos berkadar terus dengan D.
- Kerja host: tiada yang dibuang atau ditambah. K dan susunan hanya mengubah coupling dan site. Field f mesti dikira semula bagi setiap (M, K).

## 7. Had dan risiko
- Banyak baris satu seed; graf, K dan lr dipilih pada DEV lama yang sudah kerap dilihat.
- Surrogate mengabaikan noise momen dan bias warm-up, dan memakai tau satu hub. Mod kolektif lebih perlahan, jadi K besar mungkin kelihatan terlalu baik.
- Slope P(y) mempunyai ralat .02–.07: bias kecil tidak boleh diketepikan.
- Saiz sebenar Z1, pengasingan site kosong dan julat J: tidak diketahui.

## 8. Apa yang menyangkal
1. Latihan THRML D = 96, K = 1.25, 512 / 1024 tidak mengatasi K = 1 dengan sampel bebas yang sama pada 3 seed: gugurkan K = 1.25.
2. Rantai K = 1 tepat pada D = 288 mengatasi D = 96 lebih .002 pada 3 seed: dakwaan tepu gugur.
3. Susunan L = 1 bersijil dijumpai: ia patut menggantikan L = 2, kerana tau separuh pada gain tepat yang sama.

Kod: `.tmp/tracks2/D/` (`hub.py`, `tr.py`, `tr_s.py`, `mc.py`, `mc_t.py`, `stats.py`, `place.py`, `place2.py`, `board.py`); data: `res.jsonl`, `sur.jsonl`, `mc.jsonl`, `mc_t.jsonl`.
