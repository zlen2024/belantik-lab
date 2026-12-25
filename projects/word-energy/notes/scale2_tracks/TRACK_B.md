# TRACK B: spin membaca skor, bukan CPU

26 Disember 2026. Simulator, bukan chip. Data: DEV v1 lama dan embedding `sampled` K = 1 yang sudah dilatih (dibaca sahaja). Tiada TEST dibuka, tiada latihan.

**Verdict: boleh, tetapi bukan dengan program latihan sedia ada. Membaca hub program itu memerlukan kira-kira 2,048 sweep untuk ~78% gain tepat. Dua program baca pada tapak yang sama lebih cepat: (1) K = 0, field asas 0, kira semua hub: 256 sweep untuk ~76%, 1,024 untuk ~92%; (2) kira spin pembantu b − a: 128 sweep untuk ~76%, 1,024 untuk ~95%. Persamaan dua perkataan tengah juga boleh dibaca. Retrieval penuh oleh spin belum praktikal.**

Kawalan yang mesti disebut: mengira persetujuan s = t daripada spin **tanpa coupling** (J = 0) mencapai ~76% dengan 16 sweep. Jadi coupling tidak menjimatkan sampel semasa membaca. Yang dibeli oleh (1) dan (2) hanyalah: tiada XNOR atau pendaraban pada host.

## Istilah
- **Sweep**: semua spin dikemas kini sekali; di sini satu sampel setiap sweep.
- **Gain** = AUC − .5. **Nisbah** = gain sampel / gain tepat bacaan standard (purata P(y) semua hub, K = 1, field asas 1/6).
- **Slope**: kecerunan nilai THRML lawan nilai tepat; 1 = sepadan.

## Bahagian 1: skor pasangan
Gain tepat standard: D = 24 .0571 / .0572 / .0558; D = 48 .0610 / .0588 / .0585 (seed 0/1/2).

Nisbah [THRML; warm-up 256 bagi hub, 16 bagi pembantu]:

| Bacaan | Had tepat | 128 | 256 | 1,024 | 2,048 | 8,192 |
|---|---|---|---|---|---|---|
| **D = 24, 3 seed** | | | | | | |
| (a) semua hub, standard (K = 1, 1/6) | 1.00 | .40 | .47 | .66 | .78 | .93 |
| (b) satu hub hujung, standard | .91 | .37 | .44 | .63 | .72 | .85 |
| (b) satu hub tengah, standard | .99 | .30 | .38 | .58 | .70 | .89 |
| (c) K = .5, field 0, semua hub | 1.01 | .52 | .63 | .85 | .92 | .98 |
| **K = 0, field 0, semua hub** (seed 1, 2) | .99 | .63 | .75 | .92 | .95 | .98 |
| K = 0, satu hub hujung (seed 1, 2) | .55 | .29 | .36 | .48 | .50 | .53 |
| **Pembantu b − a** | 1.00 | .76 | .85 | .95 | – | – |
| **D = 48** | | | | | | |
| (a) standard (seed 0) | 1.00 | .43 | .50 | .69 | .79 | .93 |
| (b) satu hub hujung / tengah, standard (seed 0) | .86 / .98 | .32 / .29 | .38 / .33 | .58 / .56 | .67 / .65 | .80 / .87 |
| (c) K = .5, field 0 (seed 0) | 1.01 | .55 | .66 | .88 | .94 | .99 |
| **K = 0, field 0** (seed 0) | .99 | .68 | .79 | .92 | .95 | .98 |
| **Pembantu b − a** (3 seed) | .98 | .80 | .87 | .95 | – | – |

Kawalan s = t tanpa coupling [sampel NumPy tepat, bukan THRML]: 16 sweep .76, 64 .92, 128 .94 (D = 24, 3 seed).

Ralat piawai Monte Carlo bagi satu seed: hub .003–.021, hub tengah hingga .023, pembantu .004–.006 (128 sweep ke atas). Slope P(y) .99–1.03 bagi K ≤ 1.

- **(b) Satu hub tidak cukup.** Hujung kehilangan 6–14% walaupun tepat. Tengah hampir penuh jika tepat, tetapi lebih bising.
- **(c) K lebih kuat gagal.** K = 2: slope .88, hanya .69 selepas 8,192 sweep (500 pasangan, seed 0); rantai tersangkut.
- **(c) Spin bacaan tambahan gagal.** Satu spin disambung ke semua 8 hub (q = .5): purata hub hanya .56 pada 1,024 dan .78 pada 8,192 (seed 0; kiraan spin itu sendiri tidak diukur). Degree-nya M, jadi terhad pada M ≤ 16. Pada susunan sekarang satu tapak kosong menyentuh paling banyak 2 hub.
- **(d) Rantai panjang lawan pendek** [inferens daripada lengkung warm-up, tiada ujian replika khusus]: pada K = 1, 64 sweep tanpa warm-up memberi .18 berbanding .37 selepas warm-up 256; selepas ~1,024 sweep bezanya hilang. C rantai pendek membayar warm-up C kali, jadi satu rantai panjang lebih murah dalam jumlah sweep; banyak rantai hanya memendekkan giliran. Bagi K = 0, 64 sweep tanpa warm-up sudah .46–.55 berbanding .52–.58.

### Mengapa pembantu berfungsi
Hub dan relay dimatikan (coupling 0). Bagi setiap dimensi, a (field +a0) dan b (field −a0) disambung pada s dan t dengan berat al; c membatalkan coupling sampingan dengan e = ½ arccosh[cosh(2al+a0) cosh(2al−a0) / cosh² a0]. Maka

E[Σ(b − a)] = pemalar + kekuatan × Σ tanh(s-field) tanh(t-field).

Slope THRML .98–1.01. Dengan al = 0, skor ialah pemalar, jadi gain 0: coupling diperlukan. al antara .9 dan 1.2, a0 antara .9 dan 1.6 memberi hasil yang sama dalam noise; al = 1.6 dan .6 lebih teruk.

## Bahagian 2: persamaan dua perkataan tengah
u pada field s, v pada field t. Nilai **tepat**, 499,500 pasangan, purata 3 seed. Usage dan MEN ialah **EXPLORATORY** (rujukan sudah diskor sekali sebelum ini).

| Bacaan | ρ dengan cosine, D = 24 / 48 | Usage, D = 24 / 48 | MEN, D = 24 / 48 |
|---|---|---|---|
| Cosine (host) | 1 / 1 | .450 / .470 | .491 / .518 |
| Hub, vektor asal, field 0 | .959 / .966 | .415 / .435 | .528 / .546 |
| Hub, vektor dinormalkan ×.8√D, field 0 | .968 / .978 | .437 / .458 | .490 / .530 |
| Pembantu, dinormalkan ×.8√D | .966 / .977 | .436 / .459 | .493 / .527 |
| Hub, tengah + konteks, dinormalkan | .976 / .989 | .486 / .494 | .568 / .566 |
| Cosine, tengah + konteks | 1 / 1 | .494 / .496 | .559 / .576 |

Jadi P(y) ialah persamaan yang boleh digunakan. Normalisasi dibuat sekali bagi setiap perkataan oleh host.

**Sampel THRML**: 8 perkataan carian lawan 1,000 calon, D = 24, seed 0, dinormalkan ×.8√D. Usage di sini Spearman mentah dalam setiap carian (EXPLORATORY).

| Bacaan | Sweep | ρ dengan cosine | Recall@10 | 10 teratas dalam 50 | Usage |
|---|---|---|---|---|---|
| Pembantu | 64 | .735 | .15 | .36 | .341 |
| | 256 | .896 | .29 | .75 | .415 |
| | 1,024 | .954 | .44 | .86 | .437 |
| | tepat | .976 | .59 | .93 | .444 |
| Hub K = 1, field 0 | 1,024 | .766 | .20 | .51 | .348 |
| | 4,096 | .894 | .25 | .64 | .411 |
| | tepat | .964 | .54 | .90 | .446 |
| Cosine | – | 1 | 1 | 1 | .448 |

Susunan umum boleh dibaca; 10 jiran teratas tidak boleh dipercayai. Vektor asal lebih teruk (pembantu 1,024: ρ .896, recall@10 .29).

## Bahagian 3: retrieval (kebolehlaksanaan sahaja; tiada selector dilatih atau disusun)
- **Selector satu-daripada-n secara terus:** setiap pasangan calon perlu saling menolak, jadi degree n − 1 ≤ 16, iaitu n ≤ 17 sebelum sambungan bukti dikira. Bagi n ≥ 3 graf itu ada segi tiga, jadi tidak dua warna tanpa spin tambahan. V = 1,000 tidak muat terus.
- **Pembanding dua calon:** balikkan tanda coupling wheel-hub bagi calon kedua. Ia memakai graf 2M hub yang sama, degree 8, tiada edge baharu. Semakan awal 8 hub bertanda (200 pasangan): slope .999. THRML, D = 24, 16 hub, seed 0, 600 pasangan positif lawan negatif: K = .5 memberi .84 pada 1,024 sweep dan .96 pada 8,192 (had tepat .985, slope 1.003); K = 1 memberi .69 dan .92. Ini setara dengan dua bacaan berasingan pada K yang sama, bukan lebih baik.
- **Pertandingan kalah mati:** n − 1 perbandingan; bagi n = 1,000, 999 perbandingan dalam 10 pusingan. Setiap pusingan boleh membuang jiran sebenar kerana noise.
- **Yang realistik:** satu graf setiap calon, spin memberi kiraan, host memilih kiraan terbesar. V = 1,000, D = 24 memerlukan 135,000 spin serentak atau giliran. Selepas 256 sweep, 75% jiran cosine teratas berada dalam 50 calon, jadi ia penapis kasar, bukan retrieval siap.

## Resipi disyorkan
**Pembantu b − a** untuk skor pasangan dan persamaan:
- field s = h, t = g, a = +.9, b = −.9, c = 0, hub dan relay 0;
- coupling s-a, t-a, s-b, t-b = .9; s-c = +1.171, t-c = −1.171; semua coupling hub dan relay 0;
- warm-up 16, sampel 256 (~85–87%) atau 1,024 (~95%); skor = jumlah kiraan b − jumlah kiraan a;
- persamaan: normalkan setiap vektor kepada panjang .8√D dahulu.

**Jika hanya hub boleh dikira:** gadget latihan tanpa perubahan, K = 0 (relay 0), field asas f = 0, warm-up 64 [inferens; yang diukur 0 dan 256], 1,024 sampel, jumlahkan semua hub (~92%).

| | Sekarang | Resipi |
|---|---|---|
| Kerja host dibuang | P(y) tepat, purata P(y), cosine setiap pasangan | |
| Kerja host kekal atau baharu | | tulis field; tulis satu lagi program coupling; jumlah dan tolak kiraan; susun atau pilih skor terbesar; normalisasi sekali bagi setiap perkataan |
| Bit dibaca setiap sweep | – | 2D (pembantu) atau M = D/3 (hub) |

Jika kiraan spin dibuat oleh host dan bukan oleh peranti, kerja host mungkin **bertambah**: 256 sweep × 48 bit lawan 24 pendaraban pada D = 24. Sama ada Z1 mempunyai pembilang pada chip: tidak diketahui.

**Kos:** jadual latihan sekarang 2,368 sweep setiap pasangan termasuk warm-up (1,056 + 544 + 768). Skor pembantu 272 atau 1,040 sweep. Latihan tidak berubah.

## Graf dan susunan
- Sijil Z1 ideal diperiksa semula: M = 8, 16, 32 (135, 271, 543 spin), degree maksimum 8, dua warna, lulus.
- Pembantu: subset edge yang sama, 96 edge aktif pada D = 24, 192 pada D = 48. Tiada tapak atau edge baharu.
- Pengasingan sebenar tapak dengan coupling 0 pada chip: tidak diketahui.

## Risiko dan had
- Skor pembantu ialah jumlah dimensi yang bebas. Wheel tidak berkongsi bukti semasa membaca; ini memadai kerana faedah rantai datang daripada latihan (critic, `W2E_CHAIN_CRITIC.md`).
- Resipi ini dipilih pada DEV lama yang sama, jadi nombornya sedikit optimistik.
- Nisbah memakai penganggar berstrata: kebarangkalian sampel menyetujui susunan tepat diukur dengan THRML pada 500–1,200 pasangan, kemudian diberatkan dengan 800,000 pasangan DEV. Ia menganggap kesilapan bergantung pada |beza skor tepat| sahaja.
- Persamaan bersampel: satu seed, 8 perkataan carian, tiada selang keyakinan. K = 0: tiga gabungan D/seed sahaja.
- Coupling besar (1.17) dan ketepatan berat pada chip tidak diuji.

## Apa yang menyangkalnya
- Nisbah pembantu < .80 pada 256 sweep dengan 20,000 pasangan DEV tanpa pemberatan strata.
- Slope pembantu di luar .95–1.05 pada D = 96, atau skor bukan pemalar apabila al = 0.
- Pengukuran peranti menunjukkan membaca 2D spin setiap sweep lebih mahal daripada mengira skor pada host.

Skrip dan output: `.tmp/tracks2/B/` (`t0`–`t6.py`, `o1`–`o3.txt`, `k1.out`–`k3.out`).
