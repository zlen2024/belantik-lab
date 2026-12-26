# Track C: peraturan pooled daripada sampel THRML, D = 96

27 Disember 2026. Claude Opus 5.6. Simulator sahaja, bukan chip. Tiada set daripada sembilan set diskor.

**Verdict: LULUS. Pada tetapan penuh, slope update THRML lawan momen tepat = 1.004 ± .006 (S = 512) dan .984 ± .007 (S = 32); had ialah .95–1.05. Tetapan lebih murah (4 bacaan, jarak 64) juga lulus (.977 ± .010) dan sudah dilatih dalam satu pilot kecil. Warm-up 256 tidak disyorkan.**

Istilah: *sweep* = satu kemas kini semua spin. *Warm-up* = sweep yang dibuang sebelum bacaan pertama. *Slope* = 1 jika purata sampel sama dengan momen tepat. *S* = bilangan sampel fasa clamped (hub ditetapkan).

## 1. Kod dan cara semak
- `.tmp/tracks5/C/pool.py`: `sampled(key, h, g, y, K, S)`, ganti terus `distill.sampled`. Update = −(jumlah integer semua hub: bacaan − sasaran) × (kiraan on − kiraan off). Tiada momen formula. LSB 2^-18. Tiga chain dengan key berasingan.
- 4 bacaan: kiraan didarab 2 (shift), jadi sasaran 0–8 dan LSB tidak berubah.
- Field: dilatih dengan pooled tepat (V 5,000, D 96, 4.67M pasangan, guru lalai rank 300 p .5). SD 1.14, maks 2.32. 256 pasangan latihan, separuh jiran.
- Rujukan tepat disahkan bebas daripada senarai edge sebenar (830 edge, transfer matrix float64): beza maksimum 5e-7.

## 2. Bias update penuh [THRML lawan exact, seed key 0–5]
| Tetapan (warm / bacaan / jarak) | slope update | korelasi (noise dibetulkan) | slope kiraan on − off |
|---|---|---|---|
| **512 / 8 / 128, S 512** | **1.004 ± .006** | .999 | 1.000 |
| 512 / 8 / 128, S 32 | .984 ± .007 | 1.000 | 1.000 |
| **512 / 4 / 64, S 512** | **.977 ± .010** | .997 | 1.000 |
| 256 / 4 / 64, S 512 | .981 ± .025 | **.953** | 1.000 |
| K = 0 (8 / 8 / 8) | 1.003 ± .001 | 1.000 | 1.000 |

- **J = 0:** RMS purata update 354.9, noise sahaja meramal 356.4. Jadi ~0, lulus.
- **Ralat lawan kiraan:** korelasi dalam pasangan ≤ .0013, |z| ≤ 1.3 pada semua run. Tiada kebergantungan dikesan.
- Slope sahaja boleh mengelirukan: sasaran y muncul pada kedua-dua belah. Bahagian 3 mengukur hub tanpa y.

## 3. Hub sahaja, tanpa sasaran [THRML, field terlatih, 148 ulangan × 256 pasangan]
| warm / bacaan / jarak | sweep | slope jumlah hub | bias P setiap hub, purata / maks | varians noise (1 bacaan ideal = 1) |
|---|---|---|---|---|
| **512 / 8 / 128** | 1,408 | .996 ± .001 | −.004 / .005 | .31 |
| 512 / 8 / 64 | 960 | .994 ± .002 | −.006 / .008 | .47 |
| 512 / 4 / 128 | 896 | .993 ± .002 | −.007 / .009 | .51 |
| **512 / 4 / 64** | 704 | .989 ± .003 | −.010 / .013 | .67 |
| 512 / 2 / 128 | 640 | .987 ± .003 | −.011 / .015 | .75 |
| 256 / 8 / 128 | 1,152 | .979 ± .003 | −.014 / .017 | .32 |
| 256 / 4 / 64 | 448 | .944 ± .008 | −.035 / .042 | .72 |
| 256 / 2 / 128 | 384 | .932 ± .009 | −.041 / .049 | .80 |

- **Mixing 32 hub:** selepas 256 / 512 / 768 sweep, slope .905 / .983 / .996. Autokorelasi jumlah hub: .46 pada jarak 128, .66 pada 64; masa autokorelasi kira-kira 330 sweep. Jadi 8 bacaan bernilai kira-kira 3 bacaan bebas.
- Bias kecil itu nyata (|z| hingga 6 pada tetapan penuh, 9 pada 512 / 4 / 64), sentiasa ke bawah: hub bermula terlalu "off".
- Field 1.5× lebih besar: 512 / 4 / 64 memberi .994 ± .002, mixing lebih cepat.
- Field permulaan rawak (SD .1): slope ralat 1.002 (penuh) dan 1.008 (512 / 4 / 64). Slope hub sahaja tidak boleh diukur di situ kerana isyaratnya hampir sifar.
- Memulakan hub secara rawak adil tidak memendekkan warm-up (512 sweep: .981 lawan .981).

## 4. Pilot latihan, V = 1,000, D = 96, 164k pasangan, lr / LSB sama
872 perkataan DEV + 128 kerap; pasangan benchmark dan DEV dibuang daripada latihan. DEV = purata MTurk (236) dan SimVerb (376).
| Lengan | Seed | DEV | rho pasangan simpanan | r10 |
|---|---|---|---|---|
| **THRML 512 / 4 / 64** | 0 | 45.8 | .431 | .496 |
| pooled exact, lr .5 | 0 / 1 | 47.3 / 44.0 | .437 / .437 | .505 / .502 |
| surrogate | 0 / 1 | 46.0 / 43.4 | .436 / .439 | .508 / .497 |
| THRML K = 0 (LSB sama, tidak ditala) | 0 | 38.6 | .373 | .445 |
| exact K = 0 (lr .5, tidak ditala) | 0 | 39.9 | .370 | .444 |

- THRML / exact = .97 pada DEV, .99 pada rho. Beza DEV −1.5, CI95 [−3.5, +.6]: **seri**, bukan bukti sama.
- THRML K 1.25 − THRML K 0 = +7.2, CI95 [3.8, 11.0], satu seed.
- **Tidak siap:** pilot dengan tetapan penuh 512 / 8 / 128. Dua cubaan pertama tamat had 300 s tanpa checkpoint; cubaan ketiga saya hentikan kerana masa.

## 5. Kos T4 [inferens daripada 250 s (K 1.25) dan 100 s (K 0), linear dalam sweep dan D]
| Tetapan, D 96 | lawan sekarang (D 48, 1,408 sweep) | 28M pasangan |
|---|---|---|
| 512 / 8 / 128 | 2.0× | ~3,000 s, USD .55 |
| 512 / 8 / 64 | 1.6× | ~2,400 s, USD .44 |
| **512 / 4 / 64** | **1.37×** | **~2,060 s, USD .38** |

## 6. SATU cadangan
**D 96, K 1.25: warm-up 512, 4 bacaan, jarak 64, kiraan × 2, LSB 2^-18, S 512 → 32, on warm-up 32.** Dalam kod: `pool.SET[1.25] = dict(reads=4, warm=512, gap=64)`; `distill.sampled = pool.sampled`; `lr = -18`. (Lalai fail kekal 512 / 8 / 128.) K = 0 kekal 8 / 8 / 8.
Kos 31% kurang daripada tetapan penuh pada bilangan pasangan sama. Jika pilot T4 memberi < .95 daripada exact, guna 512 / 8 / 128.

## 7. Risiko
- Untuk pasangan bersasaran 0, slope 512 / 4 / 64 ialah .952: tepat di tepi had. Tetapan penuh .997.
- Pilot satu seed, 1,000 perkataan, 164k pasangan; field SD .74, lebih kecil daripada run sebenar. V = 30,000 belum diuji.
- Tetapan 960 / 896 sweep tidak dilatih. Kelajuan dan memori T4 pada D 96 belum diukur.
- Hanya rantai lurus L = 2. Susunan padat Z1 mungkin lebih perlahan. Tiada dakwaan chip.

Kod dan log: `.tmp/tracks5/C/` (`pool, common, fields, ref, trace, ana, inc, start, pilot, boot`).
