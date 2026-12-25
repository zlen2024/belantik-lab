# Track E: kelajuan sampling THRML

26 Disember 2026. Claude Opus 5.6. Kod: `.tmp/tracks/E/`. Tiada cloud, tiada latihan penuh.

**Verdict: satu step latihan THRML kini kira-kira 10x lebih cepat pada CPU ini (D = 8 dan D = 32), dengan jadual 1024/512/128 yang sama dan tanpa perubahan taburan yang dapat diukur.** Latihan penuh dengan kod baharu belum dijalankan.

## Apa yang diukur

Semua masa diambil berselang-seli dalam proses yang sama, 2 thread, sementara dua latihan lain berjalan. Percaya nisbah, bukan saat. N = 1,536 pasangan, h dan g rawak (sisihan .6).

**Seluruh step gradient** (`split.py`, median nisbah lama / baharu, julat dalam kurungan)

| `spins` (saiz bahagian batch) | D = 8, 7 ulangan | D = 32, 3 ulangan |
|---|---|---|
| Lama (`rw.py`) | 1 (3.18 s) | 1 (9.40 s) |
| None (seluruh batch) | 8.0 (6.5–9.8) | 4.0 (3.5–4.6) |
| 24576 | 8.3 (6.5–10.1) | 8.7 (5.8–11.8) |
| 6144 | 9.9 (9.2–12.6) | 9.8 (7.6–15.2) |
| **3072 (default CPU)** | **11.3 (9.2–13.0)** (.29 s) | **10.5 (8.1–15.5)** (.83 s) |

**Dalam gelung latihan** (`loop.py`, scan 10 update, D = 8, default, 4 ulangan): .214 lawan 2.735 s setiap update, **nisbah 13.0 (10.8–14.0)**. D = 32 tidak diukur dalam gelung.

**Setiap fasa, D = 8** (`bench.py`, 9 ulangan, seluruh batch)

| Fasa | Lama | Node vektor + observer, threefry | + xoshiro | Nisbah akhir |
|---|---|---|---|---|
| Hub +1, 1024 sampel | 1280 ms | 418 ms | 168 ms | 7.6 (ulangan kedua 5.5) |
| Hub −1, 512 sampel | 620 ms | 129 ms | 24 ms | 25 |
| Bebas, 64 + 128 | 1261 ms | 167 ms | 93 ms | 14 |

## Dari mana kelajuan itu datang

1. **Node vektor.** Satu node THRML memegang N salinan (shape `(N,)`). Jiran diambil sebagai satu baris penuh, bukan satu index bagi setiap spin.
2. **Observer** (`AbstractObserver` THRML) menambah kiraan spin. Tiada sampel disimpan; `rw.py` menyimpan 1024 x 24,576 bool (25 MB) pada D = 8.
3. **Superblock mengikut degree.** Node berdegree 2–3 tidak lagi di-pad ke degree hub.
4. **Conditional sampler `OddsGibbs`.** Ia menguji U(1 + q) < 1 dengan q = exp(−2γ) sebagai hasil darab. Sama dengan U < sigmoid(2γ), tanpa exp setiap sweep.
5. **Penjana nombor rawak (RNG).** Selepas 1–4, threefry milik JAX mendominasi: menjana nombor sahaja mengambil masa setara keseluruhan fasa hub +1. xoshiro128++, satu lane bagi setiap spin dan salinan, disimpan dalam `sampler_state` THRML dan di-seed oleh JAX.
6. **Fasa hub −1 tanpa mediator.** Coupling mediator ialah 0 dalam fasa itu, jadi ia tidak mempengaruhi s dan t.
7. **Bahagian kecil.** State xoshiro (16 byte setiap spin) melimpahi cache pada D = 32. Memecahkan batch memulihkan nisbah dari 4 ke 10.

**Adakah ini masih THRML?** Ya bagi enjin: `BlockGibbsSpec`, `BlockSamplingProgram` dan `sample_with_observation`. Tidak bagi sampler terbina: `SpinGibbsConditional` dan `IsingSamplingProgram` diganti dengan kelas kita melalui antara muka awam THRML. Laporan patut menulis "THRML block Gibbs program with a custom conditional sampler and RNG".

**Tulisan tangan (BUKAN THRML):** fasa hub +1 ditulis terus dalam JAX dengan threefry: nisbah 2.6, lebih perlahan daripada versi THRML dengan xoshiro (5.5) dalam proses yang sama. Tiada sebab meninggalkan THRML. Taburan versi ini tidak disemak.

**Dicuba dan ditolak:** key `rbg` lebih perlahan daripada threefry dalam versi vektor (nisbah 1.4 lawan 2.5 bagi hub +1); uniform 16-bit hampir tiada faedah. Relay lebih sedikit tidak dicuba: hanya 2 daripada 44 spin pada D = 8 dan L = 3 datang daripada placement. Compile flag dan dtype lain tidak diuji.

## Semakan taburan

| Semakan | D = 8 | D = 32 |
|---|---|---|
| Kebarangkalian flip setiap node lawan `IsingSamplingProgram` asal, state rawak, graf bebas dan hub +1 | beza maks 1.2e-7 | 1.2e-7 |
| Susunan update dua warna | sama | sama |
| Hub +1 lawan formula: slope | .99978 ± .00014 | .99987 ± .00014 |
| Hub +1: bias; rms z | 1e-5 ± 1e-4; .997 | −6e-5 ± 1e-4; 1.003 |
| Hub +1: inflation diukur / tepat (transfer matrix) | 8.666 / 8.674 | 8.690 / 8.657 |
| Hub −1: slope; inflation (tepat 1) | 1.00003 ± .00009; 1.000 | 1.00001 ± .00009; .999 |
| P̄ bebas baharu: slope | .989 ± .009 (60) | 1.000 ± .012 (40) |
| P̄ bebas baharu: bias | +.0003 ± .0003 | +.0008 ± .0004 |
| P̄ bebas lama: bias | +.0007 ± .0007 (15) | +.0011 ± .0005 (8) |
| Noise P̄ baharu / lama | .1101 / .1106 | .0877 / .0873 |
| Gradient penuh, `spins=6144`: slope (8) | .999 ± .004 | .997 ± .002 |
| Gradient penuh, default 3072: slope (16) | 1.0004 ± .0017 | tidak siap (skrip tamat sebelum bahagian ini) |
| Noise / signal gradient, baharu / lama | .414 / .413 | .374 / .374 |

- Kebarangkalian flip dan susunan update sama, jadi rantai Markovnya sama; formula tertutup menguji RNG dan observer.
- Dalam ulangan awal (6 cabutan) slope P̄ pada D = 32 ialah .930 ± .037; 40 cabutan memberi 1.000 ± .012.
- Bias P̄ kecil pada D = 32 juga ada dalam kod lama. Ia selaras dengan warm-up 64 dan permulaan hub yang berat sebelah (Kritikan 2) [inferens].
- Semakan momen dan P̄ dibuat pada seluruh batch; bahagian kecil disemak melalui gradient penuh sahaja.

## Cara guna

```
bash .tmp/tracks/slot.sh "<...>/.tmp/tracks/E/train_fast.py" --D 8 --lr .4 --seed 0     # slot.sh mematikan proses selepas 300 s: untuk latihan penuh, jalankan terus
```
Atau dalam kod: `import rw, rw_fast; rw.sampled_grad = rw_fast.sampled_grad` sebelum `train.train(..., sampled=True)`. Tandatangan sama. Hasil `train_fast.py` masuk ke `.tmp/tracks/E/out/` dan boleh dibaca oleh `eval_old.py`.
`rng="keep"` kembali kepada threefry JAX.

**Masa dijangka [inferens]:** latihan D = 8 bersendirian ~45 min / 10 ≈ 5 min; D = 32 ≈ 15–20 min. Semasa laptop sibuk ia lebih lama: smoke test `train_fast.py` (200 update) mengambil 122 s termasuk compile, iaitu ~24 min bagi latihan penuh pada kadar itu. Jadual lebih panjang, misalnya 4096/512/512, juga menjadi munasabah secara tempatan.

## Modal (ditulis, TIDAK dijalankan)

`modal_train.py` + `train_many.py`: semua seed x lr ditampal dalam satu batch pada satu T4. Hanya `fit_pairs` dan `noise` dihantar; dev/test kekal di laptop. Dengan gradient tepat, `train_many` memberi embedding yang sama seperti `train.py` (beza maks 2.5e-6, 2 config, 100 update).

Harga dari modal.com/pricing, dibaca 26 Dis 2026: T4 $.000150/s, L4 $.000206/s, A10 $.000275/s. T4 + 2 core + 4 GiB = **$.67 sejam**.

| Kerja (6 config, 2,343 update) | Masa | Kos |
|---|---|---|
| `--probe`, 60 update | ~5 min | ~$.05 |
| D = 8 | ~12 min | ~$.15 |
| D = 32 | ~20–25 min | ~$.25 |
| Had keras satu panggilan (timeout 1 jam) | 60 min | ~$.67 |

**Andaian yang belum diukur:** 5e9 update spin/s pada T4, 0.1 ms overhead setiap sweep, 2 min permulaan. Jika GPU 5x lebih perlahan, run D = 8 melepasi timeout dan **hilang**, kerana tiada checkpoint separuh jalan. Jalankan `--probe` dahulu; ia mencetak anggaran kos. Setiap run berbayar perlu "ya" pengguna.

Syor: cloud tidak diperlukan untuk D = 8. Jalankan CPU dahulu.

## Kesan graf dan Z1

Tiada perubahan pada graf, degree, dua warna, coupling atau placement. Kelajuan ini untuk simulator di CPU sahaja; ia tidak mengatakan apa-apa tentang masa chip.

## Risiko dan apa yang akan membatalkannya

- Gain latihan penuh dengan `rw_fast` belum diukur. Jika seed 0, lr .4, 1024/512/128 berbeza daripada run `rw.py` yang sedang berjalan lebih daripada variasi key sampling, cari pepijat dahulu.
- Key sampling tidak menghasilkan spin yang sama seperti `rw.py`, jadi run lama tidak boleh diulang bit demi bit.
- Default 3072 diandaikan pada CPU ini (i5-1335U, dua proses lain berjalan); nisbah bersendirian belum diukur.
