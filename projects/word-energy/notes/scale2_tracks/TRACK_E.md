# Track E: jadual sampling murah, enjin dan kos

26 Disember 2026. Claude Opus 5.6. Kod: `.tmp/tracks2/E/`. Tiada Modal, tiada TEST dibuka. Simulator, bukan chip.

**Verdict: pada jumlah sweep yang sama, lebih banyak pasangan dengan lebih sedikit sampel adalah lebih baik. Jadual 128/64/128 dengan rantai bebas yang tidak di-reset berharga .19× setiap pasangan. Dalam surrogate D = 24, 4× pasangan pada jadual itu berharga .76× run sekarang dan gainnya naik dari .057 ke .067. Tetapi pada bilangan pasangan yang SAMA ia hanya mencapai ~.90 gain tepat, jadi ia bukan pengganti percuma. Belum disahkan dengan latihan sampel penuh.**

Istilah: *surrogate* = gradient tepat + noise dan bias yang meniru sampler; bukan latihan spin. *Slope P(y)* = berapa banyak perbezaan sebenar antara pasangan yang sampai ke hub (1 = penuh). *n_eff* = bilangan sampel hub yang setara bebas. Jadual ditulis on/off/bebas; "cheap" = 128/64/128, warm-up 32/0/64.

## 1. Adakah surrogate boleh dipercayai?

| Semakan | Sampler sebenar | Surrogate |
|---|---|---|
| Noise/signal gradient, jadual sekarang, D = 24 / 48 [THRML] | .366 / .407 | .381 / .414 |
| Noise/signal, 128/64/128 warm-up 64 sejuk, D = 24 / 48 [THRML] | .722 / .789 | .738 / .800 |
| Gain penuh jadual sekarang, lr .28, 3 seed, D = 24 / 48 | .0568 / .0593 | .0571 / .0591 |
| Gain selepas 800 daripada 2,343 update, **cheap**, D = 24, seed 0 / 1 [THRML, dipotong] | .0288 / .0273 | .0267 / .0262 |
| Gradient tepat pada 800 update, seed 0 / 1 | .0375 / .0380 | |

Surrogate tepat dalam ~4% bagi noise dan sedikit pesimis (.001–.002) bagi gain jadual murah. Dua seed sahaja untuk semakan yang dipotong. Semua gain di sini: DEV v1 lama, 10 negatif pertama. Noise dan bias diukur pada embedding terlatih sahaja, dan dianggap malar sepanjang latihan.

## 2. Sampel atau pasangan? [surrogate, 3 seed]

| D = 24 | Kos lawan run sekarang | Gain | Word2Vec, pasangan sama |
|---|---|---|---|
| Tepat, 600k, lr .28 | – | .0580 | .0625 |
| 1024/512/512 (sekarang), 600k | 1 | .0571 | .0625 |
| 512/256/256, warm-up 128 sejuk, 600k | .50 | .0555 | |
| 256/128/128, tidak di-reset, 600k | .26 | .0533 | |
| **cheap**, 600k, lr .28 (lr .2: .0510) | .19 | .0523 | .0625 |
| 128/64/128, warm-up 64 sejuk, 600k | .19 | .0526 | |
| 128/64/64, warm-up 32, 600k | .13 | .0516 | |
| 64/32/64, warm-up 32, 600k | .10 | .0499 | |
| 32/16/32, tanpa warm-up, 600k | ~.04 | .0426 | |
| **cheap, 1.2M**, lr .2 (tepat .0641) | **.38** | **.0611** | .0701 |
| **cheap, 2.4M**, lr .2 (tepat .0685) | **.76** | **.0665** | .0750 |

| D = 48, 600k, lr .28 | Kos | Gain |
|---|---|---|
| Tepat; Word2Vec | – | .0609; .0642 |
| Sekarang | 1 | .0591 |
| cheap | .19 | .0552 |
| cheap, **1.2M**, lr .2 | .38 | .0643 |

- Nisbah cheap / tepat naik dengan pasangan: .90 (600k), .95 (1.2M), .97 (2.4M). Noise dipuratakan oleh update tambahan.
- **Word2Vec juga naik** dengan pasangan. Nisbah cheap / Word2Vec: .84, .87, .89. Jadual sekarang pada 600k ialah .91. Jadi jurang dengan Word2Vec tidak ditutup; jadual murah hanya membeli skala.
- Beza kecil (< ~.0015) dalam jadual ini tidak bermakna: noise key berbeza bagi setiap baris. lr hanya diuji pada .2 dan .28; 1.2M dan 2.4M pada .2 sahaja. Word2Vec pada .14 sahaja.
- FIT ada 2.1M pasangan, jadi 2.4M mengulang data. Batch lebih besar tidak diuji: ia tidak menambah throughput (bahagian 4).

## 3. Fasa bebas: apa yang mengurangkan kos? [THRML, D = 24, 384 pasangan, 16 ulangan]

| Cara | Warm-up/sampel | Bias P(y) | Slope P(y) | n_eff |
|---|---|---|---|---|
| Sejuk (sekarang) | 256/512 | +.0015 | .984 | 8.4 |
| Sejuk | 64/128 | **−.0139** | .837 | 3.3 |
| **Tidak di-reset, slot label sama** | 64/128 | **−.0026** | .880 | 2.9 |
| Annealing: 64 sweep pada K = 0 dahulu (kos tambahan) | 64/128 | +.0059 | .917 | 2.8 |
| Pautan terus L = 1, sejuk | 64/128 | −.0022 | .939 | 5.1 |
| K = 0 (rujukan) | 64/128 | −.0002 | 1.011 | 27.9 |

D = 48 [THRML, 10 ulangan]: sejuk 64/128 bias −.0186, slope .664; tidak di-reset −.0004, .723. Slope lebih lemah pada D = 48, dan jadual sekarang pun .92 di sini (critic: .99 dan 1.02; ralat statistik slope ini beberapa peratus).

- **Rantai tidak di-reset** menghapuskan hampir semua bias, tanpa kerja host tambahan. Ia tidak mempercepat mixing: slope hampir sama. Gain surrogate seri dengan mula sejuk (.0523 lawan .0526).
- **Annealing K:** tidak berbaloi. Ia menukar bias negatif kepada positif dan memerlukan program tambahan.
- **L = 1** (hub bersambung terus, warna wheel berselang-seli): tau 61 → 30. Dua warna disemak dalam kod, tetapi susunan Z1 tidak dijumpai (lihat Track D).
- tau pada K = 0 ialah ~5. Jadi kos fasa bebas datang daripada pautan hub yang kuat, bukan gadget suis.
- **Negatif lebih sedikit dengan pemberat:** tidak diuji.

## 4. Enjin

**Di mana masa T4 pergi** [diukur daripada `runs/many/*.json`]: masa ∝ bilangan update spin. Padanan: .203 ns setiap update spin terkunci, .254 ns bebas (4.9 dan 3.9 G/s); ralat ≤ 3% bagi D = 24–64, lebih besar bagi D = 8. Kadar tidak naik apabila batch atau D berganda (4.5–4.8 G/s), jadi T4 sudah tepu. Batch lebih besar dan lebih banyak seed serentak **tidak** memberi kelajuan. Gradient tepat hanya ~3 s, jadi embedding dan data bukan had.

**Punca yang mungkin [inferens]:** setiap update spin membaca dan menulis 16 byte state RNG, tetapi spin itu hanya 1 byte.

**Prototaip `eng.py` [diukur, CPU, D = 24, 1,536 pasangan, median 7 ulangan]:** xoroshiro64** (8 byte), satu nombor 32-bit untuk dua rantai, kaunter uint16.

| Fasa | Lawan `rw_fast` (seluruh batch) |
|---|---|
| on | 2.5× |
| off | 3.2× |
| bebas | 2.1× |

- Momen lawan formula: slope 1.0000, bias ≤ 1e-4, noise sama. Purata P(y) sama dalam ralat (.1410 ± .0009 lawan .1430 ± .0011).
- **Kelajuan pada T4 tidak diketahui.** Pada CPU sebahagian faedah ialah saiz cache; perbandingan dengan mod `spins=3072` tidak dibuat. Uniform 16-bit membulatkan kebarangkalian flip ≤ 2^-17.
- Bit packing tidak dibuat: field berbeza bagi setiap pasangan, jadi ia hanya membantu replika pasangan yang sama, dan setiap replika perlu warm-up sendiri [inferens].

## 5. Model kos (T4 USD .67/jam, + 2 min permulaan)

`USD = .67/3600 × (120 + 6 × positif × run × [.203 (Son + Soff) 4D + .254 Sbebas (5D + 2M − 1)] × 1e-9)`; M = D/3, S termasuk warm-up, run = seed × lr × lengan sampel. V tidak masuk ke dalam kos setiap pasangan, tetapi V besar memerlukan lebih banyak positif.

| Pelan (3 seed × K = 1 dan K = 0, satu lr) | Sekarang | Sederhana 512/256/256 | **cheap** | cheap + enjin 2× [andaian] |
|---|---|---|---|---|
| Kecil: D = 24, 1.2M | .48 | .25 | **.11** | .07 |
| Sederhana: D = 48, 2.4M | 1.87 | .95 | **.37** | .20 |
| Besar: D = 96, 10M | 15.45 (23 jam) | 7.74 | **2.96** (4.4 jam) | 1.49 |

Anggaran, bukan bil. Lengan tepat dan Word2Vec ~.01–.05 setiap satu. J = 0 dan kocok: tambah separuh lajur bagi setiap kawalan. D = 96 ialah ekstrapolasi.

## Resipi terbaik

- S_on/S_off/S_free = **128/64/128**, warm-up **32/0/64**, rantai bebas tidak di-reset (slot 0 setiap 6 = positif), satu warm-up 512 pada permulaan; K = 1, J = 1, c = 3, L = 2, ralat sendiri; lr .2; positif **≥ 1.2M, lebih baik 2.4M**; batch 256.
- Word2Vec dan lengan tepat mesti mendapat positif yang sama, dengan grid lr sendiri.
- Jika positif tidak boleh ditambah, kekalkan jadual sekarang atau 512/256/256.

Skrip sedia, **belum dijalankan** dan belum diuji pada GPU: `.tmp/tracks2/E/modal_cheap.py` (`--d 24 --probe` dahulu, kira-kira USD .03; ia mencetak kos run penuh). Ia enggan berjalan tanpa `--probe` atau `--yes`, menyimpan salinan setiap sepersepuluh run, dan memakai `chain2.py` + `eng.py`. Perlu "ya" pengguna. Run besar melebihi timeout 3 jam: pecahkan mengikut seed.

## Kesan host, graf dan Z1

- Host: kerja setiap pasangan tidak berkurang. Host lebih kerap menulis field bagi setiap sweep (~5×), kerana setiap pasangan disampel lebih singkat. Pada chip ini mungkin menjadi had; kos I/O sebenar **tidak diketahui**.
- Rantai tidak di-reset membuang penulisan state awal setiap batch. Ia memerlukan state fasa bebas kekal semasa fasa terkunci; pada site yang sama, state itu ditulis ganti, jadi chip perlu blok berasingan atau simpan-dan-pulih. Mula sejuk seri dalam surrogate jika ini tidak boleh.
- Graf, degree 8, dua warna dan placement tidak berubah.

## Risiko dan apa yang akan membatalkannya

1. Latihan THRML penuh cheap, D = 24, 1.2M, 3 seed memberi < .90 gain tepat 1.2M pada DEV lama (surrogate meramalkan .95).
2. K = 0 pada jadual dan pasangan yang sama mendapat gain yang sama: noise telah menghapuskan faedah rantai. **K = 0 dengan jadual murah tidak diuji di sini.**
3. Slope P(y) pada D = 96 dengan warm-up 64 mungkin jauh di bawah .72. Ukur dahulu sebelum pelan besar.
4. `--probe` menunjukkan enjin ringan tidak lebih laju pada T4: guna lajur "cheap", bukan lajur enjin 2×.
