# Keputusan: SGNS dilatih oleh spin bersambung, Langkah 0 dan 1

24 Disember 2026. [Protokol beku](W2E_SPIN_SGNS_PROTOCOL.md) (commit `3ea23a1`). Kod dan data keputusan: `experiments/w2e/sgns_spin_v1/`. Semuanya kiraan klasik atau simulator THRML pada CPU lokal. Tiada run chip.

**Verdict: Langkah 0 lulus. Langkah 1 gagal. Langkah 2 tidak dijalankan**, jadi belum ada embedding yang dilatih daripada sampel.

## Langkah 0: lulus [Ukur]

- Posterior `y` sama dengan sigmoid SGNS: ralat 4e-16. Gradient lawan finite difference: 4e-11.
- Tiga spin pembantu setiap dimensi menggantikan `y·s·t` dengan tepat: ralat relatif 2e-14 bagi J = .1, .3, .5 dan 1. Nota asal menggunakan empat, dan gagal pada J = 1.
- Graf satu pasangan (D = 8): 41 spin, 64 edge, `y` degree 16, dua warna. Belum disusun pada Z1.
- THRML lawan enumeration, 24 kes: ralat terbesar .0082, |z| terbesar 3.1. Gadget yang sengaja dirosakkan dikesan.
- Estimator latihan: slope .997 ± .003. Noise .194 setiap koordinat, lawan gradient tepat .074 (rms). Cara dua fasa biasa: noise .378.

## Langkah 1: gagal [Ukur, TEST, 3 seed]

| Lengan | AUC (3 seed) | Gain | Loss |
|---|---|---|---|
| Word2Vec | .5516 .5511 .5499 | .0509 | 2.639 |
| Ising, gradient tepat, J = .5 | .5372 .5421 .5368 | .0387 | 2.650 |
| Ising, J = 0 | .5015 .5006 .5006 | .0009 | 4.159 |
| Rawak, tidak dilatih | sama dengan J = 0 | .0009 | 4.159 |

R1 = **.760 [.688, .826]**, syarat ≥ .90. Kawalan J = 0 lulus: tanpa coupling, tiada apa dipelajari. Gradient tepatnya sifar, jadi embeddingnya kekal pada nilai permulaan.

## Kenapa: diagnosis post hoc [Ukur, DEV sahaja, 3 seed; tidak mengubah verdict]

Gain DEV, lr terbaik daripada grid kecil. "Data 16×" = 9.6 juta pasangan.

| Percubaan | Word2Vec | Ising | Nisbah |
|---|---|---|---|
| Resipi beku (600k) | .0592 | .0448 | .76 |
| lr .8 (terbaik), 600k | .0592 | .0503 | .85 |
| Skala permulaan dan lr disamakan | — | .0454 | .77 |
| Data 4× | .0676 | .0593 | .88 |
| Data 16× | .0710 | .0636 | .90 |
| J = 1, 600k | .0592 | .0581 | .98 |
| J = 1, data 16× | .0710 | .0702 | .99 |
| **J = .5 + field tetap −log 5 pada skor `y`**, 600k | .0607 | .0579 | .95 |
| J = .5 + field tetap, data 4× | .0684 | .0676 | .99 |

- [Inferens] Jurang datang daripada dua sumber yang sama besar. **Pertama, peraturan lr aku:** toleransi AUC .005 ialah kira-kira 10% daripada gain, jadi ia memilih lr .4 walaupun .8 lebih baik (nisbah .76 → .85). Dengan lr terbaik pun, Langkah 1 masih di bawah .90.
- [Inferens] **Kedua, field `y` yang hilang** (pada lr .8 yang sama: .85 → .95): reka bentuk memusatkan `y` pada 50:50, tetapi 5 daripada 6 pasangan ialah negatif. Setiap dimensi hanya boleh menolak skor turun paling banyak `log(1 − tanh .5) = −.62`, jadi model menggunakan banyak dimensi untuk satu offset yang sama. Offset dengan tanda salah memburukkan gain (.0327). Pada run yang gagal, hanya kira-kira 10% field tepu, jadi ketepuan bukan sebab yang ditunjukkan.
- [Inferens] Field tetap pada `y` ialah pembaikan yang lebih murah daripada J = 1, kerana J kecil lebih mudah disampel. Ia satu field pada satu spin; graf dan coupling tidak berubah.
- Versi awal nota ini menyatakan lr bukan punca utama. Itu salah, dan dibetulkan selepas [semakan critic](W2E_SPIN_SGNS_CRITIC.md) yang aku ulang sendiri (`diagnose_critic_check.json`).

## Batas

- Gain kecil secara mutlak: Word2Vec sendiri hanya AUC .551 (D = 8, 1,000 perkataan, konteks dipadankan mengikut kekerapan).
- Nisbah diagnosis dipilih selepas melihat DEV. TEST ini sudah digunakan sekali; ujian ulang memerlukan artikel baharu.
- Word2Vec diverge pada lr .4 dan .8 dalam grid (NaN, direkod sebagai AUC 0 dalam `lr_choice.json`). Optimumnya, .2, berada di dalam grid.
- J = 0 ialah kawalan yang lemah: gradientnya sifar, jadi ia sama dengan lengan rawak.
- Tiada bukti tentang Langkah 2, susunan Z1, kelajuan atau tenaga.
- Dengan `y` ditetapkan, setiap dimensi terpisah, jadi CPU boleh mengira model ini dengan tepat.

## Cadangan v2 (belum dibekukan, menunggu keputusan pengguna)

1. Field tetap `−(log 5)/2` pada `y`, J kekal .5. Word2Vec mendapat offset skor yang sama.
2. lr dipilih ikut AUC DEV tertinggi, purata 3 seed.
3. Kekalkan lengan Ising tanpa offset, dan tambah kawalan konteks yang dikocok.
4. Ulang semakan THRML Langkah 0 dengan offset.
5. TEST lebih besar daripada artikel WikiText-103 yang tiada dalam WikiText-2, dengan tajuk holdout dan PW-EVAL ditapis. WikiText-103 pernah melatih v1, jadi ia bukan data yang tidak pernah dilihat projek.

Teruskan ke Langkah 2 hanya jika Langkah 1 v2 lulus.
