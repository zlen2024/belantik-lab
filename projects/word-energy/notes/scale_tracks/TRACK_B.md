# Track B: peraturan pembelajaran dan estimator

26 Disember 2026. Model: Claude Opus 5.6. DEV lama v1 sahaja; DEV/TEST baharu tidak dibuka. Simulator, bukan chip. Tiada latihan THRML penuh dijalankan.

## Verdict
**Kekalkan peraturan r × (E_on − E_off), tukar cara mengambil sampelnya.** Anggaran noise tepat hampir sama dengan jadual 1024/512/128, dengan 3.6× kurang kemas kini spin [tepat, D = 8]. Dalam surrogate, bajet yang dijimatkan paling berbaloi dibelanjakan pada **lebih banyak pasangan**, bukan lebih banyak sampel setiap pasangan. Peraturan dua fasa, covariance dan satu y setiap pasangan semuanya lebih teruk.

## Empat perubahan (semua tidak bias bagi peraturan yang sama)
1. **Edge terus dalam fasa +1.** Hub sudah diketahui, jadi medium s–a–t (1.344 + 1.344) tidak perlu. Pada 5 site yang sama: s–a membawa J = 1 dengan field (h, g), dan t–b membawa J = 1 dengan field (g, h). c, s–b, t–a dimatikan. Setiap pasangan spin bertaburan tepat ∝ exp(J s t + h s + g t), jadi ada **dua replica bebas**. Rantai dua keadaan memberi λ = Δσ_s·Δσ_t dan inflation (1+λ)/(1−λ) ≤ 3.76, lawan kira-kira 8 bagi medium.
2. **Lebih sampel untuk positif.** Noise fasa +1 ∝ r²/n, jadi n optimum ∝ |r|. Min r²: positif .66, negatif .030. Nisbah 4:1 mengikut label sahaja mendapat hampir semua faedah (1.73× daripada maksimum 1.84×). Label diketahui lebih awal, jadi tiada bias.
3. **Fasa −1 dikongsi setiap perkataan.** Tanpa coupling, E_off[s] bergantung pada field perkataan itu sahaja. Satu rantai setiap perkataan setiap batch; semua pasangannya berkongsi. Noise yang tinggal ∝ (Σr)², dan Σr hampir sifar bagi perkataan tengah (1 positif lawan 5 negatif).
4. **Fasa bebas tidak diubah.** Ia kini kos terbesar (66%) dan noise terbesar.

## Ukuran noise
Noise/signal = kuasa noise gradient ÷ kuasa gradient. [tepat] = transfer matrix atas embedding terlatih gradient tepat, 12 batch; varians P̄ ialah pemalar terukur. Kos = kemas kini spin setiap pasangan.

| Estimator, D = 8 | noise/signal [tepat] | kos |
|---|---|---|
| Sekarang 512/128/64 | .361 | 21,784 |
| Sekarang 1024/512/128 | .157 | 46,104 |
| **Baharu, on 256 (pos) / 64 (neg), off 256 setiap perkataan, bebas 128** | **.164** | **12,856** |
| Baharu, on 128/32, off 256, bebas 64 | .331 | 8,504 |
| Satu y setiap pasangan (bukan r purata) | 1.34 | 6,500 |

Pada D = 32: baharu .072 pada 52,576, lawan .068 pada 185,568 (3.5× kurang).

| Semakan THRML | slope | noise/signal | s/langkah (128 positif) |
|---|---|---|---|
| Fasa +1 baharu, D = 8, S = 64 | .9994 ± .0005 | inflation 2.74 | |
| Fasa +1 baharu, D = 32, S = 64 | 1.0001 ± .0003 | inflation 2.19 | |
| Gradient baharu 256/64/256/128, D = 8 | 1.0013 ± .0024 | .201 | .56 |
| Gradient lama 1024/512/128, D = 8 | .9997 ± .0036 | .176 | 1.73 |
| Gradient baharu, D = 32 (32 positif, 8 ulangan) | 1.0150 ± .0045 | .102 | .85 |

- J = 0, D = 8: beza on − off ialah .019 rms (isyarat pada J = 1: .311), iaitu sebesar noise yang dijangka. Kawalan J = 0 pada **latihan** belum dijalankan.
- Slope D = 32 ialah 1.015: dalam had ±.03, tetapi 3 ralat piawai dari 1. Fasa +1 tidak bias, jadi bias P̄ fasa bebas ialah punca yang mungkin [inferens].
- Fasa +1 pada D = 32 dengan varians tepat: 192 pasangan rawak × 64 ulangan, rms z 1.007, min z .007. Warm-up 8 tidak meninggalkan bias yang dapat diukur.

## Surrogate latihan (gradient tepat + noise Gaussian; bukan latihan spin)
Gain DEV lama, lr terbaik. D = 8: seed 0–2. D = 32: seed 0–1. Nisbah kepada lengan tepat dan Word2Vec **dengan data yang sama**.

| D, pasangan positif | Lengan | Gain | /tepat | /W2V | Kos setiap 600k, lawan 1024 |
|---|---|---|---|---|---|
| 8, 600k | Word2Vec / tepat | .0610 / .0594 | | | |
| | lama 512/128/64 | .0546 | .92 | .90 | .47 |
| | lama 1024/512/128 | .0578 | .97 | .95 | 1 |
| | **baharu 256/64/256/128** | .0568 | .96 | .93 | **.28** |
| | baharu 384/96/256/256 | .0582 | .98 | .95 | .43 |
| | baharu 128/32/256/64 | .0542 | .91 | .89 | .18 |
| | satu y | .0451 | .76 | .74 | .14 |
| 8, 1.2M | Word2Vec / tepat | .0683 / .0667 | | | |
| | **baharu 128/32/256/64** | **.0647** | **.97** | **.95** | **.37** (jumlah) |
| | baharu 64/16/128/64 | .0636 | .95 | .93 | .31 (jumlah) |
| | baharu 256/64/256/128 | .0644 | .97 | .94 | .56 (jumlah) |
| 32, 600k | Word2Vec / tepat | .0665 / .0650 | | | |
| | lama 1024/512/128 | .0628 | .97 | .94 | 1 |
| | baharu 256/64/256/128 | .0616 | .95 | .93 | .28 |
| | baharu 128/32/256/64 | .0606 | .93 | .91 | .19 |

Grid lr: Word2Vec {.07, .1, .14, .2} pada D = 8 (1.2M) dan D = 32, {.14, .2} pada D = 8 (600k; terbaik di hujung .2). Tepat dan 128/32: {.2, .28, .4} pada D = 8 (1.2M) dan D = 32. Lengan lain hanya dua lr.

**Sampel atau pasangan?** Dengan lr ∝ 1/bilangan pasangan, noise terkumpul ∝ 1/(pasangan × sampel), jadi jumlah kemas kini yang penting. Surrogate setuju: 600k × 12.9k dan 1.2M × 7.2k memberi .96 dan .95 daripada lengan tepat masing-masing. Gain mutlak naik kerana data bertambah, dan Word2Vec juga naik, jadi ia mesti diberi 1.2M juga. Hadnya ialah warm-up bebas 64, yang dibayar bagi setiap pasangan.
Beza antara jadual yang berjarak kurang daripada kira-kira .002 ialah seri: sebaran antara seed ialah .002–.005.

## Peraturan yang ditolak
- **Dua fasa (contrastive, gradient tepat −log P(y = label)).** E_bebas[s] − E_label[s] = (P_b − label)(E_on − E_off): tidak bias, tetapi bagi ralat *sendiri*, bukan ralat bersama. Noise setiap fasa tidak didarab r. Walaupun dengan sampel bebas sempurna, ia memerlukan ~780 sampel **bebas** setiap fasa untuk menyamai jadual 1024, sedangkan tau hub fasa bebas ialah 27.
- **Covariance dalam rantai bebas.** Cov(y, s)/(P(1−P)) = E_on − E_off: konsisten. Noise/signal ≥ 62/n dengan sampel bebas, iaitu ~400 sampel bebas untuk .157.
- **Satu y (r̂ = y − label).** Tidak bias dan boleh melangkau kira-kira 72% pasangan [kiraan pada P = 1/6], tetapi noise r terlalu besar. Pada 1.2M: .0568 (/tepat .85).
- **Langkau pasangan |r| kecil.** Tidak bias hanya jika diberi pemberat 1/p. Faedah tambahan atas perubahan 2 paling banyak 1.84/1.73 = 6%. Tidak berbaloi.
- **Kongsi pasangan berulang.** 1,498 daripada 1,536 pasangan setiap batch adalah unik; faedah ~2%.
- **Persistent chain.** Field berubah dan pasangan jarang berulang; warm-up fasa +1 cuma 8, jadi tiada yang boleh dijimatkan.
- **Tidak dikira sebagai kaedah spin:** E[s | t] = tanh(h + Jt) atau E_on daripada sampel bebas × (1 + T s t). Host yang mengira coupling atau tanh.

## Resipi terbaik
Fail sedia: `.tmp/tracks/B/train_b.py` (memakai `fast.py`; hanya 24 langkah pertama diuji).
`--D 8 --lr .28 --seed 0 --positives 1200000 --on 128 32 --off 256 --free 64`; warm-up on 8, bebas 64; K = .5, J = 1, batch 256, lr menurun linear.
Jika 600k mesti dikekalkan: `--positives 600000 --on 256 64 --off 256 --free 128 --lr .28`.
- Ramalan: .97 daripada tepat dan .95 daripada Word2Vec (1.2M); .96 dan .93 (600k).
- Masa pada laptop yang sibuk: ~.85 s × 4,687 = **66 minit** (1.2M); ~1.35 s × 2,343 = **53 minit** (600k). Jadual lama ketika sama sibuk: ~2.8 s × 2,343 = 109 minit.
- `fast.py` menyampel fasa −1 bagi semua 1,000 perkataan (bentuk tetap untuk jit): ~1,600 kemas kini setiap pasangan lebih daripada jadual kos di atas.

## Graf, Z1 dan peranan host
- Fasa bebas: graf asal, degree ≤ 10, dua warna. Fasa +1: s–a dan t–b ialah edge gadget sedia ada; degree aktif 1; dua warna; tiada site atau edge baharu. Field g diprogram pada site a, dan h pada site b. Penempatan tidak berubah, jadi sijil lama masih terpakai [inferens; `certificate` tidak dijalankan semula].
- Host: mempurata hub, r = P̄ − label, mendarab r dengan beza momen, mempurata replica, menghantar momen −1 kepada semua pasangan perkataan itu, menulis field.

## Risiko
- Surrogate menganggap noise Gaussian dan bebas antara dimensi. Semak silang seed 0, jadual 512: surrogate .888, THRML sebenar .89.
- Noise THRML gradient baharu ialah 14% lebih tinggi daripada yang lama (.201 lawan .176); formula meramalkan 4%.
- Coupling dalam fasa +1 kini satu edge biasa. Suis tiga spin hanya diuji oleh fasa bebas, jadi dakwaan "suis dilatih" bergantung pada P̄ sahaja.

## Apa yang menyangkal resipi ini
Satu latihan THRML penuh (seed 0, 1.2M) memberi < .90 daripada lengan tepat 1.2M pada DEV lama; atau latihan J = 0 memberi |gain| > .01.
