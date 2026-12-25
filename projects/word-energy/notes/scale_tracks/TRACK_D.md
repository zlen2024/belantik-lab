# Track D: optimiser yang tahan noise

26 Disember 2026. Semua angka gain di sini ialah **surrogate** (gradient tepat + noise Gaussian), kecuali yang ditanda THRML. Tiada latihan spin dijalankan oleh track ini.

**Verdict: optimiser sahaja tidak menutup jurang sampel / tepat.** Resipi terbaik (lr ikut kekerapan perkataan + penurunan lr punca kuasa dua) menaikkan gain semua lengan 2–6%, termasuk Word2Vec, jadi nisbahnya hampir tidak berubah. Lebih banyak sampel (1024/512/128) masih lebih berkesan pada D = 8.

## Kaedah
- D = 8 dan 32, K = .5, J = 1, 600k pasangan positif, batch 256. Noise: on-phase 8.6/S, off-phase 1/S, P̄ sd .11·√(128/S) (D = 8) dan .125·√(32/S) (D = 32).
- DEV v1 lama dibahagi dua (baris genap dan ganjil, 10 negatif); angka = purata dua bahagian itu. Bukan set bebas daripada pemilihan.
- Resipi dan lr dipilih pada seed 0–1. Seed 2 dijalankan selepas itu dengan lr yang sudah dipilih. Lengan sampel D = 8 memakai 2–3 noise key setiap seed.
- Noise antara run (seed × noise key) sd kira-kira .001–.0025. Beza < .002 daripada satu atau dua run tidak bermakna. Ralat nisbah kira-kira ±.015 [anggaran].
- Padanan dengan THRML: surrogate 512/128/64 seed 0, lr .4 = .0525 (3 noise key); THRML sebenar .0535 (DEV penuh, jadi cara skor berbeza sedikit).
- Bilangan pilihan: 26 tetapan pada lengan sampel D = 8 (40 gabungan dengan lr), tambah 6 cara averaging pada run yang sama. 244 run keseluruhan.

## Resipi terbaik ("FP")
- lr perkataan w = lr · max(n_w, .05)^(−.5). n_w = kekerapan w dalam pasangan FIT dibahagi purata kekerapan, dikira berasingan bagi jadual tengah dan konteks. Pengganda jatuh antara .23 dan 2.27.
- lr(t) = lr · (1 − t/T)^.5, bukan linear.
- SGD biasa, tanpa momentum, averaging, clipping atau decay; init sd .1; batch 256; sampel malar sepanjang latihan.
- lr: sampel .28 (D = 8), .2 (D = 32); tepat .28 / .2; Word2Vec .14 / .1.

## Hasil utama (purata 3 seed, lr terbaik setiap lengan)

| D, jadual | Optimiser | Sampel | Tepat | Word2Vec | Sampel/tepat | Sampel/Word2Vec |
|---|---|---|---|---|---|---|
| 8, 512/128/64 | asal | .0520 | .0571 | .0592 | .91 | .88 |
| 8, 512/128/64 | FP | .0542 | .0597 | .0606 | .91 | .90 |
| 8, 1024/512/128 | asal | .0557 | .0571 | .0592 | .98 | .94 |
| 8, 1024/512/128 | FP | .0571 | .0597 | .0606 | .96 | .94 |
| 32, 512/128/64 | asal | .0578 | .0623 | .0637 | .93 | .91 |
| 32, 512/128/64 | FP | .0610 | .0657 | .0665 | .93 | .92 |

- FP menaikkan lengan sampel pada ketiga-tiga seed: +.0022 (D = 8) dan +.0032 (D = 32).
- Word2Vec D = 8 lebih baik lagi dengan lr ikut kekerapan dan penurunan linear (.0613, lr .2). Terhadap baseline itu, FP 512/128/64 ialah **.88** dan FP 1024/512/128 ialah .93.
- FP lawan Word2Vec *asal* memberi .92 (D = 8) dan .96 (D = 32). Itu **bukan** perbandingan adil dan tidak patut dilaporkan sebagai pencapaian.

## Pilihan lain (lengan sampel D = 8, 512/128/64; asal = .052)

| Pilihan | Gain | Run | Bacaan |
|---|---|---|---|
| lr ikut kekerapan ^−.25 / ^−.5 sahaja | .054 / .055 | 3 / 3 | membantu; Word2Vec turut naik |
| (1 − u)^.5 sahaja | .053 | 3 | mungkin membantu sedikit |
| cosine / (1 − u)² | .051 / .048 | 2 / 2 | tidak membantu / lebih buruk |
| lr malar .2 + tail average atau EMA | .052 | 2 | seri: penurunan lr sudah berfungsi sebagai averaging |
| tail average atas lr linear | ≤ asal | 2–6 | tidak membantu |
| momentum .9 / .99 | .052 / .047 | 1 / 1 | tiada bukti membantu / lebih buruk |
| Adagrad setiap perkataan, kuasa .25 / .5 | .048 / .029 | 1 / 1 | lr di hujung grid; belum dicari sepenuhnya |
| clipping norm .3 / .15 | .009 / .005 | 1 / 1 | merosakkan: positif dipotong lebih daripada negatif [tafsiran] |
| decay 3e-4 / 1e-3 | .054 / .055 | 1 / 1 | dalam julat noise |
| init .05 / .2 / .3 | .054 | 1 | dalam julat noise |
| batch 64 / 1024 | .050 / .049 | 1 / 1 | tiada bukti membantu |
| sampel sikit awal, banyak akhir (.2→1.8×) | .048 | 3 | **lebih buruk** |
| sampel banyak awal, sikit akhir | .052 | 3 | seri; bersama FP .052, lebih rendah daripada FP malar .054 |
| 3× sampel terkunci untuk pasangan positif, kos sama | .053 | 1 | belum jelas |
| warm-up lr 10% | .051 | 1 | tiada bukti membantu |

Baris dengan satu run hanya menapis: seed 0, noise key 0, dan optimiser asal pada key yang sama kebetulan tinggi (.055, lawan .0525 purata 3 key). Jadi .054–.055 bagi decay dan init bukan peningkatan. Baris itu tidak membuktikan pilihan gagal atau berjaya.

**Punca noise (D = 8, lr asal .4, 2 seed, 1 noise key).** Tepat .0573. Noise P̄ sahaja (64 sampel) .0534; P̄ sahaja (128) .0558; momen on sahaja .0558; momen off sahaja .0566; kedua-dua momen tanpa noise P̄ .0557. Jadi pada 512/128/64, noise P̄ sekurang-kurangnya sama penting dengan momen on. Menambah sampel bebas 64 → 128 ialah langkah murah pertama; gabungan 512/128/128 belum diuji.

## Kos, graf dan Z1
- Degree, dua warna, bilangan spin dan susunan Z1: tiada perubahan. FP hanya kerja host CPU: satu darab skalar setiap perkataan.
- Sweep setiap pasangan (warm-up termasuk): 512/128/64 = 801; 1024/512/128 = 1,761, iaitu kira-kira 2.2×. FP tidak menambah sweep.
- Masa THRML yang direkodkan untuk 512/128/64 D = 8: kira-kira 2,600 s dengan laptop dikongsi.

## Config untuk THRML (belum dijalankan)
Dalam `train.step`, darab lr dengan `m[0][w_][:, None]` dan `m[1][c_][:, None]`, dengan `m[i] = max(bincount(fit[:, i], minlength=V) / len(fit) * V, .05) ** -.5`, dan tukar `lrs` kepada `lr * sqrt(1 - t/T)`. Lari S = 1024/512/128, lr .28, D = 8, seed 0–1. Ramalan surrogate: gain ≈ .057. Lengan tepat (.28) dan Word2Vec (.14, serta kekerapan sahaja + linear lr .2) mesti dilatih semula dengan perubahan sama.

## Risiko
- Noise surrogate ialah Gaussian, bebas antara spin, dengan inflasi malar 8.6. Dalam sampler sebenar inflasi bergantung pada field, dan s dan t berkorelasi. Bias warm-up tidak dimasukkan.
- D = 32 tiada padanan THRML; satu noise key setiap seed.
- DEV lama sudah banyak kali dilihat, dan seed 2 dinilai pada DEV yang sama.
- Kelebihan FP mungkin khusus kepada V = 1000 dan 600k pasangan, kerana banyak perkataan jarang belum cukup dilatih [tafsiran].

## Apa yang menyangkalnya
- FP dengan THRML, D = 8, 1024/512/128, dua seed: gain tidak melebihi optimiser asal pada kedua-dua seed.
- Verdict "optimiser tidak mengubah nisbah" tersangkal jika FP menaikkan sampel / tepat ≥ .03 dalam THRML, dengan lengan tepat turut memakai FP.

Skrip dan data: `.tmp/tracks/D/` (`opt.py`, `tab.py`, `r0.jsonl`, `r1.jsonl`, `r4.jsonl`).
