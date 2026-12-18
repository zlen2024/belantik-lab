# Ablation selector Word2Energy 128

Satu seed 17 pada Modal L4. Gunakan staged WT103 train yang sama dengan J0 128, 69,644,288 pasangan positif daripada lima pass, negatif RNG yang sama, SGD, dimensi 128 pada daun dan panel WordNet tempatan yang sama. Bidang daun bermula pada nilai yang sama. Varian menambah 21 selector enam daun dengan coupling awal Gaussian berskala .08 dan medan selector awal sifar. Dua daun selebihnya bebas.

Skor latihan menggunakan partition tepat dengan empat konfigurasi dua selector bagi setiap blok. Penilaian Hellinger menggunakan marginal 64 keadaan daun dalam setiap blok, selepas selector diintegrasikan. Apabila coupling selector sifar, skor dan Hellinger kembali kepada J0 walaupun medan selector bukan sifar. Fixture float64 membandingkan juga coupling bukan sifar dengan enumerasi 14 spin.

Kriteria utama ialah MRR@10 pada panel beku dan beza berpasangan daripada J0 128, 0.12076058. Laporkan anggaran, had bootstrap dan Hit@10. Word2Vec 300 pada 0.18156746 ialah rujukan. Run satu seed memberi diagnostik awal.

Satu fungsi had 45 minit pada L4 dan dua CPU dengan RAM 8 GiB. Anggaran compute nominal pada had masa penuh USD .68. Simpan checkpoint setiap pass. Fixture scripts/w2e_z1_layout.py mengesahkan susunan ideal penuh 298 tapak, 380 edge, darjah maksimum 6 dan kotak 80 × 36. Lean membuktikan geometri per blok dalam W2EZ1Layout.lean. App Modal ap-iQqYThKC1jm25z1pqWPaBa.

Semakan CPU sebelum submit: ralat maks coupling sifar 1.19e-15, ralat enumerasi coupling aktif 6.72e-15, dan kesetaraan Hellinger marginal pada fixture. Ujian autodiff, SGD dan checkpoint untuk dua pass sintetik lulus.

Semakan pada NVIDIA L4 sebelum optimizer: ralat coupling sifar 1.11e-15 dan ralat enumerasi coupling aktif 6.44e-15. Function call fc-01MA1CFA8WVBM6N498BFEEAA3X.

## Keputusan

Lima pass selesai di L4 dalam 191.85 saat latihan yang dilapor. Kiraan pasangan setiap pass dan jumlah 69,644,288 semuanya sepadan dengan baseline bebas. MLflow run 0b067030b4bf4f469b51bb06818677c7.

| Model | MRR@10 | Anchor dengan sinonim dalam top 10 |
|---|---:|---:|
| Word2Energy 128 dengan selector | 0.12115079 | 13/60 |
| Word2Energy 128 bebas | 0.12076058 | 14/60 |
| Word2Vec 300 | 0.18156746 | 20/60 |

Beza selector tolak bebas ialah +0.000390, dengan had bootstrap kluster L95 −0.008503 dan U95 +0.007214. Beza selector tolak Word2Vec ialah −0.060417, dengan L95 −0.121429 dan U95 +0.007026. Satu seed ini memberi bukti agnostik tentang manfaat selector. Point estimate naik sedikit tetapi jurang dengan Word2Vec hampir sama.
