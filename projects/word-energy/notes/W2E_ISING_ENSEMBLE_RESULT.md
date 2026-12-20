# E1 — Independent Ising ensemble result

Tarikh 20 Disember 2026. Protokol beku `notes/W2E_ISING_ENSEMBLE_PROTOCOL.md`, commit `4eb43a8`. Verdict gate dev **FAIL (near parity)**.

## Tujuan dan pelaksanaan

[Inferens] Untuk menguji cadangan Astra selepas D1, tiga Word2Vec d300 yang dilatih secara bebas ditukar kepada 900 medan spin Ising, supaya model akhir menyimpan energy parameters sahaja. Hipotesis utama ialah ensemble meningkatkan retrieval dan transformasi Ising mengekalkan rankingnya. Reka bentuk independent spin ini tidak mempunyai selector atau coupling yang boleh membentuk beberapa basin berinteraksi.

[Ukur] Seed 17 ialah checkpoint Word2Vec asal. Seed 29 dan 43 masing-masing dilatih lima epoch menerusi Gensim 4.4.0, CPU Modal 8-vCPU per job dengan enam workers. Dua job berjalan serentak, 917.37 dan 761.05 saat masing-masing (15m17s / 12m41s), tidak termasuk staging. Corpus 80,315,054 token train-only, SHA `47846968d0b6633b3605933e42b646f6da544f441b8dcb7788eae04dc9a1175d`, vocab Gensim 158,796 bagi kedua-dua seed, 401,623,720 token observed bagi setiap run. Saiz intersection 149,459 daripada 150,000 vocab projek; 541 perkataan OOV. Tiada panel atau gold dalam training. Kos bil sebenar tidak diukur.

[Lean] Per p-bit, `h = log(cos(t)/sin(t))` dengan `t = pi/4 - x/4`. Kebarangkalian Boltzmann spin +1 ialah `cos²(t)`. BC bagi dua coordinate ialah `cos((x-y)/4)`. Lean 4.36.0, `cd theory; lake env lean W2EIsingEnsemble.lean`, exit 0. Lima theorems `spin_probability`, `spin_affinity`, `coordinate_affinity`, `encoded_angle`, `stride_no_neighbor` hanya menggunakan aksiom standard `propext`, `Classical.choice`, `Quot.sound`. Tiada `sorryAx`. Identity bagi program independent dimensi N ialah hasil darab BC setiap spin; log-affinity dijumlahkan. Formula `atanh(sin(x/2))` dan log ratio setara secara matematik, disemak numerik pada 1,001 koordinat. Skop Lean adalah persamaan scalar dan batas geometri, bukan ranking float32, generalisasi atau cip fizikal.

[Ukur] Fixture enumerasi enam spin sepadan dengan formula log partition hingga ralat 8.74e-16; trig/float32 error 2.38e-9. GPU/CPU rank parity lulus pada ketiga-tiga probe tanpa gold.

## Keputusan beku (60 anchor dev)

| Model | MRR@10 | Hit@10 |
|---|---:|---:|
| D1 sebelum ini, joint | .15488095 | 16 |
| A0 sebelum ini, joint | .16027778 | 16 |
| Word2Vec seed 17 (target) | .18156746 | 20 |
| Word2Vec seed 29 | .16407407 | 18 |
| Word2Vec seed 43 | .16721561 | 19 |
| Mean cosine ensemble (3 members) | .18105820 | 21 |
| E1 independent Ising (900 p-bits) | .18105820 | 21 |

[Ukur] Top-10 ranked lists Ising dan mean cosine ensemble sama tepat **60/60 anchor**. Seed 17 MRR replay sama tepat pada semua 60 anchor. Ising − Word2Vec asal = −.00050926, paired 95% CI [−.012893,+.008989] (47 clusters, 20,000 draws). Ising − ensemble = 0, CI [0,0] pada panel ini. Ising memenuhi syarat ≥20 hits, tetapi gagal syarat MRR strictly > .18156746; satu daripada 60 anchor tambahan mempunyai sekurang-kurangnya satu hit. Perbandingan dengan A0 +.02078042 dan D1 +.02617725 secara deskriptif; tiada dakwaan superioriti umum.

[Inferens] Ini menunjukkan bahawa pemetaan Ising dapat mengekalkan kekuatan ensemble pada panel ini. Dua seed baharu lebih lemah daripada seed asal apabila berdiri sendiri; ensemble memperbaiki hit count tetapi MRR lebih rendah sebanyak .00051 daripada sasaran. Keputusan praktikal sangat hampir, dan CI tidak menunjukkan perbezaan yang boleh dipercayai. Kelebihan Ising sendiri tidak diuji melalui reka bentuk teacher-derived ini. Ensemble menggunakan 900 medan per token berbanding 300 dimensi satu Word2Vec, kapasiti serta kos latihan berbeza. Jangan pilih seed berdasarkan skor dev.

## Standalone checkpoint dan Z1

[Ukur] `experiments/w2e/ising_ensemble_v1/student.npz` SHA `e73f5a7d3c19fac0ac25fcbbc3be9438c4e30026fa48837f9ce889e2bb211f08`, 538,650,740 bytes, keys `ids` dan `fields`, fields float32 shape 149459 x 900. Julat medan global [-.16104,.16524]. Tiada Word2Vec vectors, teacher lists, selector atau coupling. `word_energy/w2e/ising_ensemble.py` menyediakan exact `affinity`, `rank_fields` dan `layout`; `scripts/w2e_ising_ensemble_standalone.py` menggunakan checkpoint bersama vocab dan graph sahaja. Contoh spring memberikan autumn, summer, winter pada tiga pertama.

[Lean/Ukur] Susun 900 spin pada grid 30x30 stride 5, span 146x146. Semua Z1 ideal offsets mempunyai magnitud coordinate <=4, jadi tiada tepi dalam set tapak yang digunakan. `stride_no_neighbor` formalizes isolation; kod mengesahkan keseluruhan 900-coordinate certificate. Darjah digunakan 0, satu block bebas. Program boleh dipecahkan kepada tiga 300-spin program kerana log partition additive. Julat bias fizikal, pemetaan grid/sempadan, isolasi tapak yang tidak digunakan, readout dan flashing perlu disahkan backend sebenar.

[Ukur] Ujian post hoc THRML menggunakan bias-only `FactorSamplingProgram` dalam satu block (wrapper IsingEBM tidak menyokong senarai edge kosong; faktor unary langsung mempunyai tenaga yang sama). Ujian penuh 900 spin, pair bank/money, 8 titik thermodynamic integration, 8 chains, 32 warmup, 1,024 sampel per point. Classical exact joint score −.11927440, THRML estimate −.11708531, chain SE .00380928 (tidak termasuk quadrature error). Ia menggunakan model standalone tanpa teacher. Tiada pengukuran cip fizikal, full-vocabulary sampled ranking atau latency inferens Z1.

## Rekod

- Modal app `ap-44mIoUP5xwe3YauNIrKt5z`; seed29 `fc-01MA8GZBHYCJZQRAD8T3C7JG3Q`, seed43 `fc-01MA8GZC87TRKZEE4VQ4SK8DPW`; ranking student `fc-01MA8HWD9VCQFKMNC0FV9VG3A7`, teachers `fc-01MA8HWE0N38PJNVP0MTVP93P1`.
- Training/classical MLflow `9e22ab13a9734427b9134efb28d18dd4`. THRML standalone `42f7ea2ca2ce474aa63689d0715550f3`.
- Local directory `experiments/w2e/ising_ensemble_v1/`: `seed29_done.json`, `seed43_done.json`, `manifest.json`, rank artifacts, `evaluation.json`, `student.npz`, `graph.json`, `standalone_fixture.json`. Modal volume `word2energy-wt103-scale` path `/ising_ensemble_v1/` preserves both new teacher vectors and student. No HF upload or push.

## Conclusion and bounded next action

[Inferens] The E1 encoding is now a useful near-parity energy reference. Its semantic performance is inherited from the trained ensemble. A next experiment could separately test whether a direct joint-energy contrastive objective, initialized from E1 and using only corpus contexts, yields an improvement beyond equal cosine ensemble on a newly frozen comparison panel. Before training, fix the gradient, controls, exposure, topology and evaluation protocol. E1 is complete; no parameter changes were made using its dev result.
