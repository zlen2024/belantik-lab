# Handover kepada Claude: Word2Energy v4 dan benchmark similarity

## Matlamat pengguna

Pengguna mahu Claude mengambil alih penyelidikan dan scaling **Word2Energy v4**, dengan sasaran bercita-cita tinggi untuk mengatasi Word2Vec dan keputusan Gaussian dalam sembilan benchmark di bawah. Sasaran itu ialah hipotesis untuk diuji, **bukan keputusan yang telah dicapai atau jaminan bahawa semua benchmark dapat dikalahkan**. Projek juga menyasarkan laluan ke perkakasan probabilistic seperti Extropic Z1; kekalkan model yang boleh berfungsi sendiri selepas latihan dan nyatakan syarat hardware secara jujur.

Ini ialah handover, bukan arahan untuk mengubah keputusan beku atau menganggap keputusan eksploratori sebagai ujian buta. Mulakan dengan membaca `../../AGENT.md` dari root workspace dan arahan projek yang terpakai; semua path selebihnya dalam dokumen ini relatif kepada `projects/word-energy/`. Semak keadaan repo, persekitaran, batas kos dan fail sebenar sebelum menjalankan kerja. **Jangan padam atau overwrite** checkpoint, keputusan, kerja tidak dijejak atau fail pengguna.

## Keputusan terkini: sembilan benchmark

[Ukur] Ini ialah satu penilaian eksploratori checkpoint v3 yang diterbitkan. Skor ialah **100 × Spearman rank correlation**, lebih tinggi lebih baik; ia bukan accuracy dan tidak sama dengan MRR@10. Word2Energy dan SGNS tempatan dibanding pada pasangan yang sama dalam setiap baris. Nilai paper disalin daripada Figure 5 [Vilnis dan McCallum (2015)](https://arxiv.org/pdf/1412.6623), bukan run semula. `Gaussian best` memilih konfigurasi terbaik berasingan untuk setiap dataset, jadi lajur itu bukan satu model tetap.

| Benchmark | W2E v3 | SGNS tempatan 300D | Paper SG 50D | Gaussian terbaik 50D | Pasangan bersama / jumlah |
|---|---:|---:|---:|---:|---:|
| SimLex | 38.52 | 36.28 | 29.39 | 32.23 | 996/999 |
| WordSim | 38.83 | 69.35 | 59.89 | 65.49 | 353/353 |
| WordSim-S | 52.13 | 75.97 | 69.86 | 76.15 | 203/203 |
| WordSim-R | 24.94 | 62.42 | 53.03 | 58.96 | 252/252 |
| MEN | 51.97 | 70.89 | 70.27 | 71.31 | 3000/3000 |
| MC | 67.92 | 78.65 | 63.96 | 70.41 | 30/30 |
| RG | 61.34 | 73.53 | 70.01 | 77.00 | 65/65 |
| YP | 40.69 | 46.83 | 39.34 | 42.55 | 126/130 |
| Rel-122 | 48.19 | 59.61 | 49.14 | 53.74 | 100/122 |

[Inferens] Corak itu konsisten dengan v3 lebih lemah pada **relatedness** berbanding SGNS tempatan, khususnya WordSim-R dan MEN. Itu petunjuk untuk disiasat, bukan bukti tunggal tentang punca kelemahan. SimLex meningkat secara deskriptif berbanding SGNS tempatan; ketidakpastian paired belum dihitung. MC dan RG sangat kecil. WordSim, WordSim-S dan WordSim-R bertindih, begitu juga MC dan RG: jangan anggap sembilan baris sebagai sembilan ujian bebas.

[Ukur] `Word2Energy v3`: 149,459 word types, 900 unary Ising fields, pairwise `J=0`, exact log Bhattacharyya affinity; semakin hampir kepada sifar, semakin tinggi similarity. Checkpoint mengandungi field yang telah dikompil; Qwen, RoBERTa dan residual map tidak diperlukan pada inference. v3 berasaskan RoBERTa2Static dan distillation ranking Qwen2.5-7B; latihan klasik pada GPU. SGNS tempatan ialah 300D input vectors dengan cosine, dilatih pada WikiText-103. Paper menggunakan corpus, dimensi dan kemungkinan coverage yang lain. Oleh itu jadual ini **bukan perbandingan architecture terkawal**.

[Ukur] Benchmark lexical entailment berarah `dog → animal` **belum dijalankan**. Readout log-BC v3 adalah simetri dan tidak sendiri membezakan arah. Jika kajian entailment ditambah, ia memerlukan definisi score berarah yang sah, data dan protokol berasingan; pilih threshold pada validation, bukan test, dan jangan labelkan hasil sebagai dihasilkan di Z1 tanpa bukti backend.

## Mulakan dengan fail ini

### Keputusan, evaluator dan model

1. `notes/W2E_GAUSSIAN_SIMILARITY_BENCHMARK.md` — laporan keputusan semasa dan caveat.
2. `experiments/gaussian_benchmark/results.json` — keputusan penuh, coverage, SHA-256 checkpoint/dataset dan URL sumber. `experiments/gaussian_benchmark/data/` menyimpan set yang dimuat turun; `experiments/wordsim353_source.tsv` ialah WordSim penuh. Jangan anggap semua sumber berlesen untuk redistribution tanpa semakan lesen.
3. `scripts/benchmark_gaussian_comparison.py` — evaluator; dari root projek jalankan `.venv/Scripts/python.exe scripts/benchmark_gaussian_comparison.py`. Perhatikan bahawa ia menulis semula `results.json`: **buat salinan bertarikh atau tukar laluan output sebelum menjalankan semula**, supaya rekod asal terpelihara. Semak independently formula, input parsing, tie handling, counts, SHA dan data provenance sebelum menggunakan angka untuk paper.
4. `hf_release/word2energy-v3/README.md`, `config.json`, `w2e.py`, `graph.json`, `vocab.json`, `model.safetensors`, `SHA256SUMS` — keluaran model v3. Checkpoint SHA-256 yang dicatat ialah `d77deb9a8cc7e14d3e16e557055092f00644371d3d5beaaec937789beb206385`. `PUBLISHED.json` merekod penerbitan. Fail besar mungkin Git-ignored; semak kewujudan dan hash, jangan anggap semua checkpoint di Git.
5. `experiments/w2e/corpus103/word2vec300_standard/word2vec300.npz`, `config.json`, `corpus.json`, `done.json` — baseline SGNS 300D tempatan dan provenance; `scripts/w2e_word2vec300.py` ialah kod latihannya. Corpus berbeza daripada sumber v3 dan paper.
6. `hf_release/word2energy-v2/README.md`, `config.json`, `w2e.py`, `model.safetensors`, `model-wide.safetensors`, `vocab.json` — checkpoint v2 untuk kawalan tambahan; sahkan hash dan pilih checkpoint secara eksplisit.

### Asal-usul v3 dan eksperimen terdahulu

- `notes/W2E_QWEN_DISTILL_PROTOCOL.md`, `notes/W2E_QWEN_DISTILL_RESULT.md` — protokol dan dapatan v3, termasuk seed, training selection dan batas bukti.
- `word_energy/w2e/qwen_distill.py`, `scripts/modal_w2e_qwen_distill.py`, `scripts/modal_w2e_qwen_fit.py`, `scripts/w2e_log_qwen_distill.py`, `experiments/w2e/qwen_distill_v1/` — objective, teacher generation, run dan artifak. Semak fail sebenar kerana ada artifak yang tidak dijejak Git.
- `notes/W2E_X2STATIC_TEACHER_PROTOCOL.md`, `notes/W2E_X2STATIC_TEACHER_RESULT.md`, `notes/W2E_X2STATIC_LARGE_PROTOCOL.md`, `notes/W2E_X2STATIC_LARGE_RESULT.md`, `word_energy/w2e/x2static_teacher.py`, `experiments/w2e/x2static_teacher_v1/`, `experiments/w2e/x2static_large_v1/` — teacher/static initialization dan kawalan.
- `notes/W2E_LEXSUB_TEACHER_PROTOCOL.md`, `notes/W2E_LEXSUB_TEACHER_RESULT.md`, `word_energy/w2e/lexsub_teacher.py`, `experiments/w2e/lexsub_teacher_v1/` — pemilihan teacher dan had.
- `notes/W2E_WIKILEX_PROTOCOL.md`, `notes/W2E_WIKILEX_RESULT.md`, `notes/W2E_WIKILEX_V2_PROTOCOL.md`, `notes/W2E_WIKILEX_V2_RESULT.md`, `notes/W2E_WIKILEX_CONTEXT_PROTOCOL.md`, `notes/W2E_WIKILEX_CONTEXT_RESULT.md`, `notes/W2E_WIKILEX_DYNAMIC_PROTOCOL.md`, `notes/W2E_WIKILEX_DYNAMIC_RESULT.md` — usaha lexical supervision, context dan hard-negative terdahulu. Kod sepadan `word_energy/w2e/wikilex*.py` dan `scripts/modal_w2e_wikilex*.py`; hasil context/dynamic di `experiments/w2e/wikilex_context_v1/` dan `experiments/w2e/wikilex_dynamic_v1/`.
- `notes/W2E_E1_DIRECT_PROTOCOL.md`, `notes/W2E_E1_DIRECT_RESULT.md`, `notes/W2E_E1_SCALE_PROTOCOL.md`, `notes/W2E_E1_SCALE_RESULT.md`, `notes/W2E_E1_RANK_PROTOCOL.md`, `notes/W2E_E1_RANK_RESULT.md`, `notes/W2E_E1_LEXICAL_PROTOCOL.md`, `notes/W2E_E1_LEXICAL_RESULT.md` — direct energy training dan kegagalan/success terdahulu. Kod `word_energy/w2e/e1_*.py` dan `scripts/modal_w2e_e1_*.py`.
- `notes/W2E_HANDOFF_SGNS100_TO_SELECTOR_Z1.md`, `notes/W2E_WORD2VEC300_SCALE.md`, `notes/W2E_THRML_BRIDGE_RESULT.md`, `notes/W2E_THRML_SCALE_S1.md`, `notes/W2E_THRML_SCALE_S2.md` — latar scaling dan perbezaan latihan klasik/THRML.
- `notes/W2E_Z1_LAYOUT.md`, `notes/Z1_CLAIMS_CHECK.md`, `notes/TERRA_Z1_TOPOLOGY_REVIEW.md`, `scripts/w2e_z1_layout.py` — semakan topology dan perkara belum disahkan tentang backend sebenar.
- `theory/W2EQwenDistill.lean`, `theory/W2EE1Direct.lean`, `theory/W2EIsingEnsemble.lean`, `theory/W2EZ1Layout.lean` — bukti yang berkaitan; baca statement dan andaian. Lean mengesahkan pernyataan yang diformalkan, bukan keserasian chip atau prestasi model secara automatik.
- `word_energy/w2e/portable_embedding.py`, `word_energy/w2e/e1_direct.py`, `word_energy/w2e/e1_rank.py`, `word_energy/w2e/joint_embedding.py` — formula dan implementasi energy/readout yang boleh dijadikan titik mula. `tracking/mlflow.db` dan `TRACKING_DECISION.md` menerangkan rekod MLflow tempatan.

## Batas saintifik yang mesti dikekalkan

1. **Benchmark ini sudah dilihat.** Gunakannya sebagai exploratory/development sahaja selepas ini. Jangan berulang kali memilih loss, seed, checkpoint atau teacher menggunakan sembilan skor ini lalu mendakwa ia holdout bebas. Bekukan selection pada data validation berasingan; sediakan set penilaian akhir yang belum digunakan dengan provenance/lesen dan aturan pemilihan jelas. Jangan buka mana-mana split yang sebelum ini dilindungi kecuali kebenaran dan protokol baharu menyatakan dengan jelas apa yang dibuka.
2. Audit kebocoran **pasangan, pasangan terbalik, label, alias/lemma, kumpulan keluarga perkataan, serta benchmark overlap dalam data lexical/teacher**. Kehadiran perkataan sahaja dalam corpus unsupervised tidak sama dengan kebocoran label; bezakan ketiga-tiganya. External model pretraining tidak sepenuhnya boleh diaudit: catat sebagai unknown, bukan zero leakage.
3. Bandingkan v3, v4 dan baseline pada pasangan bersama, lapor coverage/OOV, versi dataset, metric, seed, paired uncertainty, dan keputusan lengkap termasuk gagal. Untuk perbandingan architecture, tambah kawalan yang sepadan dalam data, objective, kapasiti dan compute sejauh yang boleh. Perbandingan paper kekal konteks sejarah; sumber dan training tidak sepadan.
4. v3 ialah **900 independent spins**; 132 coordinate asal dipadding sifar mengikut rekod distillation. Jangan anggap ia sudah mempunyai learned nonzero spin-spin couplings. THRML ialah simulator; latihan klasik, simulator dan cip fizikal mesti dibezakan. Ideal degree-zero placement bukan pengesahan kapasiti, pengasingan spin, precision bias, latency, readout, atau execution Z1 sebenar.
5. Log provenance dan hasil ke fail/MLflow projek. Jangan ubah verdict lama. Elakkan penggunaan atau muat naik dataset/checkpoint tanpa memahami lesen masing-masing. Jangan commit, push atau publish melainkan dikehendaki atau dibenarkan dalam sesi kerja yang berkaitan.

## Cadangan kerja v4 untuk Claude pertimbangkan

1. **Audit dan reproduce dahulu.** Sahkan evaluator dan checkpoint; tambahkan ujian meaningful untuk sign log-BC, pasangan identik/simetri, Spearman dengan ties, OOV, dan perubahan dataset. Simpan hasil asal dan fail mentah yang diperlukan. Sahkan kiraan dan versi setiap dataset daripada sumber/lesen; perbandingan paper mungkin mempunyai coverage/preprocessing lain.
2. **Kajian punca yang kecil.** Bandingkan v3 dengan kawalan SGNS, v2 dan, jika sah serta tersedia, checkpoint RoBERTa2Static asal. Bezakan genuinely related pairs daripada sinonim, dan kaji effect objective distillation. Jangan gunakan keputusan benchmark yang sudah dilihat untuk melabelkan set ini sebagai ujian akhir.
3. **Reka v4 sebelum run.** Pertimbangkan objective yang mengekalkan synonymy sambil meningkatkan contextual relatedness: contohnya gabungan distributional skip-gram/co-occurrence dan teacher supervision. Pilihan itu hipotesis, bukan keputusan. Sediakan ablation standalone, tunjuk bagaimana model asal dan partition/readout dipelihara atau berubah, dan bandingkan dengan baseline setara. Nilai sama ada latih field terus, distill, atau gabungan berdasarkan bukti dan kos. Elakkan full grid search atau memburu satu nombor tanpa kawalan.
4. **Pilih model menggunakan development berasingan.** Bekukan data, seeds, target metric, checkpoint rule, early stopping, pengendalian OOV, dan final evaluation sebelum menjalankan penilaian akhir. Tunjukkan keputusan semua benchmark sekalipun satu menurun; pengguna mahu semua meningkat, tetapi jangan sembunyikan trade-off atau buat claim melebihi bukti.
5. **Hardware pathway.** Untuk setiap varian, dokumentasikan E(s), J, bias, beta, graph placement dan parameter ranges. Semak exact kecil/gradient, graph/topology dan jika sesuai Lean dengan assumptions. Lakukan THRML fixture setara exact sebelum scale, dan lapor quantization, isolation, programming, sampling serta transfer/readout yang masih belum diuji. Z1 compatibility ialah tuntutan bersyarat sehingga backend sebenar disahkan; model yang menggunakan teacher semasa training masih boleh standalone jika inference memerlukan checkpoint sendiri sahaja.
6. **Compute dan kos.** Gunakan local untuk pemeriksaan kecil dan Modal GPU jika lebih sesuai serta dibenarkan dalam sesi semasa; periksa kos, bajet dan guard yang aktual, bukan menganggap baki lama masih sah. Rekod device, versions, hashes, seed, runtime dan actual billing jika tersedia. Buat intermediate checkpoint, result dan stop condition; jangan belanjakan compute berulang selepas jelas pendekatan tidak bertambah baik.
7. **Penyampaian.** Hasilkan protokol, kod, checkpoint versioned, jadual, laporan mudah faham dalam BM, serta model card jika bersedia untuk release. Nyatakan perbandingan fair vs exploratory, hasil negatif, nilai ketidakpastian, hardware level dan data/weight license. Jangan publish sebelum syarat dan kebenaran penerbitan dipenuhi.

## Langkah pertama yang disyorkan

Audit semula `scripts/benchmark_gaussian_comparison.py`, hashes, pasangan/OOV dan sumber dataset; simpan snapshot hasil sedia ada. Kemudian bentangkan reka bentuk v4 yang memisahkan dev daripada evaluation akhir dan memilih satu eksperimen pertama yang berbaloi. Setelah protokol dan sumber compute yang terpakai jelas, teruskan kerja yang telah diizinkan tanpa menunggu soalan rutin.
