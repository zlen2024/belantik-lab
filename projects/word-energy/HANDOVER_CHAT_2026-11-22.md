# Handover dan audit kendiri: Word Energy

**ID chat Codex ini:** `01a1cd51-190e-7231-a039-a00136b1f031`  
**Tarikh laporan:** 22 November 2026, waktu Malaysia  
**Status kerja:** research goal dipause atas permintaan pengguna; laporan ini tidak menyambung latihan.  
**Skop masa:** permintaan “sepanjang 3 hari” diluaskan kepada 19–22 November 2026 (empat tarikh kalendar, supaya kerja 19 haribulan tidak tertinggal). Masa dan run diambil daripada Git dan MLflow tempatan. ID di atas ialah ID chat ini; ia **bukan** ID run MLflow. Rekod tidak membuktikan setiap run pada empat tarikh itu hanya dihasilkan oleh satu sesi chat. Nama model atau agent yang melakukan run lama tidak boleh dipastikan hanya daripada ID run.

## Bacaan paling penting sebelum butiran

Matlamat pengguna ialah satu Word Energy Embedding yang boleh dipercayai sebagai alternatif embedding sedia ada, sambil menyiasat laluan Ising/THRML ke hardware termodinamik dan Gaussian sebagai pembanding. **Matlamat itu belum tercapai.** Beberapa keputusan retrieval development bertambah baik, tetapi matched vector setanding atau lebih baik pada panel penting; ujian sense lemah; 6/8 spin tidak melepasi gate; dan bukti cip fizikal tiada. Gaussian natural-language joint yang setara juga belum ada. Skor rancangan daripada critic bukan skor prestasi model.

**Kesilapan/kelemahan aku yang wajar kau audit:**

1. Aku terlalu kerap menggunakan semula set development dan membuat susulan berdasarkan hasil yang sudah dilihat. Banyak angka adalah exploratory/post-hoc, bukannya pengesahan bebas; commit sebelum run membekukan kod tetapi tidak menjadikan data yang pernah dilihat buta semula.
2. Aku berulang kali menggunakan lexical/noise AUC sebagai petunjuk kemajuan. AUC kira-kira 0.70 lama membezakan pasangan observed daripada calon noise dalam setup tertentu; ia **bukan 70% model memahami makna**, dan tidak boleh dibanding terus dengan AUC 0.64–0.66 yang memakai data, bilangan noise dan setup lain. MRR seluruh kamus pula tugasan berlainan.
3. Ujian synthetic atau hand-crafted dapat menunjukkan formula *boleh* menghasilkan corak, tetapi aku tidak boleh menyatakan model telah belajar polysemy bahasa. Sense regions/prototype terpilih pada ujian SemCor berikut menggunakan **label latihan**, bukan muncul tanpa supervisi.
4. Penggunaan konteks kadang-kadang terhad kepada satu atau empat token, sedangkan label TWSI datang daripada ayat penuh. Oleh itu model mungkin tidak diberi maklumat yang cukup. Di sisi lain, keputusan model lemah tidak boleh disalahkan pada data tanpa ujian yang mengasingkan punca.
5. Perbandingan spin mengubah graph, bilangan parameter dan kos serentak. Ia tidak membuktikan tambah spin menyebabkan naik/turun; `2^N` ialah bilangan konfigurasi, bukannya bilangan makna yang semestinya dipelajari.
6. Pada perbandingan W awal, parameterisasi fixed dan learned berbeza; ini mengelirukan atribusi. Perbandingan kemudian lebih sepadan, tetapi komponen unary dan relative W turut berubah semasa latihan. Train loss yang turun boleh berpunca daripada memperkuat skor, bukan pembelajaran makna.
7. Aku telah membina banyak audit dan pilot kecil. Ia mendedahkan masalah, tetapi terlalu banyak pusingan pada development boleh menggunakan masa tanpa membina model joint yang lebih baik. Cadangan readout linear seterusnya juga hanya diagnostik, bukan penyelesaian akhir.
8. THRML ialah simulator; gate parity empat-spin pertama **gagal** pada semua enam kes, walaupun majoriti observable lulus. Lean memeriksa pernyataan matematik yang diformalkan, bukan mengesahkan label, semantik, keberkesanan model atau pelaksanaan chip. Tiada run cip fizikal dan tiada ukuran penggunaan tenaga hardware.
9. Audit dokumentasi tidak sempurna: sesetengah run tidak menyimpan semua nilai gradient/peak RAM, ada parser dan pemuatan checkpoint yang perlu dibaiki, dan satu review AI tamat dengan usage-limit walaupun artifact yang kelihatan lengkap. Lihat bahagian insiden di bawah.
10. Selepas arahan pause, draf protokol dan skrip linear sempat terhasil dalam workspace akibat urutan operasi; ia **belum dilatih, diuji atau di-commit**. Jangan anggap keputusan wujud. Laporan ini hanya membaca/mendokumen, bukan menyambung goal.

## Bezakan metrik

- **AUC noise/pair:** kebarangkalian skor contoh observed lebih tinggi daripada calon noise yang disampel; 0.5 kira-kira chance dalam setup binary itu, lebih tinggi lebih baik. Noise boleh menjadi alternatif perkataan yang sah.
- **MRR:** purata songsangan ranking perkataan sebenar; lebih tinggi lebih baik. Angka seluruh 2,000 calon tidak sama dengan ranking di antara 20 noise.
- **Sense balanced accuracy:** purata recall dua sense per perkataan, kemudian purata perkataan yang kedua-dua sense ada. 0.5 dijangka bagi ramalan tetap satu sense; lebih tinggi lebih baik, tetapi skor di sini dipengaruhi label, pemilihan dua sense, dan cara baca.
- **Training loss:** objective yang model sedang optimize; nilai lebih rendah pada latihan tidak membuktikan generalisasi atau makna lebih baik. Nilai epoch yang dilaporkan ialah purata minibatch sepanjang epoch.

## 19 November — sistem bersama dan empat spin

| Kerja / tujuan | Hasil dan had | Skrip utama / jejak |
|---|---|---|
| Latih shared Ising dua-spin untuk satu center + dua context; banding pair additive, vector dan context shuffle, WikiText-2, 3 seed | Joint macro noise AUC **0.69348**, additive **0.69258**, vector **0.70116**, shuffled **0.64770**. Joint mengatasi shuffle tetapi manfaat tambahan berbanding additive tidak jelas; vector lebih baik pada setup itu. | `scripts/train_wikitext_joint_context.py`, `run_wikitext_joint_context.py`, `build_wikitext2_joint_context_data.py`; [hasil](notes/WIKITEXT2_JOINT_CONTEXT_RESULTS.md), commit `65397d5`. |
| Naik kepada empat spin, 200k window, tiga epoch, vocabulary 2,000 | Joint4 document-macro noise AUC seed 17/29/43 **0.70067 / 0.69666 / 0.70631**. Ini bukan sense accuracy dan penambahan spin juga menambah graph/parameter. | `scripts/train_wikitext_four_spin.py`, `run_wikitext_four_spin.py`, `summarize_wikitext_four_spin.py`; [hasil dan ID run](notes/WIKITEXT2_FOUR_SPIN_RESULTS.md), ringkasan MLflow `c05a1d631d814a9db373876c83d7d413`, commit `12d05ab`. |
| Parity THRML pada dua triple ilustrasi dan tiga sampler seed | Semua enam gate sampling **FAIL**: rare-event river dan precision cross-correlation finance. Exact score padan, tetapi itu tidak menggantikan gate sampler. CPU simulator, bukan chip. | `scripts/audit_thrml_four_spin_joint.py`; [hasil](notes/THRML_FOUR_SPIN_PARITY_RESULTS.md), MLflow `ce2be3890c8e43bc9e74b4897feedc87`, commit `4886116`. |

## 20 November — retrieval, Lean dan skala data

- Aku memeriksa kaitan covariance dengan perbezaan skor; bukti Lean mengesahkan claim yang ditulis, bukan generalisasi model. Script: `scripts/audit_four_spin_covariance_fixture.py`, `audit_four_spin_paired_readout.py`; [rekod](notes/LEAN_COVARIANCE_VERIFICATION.md).
- Retrieval seluruh 2,000 calon dan pembetulan noise/frequency diuji pada WikiText dan UD English EWT development. Pada EWT, corrected joint minus frequency MRR **+0.01555**, dan joint minus additive **+0.00224**; pembetulan asal dipilih selepas melihat validation. [Keputusan lengkap](notes/FOUR_SPIN_SCALE_DECISION.md); run EWT `6219acde7e58415ba42ba9b067f7061e`. Script: `evaluate_four_spin_full_vocab.py`, `build_ewt_retrieval_windows.py`.
- Pada budget sama, cabang tambahan 200k window tidak memberi peningkatan stabil Ising di WikiText (beza MRR **−0.001144**, interval meliputi sifar); vector pada EWT menunjukkan **+0.004133**. Shared-fork summary `649129b36f944ded9cbad0092381c7a7`. Dua percubaan joint seed 29 gagal semakan hash bit-demi-bit dan dikekalkan dalam ledger. Script: `run_four_spin_window_scale.py`, `run_four_spin_window_fork.py`, `summarize_four_spin_window_scale.py`.

## 21 November — objektif, vector, makna dan konteks

### Full softmax dan matched vector

- Full-vocabulary softmax awal **lebih rendah** daripada margin pada MRR: WikiText **0.1686 vs 0.1945**, EWT **0.1007 vs 0.1213**. Objektif dan readout/offset asal berubah bersama, jadi punca tidak terasing. [Hasil](notes/FULL_SOFTMAX_PILOT_RESULTS.md); `run_full_softmax_pilot.py`, `summarize_full_softmax_pilot.py`.
- Dengan `log(count)` semasa latihan, MRR meningkat kepada **0.19800** WikiText dan **0.12611** EWT; pengukuran noise AUC pula menurun kepada kira-kira **0.6904** berbanding margin **0.7012**, dengan stratifikasi menunjukkan bias frequency yang kuat. Ini metrik berbeza dan development berulang. [Ablation](notes/FULL_SOFTMAX_PRIOR_ABLATION_RESULTS.md), [AUC](notes/FULL_SOFTMAX_PRIOR_NOISE_AUC_RESULTS.md); `run_full_softmax_prior.py`, `evaluate_prior_ablation_noise_auc.py`.
- Pembanding vector yang sepadan objective/parameter memberikan MRR WikiText **0.19810 vs Ising 0.19800** dan EWT **0.13483 vs Ising 0.12611**. Ini tidak membuktikan Ising lebih baik daripada embedding vector; pembanding ini juga bukan semua model embedding. [Hasil dan run IDs](notes/FULL_SOFTMAX_MATCHED_VECTOR_RESULTS.md); `run_full_softmax_matched_vector.py`, `summarize_full_softmax_matched_vector.py`.
- WiC subset development: Ising full-softmax AUC **0.56882**, matched vector **0.57561**, Jaccard **0.56377**, dengan interval luas. Hanya 167/638 contoh terpilih; tidak cukup untuk claim pemahaman sense. [Hasil](notes/FULL_SOFTMAX_WIC_PROBE_RESULTS.md), MLflow `e63956d576a8487ebcffd2f3d1521385`, `evaluate_full_softmax_wic.py`.

### Fixture, SWORDS dan masalah liputan

- Fixture dua cue, anchor dan parity menggunakan label/parameter sintetik untuk menyemak formula; keputusan bukan bukti pembelajaran bahasa. [Fixture](notes/TWO_CUE_ISING_FIXTURE_RESULTS.md), [anchor](notes/TWO_CUE_ANCHORED_FIXTURE_RESULTS.md), [audit data](notes/TWO_CUE_DATA_AUDIT_RESULTS.md). Script: `audit_two_cue_ising_fixture.py`, `audit_two_cue_anchored_fixture.py`, `audit_two_cue_data_design.py`, `audit_two_cue_bridge_data.py`.
- SWORDS external-candidate development: Ising **0.59274** vs vector **0.62272** target-macro AUC; hanya **232/1,393** candidate acceptable yang bertahan dalam pipeline eligibility (16.65%). Interval perbandingan meliputi sifar dan satu sumber dominan. MLflow `6bfbcadfb039410dbc206f963b50d2bf`; `evaluate_swords_external_candidates.py`; [hasil](notes/SWORDS_EXTERNAL_CANDIDATE_PROBE_RESULTS.md).
- Bacaan active R **0.58132**, shared-star **0.57568**, dummy **0.56737**, vector terdahulu **0.62272** pada subset itu. Context ablation tidak membuktikan gain stabil. Beberapa graph shared melebihi degree target yang diasumsikan; itu belum penilaian backend fizikal. Run `3878d013f4ae477f8af4c1e41cf1252b`, `88afd4e4710a4da3b36080581905ff07`, `ed72133747a04946a7374e621838c1f7`; script `evaluate_swords_active_r.py`, `evaluate_swords_shared_star.py`, `evaluate_swords_matched_dummy.py`. [Active R](notes/SWORDS_ACTIVE_R_PROBE_RESULTS.md), [shared](notes/SWORDS_SHARED_STAR_PROBE_RESULTS.md), [dummy dan caveat field mapping](notes/SWORDS_MATCHED_DUMMY_RESULTS.md).
- Liputan 2,000 perkataan: **74.06%** token WikiText validation; 10,000 memberi **89.37%**, tetapi 977 daripada 5,000 perkataan tambahan paling rendah ranknya tidak muncul sebagai center dalam sampel latihan cadangan. Ini audit data, bukan latihan model 10k. [Hasil](notes/VOCABULARY_COVERAGE_EXPOSURE_RESULTS.md); `audit_vocabulary_expansion.py`, `audit_vocabulary_exposure.py`; run `b255997743f34449bebac134a19496ea`, `32daa45ead0441a2bb1d1d8ac6365fad`.

### TWSI, reversal dan validiti cue

- Audit ALaSca/TWSI mendapati pair preference TWSI tersedia tetapi noisy, ada konflik dan sumber dokumen tidak jelas; parser awal salah mengendalikan tanda petikan lalu pembetulan adalah post-hoc. [Hasil dan IDs gagal/dibetulkan](notes/LEXICAL_SUBSTITUTION_TRAIN_SUPPORT_RESULTS.md); `audit_alasca_pair_support.py`, `audit_twsi_wikitext_overlap.py`.
- Split komponen TWSI mengelakkan key/hash tertentu melintasi split tetapi tidak membuktikan pemisahan dokumen. Pilot 1 cue Ising pair accuracy **.581/.591/.548** dan strict reversal **7/4/5 daripada 121**; vector **.571/.565/.568**, strict **14/9/10**. [Split](notes/TWSI_CONNECTED_SPLIT_RESULTS.md), [pilot](notes/TWSI_PAIR_RANK_PILOT_RESULTS.md), run `dc05b25eaf7c4583b4478bc734a27ebe`; `build_twsi_connected_split.py`, `train_twsi_pair_pilot.py`.
- Empat slot tidak menunjukkan kenaikan reversal yang konsisten dan turut mengubah normalisasi/padding: Ising strict **5/5/3 daripada 121**. Run `8f2b8e9cfa8344d6bed4c2155e003cda`; `train_twsi_four_cue_pilot.py`; [hasil](notes/TWSI_FOUR_CUE_PILOT_RESULTS.md).
- Panel AI kecil 24 baris: cue-only tidak pasti **19/24**; full-sentence artifact ada caveat usage-limit. Bukan penilaian manusia atau bukti semua cue tidak mencukupi. Run `bacf64ec383e4d2eb92ea50ed966eb2a`; `build_twsi_blind_cue_panel.py`, `analyze_twsi_blind_cue_panel.py`; [hasil](notes/TWSI_AI_CUE_REVIEW_RESULTS.md).
- Diagnostik posterior menunjukkan konteks mengubah taburan target (TV kira-kira **.109–.130**) tetapi tidak memastikan pilihan makna betul; reversal **4/3/0 daripada 121**. Run `1a5d7f26dc1e458bba6baaf3cc5ac3e1`; `evaluate_twsi_posterior_regions.py`; [hasil](notes/TWSI_POSTERIOR_REGION_DIAGNOSTIC_RESULTS.md).

## 22 November — spin, W dan SemCor

| Soalan / kerja | Hasil sebenar | Kod, run dan rujukan |
|---|---|---|
| 4 vs 6 spin, lexical pilot | AUC purata 4-spin **.64970**, 6-spin **.64427**, vector10 **.65347**, frequency **.66370**. Data dan metric tidak sama dengan AUC .70 lama. | `train_spin_capacity_lexical.py`, `run_spin_capacity_lexical.py`; [hasil](notes/SPIN_CAPACITY_LEXICAL_PILOT_RESULTS.md), MLflow experiment `word-energy-spin-capacity-lexical`. |
| Kawalan kekuatan W pada development yang sama | 6-spin W asal **.64427**, W relatif jumlah .8 **.65600**, frequency **.66370**; parameterisasi berbeza, perbandingan post-hoc. | `train_spin_capacity_lexical.py`, `run_spin_coupling_control.py`; [hasil](notes/SPIN_COUPLING_CONTROL_RESULTS.md). |
| 6 vs 8 spin, artikel WikiText source-fit terpisah untuk run | AUC macro 6 **.64461**, 8 **.64392**, frequency **.65459**; gate gagal. Dokumen berasal daripada source yang pernah digunakan dan noise bukan label sense. Evaluator awal gagal sebelum skor, dibaiki dan direkod. | `build_spin8_prospective_data.py`, `train_spin8_prospective.py`, `run_spin8_prospective.py`, `evaluate_spin8_prospective.py`; dataset `3387fc4fb99646f1b7aacd518f39bf10`, evaluation `c4eb4b4e2e4b4bb09c0455774b40b594`, gagal `6435475dc7d543b3aa994cd84e291caf`; [hasil](notes/SPIN_6_VS_8_PROSPECTIVE_RESULTS.md), [repair](notes/SPIN8_EVALUATION_REPAIR.md). |
| SemCor: adakah data sesuai untuk probe? | 201 calon target daripada 282 fail fit yang disaring, tetapi hanya 150 fail menyumbang noun layak. 70 fail outer-reserved belum dibuka. Mapping WordNet sebahagiannya automatik. | `audit_semcor_train_anchors.py`; run `3f7e521811bb4aa68fae1366f004256d`; [hasil](notes/SEMCOR_TRAIN_ANCHOR_FEASIBILITY_RESULTS.md), [kritik](notes/SEMCOR_TRAIN_ANCHOR_FEASIBILITY_CRITIC.md). |
| SemCor inner development: majority vs Naive Bayes | Balanced accuracy **.5000 vs .5513** pada 94 target dengan kedua-dua sense; 1,279 contoh, 456 contoh sense lain dikecualikan. Bootstrap dokumen bagi accuracy gain **[−.0007,+.0439]**; belum pasti stabil. | `evaluate_semcor_grouped_baselines.py`, `audit_semcor_paired_controls.py`; run `bd4c107ad9654a1288761a207dcd7d98`, `c20525b4457246b481e8f767d4734ec2`; [hasil](notes/SEMCOR_GROUPED_VALIDATION_RESULTS.md), [kawalan](notes/SEMCOR_PAIRED_CONTROL_RESULTS.md). |
| W jumlah tetap vs jumlah boleh belajar | Kedua-dua bermula .8; learned berakhir **1.3462/1.3293/1.3510**. Loss latihan turun tetapi bukan hasil sense. Critic mendapati sekadar menaikkan W pada checkpoint tetap juga boleh menurunkan loss batch latihan. | `train_learnable_w_strength.py`; [hasil termasuk enam ID](notes/LEARNABLE_W_STRENGTH_TRAINING_RESULTS.md), [kritik](notes/LEARNABLE_W_STRENGTH_TRAINING_CRITIC.md). |
| Checkpoint W pada SemCor dengan supervised centroid | Balanced accuracy learned **.4923/.4987/.4808**, W=0 **.5000**, NB konteks **.5513**. Tiada peningkatan stabil; readout, latihan satu cue dan bias data belum terasing. | `evaluate_learnable_w_semcor.py`; run `70f04e462a774756915b9fe0951c8686`; [hasil](notes/LEARNABLE_W_SEMCOR_RESULTS.md), [kritik](notes/LEARNABLE_W_SEMCOR_CRITIC.md). |

## Dua pelan: status dan sempadan bukti

- **Ising / Z1 first:** model Ising, latihan CPU exact dan beberapa eksperimen konteks sudah dibina. Tidak ada bukti ia pengganti embedding yang reliable. THRML simulator pernah diuji tetapi gate parity yang dinyatakan di atas gagal; belum dibuktikan semua graph boleh dimap ke hardware atau dijalankan pada Z1. Pelan asal: [WORD_ENERGY_Z1_FIRST_PLAN.md](plans/word2energy/WORD_ENERGY_Z1_FIRST_PLAN.md).
- **Gaussian:** baseline dan joint toy telah dikaji sebelum atau sekitar tempoh ini; rujukan [keputusan skala](notes/FOUR_SPIN_SCALE_DECISION.md) menyebut D=1/M=2 dan sampler klasik pada toy. Tiada pembanding Gaussian joint natural-language yang setara pada SemCor/TWSI dalam eksperimen W terkini. Pelan: [WORD_ENERGY_EMBEDDING_V2_PLAN.md](plans/word2energy/WORD_ENERGY_EMBEDDING_V2_PLAN.md). Jangan menyamakan toy sense accuracy yang tinggi dengan penguasaan bahasa.
- **Sumber dan lesen:** dataset disimpan lokal, berbeza lesen; ALaSca/TWSI yang disebut mengandungi syarat CC BY-NC-SA 4.0 menurut rekod. Rujuk sumber/lesen sebenar sebelum penggunaan semula. SWORDS mempunyai had eligibility besar. SemCor WordNet mapping automatik dan kemungkinan overlap sumber masih perlu diaudit.

## Insiden, pembaikan dan kerja yang tidak lengkap

- Dua percubaan skala `joint4` seed 29 gagal strict hash kerana beza kecil; eksperimen shared-fork baharu digunakan dan kegagalan dikekalkan ([rekod](notes/FOUR_SPIN_SCALE_DECISION.md)).
- Parser TWSI/ALaSca tersalah tafsir petikan literal; run pembetulan dikelaskan post-hoc, bukan menyembunyikan run awal ([rekod](notes/LEXICAL_SUBSTITUTION_TRAIN_SUPPORT_RESULTS.md)).
- Evaluator 6-vs-8 gagal pada pemuatan checkpoint sebelum mengeluarkan skor; pembaikan disimpan berasingan ([rekod](notes/SPIN8_EVALUATION_REPAIR.md)).
- Review AI ayat penuh menghasilkan output yang kelihatan lengkap tetapi agent berakhir usage-limit; provenance penuh belum disahkan ([rekod](notes/TWSI_AI_CUE_REVIEW_RESULTS.md)).
- Run W terkini tidak menyimpan peak RAM numerik/versi Optax; semakan had memori dibuat selepas epoch, bukan setiap saat. Semakan kesamaan init membanding clone dengan fungsi sama dan tidak begitu kuat sebagai test bebas ([kritik](notes/LEARNABLE_W_STRENGTH_TRAINING_CRITIC.md)).
- Draf yang belum diuji dan **tidak di-commit**: [SEMCOR_LINEAR_READOUT_PROTOCOL.md](notes/SEMCOR_LINEAR_READOUT_PROTOCOL.md) dan [evaluate_semcor_linear_readout.py](scripts/evaluate_semcor_linear_readout.py). Ia bukan hasil dan perlu disemak sebelum run. Perubahan `.gitignore`, `AGENT.md`, skill Lean dan fail Lean/zero-coupling sedia ada ialah perubahan lain dalam workspace; laporan ini tidak mengubahnya.

## Cara audit run dan reproduce

MLflow tempatan: `projects/word-energy/tracking/mlflow.db`; artifacts sebenar lazimnya di bawah `projects/word-energy/mlruns/`. Kedua-duanya tidak semestinya termasuk dalam Git; salin database **dan** artifacts untuk backup, dan uji remapping URI sebelum restore di mesin lain. Lihat [TRACKING_DECISION.md](TRACKING_DECISION.md). Buka MLflow UI dan pilih nama experiment/ID dalam lampiran di bawah; semak `config.json`, `run_contract.json`, `source_snapshot`, checkpoint hashes, split, seed, metrics dan status, termasuk FAILED. ID run ialah 32 aksara heksadesimal; jangan kelirukan dengan ID chat di atas.

Skrip dalam laporan ini berada di `projects/word-energy/scripts/`. Banyak `run_*.py` ialah orchestrator yang memanggil `train_*.py`; `evaluate_*.py`/`audit_*.py` biasanya bukan latihan. Untuk tahu arahan tepat dan dependencies, baca protokol dan source snapshot dalam run; menjalankan semula boleh mengambil masa/memerlukan data lokal, dan jangan buka outer-reserved hanya untuk audit. Terdapat script dalam `word_energy/` yang dipanggil oleh trainer, jadi semak dependency tersebut juga.

**Skop inventori lampiran:** semua row MLflow lokal yang bermula antara 19 Nov 00:00 dan 23 Nov 00:00 waktu Malaysia, termasuk audit, failed, evaluator dan run daripada chat lain yang berkongsi tracker. Ia senarai jejak masa, **bukan** dakwaan semua run dimulakan dalam chat ini; status dan lokasi artifact mengikut tracker pada masa laporan dijana. Run di luar julat dan eksperimen lain yang tidak ada dalam database tidak disenaraikan. Eksperimen yang telah dipadam/dipindah atau data lokal yang hilang tidak dapat dibuktikan wujud hanya daripada laporan ini.

## Lampiran: inventori run MLflow tempatan

Inventori: **137 run** dalam **16 experiment**, dijana secara read-only daripada SQLite. `Active`/`Deleted` ialah lifecycle MLflow, bukan semestinya proses masih berjalan.

### word-energy-fixed-compute-window-scale (7 run)

| Masa MYT | Nama run | Status / lifecycle | Run ID |
|---|---|---|---|
| 11-20 16:52:09 | 400k-window-joint4-17 | FINISHED / active | `73ab0e49429343179d7e34f1b8ef7a11` |
| 11-20 16:52:25 | 400k-window-vector10-17 | FINISHED / active | `d227516aab4c49419e92ede83b84daa0` |
| 11-20 16:52:31 | 400k-window-joint4-29 | FAILED / active | `a18b4ccdd44a4f1f88377e0f4d4bb357` |
| 11-20 16:53:27 | 400k-window-joint4-29 | FAILED / active | `567b39bf8c6348088b38b0f4660bd2c0` |
| 11-20 16:53:50 | 400k-window-vector10-29 | FINISHED / active | `488646a85adc42d6b28027a2dde1f584` |
| 11-20 16:54:12 | 400k-window-joint4-43 | FINISHED / active | `410ad86cbdb94e0290e28a823c65b796` |
| 11-20 16:54:42 | 400k-window-vector10-43 | FINISHED / active | `bc21b3e29d7a47698b8585aed235544e` |

### word-energy-full-softmax-matched-vector (6 run)

| Masa MYT | Nama run | Status / lifecycle | Run ID |
|---|---|---|---|
| 11-21 13:55:09 | full-softmax-vector10-seed17 | FINISHED / active | `ba3d1cfad0214f36ac30c9cf66c43b23` |
| 11-21 13:55:49 | full-softmax-vector10-seed29 | FINISHED / active | `282b6343c23b443ea852d7ef4076aafa` |
| 11-21 13:56:32 | full-softmax-vector10-seed43 | FINISHED / active | `f28f6fbb35c848d8b2947c448cb61f2d` |
| 11-21 13:57:10 | matched-vector-three-seed-summary | FINISHED / active | `2d349f15243544218e6b97fb91830306` |
| 11-21 13:57:49 | matched-vector-frequency-strata | FINISHED / active | `fbe920f4a54646d09d8e2480b1e06273` |
| 11-21 14:21:00 | full-softmax-repeated-wic-development | FINISHED / active | `e63956d576a8487ebcffd2f3d1521385` |

### word-energy-full-softmax-pilot (5 run)

| Masa MYT | Nama run | Status / lifecycle | Run ID |
|---|---|---|---|
| 11-21 09:24:11 | full-softmax-joint4-seed17 | FINISHED / active | `30c212437ae840bebf7e22fc8294c420` |
| 11-21 09:26:55 | full-softmax-joint4-seed29 | FINISHED / active | `1531b87bf41048ea89dc796970d007f4` |
| 11-21 09:28:56 | full-softmax-joint4-seed43 | FINISHED / active | `77636915e34a45768e7ea01da7d940a9` |
| 11-21 09:29:16 | baseline-provenance-audit | FINISHED / active | `c6d95c09ada74d02b3b6b4eb4d48c364` |
| 11-21 09:30:37 | three-seed-summary | FINISHED / active | `661da7b625644dccb5d49624baf02069` |

### word-energy-full-softmax-prior-ablation (5 run)

| Masa MYT | Nama run | Status / lifecycle | Run ID |
|---|---|---|---|
| 11-21 09:37:10 | full-softmax-log-count-seed17 | FINISHED / active | `34ad840584164e5dac2059ca6ef5267b` |
| 11-21 09:38:33 | full-softmax-log-count-seed29 | FINISHED / active | `6fd4829031424eba917b99c5fd1ab9ca` |
| 11-21 09:39:54 | full-softmax-log-count-seed43 | FINISHED / active | `2ee7dde861fa4e82b960c0767e4bef6b` |
| 11-21 09:41:20 | three-seed-summary | FINISHED / active | `b93a831d6d8248c1a1bdca5cf389fef0` |
| 11-21 13:46:56 | paired-historical-noise-auc | FINISHED / active | `9e0a8ff84d364bf3b3ab852ce24cc2e5` |

### word-energy-full-vocabulary-retrieval (3 run)

| Masa MYT | Nama run | Status / lifecycle | Run ID |
|---|---|---|---|
| 11-20 16:46:27 | frozen-2000-candidate-retrieval | FINISHED / active | `411d36760c164244900f1e901a72f85b` |
| 11-20 16:47:23 | fixed-log-noise-correction | FINISHED / active | `782220fbb92b4f18ac410c53e0e44ff4` |
| 11-20 16:50:37 | ewt-fixed-replication | FINISHED / active | `6219acde7e58415ba42ba9b067f7061e` |

### word-energy-learnable-w-strength (7 run)

| Masa MYT | Nama run | Status / lifecycle | Run ID |
|---|---|---|---|
| 11-22 06:48:33 | fixed-seed17 | FINISHED / active | `5e1958ea3c04411bb246a1dababecf9e` |
| 11-22 06:48:39 | learned-seed17 | FINISHED / active | `d410f28ca0984d16ac71c4914600974d` |
| 11-22 06:49:01 | fixed-seed29 | FINISHED / active | `1274d6ea2d8341f1b8a972d5df7b54fb` |
| 11-22 06:49:07 | learned-seed29 | FINISHED / active | `10ccf64f2c544a25b983cc50ab1ea5d3` |
| 11-22 06:49:30 | fixed-seed43 | FINISHED / active | `da099306ecff4d4a9f5441f6d2eebcea` |
| 11-22 06:49:36 | learned-seed43 | FINISHED / active | `828a4c17fe694f9e9bd41f7a6c63d37f` |
| 11-22 06:56:16 | semcor-inner-dev-crossover | FINISHED / active | `70f04e462a774756915b9fe0951c8686` |

### word-energy-natural-context-evaluation (26 run)

| Masa MYT | Nama run | Status / lifecycle | Run ID |
|---|---|---|---|
| 11-21 14:25:31 | swords-development-label-blind-coverage | FINISHED / active | `60dbe81ed2dd4d2ebe2f3cd6dbf6607a` |
| 11-21 14:28:10 | swords-development-source-concentration | FINISHED / active | `c630f871c2e241ff9b25dda630d06b5a` |
| 11-21 14:40:15 | swords-external-candidates-development | FINISHED / active | `6bfbcadfb039410dbc206f963b50d2bf` |
| 11-21 14:49:38 | active-correlation-reference-verification | FINISHED / active | `535bc92376a34aa3a2fdc5309c781321` |
| 11-21 14:52:18 | train-only-vocabulary-expansion-coverage | FINISHED / active | `b255997743f34449bebac134a19496ea` |
| 11-21 14:54:58 | ten-thousand-vocabulary-window-exposure | FINISHED / active | `32daa45ead0441a2bb1d1d8ac6365fad` |
| 11-21 15:09:41 | swords-posthoc-active-window-R | FINISHED / active | `3878d013f4ae477f8af4c1e41cf1252b` |
| 11-21 19:30:21 | swords-posthoc-crossed-support-audit | FINISHED / active | `74be8268c85643028f468705fe42cdad` |
| 11-21 19:35:37 | coinco-swords-development-source-overlap | FINISHED / active | `85792bee6e1a4a119946b8b8b4f6a4f1` |
| 11-21 19:40:23 | shared-star-exact-readout-verification | FINISHED / active | `9d60cc96f3d1410e8e95e681bd43318c` |
| 11-21 19:43:09 | swords-shared-star-posthoc | FINISHED / active | `88afd4e4710a4da3b36080581905ff07` |
| 11-21 19:50:31 | swords-matched-dummy-control | FINISHED / active | `ed72133747a04946a7374e621838c1f7` |
| 11-21 19:58:38 | shared-pair-training-primitive-verification | FINISHED / active | `e9dde0a8d6a74efd86bc560ab0733685` |
| 11-21 20:01:50 | alasca-silver-training-pair-support-audit | FINISHED / active | `d4ac54d5e85745f5a1a24effbcd31f25` |
| 11-21 20:03:30 | twsi-training-pair-support-audit | FINISHED / active | `059ef615030a48498bddbd8d6e0e41cb` |
| 11-21 20:06:28 | alasca-training-pair-support-audit | FINISHED / active | `7b37145da74c4dc9a3df61db491ae429` |
| 11-21 20:06:28 | twsi-training-pair-support-audit | FINISHED / active | `1cf5ff5f7fec496487f3336c13c361c8` |
| 11-21 20:10:46 | twsi-wikitext-train-exact-overlap-audit | FINISHED / active | `cc2e0e7097ed47029eb9e1ba14c59dec` |
| 11-21 20:15:21 | twsi-connected-group-split-feasibility | FINISHED / active | `16e0bf36c0574dcb92cd88cdf1a9b1d3` |
| 11-21 20:19:20 | twsi-shared-pair-ranking-pilot | FINISHED / active | `dc05b25eaf7c4583b4478bc734a27ebe` |
| 11-21 20:27:20 | twsi-four-cue-pair-ranking-pilot | FINISHED / active | `8f2b8e9cfa8344d6bed4c2155e003cda` |
| 11-22 00:28:18 | twsi-blind-ai-cue-sufficiency-review | FINISHED / active | `bacf64ec383e4d2eb92ea50ed966eb2a` |
| 11-22 00:35:18 | twsi-target-posterior-region-diagnostic | FINISHED / active | `1a5d7f26dc1e458bba6baaf3cc5ac3e1` |
| 11-22 01:38:12 | semcor-train-anchor-feasibility | FINISHED / active | `3f7e521811bb4aa68fae1366f004256d` |
| 11-22 01:43:18 | semcor-grouped-dev-baselines | FINISHED / active | `bd4c107ad9654a1288761a207dcd7d98` |
| 11-22 06:43:59 | semcor-paired-document-controls | FINISHED / active | `c20525b4457246b481e8f767d4734ec2` |

### word-energy-spin-capacity-lexical (12 run)

| Masa MYT | Nama run | Status / lifecycle | Run ID |
|---|---|---|---|
| 11-22 00:59:54 | ising4-seed17 | FINISHED / active | `ee7ef90943c94f95b9eaecf0f6245c06` |
| 11-22 01:00:08 | ising6-seed17 | FINISHED / active | `e136ad7fa17a4d69b51368f66f2049e2` |
| 11-22 01:00:20 | vector10-seed17 | FINISHED / active | `e4a3bf6c28ae409891b904ab99367cff` |
| 11-22 01:00:30 | vector21-seed17 | FINISHED / active | `1eaadadf059b42f4bd806a3649066597` |
| 11-22 01:00:42 | ising4-seed29 | FINISHED / active | `ca1b483c9ae84a90b7596d5f798f9ea1` |
| 11-22 01:00:55 | ising6-seed29 | FINISHED / active | `3f8154817a4744ccaebca98d5b1c6b2d` |
| 11-22 01:01:10 | vector10-seed29 | FINISHED / active | `7b4709a0745d488296a0c0acfc008c66` |
| 11-22 01:01:20 | vector21-seed29 | FINISHED / active | `60c9034393bd4251b36a042953b6b1c8` |
| 11-22 01:01:31 | ising4-seed43 | FINISHED / active | `a277f0b11991410d9c31ac7937f5c7b3` |
| 11-22 01:01:45 | ising6-seed43 | FINISHED / active | `df42c941bec84ef79e08a9088bd1ac68` |
| 11-22 01:01:58 | vector10-seed43 | FINISHED / active | `f28f43bdfad44d8cb3d42672883c44d6` |
| 11-22 01:02:07 | vector21-seed43 | FINISHED / active | `a0d51826c0e44c45a278d803e13ddc1b` |

### word-energy-spin-coupling-control (12 run)

| Masa MYT | Nama run | Status / lifecycle | Run ID |
|---|---|---|---|
| 11-22 01:09:53 | ising4-fixed-seed17 | FINISHED / active | `701ef666c76e49738b2ca5e1d5fae674` |
| 11-22 01:10:06 | ising4-redistribute-seed17 | FINISHED / active | `5bcef18d561f4326b3d10498de996c1c` |
| 11-22 01:10:20 | ising6-fixed-seed17 | FINISHED / active | `ba6cfdc2d5024078b84b25a1606c074b` |
| 11-22 01:10:34 | ising6-redistribute-seed17 | FINISHED / active | `923cddc830d74fb38d20d757a116f963` |
| 11-22 01:10:49 | ising4-fixed-seed29 | FINISHED / active | `0242362050a7485eb657e020f81b9e12` |
| 11-22 01:11:01 | ising4-redistribute-seed29 | FINISHED / active | `34437fe6c5f3461e89c25210608ee862` |
| 11-22 01:11:19 | ising6-fixed-seed29 | FINISHED / active | `7e7e84bf224244fea782738d8c661964` |
| 11-22 01:11:36 | ising6-redistribute-seed29 | FINISHED / active | `bbc178b9adfe4a4782f74d7bcd4c0fae` |
| 11-22 01:11:50 | ising4-fixed-seed43 | FINISHED / active | `e39f9400a8f74f2db529c1d2ee14f55e` |
| 11-22 01:12:03 | ising4-redistribute-seed43 | FINISHED / active | `a2c73a281a204734b4d91dbf7beba2a2` |
| 11-22 01:12:16 | ising6-fixed-seed43 | FINISHED / active | `fa9db5dfcc5646b1a78f1a75180f887c` |
| 11-22 01:12:30 | ising6-redistribute-seed43 | FINISHED / active | `b01839544ae845eba6953cd5ea84d818` |

### word-energy-spin8-prospective (9 run)

| Masa MYT | Nama run | Status / lifecycle | Run ID |
|---|---|---|---|
| 11-22 01:25:03 | spin8-prospective-data | FINISHED / active | `3387fc4fb99646f1b7aacd518f39bf10` |
| 11-22 01:25:21 | ising6-seed17 | FINISHED / active | `6ced948546b8422a90f575975a7c6889` |
| 11-22 01:25:36 | ising8-seed17 | FINISHED / active | `267a62aa8fd44429bf266f32aad3726e` |
| 11-22 01:25:56 | ising6-seed29 | FINISHED / active | `9423dd6e418041378bbb1a5c0584b99d` |
| 11-22 01:26:10 | ising8-seed29 | FINISHED / active | `751f41da54e046ee801b009b6e3bac27` |
| 11-22 01:26:30 | ising6-seed43 | FINISHED / active | `a0b5d7d44f24479f9c0713383dad2035` |
| 11-22 01:26:44 | ising8-seed43 | FINISHED / active | `d421d076effb4c7aa658484c6ac345fa` |
| 11-22 01:28:36 | evaluation-load-failure-repair-record | FINISHED / active | `6435475dc7d543b3aa994cd84e291caf` |
| 11-22 01:28:55 | spin6-vs-spin8-reserved-article-evaluation | FINISHED / active | `c4eb4b4e2e4b4bb09c0455774b40b594` |

### word-energy-thrml-four-spin-parity (2 run)

| Masa MYT | Nama run | Status / lifecycle | Run ID |
|---|---|---|---|
| 11-19 15:40:03 | four-spin-learned-joint-parity | FINISHED / active | `ce2be3890c8e43bc9e74b4897feedc87` |
| 11-21 15:00:36 | posthoc-active-R-existing-chains | FINISHED / active | `1e60f084b58e4ca5a9098f13e57fe0c8` |

### word-energy-two-cue-fixtures (5 run)

| Masa MYT | Nama run | Status / lifecycle | Run ID |
|---|---|---|---|
| 11-21 14:04:22 | ising-hand-constructed-parity | FINISHED / active | `c61f719ebfe342f49a84fad256ff11aa` |
| 11-21 14:08:16 | ising-hand-set-two-minima-anchor-map | FINISHED / active | `1808b653756e4c1b9b3e7c23f51ac8a5` |
| 11-21 14:09:24 | posthoc-fixture-partition-readout | FINISHED / active | `e59553b0de3746d0af6f8faff08b79e1` |
| 11-21 14:15:10 | two-cue-data-supervision-audit | FINISHED / active | `0c6cc727385b4479928b6225f3ca35c1` |
| 11-21 14:17:20 | two-cue-four-token-bridge-data-audit | FINISHED / active | `646ddb48a81d464f9f097ee66a8b4643` |

### word-energy-wikitext2-four-spin-context (14 run)

| Masa MYT | Nama run | Status / lifecycle | Run ID |
|---|---|---|---|
| 11-19 15:32:53 | wikitext-four-spin-joint4-seed17 | FINISHED / active | `457aaa1ab2af46678844386986a61b32` |
| 11-19 15:33:30 | wikitext-four-spin-pair_add4-seed17 | FINISHED / active | `e939ae16e2aa4fa0a0baaf7fb846e8c8` |
| 11-19 15:33:57 | wikitext-four-spin-vector10-seed17 | FINISHED / active | `bf13c1856c884633adbea51758024039` |
| 11-19 15:34:13 | wikitext-four-spin-joint4_shuffled-seed17 | FINISHED / active | `069bd8f936c941129aee311d0af5aaa6` |
| 11-19 15:34:38 | wikitext-four-spin-joint4-seed29 | FINISHED / active | `1cca3e70769b42a7b8b5e64cf5987b08` |
| 11-19 15:35:06 | wikitext-four-spin-pair_add4-seed29 | FINISHED / active | `655a436a788f49abb4b3500b35ab930a` |
| 11-19 15:35:35 | wikitext-four-spin-vector10-seed29 | FINISHED / active | `07ab333a95e6489e8a0c37b5d88832a3` |
| 11-19 15:35:53 | wikitext-four-spin-joint4_shuffled-seed29 | FINISHED / active | `0a7ad8261ef84c0cadc4cab349795ba2` |
| 11-19 15:36:20 | wikitext-four-spin-joint4-seed43 | FINISHED / active | `b1de614b15144b9e98bb2a5e70584b31` |
| 11-19 15:36:52 | wikitext-four-spin-pair_add4-seed43 | FINISHED / active | `0dc398804071468d92247d7d8504bd8d` |
| 11-19 15:37:19 | wikitext-four-spin-vector10-seed43 | FINISHED / active | `d6981991a7bc4871b01e21246bdd79b3` |
| 11-19 15:37:37 | wikitext-four-spin-joint4_shuffled-seed43 | FINISHED / active | `287d769711ba4d489b24d23b2f117da8` |
| 11-19 15:39:30 | four-spin-repeated-wic-development | FINISHED / active | `1e43fb7e38524085b4807478b0dd503f` |
| 11-19 15:39:43 | four-spin-context-summary | FINISHED / active | `c05a1d631d814a9db373876c83d7d413` |

### word-energy-wikitext2-four-spin-readout (2 run)

| Masa MYT | Nama run | Status / lifecycle | Run ID |
|---|---|---|---|
| 11-20 16:44:27 | same-checkpoint-joint-vs-additive | FINISHED / active | `3127680692bb423d8bdd780515b7fd65` |
| 11-20 16:45:10 | same-checkpoint-readout-pair_add4 | FINISHED / active | `de8d4a33898c4cbd92c5880d09568df2` |

### word-energy-wikitext2-joint-context (15 run)

| Masa MYT | Nama run | Status / lifecycle | Run ID |
|---|---|---|---|
| 11-19 09:16:53 | joint-context-window-data | FINISHED / active | `f1b7db5231ed4a5788b566e388f8e731` |
| 11-19 09:17:27 | wikitext-joint-joint-seed17 | FINISHED / active | `d4ac69067db94b9ba6e9bee33e6d35da` |
| 11-19 09:17:50 | wikitext-joint-pair_add-seed17 | FINISHED / active | `cb6a51e8a6c045fe8d8c9d7600a800f0` |
| 11-19 09:18:10 | wikitext-joint-vector-seed17 | FINISHED / active | `238d4bdaa10b4d949c4cf7c5b162bc12` |
| 11-19 09:18:27 | wikitext-joint-joint_shuffled-seed17 | FINISHED / active | `dccc22087adb4af19e1c3d5a84a4bbaa` |
| 11-19 09:18:56 | wikitext-joint-joint-seed29 | FINISHED / active | `5459599bea1042d7ba4cc6cc9dd5e8e7` |
| 11-19 09:19:25 | wikitext-joint-pair_add-seed29 | FINISHED / active | `df570c9a41524b67865f761176181693` |
| 11-19 09:19:48 | wikitext-joint-vector-seed29 | FINISHED / active | `d4b280542ad84888983e65f6d96c2d46` |
| 11-19 09:20:05 | wikitext-joint-joint_shuffled-seed29 | FINISHED / active | `c9288b36529a48b2bb39729fe6a25fc2` |
| 11-19 09:20:28 | wikitext-joint-joint-seed43 | FINISHED / active | `1ca78c0254ef45688c6ab4dc850c99d9` |
| 11-19 09:20:51 | wikitext-joint-pair_add-seed43 | FINISHED / active | `92eba2d279114bb7b9da63a4c543a052` |
| 11-19 09:21:13 | wikitext-joint-vector-seed43 | FINISHED / active | `073d6ac07df149a8ade0be8ec257e527` |
| 11-19 09:21:32 | wikitext-joint-joint_shuffled-seed43 | FINISHED / active | `06ec285b31e44e3a8aae818fd6378788` |
| 11-19 09:22:36 | joint-repeated-wic-development | FINISHED / active | `48704618227d4d98b98056908c3b5591` |
| 11-19 09:22:45 | joint-context-summary | FINISHED / active | `29469e5750ab490eb6e8f4d2650cbeb8` |

### word-energy-window-scale-shared-fork (7 run)

| Masa MYT | Nama run | Status / lifecycle | Run ID |
|---|---|---|---|
| 11-20 16:54:56 | paired-joint4-17 | FINISHED / active | `1eb4520b22c24c5d95f73b627e3e77fb` |
| 11-20 16:55:17 | paired-vector10-17 | FINISHED / active | `e39982a310d344a7af4d0a6251799fe9` |
| 11-20 16:55:21 | paired-joint4-29 | FINISHED / active | `fa79f95f99ce4ca1b2cc4ae5cbc76e96` |
| 11-20 16:55:35 | paired-vector10-29 | FINISHED / active | `3cf20c4471ea4e869999bd89c6fb54e3` |
| 11-20 16:55:40 | paired-joint4-43 | FINISHED / active | `ecc90b2a0dd74d6fac7d9b7bd11494b0` |
| 11-20 16:55:55 | paired-vector10-43 | FINISHED / active | `828009df8f054d94b397f82c0844128b` |
| 11-20 17:31:06 | window-scale-decision | FINISHED / active | `649129b36f944ded9cbad0092381c7a7` |
