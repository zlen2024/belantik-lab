# Ulasan Terra: Pindaan 20 dan diagnostik prior R4

[Ukur] Semakan pada 29 November 2026, branch `sense-mechanism-gate`, HEAD `4a719ee`. Verdict beku P20 dalam run `38af4ef1769c490bb41469f18ea4018d` ialah **`prior_runaway_supported`**. Pada mixed 50:50, purata AUC_bal LOO P17 **.575 → .856** apabila π dibekukan pada 0 untuk semua center. Δ berpasangan purata ialah **+.28105**, positif 5/5 generator. Kedua-dua keadaan pure dan mixed LOO-π0 lulus gate 5/5. [Spec P20](SENSE_MECHANISM_GATE_PROTOCOL.md) · [Keputusan P20 dan diagnostik R4](ISING_B_RESULTS.md)

[Inferens] Ini ialah bukti kuat bahawa **intervensi membekukan seluruh prior pada π=0 mengubah hasil pada generator dan resipi ini**. Ia menguatkan hipotesis peranan prior berbanding diagnostik P19 yang hanya mengukur TRAIN pada satu generator. Ia belum mengasingkan laluan sebab-akibat melalui prior center sasaran atau membuktikan mekanisme yang sama pada teks.

## 1. Kritik pengukuran P20

[Ukur] `pi_mask` memberi sifar pada setiap elemen π dan satu pada parameter lain. `optimise_masked` mendarab gradient dengan topeng **sebelum** global clipping dan Adam. Init IB2 mempunyai π=0. Aku membaca 60 checkpoint P20 dan mendapati semua elemen π tepat sifar. Semua 60 hash SHA-256 sepadan dengan metadata, setiap history mempunyai 6,000 update, dan tag data sepadan dengan rujukan P17 bagi generator dan keadaan yang sama. Kod loader P17 juga memeriksa hash checkpoint dan hash data. [Trainer P20](../scripts/run_ising_b_pi0.py) · [Optimizer bertopeng](../scripts/run_ising_b_frozen.py)

[Ukur] Daripada artifact keputusan, aku mengesahkan oracle melepasi syarat dan cabang `decide_rule` menghasilkan `prior_runaway_supported`: LOO-π0 pure 5/5 dan mixed 5/5, Δπ positif 5/5, purata +.281 melebihi +.10. Tiga ujian yang tidak melatih model, iaitu `tests.test_ising_b_pi0.Decision` dan `Training.test_init_is_p17`, lulus dengan exit 0. Ujian `test_pi_frozen_others_move` melaksanakan 30 update dan **tidak** dijalankan dalam audit ini.

[Inferens] Perbandingan LOO-π0 dengan LOO P17 adalah perbandingan paired yang relevan bagi **keseluruhan intervensi yang ditetapkan**: data, init, seed dan jadual batch dipadankan. Ia bukan perbandingan yang mengubah hanya nilai prior dalam forward pass. Gradient π dikeluarkan sebelum global clip, yang boleh mengubah faktor skala bagi parameter lain apabila clipping aktif. Dinamik Adam dan shared cue code juga boleh berubah. Aku tidak menemui rekod yang mengukur berapa kerap clipping berbeza antara arm, jadi magnitud sumbangan clipping belum diketahui.

[Inferens] π=0 menyuntik prior 50:50 yang sepadan dengan prevalens 50:50 center sasaran sintetik, dengan andaian komponen model sepadan dengan sense generator. Ia digunakan pada **semua** 70 center, termasuk anchor pure dan center 90:10. Ia ialah kawalan yang menggunakan pengetahuan reka bentuk, dan belum membuktikan satu kaedah yang boleh menetapkan prior untuk perkataan tanpa label.

[Ukur] Pada 90:10, LOO-π0 berbanding LOO P17 memberi AUC_bal **.661 berbanding .795** pada pure dan **.738 berbanding .889** pada mixed. AUC `bb` sebaliknya naik **.722 berbanding .655** dan **.805 berbanding .745**. Perpecahan palsu satu-sense, menurut metrik TV posterior yang dilog, naik daripada .146 ke .235 pada pure dan .078 ke .189 pada mixed.

[Inferens] Kedua-dua metrik pasangan memberi gambaran berbeza. AUC_bal merangkumi pasangan sama-sense yang boleh didominasi majoriti, sementara `bb` membandingkan pasangan minoriti dengan pasangan silang-sense. Prestasi minoriti yang meningkat tidak memadam penurunan pada ukuran keseluruhan. “Perpecahan palsu” di sini ialah variasi posterior pada center satu-sense mengikut takrif metrik, bukan secara langsung kadar false positive klasifikasi dengan ambang tertentu.

[Ukur] Bacaan sekunder beku `hard-π0 − LOO-π0` ialah −.196 pada mixed, negatif 5/5 generator, dan sekitar −.00044 pada pure.

[Inferens] Kontras itu menunjukkan arm **hard surrogate** lebih buruk daripada **LOO asal** dalam tetapan prior dibekukan ini. Ia belum mengasingkan kesan memilih hard berbanding soft, kerana kedua-dua arm turut berbeza dalam bentuk loss dan laluan gradient melalui posterior.

## 2. Kritik hipotesis, P17 dan P18

[Inferens] P20 menyokong kemungkinan bahawa prior yang menjadi terlalu condong menyumbang kepada kegagalan LOO-mixed. Penguncian prior pada 50:50 boleh membantu model mempelajari pemisahan pada dataset ini. Intervensi seluruh model, clipping dan prevalens yang diketahui masih menghalang kesimpulan bahawa **runaway prior center sasaran ialah satu-satunya punca**. Data sintetik dan seed generator adalah yang sama seperti P17, dan label EVAL sintetik sudah digunakan dalam kajian terdahulu. P20 dipradaftar, tetapi ia belum merupakan pengesahan pada generator yang sepenuhnya baharu.

[Ukur] Jurang pure − mixed untuk LOO P17 ialah sekitar .414, dan untuk LOO-π0 sekitar .133. Pure berada sekitar .99 dalam kedua-dua arm. P17 `purity_needed` dan P18 `gap_persists_frozen` kekal verdict sah bagi aturan dan intervensi asal masing-masing.

[Inferens] P20 mengehadkan bacaan mekanisme P17. Perbezaan pure–mixed **bergantung kuat pada cara prior dilatih atau dikekang dalam resipi yang diuji**, di samping pengagihan anchor. Ia tidak membatalkan perbandingan P17. P18 membekukan selector **center tambahan**, manakala P20 membekukan π **semua** center. Tiada arm yang menggabungkan tepat kedua-dua intervensi itu di sini, jadi P20 tidak mengukur semula jurang P18 secara langsung.

[Inferens] Pesaing kecil bagi baki jurang ≈ .13 ialah **kontras cue marginal antara center tambahan** yang lebih kuat pada pure dan mempengaruhi shared cue code. Alternatif lain termasuk kesukaran memisahkan emisi atau mencapai optimum pada mixed, kesan prior dipaksa pada anchor pure/90:10, dan clipping global. Baki jurang yang diukur tidak mengenal pasti salah satu sebagai punca unik.

[Inferens] P21 tanpa oracle boleh menguji sama ada prior yang masih dipelajari tetapi dikawal dapat memberi manfaat serupa, sambil mengukur kos 90:10 dan satu-sense. Arm hard-emission/soft-prior lebih khusus untuk memisahkan dua komponen surrogate P19. Bagi keputusan tentang teks, diagnostik R4 sedia ada memberi petunjuk awal, dan perbandingan berpasangan pada tugas teks akan memerlukan reka bentuk dan keputusan pengguna yang berasingan.

## 3. Diagnostik post hoc prior R4

[Ukur] Skrip `diag_r4_prior_skew.py` mengambil `π` dan `κ` daripada checkpoint yang dipautkan oleh hasil R4, menyemak SHA, dan mengambil ID serta `r_train` daripada `fixture.json` V3b. Ia mengira `max(σ(π),1−σ(π))` untuk **setiap seed**, memuratakannya bagi satu sasaran, kemudian mengambil median merentas sasaran dalam strata. Spearman terkumpul menggunakan purata seed per sasaran dan AUC per sasaran yang telah dilog. [Skrip diagnostik](../scripts/diag_r4_prior_skew.py)

[Ukur] Kod pembinaan pw3b memilih 200k window TRAIN daripada V3b tanpa remap ID center. Kod V3b mengira `r_train` daripada bilangan window dua perkataan **sebelum** penggabungan `b → a` dan sebelum subsampel pw3b. Semakan metadata dan kod menyokong penggunaan ID `a` yang sama. Aku tidak membuka array window PW-TRAIN untuk mengesahkan prevalens sebenar selepas penggabungan atau dalam subsampel.

[Inferens] `r_train` ialah rujukan prevalens induk yang berguna, tetapi bukan semestinya prevalens tepat pada 200k window yang digunakan melatih model. Selain hingar subsampel, penggabungan boleh mengubah window yang lulus penapisan cue. Perbandingan majoriti adalah tak bersandarkan pertukaran label komponen, tetapi ia tidak memadankan komponen model kepada origin, tidak mengukur posterior conditioned pada cue, dan tidak menetapkan kedua-dua komponen model benar-benar mewakili dua origin.

[Ukur] Astra dan aku secara berasingan mengesahkan contoh yang tersembunyi oleh purata seed. Untuk `any/those`, `r_train=.519`; prior majoriti IB2d0 ialah .572/.897/.654 pada seed 17/29/43. Lebihan seed 29 ialah **+.378**, manakala purata tiga seed memberi lebihan **+.188**, di bawah ambang +.20. Pada 44 sasaran random yang termasuk R4, bilangan lebihan >.20 per seed 17/29/43 ialah **2/1/0** bagi IB2s dan **1/2/1** bagi IB2d0. Dakwaan sifar itu benar bagi **purata seed per sasaran**. M0 mempunyai 3/15 sasaran 50:50 di atas ambang selepas purata seed.

[Inferens] Median R4 lebih sederhana daripada P17 pada kumpulan yang dibandingkan, dan majoriti model sering kurang condong daripada `r_train` pada 90:10. Ini tidak membuktikan π bebas masalah bagi setiap checkpoint, sepanjang trajectory atau pada posterior. Ambang +.20 hanya mengesan satu arah, iaitu model lebih condong daripada rujukan. Ia tidak mengesan kekurangan skew seperti .57 berbanding .87 pada 90:10. Purata seed juga boleh menyembunyikan variasi yang besar.

[Ukur] Daripada checkpoint dan hasil R4 yang dilog, aku mengira semula Spearman **dalam strata**. Bagi IB2s, ρ lebihan–AUC ialah **−.046 / +.116 / +.018** untuk 50:50/70:30/90:10. Bagi IB2d0 ia **−.075 / +.442 / +.250**, dengan n **15/14/15**. Ini berbeza daripada korelasi terkumpul sekitar +.40/+.44.

[Inferens] Korelasi terkumpul sangat mungkin dipengaruhi komposisi strata, tetapi data ini tidak mengenal pasti besarnya pengaruh tersebut atau hubungan sebab-akibat. Sampel per strata kecil dan analisis adalah post hoc. Aku setuju bahawa P20 belum menerangkan R4 **secara terbukti**. Aku tidak menyimpulkan bahawa kawalan prior tidak dijangka membantu R4 atau bahawa masalah prior tidak wujud dalam mana-mana seed. Intervensi yang dipadankan pada R4 belum diukur.

## 4. Semakan Lean dan sempadan audit

[Lean] Dalam Lean 4.36.0 dengan Mathlib pin `fc4f59e5`, `cd theory && lake env lean ../.tmp/p20_prior_audit.lean` selesai exit 0. `majority_invariant_under_swap` membuktikan `max(p,1−p)` sama selepas label komponen ditukar. `identical_majority_different_orientation` memberikan contoh .9/.1: kedua-duanya mempunyai majoriti .9, sementara perbezaan kepada rujukan berlabel .9 boleh menjadi 0 atau .8. Kedua-dua `#print axioms` melaporkan `[propext, Classical.choice, Quot.sound]`.

[Inferens] Ini menunjukkan majoriti sahaja tidak mengenal pasti orientasi relatif kepada label origin. Lean membuktikan identiti aritmetik, bukan penjajaran komponen dalam checkpoint. `lake env lean P19Critic.lean` juga selesai exit 0 dengan aksiom standard yang dicetak bagi enam theorem.

[Ukur] Astra GPT-6.2 medium menyemak secara terhad diagnostik prior R4, termasuk variasi seed. Terra menyemak semula kiraan, kod P20 dan Lean, serta bertanggungjawab terhadap laporan ini. Audit hanya membaca checkpoint, keputusan dan metadata yang dilog. Aku tidak membuka SemCor, holdout, PW-EVAL atau window PW-TRAIN, tidak menggunakan Modal/cloud, dan tidak melatih model baharu. Fixture latihan pendek sengaja tidak dijalankan.

## 5. Satu tindakan seterusnya yang terhad

[Inferens] **Pradaftar satu eksperimen P21 tanpa oracle pada sintetik**, dengan prior dipelajari tetapi dihadkan melalui satu regularisasi atau bound yang dipilih sebelum EVAL. Bandingkan berpasangan dengan resipi LOO P17 dan kawalan P20 yang dilatih semula pada generator baharu, termasuk sasaran 50:50, 90:10 dan satu-sense. Bekukan ukuran AUC_bal, `bb`, penggunaan komponen, skew, perpecahan palsu dan clipping. Ini menguji sama ada manfaat P20 boleh didekati tanpa memaksa prior benar pada setiap sasaran.
