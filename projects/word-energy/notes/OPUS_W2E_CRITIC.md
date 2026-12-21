# Critic Word2Energy Fasa A/B: keputusan leksikal dev (Claude Opus 5.5)

Tarikh: 8 Disember 2026. Skop: rekod **development** sahaja (150 dokumen dev, 3 seed). Tiada SemCor, holdout, GATE, PW-EVAL atau `eval_*` dibuka. Tiada Modal/cloud/GPU. Tiada fail kod, ujian, nota beku atau `experiments/w2e/dev` diubah. Diagnostik critic berada di `.tmp/critic_w2e/` (CPU tempatan, `execution_tier=classical`, `device_class=cpu_gpu_simulator`). Fail Lean baharu: `theory/W2ECriticBounds.lean`.

Tag: **[Ukur]** = diukur dalam giliran ini atau dibaca terus daripada artifak; **[Lean]** = disemak kernel Lean pada pernyataan yang dinyatakan; **[Inferens]** = tafsiran aku.

Sumber yang dibaca: `notes/ASTRA_WORD2ENERGY_ARCH_PLAN.md` (§3, §5.B, §7), `notes/W2E_PREREG_PHASE_AB.md`, `word_energy/w2e/{core,model,train,evaluate,gate,data,experiment}.py`, `scripts/w2e_cli.py`, `tests/test_w2e_core.py`, `experiments/w2e/dev/{analysis,lr_selection,diagnostics,bench}.json` dan `done.json` setiap run, MLflow run agregat `cab0b39d64864a0090e58045a265149a` (baca sahaja: status FINISHED, tag `execution_tier`, `device_class`, `energy_convention`, `variable_encoding`, `data_hash`, `limitations`, `semcor_read`, `final_eval_opened`, H1/H2 ada).

---

## 0. Ringkasan verdict critic

- [Ukur] Angka yang dilaporkan **betul dan boleh diulang**. CE dikira semula dengan numpy dari awal (enumerasi 2^K, logsumexp sendiri) bagi enam run seed 17: beza maksimum 8.9e-16 nats. Latihan semula B dan SGNS-d6 seed 17 menghasilkan CE epoch 8 yang sama bit demi bit dengan `done.json`.
- [Ukur] Tiada kebocoran split yang bermakna. Data dibina semula daripada parquet dengan hash array yang sama. Tajuk bertindih 0. Hanya 11/4,362 baris dev (542 aksara, boilerplate seperti "Note : Flags indicate…") wujud tepat dalam train. 0.22% 8-gram dev wujud dalam train.
- [Ukur] Jurang B−SGNS-d6 dan STOP H2 **tidak bergantung** pada had 8 epoch. Dengan pemilihan epoch oracle pada dev (seed 17, 24 epoch), B terbaik 5.8602 dan SGNS-d6 terbaik 5.8245, jadi jurang ialah .0357 > .02. J0 kekal lebih baik daripada B, dan J0K11 lebih baik dengan .0165. Keputusan ini juga tidak bergantung pada saiz data dalam julat 4×. Pada 400k pasangan (seed 17, deskriptif), B−u6 = +.029, J0−B = −.002 dan J0K11−B = −.039.
- [Inferens] Eksperimen sah untuk apa yang ia ukur. Kesimpulan **H1 = INCONCLUSIVE** (coverage gagal, tiada similarity) dan **H2 = STOP** adalah betul mengikut aturan beku. Label `H1_ce_component = STOP` hanya deskriptif. Pelan §7 meletakkan STOP H1 di bawah syarat "benchmark yang sensitif" selepas coverage lulus, jadi ia tidak boleh dilapor sebagai STOP H1 berlesen.
- [Inferens] Tafsiran perlu diperketat. (a) Rejim data sangat kecil: model kiraan bersmoothing pada 100k pasangan yang sama (α dipilih pada dev, deskriptif) mencapai 5.8116, lebih baik daripada semua arm terlatih. Dengan semua 2.41 juta pasangan train ia mencapai 5.533. (b) Pada 100k, sekitar .017 daripada jurang .039 ialah kos **tying/PSD** yang dikongsi dengan SGNS tied. Ia berpunca daripada data window ±2 yang heterofilik. (c) Baki ≈ .022 ialah kos khusus kepala B K=6 berbanding vektor tied. Pada 4× data, komponen (b) hilang (t11 < u6), manakala (c) membesar kepada ≈.038.
- [Lean] Tiga lema baharu dibina tanpa `sorryAx`. Lema itu ialah batas |S_B| ≤ c, implikasi heterofili selepas softmax, dan fakta bahawa dot product tied memenuhi premis yang sama. Aksiom: `propext`, `Classical.choice`, `Quot.sound`.

---

## 1. Kritik eksperimen

### 1.1 Ketepatan pengiraan (sign, numerik, laluan latih lawan nilai)

| Semakan | Hasil |
|---|---|
| Suite ujian `tests/run_w2e_tests.py` | [Ukur] 18/18 PASS (termasuk transfer lawan brute force, enumerasi lawan transfer, witness 65/64 dan 1057/1040 lawan 1060/1040, gradient lawan central difference, resume bitwise). |
| `core.log_z_star` (transfer) lawan oracle `brute_log_z_star` | [Ukur] Diuji dalam suite pada K≤4, m≤2. Oracle berasingan secara kod (enumerasi numpy 2^{LK}). Tanda: `L_w = h·s + Σ J s_i s_{i+1}`, interaksi `+λ s_i t_i`, `S = log Z_pair − log Z_w − log Z_v`. Ini sepadan dengan pelan §5.B. |
| `model.pair_g` (latihan, transfer) lawan `model.g_matrix` (nilai, enumerasi) pada parameter B **terlatih** (s17, \|h\|≈.94, \|J\|≈1.05) | [Ukur] 300 pasangan rawak, beza maksimum 7.5e-15. |
| CE dikira semula dari awal dengan numpy (bukan `core`/`evaluate`) | [Ukur] B, J0, sharedJ, J0K11, SGNS-u6 dan SGNS-t11 (s17) memberi beza CE@T* dan CE@T=1 ≤ 8.9e-16. Carian grid T (141 titik log) memberi minimum dalam 2e-6 nats daripada T* tersimpan, jadi `fit_temperature` tidak terperangkap. |
| Offset dan kalibrasi | [Ukur] Latihan `x = g + b + log(f_pair/ν)` (`train.py:24–25`). Penilaian `p_T ∝ f_pair·exp(g/T)` (`evaluate.py:18`). T hanya membahagi g dan offset tidak diskala. Ini mengikut pelan §5 "arm offset eksplisit". Konvensyen sama untuk semua arm. |
| Product-of-marginals | [Ukur] `h' = artanh(∂ log Z/∂h) = artanh(E_q s_i)`, `J'=0`, dengan λ, γ, b dan T_B dikekalkan (`model.py:122–129`). Ini tepat kerana bagi spin bebas `E s_i = tanh h_i`. Ujian memastikan min dipelihara. |
| Gate | [Ukur] `gate.py` sepadan dengan jadual pelan §7: H1 GO/STOP/INCONCLUSIVE termasuk tepi (U95=.02 → GO; L95(B−uni)≥0 → STOP), H2 STOP jika mana-mana U95<.01, dan GO jika semua L95≥.01. Penambahan prereg: jika SGNS tidak mengatasi unigram, H2 INCONCLUSIVE. Ujian sempadan wujud (`test_gate_boundaries_and_missing_inputs`). |
| Bootstrap | [Ukur] `analyze()` mempuratakan beza per dokumen merentas tiga seed, kemudian resample 150 dokumen dengan kunci 20261208. Draw yang sama digunakan untuk semua perbandingan kerana generator dimulakan semula dengan kunci sama. Kuantil 5% dan 95% sepadan dengan prereg §3. |

[Inferens] Aku tidak menemui ralat tanda, ralat numerik atau ketidakpadanan laluan latih/nilai yang boleh menghasilkan jurang .039 atau STOP H2.

### 1.2 Split, kebocoran dan penyalahgunaan data

- [Ukur] `data.build()` dibina semula daripada `train.parquet` (SHA beku). Hash semua array sama dengan `experiments/w2e/data/manifest.json`. Vocabulary, f_pair dan ν dikira daripada dokumen train sahaja (`data.py:103–125`). Pasangan dev hanya datang daripada `token_stream(dev_docs)` (`data.py:110,114`).
- [Ukur] Pertindihan: 11 baris dev yang sama tepat dengan baris train, kesemuanya nota jadual boilerplate. 8-gram dev yang muncul dalam train: 0.22%. Kesannya diabaikan untuk CE window ±2.
- [Ukur] Pemilihan lr (seed 17) dan padanan T menggunakan **set dev yang sama** dengan perbandingan akhir. [Inferens] Bias optimisme kecil: T ialah satu skalar pada 771,760 pasangan, dan CE rata di sekitar T* (beza <2e-6 antara T* dan grid). Pemilihan 1-daripada-4 lr pada seed 17 berskala ~10⁻³, jauh di bawah .039. Ini bukan punca jurang. Ia tetap menjadikan semua nombor **dev-tuned**, bukan anggaran generalisasi buta.

### 1.3 Pengoptimuman dan tuning yang tidak sama (8 epoch, grid lr, tepi sgns_t11)

- [Ukur] Trajektori 24 epoch, seed 17, lr terpilih, CE dev @T* (`.tmp/critic_w2e/traj_*.json`). Epoch 8 menghasilkan semula `done.json` tepat.

| Arm | CE @ep8 | CE terbaik (epoch) | CE @ep24 | train loss ep8 → ep24 | T* ep8 → ep24 |
|---|---|---|---|---|---|
| B | 5.8635 | 5.8602 (14) | 5.8636 | 2.414 → 2.343 | 1.75 → 2.27 |
| J0 | 5.8606 | 5.8585 (14–16) | 5.8585 | 2.429 → 2.371 | 1.49 → 1.92 |
| sharedJ | 5.8625 | 5.8625 (8) | 5.8692 | 2.406 → 2.369 | 1.77 → 2.26 |
| J0K11 | 5.8437 | 5.8437 (8) | 5.8493 | 2.356 → 2.262 | 1.64 → 2.22 |
| SGNS u6 | 5.8270 | 5.8245 (6) | 5.8439 | 2.400 → 2.368 | 1.57 → 2.00 |
| SGNS t11 | 5.8408 | 5.8404 (6) | 5.8498 | 2.355 → 2.279 | 1.50 → 2.10 |

- [Ukur] Train loss yang terus menurun bukan petanda kurang latihan pada dev. Semua arm mencapai minimum dev pada epoch 6–16, kemudian overfit. T* meningkat secara monotonik, iaitu model semakin terlalu yakin. Pada epoch 8, train loss B (2.414) lebih tinggi daripada sharedJ (2.406) walaupun sharedJ bersarang dalam B. Jadi B memang kurang dioptimumkan pada epoch 8, kerana J per perkataan hanya menerima gradient jarang. Menjelang epoch 24, train loss B (2.343) lebih rendah daripada sharedJ/J0 tetapi CE dev tidak bertambah baik. Kapasiti tambahan B dipakai untuk menghafal, bukan untuk generalisasi.
- [Ukur] Dengan epoch oracle per arm (seed 17, deskriptif): B−SGNS-u6 = +.0357, J0−B = −.0017, sharedJ−B = +.0023, J0K11−B = −.0165. [Inferens] Tiada gain H2 yang menghampiri margin .01 kecuali sharedJ, yang masih ~4× di bawah margin. Komponen CE H1 dan STOP H2 kekal di bawah pembetulan latihan ini.
- [Ukur] Grid lr: T* meningkat dengan lr bagi setiap arm (contoh SGNS-u6: .003→1.12, .1→2.62). Pada 8 epoch tetap, lr berfungsi sebagai **regulariser/early-stopping tersirat**. sgns_t11 memilih lr .003 di tepi grid. Trajektori menunjukkan t11 pada lr .003 mencapai minimum pada epoch 6 (5.8404) berbanding 5.8408 pada epoch 8. [Inferens] Lanjutan grid ke bawah mungkin memperbaiki t11 sebanyak ~10⁻³. Jika berlaku, jurang B−t11 (+.0217) menjadi lebih besar, jadi tepi ini konservatif bagi dekomposisi di §1.5.

### 1.4 Rejim data dan kawalan lemah

- [Ukur] Hanya 50,000 daripada 1,206,503 pasangan tak berarah train yang sah (4.1%) digunakan (`data.py:115`), mengikut "100k pasangan positif" dalam pelan §7. Semua arm berada .07–.11 nats di bawah unigram.
- [Ukur] Model kiraan `p(v|w) = (c(w,v) + α f_pair(v))/(c(w)+α)` pada **100k pasangan yang sama** memberi 5.8116 pada α=800. α ini dipilih pada dev, jadi angka ini optimistik dan deskriptif sahaja. Ia masih lebih baik daripada SGNS-u6 (5.8265) dan B (5.8652). Pada **semua** pasangan train ia mencapai 5.5327 (α=500, masih di tepi grid).
- [Inferens] Maknanya benchmark ini mengukur bias induktif di bawah kekurangan data yang teruk, bukan had kapasiti representasi. Kawalan kiraan/PPMI tersenarai dalam pelan §7 "Data dan perbandingan" tetapi tidak termasuk dalam matriks prereg. Ketiadaan itu tidak membatalkan perbandingan B lawan SGNS. Namun ayat seperti "B mendekati SGNS" atau "J_w tidak berguna" mesti disertai syarat "pada 100k pasangan, 8 epoch".
- [Ukur] Diagnostik 4× data (400k pasangan tak berarah, 8 epoch, lr sama, seed 17; f_pair dibina semula daripada pasangan lebih besar; deskriptif): semua arm bertambah baik ≈.08–.10 nats, tetapi B kekal > u6 + .02 dan J0 ≤ B (§1.7).

### 1.5 Had struktur kepala B, simetri dan heterofili

- [Lean]+[Ukur] Kernel B dan SGNS tied memenuhi `2g(a,b) ≤ g(a,a)+g(b,b)`: B melalui Cauchy–Schwarz pada `exp S_B` (`W2ECauchySchwarz.lean`), dan tied melalui `w2e_tied_dot_cs`. Selepas softmax dengan prior positif, `w2e_softmax_heterophily` memberi `p(b|a)p(a|b) ≤ p(a|a)p(b|b)`. [Ukur] Pada skor terlatih, peratus jisim pasangan dev yang melanggar syarat ini ialah: B 0.0%, SGNS t11 0.0% dan **SGNS u6 70.9%**. Dalam PMI empirik semua pasangan train (add-0.5), 93.3% jisim pasangan bukan-diri dalam top-200 perkataan melanggar syarat itu, dan 87.4% bagi top-1000. Pasangan diri hanya 0.85% dan 0.48% daripada jisim.
- [Inferens] Data window ±2 (perkataan fungsi diikuti kandungan) bersifat **heterofilik secara dominan**. Comparator primer untied boleh mewakili ini, manakala B dan tied tidak. Pada 100k pasangan, ini menjelaskan sekitar .017 daripada jurang: t11−u6 = 5.8435−5.8265. Pada 4× data kesan ini terbalik (§1.7). Pelan §3 H4 meramalkan perkara ini: "jurang lawan SGNS untied boleh datang daripada keperluan similarity indefinite". Kawalan signed-bilinear dalam pelan §7 item 6, yang direka untuk memisahkan kesan ini, **tidak dilaksanakan** dalam matriks prereg.
- [Ukur] Baki jurang: B−t11 = +.0217 [L95 .0199, U95 .0236]. J0K11 (5.8456) hampir sama dengan t11 (5.8435). [Inferens] Kos khusus Ising pada K=6 ialah ≈.02 berbanding vektor tied dengan parameter sepadan. Kos ini bukan kos simetri.
- [Lean]+[Ukur] Batas skor: `w2e_score_bounded` memberi |S_B| ≤ Kλ, jadi |g| ≤ γKλ = 3.163 bagi B s17. [Ukur] Nilai maksimum \|g\| ialah 3.162, jadi batas dicapai, tetapi hanya 0.66% entri dan 1.28% pasangan dev melebihi 90% batas. Purata julat baris B (4.88) lebih besar daripada t11 (4.07). [Inferens] Batas ini tidak mengikat secara material. Menurut diagnostik, λ dan γ boleh dilatih dan tidak bergerak ke arah julat yang lebih besar (λ≈.80, γ≈.66).
- [Ukur] Bentuk landskap: entropi q_w purata B ialah .98 nats (exp H ≈ 3.7 keadaan efektif), berbanding J0 2.35. 72% perkataan mempunyai keadaan teratas >.5, dan semua 64 keadaan muncul sebagai argmax. Korelasi antara G terlatih dan kernel Hamming kod keras `γλ s*_w·s*_v` ialah .81. [Inferens] J_w membolehkan q_w menjadi tajam, lalu B berkelakuan hampir seperti **kod binari 6-bit dengan similarity Hamming**. Ini kernel berkuantum dan PSD. Hipotesis ini selaras dengan B < J0 pada dev walaupun B mempunyai train loss lebih rendah selepas latihan panjang.

### 1.6 Seed dan kuasa

- [Ukur] Sisihan antara seed kecil. CE@T* B ialah 5.8635/5.8654/5.8666, dan u6 ialah 5.8270/5.8238/5.8286. Semua perbandingan primer mempunyai tanda yang sama pada setiap seed (dari `per_seed`). SE dokumen bagi B−u6 ialah .0011, iaitu MDE 80% = .0027 ≪ .02. [Inferens] Tiga seed mencukupi untuk tanda dan magnitud jurang ini. CI tetap bersyarat pada seed yang diuji dan pada **set dev yang juga digunakan untuk tuning**.

### 1.7 Diagnostik 4× data

[Ukur] 400k pasangan tak berarah (800k berarah) dibina semula dengan `data.build(n_undirected=400000)`. f_pair diambil daripada pasangan baharu, manakala split, vocab, ν dan pasangan dev tidak berubah. Konfigurasi: seed 17, lr terpilih pada 100k (tidak ditala semula), 8 epoch. Ini rekod deskriptif tanpa bootstrap (`.tmp/critic_w2e/log_big_*.txt`).

| Arm | CE@T* ep8, 100k (rasmi s17) | CE@T* ep8, 400k | T* 400k |
|---|---|---|---|
| B | 5.8635 | 5.7844 | 1.19 |
| J0 | 5.8606 | 5.7820 | 1.11 |
| J0K11 | 5.8437 | 5.7454 | 1.16 |
| SGNS t11 | 5.8408 | 5.7463 | 1.15 |
| SGNS u6 | 5.8270 | 5.7550 | 1.11 |

- [Ukur] Dengan 4× data: B−u6 = +.0294 (masih > .02); B−t11 = +.0382; J0−B = −.0024; J0K11−B = −.0390. Susunan SGNS **terbalik**, iaitu t11 lebih baik daripada u6 sebanyak .0087. T* jatuh ke ~1.1–1.2, jadi overfit berkurang.
- [Inferens] (i) Komponen CE H1 dan STOP H2 tidak hilang apabila data ditambah 4×. J_w masih tidak memberi gain berbanding J0 pada K sama. (ii) Kos tying/PSD (§1.5) bergantung pada skala. Pada 100k, heterofili menguasai (u6 > t11). Pada 400k, kapasiti/rank menguasai (t11 > u6). (iii) Jurang B kepada model parameter-sepadan (J0K11, t11) **membesar** daripada ≈.02 kepada ≈.038. Bukti ini menunjuk kepada had kapasiti kernel pasangan K=6 (64 keadaan, kod hampir diskret) sebagai komponen yang semakin dominan, bukan kepada simetri. Ini satu seed, dengan lr tidak ditala semula. Ia tidak boleh menggantikan gate.

### 1.8 Tuntutan yang tidak disokong (risiko pelaporan)

- [Inferens] "H1 STOP" tidak boleh dilaporkan. Yang sah: "komponen CE melepasi syarat STOP secara deskriptif; H1 INCONCLUSIVE kerana coverage 74.5%/73.1% < 90% dan tiada set similarity berlesen".
- [Inferens] "J_w tidak menyimpan maklumat berguna" juga terlalu luas. Product-of-marginals memburukkan CE sebanyak .0086 [.0082, .0090], jadi checkpoint B **memang** menggunakan korelasi. Yang gagal ialah nilai tambah berbanding model ringkas yang dilatih semula (J0, J0K11), yang boleh menggantikan maklumat itu. Ini tepat seperti dibezakan dalam pelan §7.5.
- [Inferens] Equal-compute tidak dilaporkan. Pelan §7 meminta "laporan equal-compute". J0K11 menggunakan Q=2048 keadaan berbanding 64 bagi B.

---

## 2. Kritik hipotesis

### H1: satu landskap per perkataan menandingi SGNS (CE dan similarity)

- [Ukur] Ramalan yang gagal: "U95(CE_B − CE_SGNS-d6) ≤ .02". Nilai terukur ialah +.0387 [.0369, .0405], dan dengan epoch oracle +.0357.
- [Inferens] Status: **belum diuji secara sah**, bukan ditolak. Ada tiga sebab. (1) Gate coverage gagal kerana sifat V=2,000, dan pelan meletakkan STOP di bawah syarat coverage lulus. (2) Komponen similarity tiada. (3) Rejim data 4% bermakna semua model hampir unigram (.07–.11 nats), sedangkan data yang sama membenarkan ≥.40 nats. Namun keputusan ini ialah **bukti dev yang konsisten menentang** versi kuat H1 bagi kepala B simetri λ≥0 pada K=6. Jurang adalah 2× margin, stabil merentas seed, dan stabil terhadap panjang latihan.
- [Inferens] Hipotesis pesaing terkecil (**H1-alt**): jurang B−SGNS-u6 berpunca daripada dua had kepala pasangan, bukan daripada idea landskap per perkataan. Had pertama ialah (i) kekangan homofili PSD, yang dikongsi dengan tied (≈.017 pada 100k) pada data heterofilik. Had kedua ialah (ii) kapasiti kernel K=6 (64 keadaan, berkelakuan seperti kod 6-bit). Diagnostik 4× data menunjukkan (ii) semakin dominan apabila data bertambah. Ramalan boleh diuji: B dengan λ **bertanda** tetap (contohnya λ_i<0 pada separuh koordinat, sama seperti `diag(±1)` pelan §7.6, yang kekal simetri tetapi tidak PSD) serta SGNS signed-bilinear tied sepatutnya memulihkan sebahagian besar daripada komponen (i) pada 100k. Komponen (ii) hanya boleh diuji dengan K lebih besar dan bajet parameter yang dipadankan semula, iaitu prereg berasingan.
- [Inferens] Bukti yang akan mengubah kesimpulan: (a) set similarity berlesen dengan coverage ≥80% dan Δρ dalam margin; (b) V atau tokenisasi yang mencapai coverage ≥90% dengan prereg baharu; (c) B bertanda λ yang mencapai U95(B−u6) ≤ .02 pada data dan bajet yang sama.

### H2: J khusus perkataan menyimpan maklumat berguna di luar medan

- [Ukur] Ramalan yang gagal: L95 gain ≥ .01 pada semua empat comparator. Tiga gain bertanda negatif: J0 −.0035, sharedJ −.0018, J0K11 −.0196. Product-of-marginals +.0086 di bawah margin.
- [Inferens] Status: **STOP sah untuk scale J_w berdasarkan bukti leksikal pasangan ini**. Ini bukan penolakan umum terhadap J_w. Pelan §5.B membuktikan bahawa data pasangan **tidak dapat mengenal pasti J** (witness K=2: q dan q′ memberi skor pasangan yang sama). Objektif pasangan secara struktur tidak boleh memberi ganjaran kepada maklumat korelasi yang hanya kelihatan dengan ≥3 occurrence. H2 diuji pada objektif yang paling lemah untuk mengesannya. Ini dijangka oleh pelan, dan keputusan STOP konsisten dengannya.
- [Inferens] Hipotesis pesaing terkecil (**H2-alt**): pada rejim pasangan dengan data kecil, J_w hanya menambah kebebasan untuk menajamkan q_w menjadi kod diskret (entropi .98 lawan 2.35 nats), yang memudahkan hafalan. Bukti: B mempunyai train loss lebih rendah tetapi dev lebih buruk selepas 24 epoch. Namun pada 4× data, J0−B masih −.002 (§1.7), jadi penjelasan "hafalan data kecil" sahaja tidak mencukupi. Penjelasan yang lebih ringkas: pada objektif pasangan, nilai bagi J_w tidak boleh dikenal pasti dan ia tidak memberi gain. Ujian yang masih terbuka: dengan objektif konteks m≥1 (track konteks, pelan §5.B), J_w sepatutnya menunjukkan gain jika H2 benar. Bagi objektif pasangan, H2 tidak boleh lulus dengan cara yang bermakna kecuali korelasi memberi kelebihan bentuk kernel.
- [Inferens] Bukti yang akan mengubah kesimpulan: gain J_w ≥ .01 lawan J0K11 pada objektif konteks atau tiga-occurrence, dengan prereg baharu dan selepas H1 dibuka semula. Fasa C dalam prereg semasa disekat kerana H1 bukan GO.

---

## 3. Lean

| Tuntutan | Status |
|---|---|
| CS log-kernel: `2 log⟨x,y⟩ ≤ log⟨x,x⟩ + log⟨y,y⟩` (`theory/W2ECauchySchwarz.lean`, `w2e_log_cauchy_schwarz`) | [Lean] Dibina semula dalam giliran ini: `cd theory && lake env lean W2ECauchySchwarz.lean`. Aksiom: `propext`, `Classical.choice`, `Quot.sound`. |
| `w2e_score_bounded`: p, q vektor kebarangkalian atas `Fintype ι`, dan `exp(−c) ≤ k s t ≤ exp c` ⇒ `−c ≤ log Σ_s Σ_t p_s q_t k_{st} ≤ c` | [Lean] Fail baharu `theory/W2ECriticBounds.lean`, terbukti. Pemetaan (di atas kertas, tidak diformalkan): `k(s,t)=exp(λ s·t)` pada {−1,1}^K, λ≥0 ⇒ c=Kλ. |
| `w2e_softmax_heterophily`: g simetri pada (a,b), `2g(a,b) ≤ g(a,a)+g(b,b)`, T>0, f>0, Z>0 ⇒ `p(b|a)p(a|b) ≤ p(a|a)p(b|b)` dengan `p(v|w)=f v·exp(g w v/T)/Z w` | [Lean] Terbukti. Ini menutup langkah "selepas softmax" dalam pelan §5.B yang sebelum ini hanya atas kertas. |
| `w2e_tied_dot_cs`: `2⟨u,v⟩ ≤ ⟨u,u⟩+⟨v,v⟩` | [Lean] Terbukti. Ia menunjukkan SGNS tied berkongsi kekangan heterofili B, jadi kekangan ini tidak menjelaskan jurang B−t11. |

- Arahan: `cd projects/word-energy/theory && lake env lean W2ECriticBounds.lean`. Toolchain `leanprover/lean4:v4.36.0` (Lean 4.36.0, Lake 5.0.0), Mathlib dipin `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`. Import khusus: `Mathlib.Analysis.SpecialFunctions.Log.Basic`, `Mathlib.Algebra.Order.BigOperators.Ring.Finset`. Tiada diagnostik ralat. SHA-256 fail: `130c373e…8694a5`.
- `#print axioms` (dalam fail, dijalankan oleh `lake env lean`): ketiga-tiga teorem bergantung pada `[propext, Classical.choice, Quot.sound]`, tanpa `sorryAx`. Percubaan pertama gagal kerana `div_add_div_same` tiada dalam Mathlib yang dipin. Ia diganti dengan `← add_div`. Fail ini tidak berada dalam `lean_lib WordEnergy`, jadi audit aksiom dibuat dalam fail yang sama dan tiada probe import modul berasingan.
- Had: teorem menyemak pernyataan nombor nyata sahaja. Teorem tidak mengesahkan kod JAX, latihan, data atau sebarang hasil CE. Pengkhususan `k = exp(λ s·t)` ⇒ c=Kλ dibuat atas kertas.
- Tidak berbaloi atau tidak terpakai dalam bajet ini: (i) H1/H2 ialah tuntutan statistik dan tidak boleh diformalkan. (ii) Ketidakbolehkenalpastian J daripada pasangan, iaitu witness K=2 pelan §5.B, sudah diuji secara exact dengan pecahan rasional dalam `test_two_spin_known_answer_fixtures`. Formalisasi Lean bagi jumlah 16 keadaan mungkin tetapi melebihi ~10 minit dan tidak mengubah keputusan.

---

## 4. Senarai kecacatan (mengikut keterukan)

1. **Sederhana, tafsiran**: kawalan signed-bilinear pelan §7 item 6 tidak berada dalam matriks prereg (`notes/W2E_PREREG_PHASE_AB.md:28`). Tanpanya, comparator primer untied tidak dapat dipisahkan daripada kos PSD/heterofili. Ini tidak membatalkan gate, tetapi mengehadkan apa yang boleh disimpulkan tentang "landskap per perkataan".
2. **Sederhana, tafsiran**: rejim data 4% (`word_energy/w2e/data.py:115`, n_undirected=50,000 daripada 1,206,503) ditambah ketiadaan kawalan kiraan/PPMI (pelan §7 "Data dan perbandingan"). Model kiraan pada data yang sama mengatasi semua arm. Ini mengikut spesifikasi smoke pelan, tetapi had ini mesti ditulis dalam setiap kesimpulan.
3. **Rendah, pelaporan**: `analysis.json` merekod `"H1_ce_component": "STOP"` (`word_energy/w2e/experiment.py:139`) di sebelah `"H1": "INCONCLUSIVE"`. Label ini mudah dibaca sebagai STOP berlesen. Cadangan: tambah nota "deskriptif; gate coverage gagal" tanpa mengubah logik.
4. **Rendah, protokol**: 8 epoch tetap tanpa early stopping (`experiment.py:13`, `train.py:76`). Grid lr bertindak sebagai regulariser tersirat, dan sgns_t11 berada di tepi grid (`lr_selection.json`, `edge: true`). Trajektori menunjukkan kesan pada ordering kecil (§1.3).
5. **Rendah**: laporan equal-compute (pelan §7 H2 dan baris 196) tiada. J0K11 menggunakan 2048 keadaan lawan 64.
6. **Remeh**: `model.py:118` mengira `raw_gamma` sebagai parameter aktif untuk arm SGNS walaupun γ tidak digunakan dalam `pair_g`/`g_matrix` SGNS. Kesannya +1 parameter global, tiada kesan pada keputusan.

Tiada kecacatan ditemui dalam `core.py` (transfer/oracle), `evaluate.py` (CE/T), `gate.py` (aturan) atau `analyze()` (pairing/bootstrap) yang mengubah mana-mana angka.

---

## 5. Satu tindakan seterusnya yang terbatas

**Tambah kawalan yang ditetapkan (add specified control), di bawah pradaftar baharu bertanda "Fasa A/B-2, dev sahaja":** dua arm baharu pada **data, pasangan, noise, offset, 8 epoch, grid lr, seed 17/29/43 dan bootstrap yang sama tepat**:
(a) `sgns_sb11`: SGNS signed-bilinear tied d=11, `g = u_w^T diag(σ) u_v` dengan σ = (+1)^6(−1)^5 dibekukan sebelum latihan (pelan §7.6);
(b) `B_signed`: B K=6 dengan λ_i = σ_i·softplus(raw), dengan σ = (+1)^3(−1)^3 dibekukan. Kepala kekal simetri tetapi tidak PSD, dan satu landskap per perkataan dikekalkan.
Endpoint deskriptif yang didaftarkan awal: CE(sgns_sb11) − CE(sgns_t11) dan CE(B_signed) − CE(B), dengan CI 95% satu sisi. Jangkaan H1-alt(i): kedua-duanya < 0, dan sgns_sb11 memulihkan ≥ separuh daripada jurang t11−u6. Jika B_signed tidak bertambah baik sedangkan sgns_sb11 bertambah baik, kekangan PSD bukan had utama B, dan penjelasan beralih kepada kapasiti K=6 (H1-alt(ii)). Keputusan itu kemudian memerlukan prereg berasingan dengan K lebih besar. Tiada perubahan pada gate H1/H2 sedia ada. Kos dijangka: ~2 × 6 run tuning + 2 × 3 run akhir, < 10 minit CPU tempatan.

Diagnostik 4× data (§1.7) dan model kiraan **tidak** digunakan untuk mengubah keputusan. Ia hanya menjadi input kepada keputusan pengguna sama ada fasa seterusnya perlu menaikkan saiz data melalui prereg berasingan.

### Yang TIDAK boleh diubah tanpa pradaftar baharu

- Split artikel 450/150 (seed 52010), vocabulary 2,000 train-only, tokenisasi, window ±2, sampel 50k pasangan (seed 17), simetrisasi, f_pair add-0.5, ν = unigram^.75, R=5.
- Logit/offset `g + b + log(f_pair/ν)`, kalibrasi `f_pair·exp(g/T)` dengan T dipadan dan T=1 dilaporkan.
- Matriks arm beku, init, λ global λ≥0 bagi B/J0/sharedJ/J0K11, 8 epoch, grid lr {.003,.01,.03,.1} dan aturan pemilihan pada seed 17, seed 17/29/43.
- Endpoint CE macro-dokumen, bootstrap 10,000 dengan kunci 20261208, margin .02 (CE), .03 (ρ), .01 (H2), gate coverage 90%/80% dan aturan power.
- Verdict semasa: **H1 INCONCLUSIVE**, **H2 STOP** (untuk scale J_w atas bukti leksikal pasangan). Jangan tukar label, tambah epoch, pilih epoch terbaik atau buang sgns_u6 sebagai comparator primer secara retroaktif. Keputusan trajektori dan 4× data dalam nota ini ialah diagnostik critic dan bukan rekod gate.
- Tiada pembukaan SemCor, holdout, GATE, PW-EVAL atau `eval_*`. Tiada Fasa C/THRML sebelum H1 GO.
