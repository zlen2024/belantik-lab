# Critic Pindaan 15 R4 pseudoword (IB2-distill, ujian pemindahan guru): `transfer_not_specific`

- **Tarikh:** 28 November 2026. **Branch:** `sense-mechanism-gate` (HEAD `d8d700a`; tree kotor: fail critic ini, `theory/IsingBP15Critic.lean` dan fail tidak dijejak sedia ada).
- **Peranan:** critic skeptikal (AGENT.md "Critic checkpoint"). Dipanggil kerana kawalan wajib M0 memadankan isyarat yang didakwa (T3 gagal).
- **Dibaca:** protokol §15 (baris 944–1003) serta §10–§14; `notes/ISING_B_RESULTS.md` (P10–P15 dan ulasan Terra); critic P11–P14; `scripts/run_ising_b_r4.py`, `scripts/run_ising_b.py`, `scripts/build_sense_b_synthetic.py`, `word_energy/ising_selector_b.py`, `word_energy/sense_mixture_b.py`; log mentah `scratchpad\r415.log` (553 baris, 0 baris error/nan/exceed); `results.json` run keputusan `480712b031e54215bdc4f35ef5ac3bce`; 12 run latihan `ising-b-r4-{IB2d0,M0,R0,IB2}-seed{17,29,43}`; guru `sense-b-r4-B2-seed*`.
- **Persekitaran:** rujukan klasik CPU (enumerasi tepat 2 × 64 state). Bukan THRML, bukan hardware.
- **Diagnostik baharu:** (a) analisis semula `results.json` yang sudah dilog (tiada bacaan baharu PW-EVAL, tiada tuning); (b) satu ujian sintetik post hoc dengan generator segar (seed 4242), tidak membaca PW, SemCor atau holdout. SemCor (termasuk 70 fail outer-reserved) dan holdout **tidak dibuka**. **Verdict beku `transfer_not_specific` tidak diubah.**

## 1. Kritik eksperimen

**Ringkas: tiada bug, tiada kebocoran, dan verdict mengikut aturan beku dengan betul. Masalahnya ialah reka bentuk: pada R4, IB dari kosong sudah mencapai tahap guru, jadi ujian ini tidak dapat mengenal pasti pemindahan yang khusus kepada guru. T3 juga menguji M0 terhadap null, bukan terhadap pelajar.**

### 1a. Kesahan pengiraan
- [Ukur] Semakan identiti dalam `r4()` (`run_ising_b_r4.py:223–226`) memaksa `macro_auc` dan `null_mean` B2 sama dengan run P9 R4 `sense-b-r4-pseudoword` (`85338be6…`) dalam 1e-12 bagi **setiap** kumpulan. Run keputusan selesai, jadi pasangan, null dan bootstrap sama tepat dengan P9 R4.
- [Ukur] `decide` (`run_ising_b_r4.py:137–144`) dan `primary` (`:131–134`) sepadan dengan jadual §15.4. Nilai yang dilog: G = (pooled, 3/3), T1 = (pooled, 3/3), T2 LB = −.02517, M0 = (pooled, 3/3). [Lean] `observed_verdict` mengesahkan bahawa input ini memberi `transfer_not_specific`.
- [Ukur] 12 run latihan selesai (`r415.log`), objektif fit IB2d0 .307–.317, M0 .234–.242, R0 .335–.340. Latihan IB ≈ 67 s, IB2s 84–87 s. Tiada pelanggaran bajet.
- [Ukur] Null 50:50 berpusat pada .4996–.4998 dan q97.5 seed pada .509–.514 bagi semua skorer. Null tidak berat sebelah.

### 1b. Adakah M0 benar-benar tanpa maklumat pecahan guru?
- [Ukur] Dalam **semua** arm, κ tidak diwarisi. `init_from_fit` (`run_ising_b_r4.py:81–85`) mengambil `a = t.mean(1)`, κ = draw `.01·N` P10 dan π = 0. Pecahan guru `(t0 − t1)/2` dibuang. Jadi IB2d0 dan M0 hanya berbeza pada **code cue Ising6, `b` dan `a`**. Code IB2d0 difit kepada dua komponen B2; code M0 difit kepada marginal B2 (`marginal_targets`, `:52–54`, satu komponen).
- [Inferens] Oleh itu M0 ialah kawalan yang betul bagi soalan "adakah code perlu difit kepada pecahan guru?". Ia **tidak** bebas daripada guru: code M0 mewarisi geometri cue global yang B2 pelajari daripada korpus, iaitu ramalan marginal 2000 center. Pada teks sebenar, geometri global inilah yang membawa arah sense pseudoword (lihat §1d).
- [Ukur] Pada κ = 0 dan π = 0, posterior ialah tepat 1/2 bagi semua arm (Lean P12 `symmetric_posterior`, P10 `post_flat`). Jadi pecahan selector dalam IB2d0, M0, R0 dan IB2s **semuanya dicipta oleh latihan IB** pada PW-TRAIN. Ia tidak disalin.

### 1c. T3 ialah ujian null, bukan ujian kekhususan berpasangan
- [Lean] `verdict_ignores_paired_specificity`: verdict bergantung hanya pada (G, T1, T2 LB, M0 berbanding null). Kontras berpasangan IB2d0 − M0 dan baseline IB2s tidak pernah masuk. `specific_advantage_not_sufficient` menunjukkan satu input yang mempunyai LB berpasangan IB2d0 − M0 > 0 tetapi tetap memberi `transfer_not_specific`. `transfer_with_m0_better` pula menunjukkan input yang memberi `ib_transfers_teacher_senses` walaupun min M0 lebih tinggi.
- [Ukur] IB2s (resipi P10 tanpa guru) lulus `primary` dengan margin terbesar: .583, LB − null +.047, 3/3 seed. Jadi apa-apa arm IB yang dilatih pada PW-TRAIN dijangka lulus null. T3 hampir pasti gagal sebaik sahaja IB-native berjaya pada R4.
- [Inferens] Kriteria T3 dikalibrasi daripada R3, di mana M0 post hoc memberi .62/.51/.51 (critic P12 §1g). Ia tidak boleh memisahkan "pemindahan khusus" daripada "IB belajar sendiri" pada data yang IB2s sudah selesaikan. Ini bukan bug. Ia batasan reka bentuk yang diketahui hanya selepas IB2s dijalankan; IB2s belum pernah dilatih pada pw3b sebelum P15.

### 1d. IB2s berjaya pada R4 tetapi gagal pada R3: adakah ini konsisten?
- [Ukur] Generator R3 (`build_sense_b_synthetic.py:24–28`) mencabut set topik 30 cue **secara bebas bagi setiap (center, sense)**. Tiada center lain yang berkongsi topik itu. Pada pseudoword, dua "sense" ialah dua perkataan sebenar (contohnya `british/film`, `all/th`). Cue-nya berkongsi profil taburan dengan banyak center lain dalam 2000 center.
- [Ukur] **Ujian sintetik post hoc** (`p15critic/shared_geometry.py`, seed generator 4242, resipi beku P10: 6000 update, batch 128, Adam .01, clip 5): 30 center R3 asal ditambah 40 center satu-sense. Bagi "independent", 40 center tambahan menggunakan topik segar. Bagi "shared", setiap center tambahan menggunakan tepat satu daripada 40 topik sense center dua-sense. Saiz korpus sama. AUC_bal 50:50 (10 center):

| Generator | Oracle | IB2 dari kosong s17 / s29 | B2 s17 / s29 |
|---|---|---|---|
| independent (seperti R3) | .997 | .619 / .613 | .880 / .980 |
| shared (seperti teks) | .994 | **.935 / .968** | .987 / .985 |

- [Inferens] Kegagalan IB dari kosong pada R3 (.62–.66) dihasilkan semula dalam generator independent (.61–.62). Ia hilang hampir sepenuhnya apabila topik sense dikongsi dengan center lain. Jadi kejayaan IB2s pada R4 **konsisten** dengan R3: perbezaannya terletak pada tugas, bukan pada penilaian. Kaveat: 2 seed sahaja, satu generator, dan perkongsian di sini "bersih" (taburan sama tepat), yang lebih kuat daripada teks sebenar. Ini sokongan mekanisme, bukan bukti bahawa ia mekanisme R4.

### 1e. Distill sebenarnya merugikan pada R4
- [Ukur] IB2d0 − IB2s = −.013, CI [−.022, −.005]. Hanya CI berpasangan ini yang tidak meliputi 0. CE held-out-cue IB2d0 lebih teruk daripada IB2s sebanyak .069 [.056, .083], dan lebih teruk daripada B1w klasik (.021).
- [Ukur] Objektif fit split R4 ialah .31, kira-kira 2.7× R3 (.11–.12), dengan 1 restart sahaja (§15.2).
- [Inferens] Code Ising6 yang difit kepada dua komponen B2 dengan 2000 cue ialah titik mula yang lebih buruk daripada init rawak P10. Code itu memaksa geometri yang menampung pecahan guru dengan buruk. Code itu lebih buruk sebagai model marginal (M0 .24 lebih rendah), dan latihan IB tidak sepenuhnya membaikinya dalam 6000 update.

### 1f. Bilangan sasaran dan kuasa
- [Ukur] Ada 15 sasaran `random:50:50`; `however/haifa` dikecualikan kerana sokongan [649, 0]. AUC per sasaran sangat berkorelasi antara skorer: IB2d0–IB2s r = .98, IB2d0–B2 .92 dan IB2d0–M0 .92. Kesukaran sasaran menguasai, contohnya `short/scored` .72–.79 dan `history/group` ≈ .50.
- [Ukur] SD beza berpasangan per sasaran dan MDE80 (dua hujung, α = .05, 2.8·SE):

| Kontras | Min | SD | MDE80 |
|---|---|---|---|
| IB2d0 − M0 | +.007 | .032 | .023 |
| IB2d0 − B2 | −.011 | .033 | .024 |
| IB2d0 − IB2s | −.013 | .018 | .013 |
| IB2d0 − R0 | +.013 | .036 | .026 |

- [Inferens] Pada n = 15, kelebihan khusus IB2d0 berbanding M0 yang ≥ .023 (had atas CI .023) sudah hampir disingkirkan. Kesan yang lebih kecil, iaitu < 1 center pada skala ini, tidak dapat dikesan. Menggandakan sasaran tidak membantu kerana IB2s ≈ B2: siling isyarat guru (.58) terlalu rendah.
- [Lean] `one_target_bound` dan `one_target_exceeds_margin`: dengan 15 sasaran, satu sasaran boleh menggerakkan min makro sehingga 1/15 ≈ .067, iaitu lebih daripada margin T2 (.03). Margin T2 lebih kecil daripada pengaruh satu sasaran.
- [Ukur] SD seed per sasaran ialah .023 (IB2s) hingga .042 (R0). Tiga seed sudah mencukupi untuk kesimpulan nisbah ini; seed bukan kekangan utama.

### 1g. Penyimpangan 70:30 / 90:10: dakwaan "tidak dilaksanakan" tidak tepat
- [Ukur] `r4()` mengira **semua** kumpulan (`groups = sorted({(kind, stratum)})`, `:185`) untuk bal/aa/bb. `results.json` run `480712b0…` mengandungi `random:70:30` (14 sasaran) dan `random:90:10` (15 sasaran) dengan AUC, null, CI dan kontras berpasangan. Sel itu **dikira dan dilog, tetapi tidak dilaporkan** dalam ISING_B_RESULTS. Ini penyimpangan pelaporan, bukan pelaksanaan.
- [Ukur] Nilainya (macro AUC [LB − null]):
  - 70:30 bal: B2 .565 [+.008], IB2d0 .543 [+.002], M0 .548 [+.000], R0 .523 [+.005], IB2s .555 [+.007]. **IB2d0 − B2 = −.022 [−.050, −.001]**.
  - 70:30 bb: B2 .575 [+.027], IB2d0 .534 [+.000], M0 .553 [+.021], IB2s .551 [+.016].
  - 90:10 bb: B2 .555 [+.032], IB2d0 .539 [+.023], M0 .542 [+.022], R0 .542 [+.019], IB2s .548 [+.018].
- [Inferens] Sel ini tidak mengubah gate, yang hanya 50:50. Tetapi ia menambah satu fakta deskriptif: pada 70:30, pelajar kehilangan lebih banyak berbanding guru (LB −.050 < −.03) dan tidak mengatasi M0 (−.005). Tiada sel yang menunjukkan kekhususan IB2d0.

## 2. Kritik hipotesis

**Dakwaan sempit:** "selector Ising dengan code Ising6 yang di-distill daripada guru klasik B2 bebas label boleh membaca pecahan sense guru."

- [Ukur] Bahagian "boleh membaca pecahan sense pada tahap guru" **tidak dibantah**. T1 dan T2 lulus, nisbah `(A_S − .5)/(A_T − .5)` = .86, dan 3/3 sasaran AUC > .6 pelajar juga dikongsi guru.
- [Inferens] Bahagian "**pecahan guru**", iaitu pemindahan yang khusus kepada guru, **tidak diuji secara bermakna pada R4**. Ia juga tidak ditolak. M0, R0 dan IB2s mencapai tahap yang sama tanpa code split guru. Jadi pada R4, "membaca pecahan guru" dan "mempelajari sense daripada data" tidak dapat dibezakan. Kesimpulan yang betul: **tidak dapat dikenal pasti pada R4**, bukan "gagal" dan bukan "disokong".
- [Ukur + Inferens] Kesimpulan program P10–P14, "IB tidak mempelajari code sendiri dengan resipi yang diuji", **mesti dihadkan** kepada R3 sintetik dengan topik sense bebas per center. Dengan resipi P10 yang sama tepat, IB2s mencapai .583 pada R4 (≈ B2 .580), dan .935–.968 pada sintetik dengan topik dikongsi. Larangan "model Ising tidak mempelajari sense" tidak boleh dibawa ke teks.
- **Hipotesis bersaing terkecil, H_shared:** "Resipi IB P10 mempelajari code Ising6 yang bermaklumat sense apabila profil cue setiap sense juga dinyatakan oleh center lain dalam korpus. Kegagalan R3 berpunca daripada generator yang memberi setiap sense topik unik, bukan daripada keluarga IB atau pengoptimumannya."
  - [Ukur] Ia menjelaskan IB2s ≈ B2 pada R4, M0/R0 lulus null, korelasi .98 antara IB2d0 dan IB2s, dan keputusan sintetik shared/independent.
  - [Inferens] Ramalan yang boleh menolaknya: pada generator shared yang **dipradaftar** (≥ 3 seed, tahap perkongsian dikawal), IB2 dari kosong mesti melepasi ambang R3 (.747); pada independent ia mesti gagal. Ramalan kedua ialah AUC IB2s meningkat dengan tahap perkongsian.
  - Bukti yang akan mengubah kesimpulan: IB2s gagal pada generator shared yang dipradaftar, atau, pada data dengan isyarat guru jauh lebih tinggi daripada IB2s, IB2d0 > M0 secara berpasangan.
- [Inferens] Pada R4, guru B2 sendiri lemah (.58). Mengikut P13/P14, pelajar distill hanya mengatasi IB dari kosong apabila A_T jauh lebih tinggi daripada A_0 (θ ≤ 55°). Pada R4 A_T ≈ A_0, jadi tiada ruang bagi pemindahan untuk kelihatan. Pseudoword pw3b bukan tempat yang boleh membezakan pemindahan khusus daripada pembelajaran asli.

## 3. Lean 4

- **Fail:** `theory/IsingBP15Critic.lean` (sha256 `7cb5c8f2c8dc8da7…`). Lean 4.36.0, Mathlib `fc4f59e5` (pin projek). Tiada `deriv` dan tiada `Finset.sum_div`.
- **Kenyataan:**
  - **Q1** `observed_verdict`: transkripsi `decideR4` ditambah `Primary.pass`/`.any` (`pass = pooled ∧ seeds ≥ 2`, T2: `−3/100 < lb`). Pada input yang dilog (T2 LB dibundarkan −2517/100000), hasilnya ialah `transfer_not_specific`.
  - **Q2** `verdict_ignores_paired_specificity`: verdict tidak berubah apabila IB2s, min/LB IB2d0 − M0 atau min IB2d0 − IB2s ditukar.
  - **Q3** `transfers_needs_m0_fail`: `ib_transfers_teacher_senses` ⇒ `M0.pass = false`. `specific_advantage_not_sufficient` dan `transfer_with_m0_better` ialah dua saksi yang menunjukkan T3 bukan ujian kekhususan berpasangan.
  - **Q4** `one_target_bound`: bagi `f, g : Fin n → ℝ` yang sama kecuali di `i` dengan `|f i − g i| ≤ 1`, `|Σf/n − Σg/n| ≤ 1/n`. `one_target_exceeds_margin` memberi `3/100 < 1/15`.
- **Andaian:** rule dimodelkan seperti dalam `run_ising_b_r4.py:131–144`. Bacaan T2 LB dibundarkan kepada 5 tempat perpuluhan (nilai sebenar −.025170…, jauh daripada sempadan −.03). AUC per sasaran berada dalam [0, 1].
- **Arahan:** `cd theory && lake env lean IsingBP15Critic.lean` → **exit 0**. Tiada error. Amaran linter sudah dibuang; versi akhir tiada diagnostik.
- **Axiom:** salinan sementara dengan `#print axioms` bagi tujuh deklarasi → exit 0. Semuanya bergantung pada `[propext, Classical.choice, Quot.sound]` sahaja; tiada `sorryAx`. Log: `p15critic/lean_axioms.log`.
- **Skop:** Lean menyemak **logik aturan keputusan seperti yang ditranskripsikan** dan satu ketaksamaan purata terhingga. Ia **tidak** menyemak bahawa Python melaksanakan transkripsi ini (itu disemak dengan membaca kod, [Ukur]), dan tidak menyemak AUC, bootstrap, latihan IB, mekanisme H_shared atau hardware.

## 4. Fail dan run

- Scratch: `C:\Users\MUHAMA~1\AppData\Local\Temp\claude\f923afe8f7ff3cb5\e10ef8fd-21f3-4ebc-8f76-b0d511baf489\scratchpad\p15critic\`. Kandungan: `a.py` (analisis results.json), `shared_geometry.py` dan `shared_geometry.json` (ujian sintetik, ≈ 8 latihan CPU), `lean_axioms.log`, dan `results.json` (salinan artifact run keputusan).
- MLflow: run `ising-b-r4-p15-critic` = `a274f99bc2a942a9b992da93cbaccc8c`, ditag `critic_of = 480712b031e54215bdc4f35ef5ac3bce`, dengan nota ini, fail Lean dan fail scratch sebagai artifact.

## 5. Satu tindakan seterusnya (terhad)

**Revise the explanation.** Pinda bacaan dalam `ISING_B_RESULTS.md` melalui seksyen bertulis baharu. Verdict P15 tidak diubah. Pindaan itu meliputi tiga perkara:
1. P15 ditulis sebagai "pemindahan khusus guru **tidak dapat dikenal pasti** pada R4 kerana IB dari kosong sudah setara guru; T3 ialah ujian null pada kawalan, bukan ujian berpasangan".
2. Kesimpulan program "IB tidak mempelajari code sendiri" dihadkan kepada "R3 sintetik dengan topik sense bebas per center". H_shared dicatat sebagai hipotesis bersaing, dengan ujian sintetik post hoc sebagai bukti awal [Ukur, post hoc, 2 seed].
3. Catatan penyimpangan dibetulkan: sel 70:30/90:10 **sudah dikira** dalam `results.json` dan kini dilaporkan, termasuk IB2d0 − B2 70:30 = −.022 [−.050, −.001].

Sebarang ujian H_shared yang dipradaftar, atau R5/THRML, memerlukan keputusan pengguna dan pindaan berasingan.

## Ringkasan bahasa mudah
Model Ising yang belajar daripada guru klasik memang memisahkan dua makna pseudoword hampir sebaik guru. Tetapi model Ising yang belajar **tanpa guru** juga berjaya, malah sedikit lebih baik. Jadi ujian ini tidak dapat menunjukkan bahawa guru diperlukan. Kenapa model tanpa guru gagal pada data sintetik dahulu tetapi berjaya pada teks? Data sintetik memberi setiap makna perkataan "topik" yang tidak dikongsi dengan perkataan lain. Pada teks sebenar, perkataan lain membantu model mempelajari kumpulan konteks itu. Ujian kecil kami mengesahkan corak ini pada data sintetik: apabila topik dikongsi, model Ising tanpa guru naik dari .62 ke .94–.97.
