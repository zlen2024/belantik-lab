# Kritik bebas DRAF v2 Pindaan 50a (pembaikan G4-0) — BELUM SEDIA DIBEKUKAN

Pengkritik: Opus 5.5 (effort HIGH). Tarikh 2 Disember 2026. HEAD `90c043f` (branch `sense-mechanism-gate`). Draf yang dikritik: `notes/PINDAAN_50A_DRAF_V2.md` (tidak beku).

Tag: **[Ukur]** = dikira atau dibaca di sini; **[Lean]** = disemak oleh kernel Lean; **[Inferens]** = tafsiran.

Skop dipatuhi [Ukur]: tiada SemCor (termasuk 70 fail outer-reserved), holdout, PW-EVAL atau kunci `eval_*` dibuka. Hanya artifak sedia ada dibaca: `.p41_results.json`, `.p43_results.json`, `.p48_rows.json.gz` (baca sahaja; tiada data pw4 dibaca semula). Tiada Modal, GPU, extro-sim, cloud, hardware atau training. G4-0 tidak dijalankan. Protokol, kod, draf dan MLflow tidak diubah; tiada commit. Fail baharu: laporan ini dan `theory/P50aCritic.lean`.

Skrip simulasi (di luar repo, dalam scratchpad sesi `.../scratchpad/p50a/`), dijalankan dari `projects/word-energy` dengan `JAX_PLATFORMS=cpu .venv/Scripts/python <skrip> .`:
- `sim_tail.py` — z\* bervektor; disahkan sama dengan `scripts.run_g4_0.zstar_test` (beza maksimum **0.0** pada 300 draw); ekor |z\*| pada 100,000 ujian setiap sel.
- `sim_degen_binom.py` — p degenerat bagi rantai bukan pegun; kalibrasi mod binomial.
- `sim_r2_filter.py` — kadar penolakan selepas kelas R2 (degenerat / under-resolved / boleh diuji) dikenakan.
Jumlah masa CPU kira-kira 15 minit merentas beberapa proses latar (melebihi sasaran ~5 minit; tiada run penuh).

---

## Ringkasan

| | |
|---|---|
| Skor draf v2 | **5.75/10** (Astra: 5.0 untuk Pindaan 50 asal). Skor ialah penilaian reka bentuk, bukan ukuran model. |
| Sedia dibekukan? | **Tidak.** Dua BLOCKER baharu. |
| BLOCKER N1 | Kelas "boleh diuji" R2 (§2.3) **tidak terkalibrasi apabila ρ > 0**. z\* mod normal ialah statistik t antara-rantai (ekor t₃₁); mod binomial juga terlalu liberal. Null §4 akan **gagal secara reka bentuk** (jangkaan ~220–310 penolakan, had 7). |
| BLOCKER N2 | Kawalan L3 (§5) **tidak boleh dipenuhi** oleh R2 seperti ditulis: semua 40 run OLD pada T1/T2 jatuh dalam kelas "under-resolved" (τ̂ 93–203), jadi tidak diuji. |
| MAJOR | N3 lubang kuasa kelas degenerat; N4 `N_nyata` tidak ditakrif (union boleh jadi .0142); N5 saiz keluarga m; N6 peraturan envelope L1; N7 tiada detektor tanpa oracle untuk laluan Z1. |
| Astra B1/B2/B3 | B1 **selesai pada prinsip** (p degenerat sah; Lean). B2 **sebahagian** (CP betul hanya jika N_nyata = 10⁸; dan kadar sebenar bukan α\*, lihat N1). B3 **dispesifikasikan** (§7) tetapi kod belum diubah. |

---

## 1. Semakan angka dalam draf

| Tuntutan draf | Semakan | Status |
|---|---|---|
| CP95 atas untuk ≤ 7 daripada 10⁸ = 1.3148e-7; × 72,000 = 0.00947 | `beta.ppf(.95, 8, 1e8−7)` = 1.3148e-7; × 72,000 = 0.009467 [Ukur] | **Betul jika N = 10⁸** |
| Sama, tetapi untuk "N_nyata" | Jika 10⁸ dibahagi sama rata kepada 6 nilai ρ (4 nyata + 2 tekanan), N_nyata = 6.67e7 → CP = 1.972e-7 → × 72,000 = **0.0142 > 0.01** [Ukur] | **Bergantung pada takrifan yang tiada** |
| Peluang lulus 0.867 jika kadar = 5e-8 | `binom.cdf(7, 1e8, 5e-8)` = 0.8666 [Ukur] | Betul secara aritmetik, tetapi kadar sebenar ≈ 118 × α\* (N1) |
| P(semua sifar), r = .01, ρ = .8 | `.99^32 × .998^3168` = 0.001276 [Ukur] | Betul |
| ρ = .55 → τ ≈ 3.4 | τ∞ = 3.444; untuk n = 100, τ = 3.390 [Ukur] | Betul |
| 28 strata, n_s ≈ N/28 | Separuh r daripada kumpulan oracle P48 (bertumpu) → bin r tidak sama saiz; 7 bin r tidak ditakrif | **Tidak tepat** |
| Masa 2.5–4 j | Tiada ukuran run penuh. Ukuran warm 0.41–0.93 ms/ujian hanya untuk peraturan lama. Langkah exact/IID untuk 15 trajektori × 300 langkah × 3 seed belum diukur. | **Belum disokong**; Stage 0 draf (ukur dahulu) ialah pendekatan betul |
| Kelas degenerat: "sifar penolakan pada semua strata" | Penolakan degenerat hanya mungkin jika r ∈ (0.4087, 0.5913) (kerana (1−r)³² < 5e-8 ⇔ r > 0.4087) [Ukur]. Jejak semua-sama pada r ≈ .5 hampir mustahil di bawah null. | Betul tetapi **remeh** — syarat ini sentiasa lulus |

---

## 2. Soalan bahagian 11 draf

### (a) Adakah p degenerat (1 − r)^C sah?

[Lean] **Sah di bawah andaian yang lebih lemah daripada "pegun".** Bagi satu rantai dengan n bacaan, peristiwa "semua bacaan 0" terkandung dalam "bacaan k ialah 0" bagi setiap k. Jadi P(semua 0) ≤ purata_k P(bacaan k = 0) = 1 − E[min rantai]. Jika jangkaan bacaan setiap rantai = r (iaitu tiada bias), maka P(semua 0) ≤ 1 − r. **Tiada andaian pegun atau Markov diperlukan.** Untuk C rantai bebas, hasil darab ≤ (1 − r)^C. Dibuktikan dalam `theory/P50aCritic.lean` (`all_zero_le_of_mean`, `indep_all_zero_le_pow`).

[Ukur] Bila ia gagal: rantai bermula pada keadaan tetap 0 dan melekit. Simulasi (20,000 × 32 rantai, warm-up w, n = 100):

| r | ρ | w | P(satu rantai semua-0) MC / analitik | had 1 − r | P(32 rantai) analitik | p yang didakwa | kekurangan jangkaan min |
|---|---|---|---|---|---|---|---|
| .45 | .999 | 200 | .8785 / .8784 | .55 | 1.6e-2 | 4.9e-9 | .351 |
| .45 | .99 | 200 | .3901 / .3905 | .55 | 8.6e-14 | 4.9e-9 | .038 |
| .45 | .999 | 2000 | .5831 / .5842 | .55 | 3.4e-8 | 4.9e-9 | .058 |
| .2 | .999 | 200 | .9448 / .9448 | .80 | .163 | 7.9e-4 | .156 |

[Inferens] Apabila had per-rantai dilanggar, bacaan itu **memang bias** (jangkaan min lebih rendah daripada r sebanyak .04–.35). Jadi penolakan di sini ialah pengesanan benar bagi bias masa-terhingga, bukan amaran palsu. `hinton_init` diketahui tidak pegun (P41: ~14% keadaan awal dalam basin B berbanding jisim .031), jadi kes ini relevan. **Pembetulan teks:** gantikan "C rantai bebas dan pegun" dengan "jangkaan bacaan setiap rantai = r, dan rantai bebas (kunci dan init berasingan)". Kebebasan antara rantai mesti disemak dalam kod (init dan kunci per rantai), kerana ia andaian yang tidak diuji.

[Ukur] **Terlalu konservatif?** Ya, untuk kebanyakan r. Pada C = 32 dan α\* = 5e-8, jejak semua-0 hanya boleh ditolak jika r > 0.4087. Contoh: jejak semua-0 pada r = .1 mempunyai peluang IID .9³²⁰⁰ ≈ 1e-146, tetapi p degenerat = .9³² = .034 → **tidak ditolak**. Ini lubang kuasa (lihat N3), terutamanya untuk ruang dua-basin: rantai yang tersekat dalam basin dengan h ≡ 0 akan menghasilkan tepat jejak sebegini.

### (b) Adakah L1 sebagai primer betul?

[Inferens] Untuk k ≤ 2, ya: ralat gradien dan jarak trajektori yang dikira tepat ialah estimand yang paling relevan untuk latihan, dan tidak bergantung pada model null. Tetapi ia menyembunyikan dua masalah:
1. **Kedua-dua L1 dan L2 memerlukan oracle.** z\* menggunakan r exact; L1 menggunakan g exact dan trajektori exact. Untuk k > 2 atau Z1, tiada oracle, jadi **tiada satu pun lapisan G4-0 boleh dipakai di sana**. "Gadget lulus" pada k ≤ 2 tidak memberitahu kita sama ada diagnostik tanpa oracle (R-hat, τ̂, occupancy basin, persetujuan antara kunci) akan mengesan kegagalan.
2. **Peraturan verdict tidak konsisten dengan "L2 sekunder".** Susunan verdict §7b meletakkan `g4_0_rule_fail` (null L2) sebelum semua yang lain. Jadi lapisan "sekunder" itulah yang menentukan G4-0. Dengan N1, G4-0 akan gagal kerana lapisan sekunder.

Cadangan: kekalkan L1 sebagai primer, tetapi tambah lapisan **L4 (deskriptif)**: rekod diagnostik tanpa oracle bagi setiap posterior dan ukur sensitiviti/spesifisitinya terhadap label L1/L2. Itu satu-satunya bukti yang boleh dibawa ke Z1.

### (c) Sempadan ρ ≤ .55, τ̂ > 4, dan strata 28 dengan pengawal ≤ 2

[Ukur] **Kadar under-resolved:** τ̂ di sini = n × var(min rantai)/var(bacaan), dianggar daripada 32 rantai (≈ χ²₃₁/31 × τ). P(τ̂ > 4) pada ρ = .55 ialah **0.22** (simulasi; analitik χ² 0.24). Pada P48 sebenar (14,400 baris): τ̂ median 1.016, maksimum 3.09; tiada baris τ̂ > 4; 6 baris under-resolved (semua minoriti < 5); **0/300** langkah melepasi had 5% (≥ 3 daripada 48). Jadi had 5% sesuai untuk rejim P48, tetapi pada τ sebenar ≈ 3.4 hampir setiap langkah akan `inconclusive`.

[Ukur] **Pengawal per stratum (n_s = 10⁸/28 = 3.57e6, andaian strata sama saiz):**
- Peluang false-fail jika setiap stratum berkadar α\*: P(> 2) = 8.3e-4 setiap stratum; **0.023** untuk mana-mana daripada 28.
- Peluang terlepas: pengawal hanya mencetus dengan peluang 0.27 pada 10 × α\*, 0.69 pada 20 ×, 0.95 pada 35 ×.
- Had atas CP serentak 95% (Bonferroni 28) dengan sifar penolakan: **1.77e-6**, berbanding 1.39e-7 yang diperlukan per ujian (.01/72,000). Untuk mengesahkan per stratum perlukan n_s ≈ 4.6e7, iaitu ≈ 1.3e9 ujian jumlah.

[Inferens] Ya, keyakinan serentak diperlukan jika draf mahu tuntutan per stratum; Bonferroni 28 (setiap CP pada 1 − .05/28) sudah memadai secara formal, tetapi tidak boleh dicapai dengan 10⁸. Maka pengawal ≤ 2 hanyalah **penggera kasar**, bukan sijil. Draf mesti menyatakan begitu, dan tuntutan FWER hanya untuk campuran yang dijana.

### (d) Envelope leave-one-out dan η\*

[Ukur] Peraturan "≤ 1% langkah dan tiada 3 berturut-turut" pada T = 300 bermaksud ≤ 3 pelanggaran. Jika setiap langkah melanggar secara bebas dengan peluang q: false-fail = 0.0003 (q = .001), 0.014 (q = .003), **0.35 (q = .01)**, 0.85 (q = .02). Jadi peraturan ini bergantung kuat pada q sebenar IID, yang tidak diketahui.

[Inferens] Masalah lain:
- d(t) ialah proses licin (θ berubah sedikit setiap langkah), jadi pelanggaran datang dalam larian panjang. Syarat "3 berturut-turut" menjadi hampir "tidak pernah melanggar" untuk d.
- Nisbah d_hib/median d_iid dalam P48 ialah .51–.67, iaitu d bertumpu ketat. Dengan δ = 3 × median, replikat IID hampir tidak pernah melanggar δ. Ujian leave-one-out (≥ 9/10 lulus) hampir pasti lulus, jadi ia hanya mengesan envelope yang terlalu ketat; ia **tidak** mengukur kuasa.
- Kuasa sebenar datang daripada η\* sahaja. Tetapi (i) tahap hingar dalam lengan bias tidak ditakrif ("ditambah hingar IID": M = 1,000? ESS ≈ 3,150?); (ii) anjakan logit seragam pada semua posterior bukan mod kegagalan sebenar. P41 ialah bias **setempat** pada posterior basin-jarang. Tambah satu lengan bias setempat (contoh: anjakan hanya pada posterior dengan min(r, 1−r) < .05, atau "basin beku" yang membuang jisim basin terkecil).
- Kosinus ≥ .99 ialah nilai tetap; ia mesti disemak terhadap IID M = 1,000 sendiri (lewat dalam latihan, ‖g‖ kecil dan kosinus IID mungkin < .99).

### (e) Kawalan L3 pada artifak P43/P41

[Ukur] Peraturan R2 dikenakan pada baris yang disimpan (N = 32,000 = 32 × 1,000; τ̂ = N/ESS; min; oracle). Fail penuh: `.../scratchpad/l3_rows.txt`.

| Sasaran / lengan | τ̂ | Kelas R2 | Ditandakan pada 5e-8 jika kelas diabaikan |
|---|---|---|---|
| T1 OLD (20) | 115–190 | **semua under-resolved** | 13/20 |
| T2 OLD (20) | 93–203 | **semua under-resolved** | 20/20 (mod binomial) |
| T3 OLD (20) | 10–44 | semua under-resolved | 0/20 |
| T0 (C0) OLD / CF (40) | 1.0–1.8 | boleh diuji | 0/40 (p min .025) |
| T1/T2/T3 CF (60) + T0 CF | 1.0–1.7 | boleh diuji | **0/80** (p min .034) |
| P41 E seed 0 T1 | 1.0 | boleh diuji | **ya**, z\* = −10.21, p = 1.9e-24 |

[Inferens] **Kriteria ≥ 18/20 OLD pada T1 dan T2 tidak boleh dipenuhi oleh R2 seperti ditulis:** semua 40 run OLD tidak diuji (under-resolved). Walaupun kelas itu diabaikan, T1 hanya 13/20. Kriteria hanya lulus jika "ditandakan" ditakrif sebagai **(p < α\*) ATAU under-resolved ATAU degenerat-mencurigakan**. Dengan takrifan itu: OLD 40/40, CF 0/80, C0 0/40, P41 E seed 0 T1 ditandakan. Dua kaveat:
1. Artifak ini menggunakan N = 32,000 (n = 1,000), bukan N = 3,200 (n = 100) seperti G4. Kawalan tidak menguji rejim G4.
2. Penulis sudah melihat data ini, jadi kawalan ini ialah semakan konsistensi, bukan pengesahan buta.

---

## 3. Isu yang belum disebut

### N1 — BLOCKER: z\* tidak terkalibrasi apabila ρ > 0 (draf §2.3, §4)

[Lean] `zstar_sq_identity`: apabila τ̂ ≥ 1 (lantai tidak aktif), z\*² = z_b² × v_x / (r(1 − r)), dengan z_b = (m − r)/√(v_m/C) ialah statistik antara-rantai yang sama seperti P48. Di bawah null, v_x ≈ r(1 − r), jadi **z\* ≈ z_b ~ t₃₁**. "Pembaikan" z\* hanya mengubah kes τ̂ < 1 (lantai) dan λ < 20 (binomial).

[Ukur] Simulasi null (100,000 ujian setiap sel; z\* bervektor = `zstar_test` tepat):

| r | ρ | sd(z\*) | P(\|z\*\| > 4) | P(> 5) | P(> 5.45) | normal > 5.45 | t₃₁ > 5.45 |
|---|---|---|---|---|---|---|---|
| .5 | 0 | .961 | 2.0e-5 | 0 | 0 | 5.0e-8 | 5.9e-6 |
| .5 | .2 | 1.026 | 2.1e-4 | 1e-5 | 0 | | |
| .5 | .4 | 1.031 | 3.6e-4 | 2e-5 | 1e-5 | | |
| .5 | .55 | 1.033 | 5.0e-4 | 4e-5 | 1e-5 | | |
| .2 | .4 | 1.032 | 3.7e-4 | 3e-5 | 1e-5 | | |
| .2 | .55 | 1.033 | 4.7e-4 | 3e-5 | 2e-5 | | |

Rujukan: normal P(\|Z\| > 4) = 6.3e-5, P(> 5) = 5.7e-7; t₃₁: 3.65e-4 dan 2.15e-5. Pada ρ ≥ .2 ekor z\* sepadan t₃₁, malah sedikit lebih berat pada ρ = .55.

[Ukur] Mod binomial (r kecil) juga terlalu liberal (20,000 ujian setiap sel, `zstar_test` sebenar, tanpa kelas R2):

| r | ρ | P(p < 1e-3) | P(p < 1e-4) | P(p < 1e-5) |
|---|---|---|---|---|
| .003 | .55 | 1.4e-2 | 1.0e-4 | 5.0e-5 |
| .01 | .2 | 2.1e-3 | 3.0e-4 | 1.0e-4 |
| .01 | .4 | 3.4e-3 | 5.0e-4 | 1.0e-4 |
| .01 | .55 | 4.9e-3 | 1.4e-3 | 3.5e-4 |

[Ukur] **Selepas kelas R2 dikenakan** (degenerat → (1−r)^C; minoriti < 5 atau τ̂ > 4 → tidak diuji; kadar dikira atas semua draw; 20,000 ujian setiap sel; `sim_r2_filter.py`):

| r | ρ | under-resolved | P(p < 1e-4) | P(p < 1e-5) | P(p < 1e-6) |
|---|---|---|---|---|---|
| .01 | .4 | 2.8% | 4.5e-4 (4.5×) | 1.5e-4 (**15×**) | 5e-5 (50×, 1 kejadian) |
| .01 | .55 | 21% | 1.4e-3 (14×) | 2.5e-4 (**25×**) | 0 |
| .003 | .55 | 36% | 5e-5 | 0 | 0 |
| .5 | .4 | 0.5% | 5.0e-4 (5×) | 1.5e-4 (**15×**) | 1e-4 (2 kejadian) |
| .5 | .55 | 22% | 4.5e-4 (4.5×) | 1.5e-4 (**15×**) | 0 |

Kelas under-resolved **tidak** membaiki kalibrasi; ia hanya membuang 0.5–36% posterior. (Kiraan pada 1e-6 hanya 0–2 kejadian; angka itu kasar.)

[Inferens] Pada α\* = 5e-8 (ambang normal |z| = 5.45), kadar t₃₁ ialah 5.9e-6 = **118 × α\***. Dengan 3/4 draw berada dalam strata ρ > 0 dan 50–70% dalam mod normal, jangkaan **~220–310 penolakan daripada 10⁸**, berbanding had 7. Pengawal per stratum juga tercetus hampir pasti (P = 1.00 pada 118 × α\*). **G4-0 v2 akan memberi `g4_0_rule_fail` secara reka bentuk**, seperti B1 dahulu. Ini juga bermakna G4-1 akan memberi penggera palsu pada posterior biasa dengan τ ≈ 1.5–3.

Penyelesaian konkrit (pilih satu sebelum beku, dan sahkan dengan pilot):
- **(A, disyorkan)** Varians oracle dengan **τ_max tetap = 4** (tanpa anggaran): z_c = (m − r)/√(r(1 − r) × 4/N); binomial exact dengan n = N/4. τ̂ > 4 → `out_of_domain` (bukan lulus). Tiada hingar daripada τ̂, jadi tiada ekor t. Kos: kuasa berkurang (bias perlu ≈ 2× lebih besar daripada dengan τ = 1).
- **(B)** Rujukan Student t₃₁ untuk z_b (ambang dua hujung 5e-8 = **7.14**). Masih perlu disahkan kerana pada ρ = .55 ekornya lebih berat daripada t₃₁.
- **(C)** Jadikan null L2 deskriptif sahaja dan buang `g4_0_rule_fail` daripada verdict (konsisten dengan "L2 sekunder").

Bagi (A) atau (B): jalankan pilot lokal ≤ 10⁶ ujian setiap stratum ρ ∈ {0, .2, .4, .55} dan r ∈ {.003, .01, .1, .5} dan semak kadar pada α ∈ {1e-4, 1e-5, 1e-6} ≤ α × 1.5 sebelum membekukan. Pilot ini bukan run G4-0.

### N2 — BLOCKER: kawalan L3 tidak boleh dipenuhi / tidak ditakrif (draf §5)

Lihat 2(e). Wajib: takrif "ditandakan" = (p < α\*) ∨ under-resolved ∨ degenerat-mencurigakan (N3); nyatakan N = 32,000 dan bahawa ia bukan rejim G4; tandakan sebagai semakan post-hoc. Nilai cadangan: OLD T1 dan T2 ≥ 18/20 ditandakan; CF 0/80 pada p < α\*; P41 E seed 0 T1 mesti ditandakan.

### N3 — MAJOR: lubang kuasa kelas degenerat (draf §2.1)

Jejak degenerat dengan λ = N × min(r, 1 − r) besar dan p_deg ≥ α\* kini dianggap "tidak ditolak". Cadangan: jika λ > 7 (peluang IID semua-sama < 1e-3) dan p_deg ≥ α\*, kelaskan sebagai **under-resolved** (dikira dalam bajet 5%). Kesan pada P48 [Ukur]: 6 baris degenerat semuanya λ < 3, jadi **tiada perubahan**. Kos penggera palsu di bawah sampler IID sempurna dengan oracle P48: jangkaan 0.0023 baris dalam 14,400 (≈ 0.007 dalam 43,200).

### N4 — MAJOR: N_nyata dan strata tidak ditakrif (draf §4)

Nyatakan bilangan ujian dalam strata nyata (cadangan: 10⁸ ujian **hanya** untuk strata nyata; strata tekanan ditambah berasingan, contoh 2 × 10⁷), takrifan 7 bin r, dan peruntukan sama saiz (bukan "≈ N/28").

### N5 — MAJOR: saiz keluarga m dan validasi bersyarat

[Ukur] G4-1 menghasilkan 48 posterior × 3 seed × T: T = 300 → **43,200**; 72,000 sepadan dengan T = 500. [Lean] Union bound sah tanpa kebebasan (`union_bound`), jadi kebergantungan antara 48 posterior satu minibatch atau merentas langkah **tidak** merosakkannya. [Inferens] Tetapi union bound memerlukan setiap ujian mempunyai kadar ≤ u **bersyarat pada θ_t** (yang adaptif). Null yang mencampur r hanya memberi kadar purata campuran. Jadi: bekukan m = 144 × T_max (T_max ditetapkan oleh Pindaan 51, ≤ 500); tuntutan FWER hanya untuk posterior dalam domain (r dalam bin, τ̂ ≤ 4); posterior di luar domain dikira inconclusive, bukan lulus.

### N6 — MAJOR: peraturan envelope L1 (draf §3)

Lihat 2(d). Wajib: takrif hingar lengan bias; tambah lengan bias setempat; kalibrasi q (kadar pelanggaran IID per langkah) daripada data leave-one-out dan pilih had pelanggaran supaya false-fail ≤ .05 untuk q yang diukur; kosinus daripada IID, bukan .99 tetap.

### N7 — MAJOR (hipotesis): tiada detektor tanpa oracle (draf §1)

Lihat 2(b). Tambah L4 deskriptif dalam G4-1.

### Isu lain

- **(iii) Bias τ̂.** [Ukur] τ̂ ialah anggaran "chains as batches" dengan 31 df (bukan batch-means dengan banyak batch). Sisihan relatif ≈ √(2/31) = 25%. Ia tidak bias teruk (sd z\* ≈ 1.03), tetapi hingarnya ialah punca ekor t₃₁ (N1).
- **(iv) Normal lawan binomial pada λ = 20.** [Inferens] λ menggunakan n_eff yang bising, jadi mod bertukar secara rawak di sekitar sempadan; kedua-dua mod terlalu liberal apabila ρ > 0. Penyelesaian (A) membuang masalah ini kerana n tetap.
- **(v) Masa.** Lihat jadual §1.
- **(vi) Fail-closed yang masih terlepas.** Tiada rekod tentang (1) apa berlaku pada langkah `inconclusive` di G4-0 sendiri; (2) kebebasan init/kunci antara rantai (andaian p degenerat); (3) hash fail artifak kawalan `.p41/.p43_results.json`; (4) semakan bahawa lengan exact G4-0 sama bitwise dengan trajektori exact P48 pada langkah sepunya.
- **(vii) Blocker Astra.** B1 selesai pada prinsip (kelas degenerat tidak lagi menolak palsu; [Ukur] penolakan degenerat hanya mungkin untuk r ∈ (.41, .59)). B2 sebahagian (N4, N1). B3 dispesifikasikan dengan baik dalam §7, tetapi kod dan ujian belum wujud. MAJOR Astra: kuasa → sebahagian (η\*, 80 sel logit); FIT-dev → didedahkan; G4-1 → betul di luar skop.

---

## 4. Kritik hipotesis

[Inferens] **Apa yang G4-0 v2 (selepas dibaiki) boleh simpulkan:** peraturan ukuran terkalibrasi pada model tekanan Markov dua-keadaan dalam domain (r, ρ) yang dibekukan; envelope hingar IID M = 1,000 bagi tiga seed; peraturan menangkap kawalan OLD yang diketahui.

**Apa yang G4-1 boleh simpulkan:** pada k ≤ 2, latihan hibrid PT+CF kekal dalam envelope exact selama T langkah, dengan bias logit seragam ≥ η\* dikesan.

**Apa yang tidak boleh disimpulkan:** ketepatan sampler tanpa oracle; laluan Z1 atau k > 2; prestasi cip; nilai semantik; ketiadaan bias setempat yang lebih kecil daripada envelope.

**Hipotesis pesaing terkecil:** hibrid lulus L1 hanya kerana posterior fixture ini mudah (τ ≈ 1, P48 median τ̂ 1.016). Sampler yang terlepas basin berjisim < ~1% akan lulus juga, kerana kesan gradiennya di bawah envelope 3 × median hingar IID.

**Ramalan yang boleh gagal:** (1) lengan rosak yang sengaja (CF dimatikan, atau basin dibekukan) mesti melanggar L1 dalam T = 300; jika tidak, L1 tiada kuasa untuk mod kegagalan yang menjadi sebab CF wujud. (2) Nisbah d_hib/median d_iid ≈ √(1000/ESS) ≈ .56 (P48 .565); nisbah > 1 yang konsisten menandakan bias.

---

## 5. Lean 4

[Lean] Fail: `theory/P50aCritic.lean` (sha256 `2bd0f8f1…7a8c`). Arahan: `cd theory && lake env lean P50aCritic.lean`. **Exit 0**, tiada ralat (hanya amaran penggunaan nama `if_pos`/`if_neg`/`push_neg` yang deprecated). `#print axioms` bagi kesemua lapan teorem: `[propext, Classical.choice, Quot.sound]`, **tiada `sorryAx`**.

Persekitaran: Lean 4.36.0 dipin. Modul Mathlib `MeasureTheory`, `Probability` dan `Real` **tidak dibina** dalam `theory/.lake` (cubaan pertama dengan `Measure` gagal kerana `.olean` tiada). Jadi pernyataan dibuat pada **ruang kebarangkalian terhingga dengan pemberat rasional** (`prob w E = Σ_{ω∈E} w ω`, w ≥ 0).

| Teorem | Pernyataan |
|---|---|
| `union_bound` | m peristiwa, setiap satu P ≤ u ⇒ P(kesatuan) ≤ m·u. Tiada andaian kebebasan. |
| `all_zero_le_each` | P(semua bacaan 0) ≤ P(bacaan j = 0), bagi setiap j. |
| `all_zero_le_average` | n·P(semua 0) ≤ Σ_k P(bacaan k = 0). |
| `all_zero_le_of_mean` | Jika Σ_k P(bacaan k = 0) = n·q, maka P(semua 0) ≤ q. Dengan q = 1 − r: had per-rantai draf, di bawah "jangkaan bacaan = r" (tanpa pegun/Markov). |
| `indep_all_zero` | C rantai bebas (pemberat hasil darab pada `Fin C → S`): P(semua rantai semua-0) = P(satu rantai)^C. |
| `indep_all_zero_le_pow` | Jika P(satu rantai semua-0) ≤ q, maka P(semua C) ≤ q^C. |
| `nonstationary_counterexample` | ((11/20) + (9/20)(999/1000)²⁰⁰)·(1 − (9/20)(1/1000))⁹⁹ > 11/20: had 1 − r gagal bagi rantai yang bermula pada 0 (r = .45, ρ = .999, w = 200, n = 100). |
| `zstar_sq_identity` | Jika τ̂ = N/ESS ≥ 1, ESS = v_x·C/v_m: z\*² = z_b²·v_x/(r(1 − r)). |

**Yang TIDAK dibuktikan:** bahawa rantai THRML/PT bebas atau tidak bias; bentuk tertutup kebarangkalian rantai Markov (hanya aritmetik disemak); sebarang kebarangkalian ekor (t₃₁, normal, binomial, Clopper–Pearson); kesahihan kod Python; sebarang keputusan G4. Pemberat rasional ialah had formal: teorem berlaku untuk ruang terhingga, bukan ukuran umum.

---

## 6. Skor dan kesediaan

| Komponen | Markah | Asas |
|---|---:|---|
| Pengukuran / FWER | 1.0/3 | B1 selesai; CP betul untuk N = 10⁸; tetapi N1 menjadikan null gagal secara reka bentuk; N4 dan N5. |
| Fail-closed / provenance | 1.25/2 | §7 menyeluruh (manifest, digest, stage, NaN); kod belum ada; N2 dan (vi). |
| Fidelity / hipotesis | 0.75/1.5 | L1 tepat dan η\* idea baik; envelope tiada kuasa sendiri; tiada bias setempat; tiada L4. |
| Data / skop | 1.25/1.5 | FIT-dev didedahkan; kawalan N = 32,000 tidak sepadan; tiada bacaan terlarang. |
| Operasi / rekod | 0.5/1 | Stage 0 baik; masa belum diukur; MLflow belum dinyatakan untuk lapisan baharu. |
| Sampler / G4-1 | 1.0/1 | Pemisahan G4-1 betul. |
| **Jumlah** | **5.75/10** | Astra memberi 5.0 untuk Pindaan 50 asal. Skor bukan ukuran model dan tidak menggantikan blocker. |

**Sedia dibekukan: TIDAK.** Perubahan WAJIB:

1. **N1 (BLOCKER):** ganti ujian "boleh diuji" dengan (A) τ_max = 4 tetap, atau (B) rujukan t₃₁ (ambang 7.14), atau (C) L2 deskriptif; sahkan dengan pilot ≤ 10⁶ setiap stratum sebelum beku.
2. **N2 (BLOCKER):** takrif "ditandakan" dalam L3; nyatakan N = 32,000 dan sifat post-hoc.
3. **N3:** degenerat dengan λ > 7 dan p_deg ≥ α\* → under-resolved.
4. **N4:** N_nyata = 10⁸ untuk strata nyata sahaja; 7 bin r ditakrif; strata sama saiz; pengawal ≤ 2 dilabel penggera, bukan sijil.
5. **N5:** m = 144 × T_max; tuntutan bersyarat pada domain; out_of_domain = inconclusive.
6. **N6:** takrif hingar lengan bias, tambah lengan bias setempat, kalibrasi had pelanggaran dan kosinus daripada IID.
7. **N7:** L4 deskriptif (diagnostik tanpa oracle lawan label L1).
8. Teks p degenerat: "jangkaan bacaan setiap rantai = r dan rantai bebas", bukan "pegun".

---

## 7. Satu tindakan seterusnya

**Repair the measurement:** tulis draf v3 yang menggantikan ujian "boleh diuji" R2 dengan pilihan (A) τ_max = 4 tetap, dan jalankan **satu pilot null lokal** (≤ 10⁶ ujian setiap sel ρ ∈ {0, .2, .4, .55} × r ∈ {.003, .01, .1, .5}, CPU, ≤ 30 minit, tiada data pw4) untuk menunjukkan kadar penolakan pada α ∈ {1e-4, 1e-5, 1e-6} ≤ 1.5 α, sebelum meminta kritik semula. Jangan bekukan 50a, ubah kod, atau jalankan G4-0 sebelum itu.
