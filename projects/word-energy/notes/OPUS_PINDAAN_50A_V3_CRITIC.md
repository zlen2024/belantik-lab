# Kritik bebas DRAF v3 Pindaan 50a (pembaikan G4-0) — BOLEH DIBEKUKAN SELEPAS PEMBETULAN

Pengkritik: Opus 5.5. Tarikh 3 Disember 2026. HEAD `90909b6` (branch `sense-mechanism-gate`). Draf: `notes/PINDAAN_50A_DRAF_V3.md` (tidak beku).

Tag: **[Ukur]** = dikira atau dibaca di sini; **[Lean]** = disemak oleh kernel Lean; **[Inferens]** = tafsiran saya.

**Skop dipatuhi [Ukur].** Tiada SemCor (termasuk 70 fail outer-reserved), holdout, PW-EVAL atau kunci `eval_*` dibuka. Data yang dibaca: `.g4_null_pilot.json`, `.g4_null_smoke.json`, `.p48_results.json` (median/senarai `d_iid`, `dL_*` sahaja) dan medan `oracle` dalam `.p48_rows.json.gz`. Tiada Modal, GPU, extro-sim atau kerja berbayar. Semua pengiraan di CPU laptop. Protokol, kod dan draf tidak diubah; tiada commit. Fail baharu: laporan ini dan `theory/P50aV3Critic.lean`.

**Skrip kritik** (scratchpad sesi, `.../scratchpad/v3/`, dijalankan dari `projects/word-energy` dengan `.venv/Scripts/python`):
- `exact_bound.py` — **had atas tepat** (tanpa Monte Carlo) bagi kadar penolakan peraturan A di bawah null Markov dua keadaan. Lihat §2.1.
- `pilot_vs_exact.py` — bandingkan setiap kiraan pilot Modal dengan had tepat itu.
- `bin_bounds.py`, `rho_c.py` — purata had dalam bin r; nilai ρ terbesar yang selamat.
- `mc_strata.py` — Monte Carlo CPU kecil bagi reka bentuk per stratum draf (kernel JAX projek, `JAX_PLATFORMS=cpu`).

---

## Ringkasan

| | |
|---|---|
| Skor v3 | **7.0/10** (v2: 5.75; Terra v2: 5.75; Astra v2: 6.0). Skor menilai reka bentuk, bukan model. |
| Sedia dibekukan? | **Belum. Boleh dibekukan selepas 7 pembetulan (§8).** Tiada BLOCKER statistik baharu yang membatalkan peraturan A. Tetapi ada dua MAJOR yang boleh membuat G4-0 gagal atau membuat tuntutan FWER salah. |
| Yang baik | Peraturan A betul-betul membaiki N1 untuk ρ ≤ .4 (dibuktikan secara tepat di sini, bukan hanya pilot). B1 selesai. N2 selesai. Semua aritmetik CP betul. Kernel GPU sepadan dengan had tepat. |
| MAJOR M1 | **Penjaga langkah (≤ 5% unresolved+OOD) tidak melindungi daripada posterior τ tinggi yang terpencil.** Posterior yang lulus τ̂ ≤ 4 tidak dikira dalam bajet 5%. Jadi penjaga tidak boleh menyekat penolakan palsu daripadanya. |
| MAJOR M2 | **Strata ρ = .55 berkemungkinan menyebabkan `g4_0_rule_fail` secara reka bentuk**, sedangkan langkah ρ = .55 sudah pun inconclusive (OOD 22–29%). Strata itu menanggung risiko tanpa faedah. |
| MAJOR M3 | Tuntutan "mana-mana r dalam bin" dan "sebarang campuran" (§4 baris 49–50) **salah secara logik**: purata dalam bin tidak menghadkan r terburuk. Bercanggah juga dengan §10 baris 83. |
| MAJOR M4 | Null peringkat langkah: penyebut ≤ 14/9.6e7 salah (hanya ≈ separuh langkah lulus penjaga → CP ≈ 4.6e-7 > u). ρ dikongsi dalam satu langkah, jadi ia tidak menguji M1. Tiada tempat dalam verdict. |
| MAJOR M5 | L1: peraturan LOO "semua 60 lulus" dengan Lm (max \|ΔL\|) berisiko gagal palsu tinggi; lengan bias M = 1,000 lebih bising daripada hibrid, jadi η\* terlalu optimistik. |
| Lean | 15 teorem, exit 0, tiada `sorryAx` (§6). |

---

## 1. Semakan angka (Soalan 2)

| Tuntutan draf | Semakan saya | Status |
|---|---|---|
| m = 144 × T_max = 43,200 (baris 50) | 48 × 3 × 300 = 43,200 [Ukur][Lean `family_size`] | Betul |
| u = .01/43,200 = 2.31e-7 | 2.3148e-7 [Ukur] | Betul |
| CP Bonferroni-28 (satu hujung, 1 − .05/28), n = 5e7: 0 → 1.27e-7, 1 → 1.72e-7, 2 → 2.107e-7, 3 → 2.46e-7 | `beta.ppf(1-.05/28, k+1, n-k)`: **1.2656e-7, 1.7177e-7, 2.1065e-7, 2.4644e-7** [Ukur] | Betul |
| 2.107e-7 × 43,200 = 0.0091 ≤ .01 | 0.00910 [Ukur][Lean `cp2_union`]; 3 penolakan → 0.01065 > .01 [Lean `cp3_union_fails`] | Betul; ambang ≤ 2 ialah yang paling longgar yang sah |
| Null langkah: ≤ 14 daripada 9.6e7, CP95 ≈ 2.2e-7 | `beta.ppf(.95, 15, 9.6e7-14)` = **2.2798e-7** (× 43,200 = .0098) [Ukur] | Betul **hanya jika semua 9.6e7 ujian berada dalam langkah lulus**. Lihat M4: penyebut sebenar ≈ 4.8e7 → CP 4.5597e-7 → × 43,200 = **.0197 > .01** [Ukur][Lean `step_null_half_n_fails`] |
| Pilot ρ = .55, α = 1e-5: 21–64 daripada 1.3–1.6e7 teruji (0.15–0.4× nominal) | 21, 29, 64, 30 daripada 12.6, 15.8, 15.6, 15.5 juta: **0.17–0.41×** [Ukur] | Betul |
| Pilot ρ ≥ .7: "penolakan palsu 8–55× nominal setiap ujian dihasilkan" (baris 15) | Per ujian dihasilkan pada α = 1e-7: ρ = .7, r = .1/.5: **7.5× / 8×**; ρ = .85, r = .1: **25.5×**. Contoh draf sendiri (220 pada 1e-5 daripada 2e7) ialah **1.1×** sahaja. Saya tidak jumpa 55× [Ukur] | Angka tidak konsisten; ganti dengan jadual sebenar |
| Kos null ≈ 1.8e9 × 0.57 µs ≈ 17 min | 1.776e9 × 0.57 µs = 1,012 s [Ukur]. Sel binomial (r kecil) lebih perlahan (16 s berbanding 9 s per 2e7 dalam pilot) | Munasabah; tambah ~30% |
| Jangkaan penolakan per stratum jika peraturan tepat pada α\* | 2e-7 × 5e7 = **10** [Lean `nominal_expected_per_stratum`] | Draf tidak menyebut ini. Ambang ≤ 2 hanya lulus jika peraturan ≥ ~5× konservatif pada α\*. Lihat M2. |

**Konsistensi dalaman [Ukur].** Tiada lagi baris "lulus jika ≤ 1 penolakan" dalam v3; §4 baris 50 hanya menyebut ≤ 2. Tetapi ada lima percanggahan atau baris basi:
1. Baris 50 "FWER ≤ 0.01 untuk **sebarang** campuran ... bukan hanya campuran yang dijana" lawan baris 83 "FWER sah untuk campuran dijana sahaja".
2. Baris 7–8 menerangkan pilot CPU `scripts/pilot_g4_0a.py` dengan tiga peraturan (R2, A, B) dan `.pilot_g4_0a.json`. Fail JSON itu **tidak wujud**. Pilot Modal sebenar hanya melaksanakan peraturan A (`scripts/g4_vec_jax.py`). Peraturan B tidak pernah diuji.
3. Baris 30 "(Pilihan B atau C menggantikan perkara 4 jika pilot menetapkannya.)" sudah basi; pilot memilih A.
4. Baris 25: degenerat dilabel **inconclusive** "jika marginal selepas warm-up tidak dapat dijamin (init `hinton_init` ...)". Semua rantai G4 memang guna `hinton_init`. Jadi ayat ini bermaksud degenerat sentiasa inconclusive. Tetapi kod (`scripts/g4_vec.py:44-45`, `scripts/g4_vec_jax.py:42-47`) memberi p_deg dan boleh menolak. Pilih satu.
5. Baris 72: verdict menyebut "null agregat", tetapi §4 kini per stratum. Null langkah dan 80 sel kuasa tiada tempat dalam verdict.

---

## 2. Soalan 1: Adakah peraturan A sah secara statistik?

### 2.1 Had atas tepat: sumbangan baharu kritik ini

[Ukur] Keputusan "tolak" peraturan A bergantung **hanya pada K** (jumlah bacaan 1). Degenerat (K = 0 atau N), minoriti < 5, z ujian normal, dan k = ⌊K/4 + 1/2⌋ ujian binomial semuanya fungsi K. Hanya kelas out-of-domain (τ̂ > 4) memerlukan maklumat lain, dan kelas itu **hanya membuang** penolakan. Maka:

  P(tolak ∧ teruji) ≤ Σ_K P(K) · 1[K dalam kawasan tolak]  ([Lean] `filter_only_removes`).

Bagi null Markov dua keadaan yang pegun, taburan K boleh dikira **tepat** dengan DP (satu rantai: 100 langkah × 2 keadaan; kemudian konvolusi 32 rantai). Tiada Monte Carlo diperlukan.

**Semakan silang dengan pilot Modal [Ukur].** Untuk 24 sel × 5 nilai α = 120 perbandingan, kiraan pilot tidak pernah melebihi had tepat secara signifikan (Poisson p < 1e-3). Satu sel sedikit luar biasa: ρ = .55, r = .5, α = 1e-7, 2 penolakan berbanding had jangkaan 0.123 (p = .007; dengan 120 perbandingan ini tidak luar biasa). Kesimpulan: **kernel GPU dan simulator konsisten dengan teori**.

**Had tepat pada α\* = 2e-7, sup atas r (grid log 169 titik, 1e-4 hingga .5; simetri r ↔ 1 − r) [Ukur]:**

| ρ | sup_r had | Di mana | Bilangan r dengan had > u |
|---|---|---|---|
| 0 | 8.6e-20 | r = .025 | 0/169 |
| .2 | 1.1e-10 | r = 1.5e-4 | 0/169 |
| .4 | 3.9e-7 | r = 1.5e-4 | 4/169 (semua r < 3e-4) |
| .55 | 2.0e-5 | r = 1.5e-4 | 103/169 |
| .6 / .65 / .7 | 6.0e-5 / 1.7e-4 / 4.2e-4 | r kecil | 158 / 169 / 169 |

**Nilai ρ terbesar dengan sup ≤ u [Ukur]:** untuk r ∈ [1e-3, 1 − 1e-3], **ρ ≤ .46** (sup 1.67e-7); untuk r ∈ [3e-4, 1 − 3e-4], ρ ≤ .44. Had meningkat secara monoton dengan ρ pada setiap r dalam grid.

[Inferens] Maksudnya:
- **Untuk ρ ≤ .2, peraturan A sah secara tepat untuk semua r yang diuji**: margin ≥ 2,000 kali bagi r ≥ 1e-4, dan ≥ 8 kali bagi r hingga 1e-6 (had 2.7e-8 pada r = 1.3e-5). Monte Carlo per stratum tidak diperlukan di situ.
- Untuk ρ ≤ .46 dan r ∈ [.001, .999], kesahan juga tepat, **tanpa bergantung pada pemilihan τ̂**.
- Untuk ρ = .55 dan untuk r < 3e-4, kesahan **bergantung sepenuhnya pada penapis τ̂ ≤ 4**. Ayat draf "tiada anggaran τ̂ dalam statistik" (baris 28) benar untuk formula, tetapi τ̂ masih melakukan kerja statistik melalui pemilihan.
- Kenapa r kecil buruk? Pada r = 1e-5 dan ρ = .4, satu larian 10 bacaan 1 berturut-turut (peluang ≈ .4⁹) sudah memberi k = 3 daripada binomial n = 800, iaitu p ≈ 1e-7. Larian seperti itu hampir selalu OOD (τ̂ ≈ 10), jadi penapis menyelamatkannya. Itu kebergantungan, bukan jaminan.

### 2.2 Kesan pemilihan τ̂ ≤ 4 dan penjaga langkah (M1)

[Ukur] Penjaga langkah (baris 29) mengira **unresolved + out-of-domain** sahaja (kod: `cls` 2 dan 3). Posterior yang **teruji** (τ̂ ≤ 4) tidak masuk dalam bajet 5%.

[Inferens] Akibatnya: ambil satu posterior dengan τ sebenar tinggi (contoh ρ = .7) dalam langkah yang lain-lainnya bersih. Apabila posterior itu kebetulan lulus τ̂ ≤ 4 (12% pada ρ = .7, r = .5), ia **teruji** dan **tidak** menggunakan bajet. Penjaga tidak nampak apa-apa. Jadi kadar penolakan palsu bagi posterior itu ialah kadar per ujian dihasilkan dalam strata tekanan, hampir tanpa pengurangan:

| Strata tekanan (pilot) [Ukur] | Per ujian dihasilkan, α = 1e-7 | Per ujian dihasilkan, α = 1e-6 | Berbanding u = 2.31e-7 |
|---|---|---|---|
| ρ = .7, r = .1 | 7.5e-7 | 3.8e-6 | **3–16× u** |
| ρ = .7, r = .5 | 8.0e-7 | 4.4e-6 | **3.5–19× u** |
| ρ = .85, r = .1 | 2.6e-6 | 4.7e-6 | **11–20× u** |

[Inferens] Penjaga hanya menyekat apabila ≥ 3 daripada 48 posterior ditandakan. Jika setiap posterior τ tinggi ditandakan secara bebas dengan peluang f ≈ .88, sumbangan maksimum ialah kira-kira **3 posterior τ tinggi teruji setiap langkah**. Dengan kadar ~1.3e-6 hingga 3e-6 pada α\* (interpolasi log antara 1e-7 dan 1e-6), 900 langkah memberi FWER tambahan **≈ 0.004–0.008**. Ditambah 0.0091 daripada strata nyata, jumlah boleh melebihi 0.01. Ini senario terburuk, bukan jangkaan. P48 sebenar mempunyai τ̂ maksimum 3.09 dan median 1.016 (Opus v2, Terra v2). Tetapi draf menyatakan perlindungan sebagai jaminan ("dilindungi ... penjaga domain peringkat langkah", baris 15), dan itu tidak betul.

[Inferens] **Adakah penjaga sendiri mencipta kesan pemilihan?** Untuk FWER **tanpa syarat**, tidak: penapis hanya membuang penolakan ([Lean] `filter_only_removes`). Tetapi kadar **bersyarat pada langkah lulus** boleh lebih tinggi daripada kadar tanpa syarat ([Lean] `conditioning_can_raise_rate`). Draf menggunakan kadar bersyarat dalam null langkah (baris 52). Union bound memerlukan kadar tanpa syarat bagi setiap ujian, jadi null langkah mengukur kuantiti yang salah untuk tujuan itu. Tentang kitaran adaptif: langkah inconclusive yang diulang "dengan rantai lebih panjang" (baris 29) ialah ujian baharu. Ia mesti dikira dalam m (43,200), jika tidak union bound terkurang kira.

### 2.3 Bahagian lain peraturan A

- **Degenerat dua hujung [Lean].** `two_sided_degenerate_valid`: jika P(semua-0) ≤ a dan P(semua-1) ≤ b, tolak bila 2a < α atau 2b < α memberi P(tolak) ≤ α. `one_sided_degenerate_invalid`: tanpa faktor 2 (contoh Terra, r = 1/2, C = 32), kadar menjadi 2^-31 > α. Andaian a = (1 − r)^C masih memerlukan "jangkaan bacaan = r dan rantai bebas" (`theory/P50aCritic.lean`).
- **k = ⌊K/4 + 1/2⌋ [Lean].** `round_half_up_div4`: bagi setiap K asli, ⌊K/4 + 1/2⌋ = (K + 2) div 4. Kod `(K + 2)//4` (`scripts/g4_vec.py:52`, `scripts/g4_vec_jax.py:48`) tepat sama. Tiada kekaburan pembundaran.
- **B1 [Ukur].** Jejak semua-sifar pada r = .01: p_deg = 2(.99)³² = 0.45, λ = 32 > 7 → unresolved, bukan tolak. Penolakan degenerat hanya mungkin bila r ∈ (.3957, .6043), di mana jejak semua-sama hampir mustahil di bawah null.
- **Counterexample IID Terra (R2) [Ukur].** Diuji dalam `tests/test_g4_vec.py:51-54` dan p > 1e-3 di bawah A. Had tepat ρ = 0 (sup 8.6e-20) mengesahkannya untuk semua r.
- **Ujian kod [Ukur].** Ujian JAX lawan NumPy (`tests/test_g4_vec_jax.py`) hanya membandingkan dua momen pertama simulator, bukan ekor. Had tepat §2.1 kini menjadi semakan ekor yang lebih kuat. Tambah ujian: kadar per K daripada simulator lawan DP.

---

## 3. Soalan 3: Apa yang ditutup dan tidak ditutup oleh pensijilan per stratum?

[Inferens] Pensijilan per stratum **mengukur purata kadar dalam setiap bin** (r log-seragam). Ia tidak menutup:

1. **r terburuk dalam bin (M3).** Purata ≤ u tidak bermakna setiap r ≤ u ([Lean] `mixture_average_not_sup`). Proses adaptif θ_t boleh duduk pada r terburuk. Union bound memerlukan had **bagi setiap sejarah** ([Lean] `adaptive_total_prob`), iaitu sup, bukan purata. Contoh [Ukur]: pada ρ = .55, had tepat dalam bin [.01, .1) ialah 6.6e-8 pada r = .024, tetapi **1.5e-6 pada r = .026** (tepat selepas suis normal/binomial pada λ_A = 20). Purata bin menyembunyikan puncak 23 kali ganda.
2. **ρ antara titik grid.** Strata hanya pada ρ ∈ {0, .2, .4, .55}. Kadar meningkat dengan ρ, jadi ρ = .55 menghadkan ρ < .55 jika keputusan ekor monoton. Tetapi posterior dengan ρ ∈ (.55, .7) tidak ditutup langsung, dan ia boleh lulus τ̂ ≤ 4.
3. **Bin hujung tidak ditakrif.** "Log-seragam" pada (0, .001) dan (.999, 1) memerlukan had bawah positif. Draf tidak menyatakannya.
4. **Model null.** Markov dua keadaan pegun dengan autokorelasi geometri. Rantai THRML/PT sebenar: banyak keadaan tersembunyi, basin metastabil (autokorelasi tidak geometri), dan init `hinton_init` tidak pegun (P41). Tiada pensijilan untuk itu.
5. **Oracle bergantung pada θ_t.** r dikira tepat pada θ_t; jika θ_t adaptif mendorong r ke kawasan buruk (r kecil), purata strata tidak relevan.
6. **Kalibrasi FIT-dev** (Lm) digunakan untuk gate; didedahkan (baris 83). Bukan test bebas.
7. **Jambatan τ̂ ke rantai THRML.** Ditutup hanya oleh andaian "τ sebenar ≤ τ(ρ = .55) ≈ 3.39 dan ekor seperti Markov". Andaian ini **tidak boleh disemak** daripada satu jejak.

---

## 4. Soalan 4: L1, L3, kuasa, manifest, verdict

### 4.1 Adakah kriteria null boleh dicapai? (M2)

[Ukur] Had tepat (§2.1) dipuratakan dalam setiap bin pada α\* memberi **had atas** jangkaan penolakan per 5e7 ujian:

| Stratum | ρ = 0 | ρ = .2 | ρ = .4 | ρ = .55 |
|---|---|---|---|---|
| (1e-6, .001) log | ~0 | 0.14 | **≤ 50** | **≤ 876** |
| [.001, .01) log | ~0 | ~0 | 0.08 | **≤ 26** |
| [.01, .1) log | ~0 | ~0 | 0.07 | **≤ 20** |
| [.1, .9] seragam | ~0 | ~0 | 0.002 | **≤ 1.9** |

Had atas ini mengabaikan penapis OOD. Kadar sebenar lebih rendah. Monte Carlo CPU saya (kernel projek, reka bentuk per stratum draf) mengukur kadar sebenar: **[MC_TABLE]**

[Inferens] Jika jangkaan penolakan per stratum ialah λ, peluang lulus ≤ 2 ialah 0.92 (λ = 1), 0.68 (λ = 2), 0.42 (λ = 3) [Ukur, Poisson]. Dengan 6 strata ρ = .55 yang berisiko (dua bin cermin bagi setiap tiga bin r kecil), `g4_0_rule_fail` mudah berlaku **walaupun peraturan baik**. Dan faedahnya kosong: draf sendiri berkata langkah ρ = .55 sentiasa inconclusive (baris 15; P(≤ 2 daripada 48 | f = .22) = 0.0007 [Ukur]).

### 4.2 L1 (M5)

- **Peraturan LOO "semua 60 lulus".** Untuk setiap seed dan statistik, replikat IID terbesar mesti ≤ 1.25 × yang kedua terbesar. Simulasi generik [Ukur] (20 replikat): lognormal σ = .1 → 0.2% gagal per pasangan; σ = .2 → 7.8%; |N| (half-normal) → **36%**; max 12 |N| → 12%.
- **D** kelihatan selamat. Daripada P48 (K = 10) [Ukur]: log-sd `d_iid` 0.06–0.13 setiap checkpoint, dan nisbah teratas/kedua bagi D (max 4 checkpoint) 1.03–1.11. Tetapi D draf ialah max atas **semua t ≥ 10**; d(t) kecil pada awal t lebih bising.
- **Lm** berisiko. Purata ΔL IID sama dengan ΔL exact dalam ~3e-4 (P48, checkpoint 25 dan 100) [Ukur], jadi |ΔL| IID ialah hingar sekitar sifar, iaitu jenis half-normal. Dengan 3 seed, peluang gagal palsu ≈ 30–75% [Inferens]. **Kalibrasi pada seed IID berasingan** (Terra, baris 94) diminta oleh draf sendiri tetapi tidak dimasukkan dalam §3.
- **η\* terlalu optimistik.** Lengan bias menggunakan IID M = 1,000 (baris 41), tetapi hibrid mempunyai ESS ≈ 3,150 (d_hib/median d_iid ≈ .56 dalam P48). Hibrid dengan bias yang sama lebih senyap, jadi **lebih sukar dikesan** daripada lengan bias. Tuntutan "tiada bias ≥ η\*" melebihi bukti. Gunakan M = 3,200 dalam lengan bias, atau laporkan kedua-duanya.

### 4.3 L3, kuasa, manifest, verdict

- **L3(a)** [Ukur daripada Opus/Terra v2]: OLD T1/T2 semua OOD/unresolved pada N = 32,000 → 20/20 ditandakan; CF 0/80 ditolak. Boleh dicapai, tetapi sudah dilihat (post-hoc, dilabel dengan betul).
- **L3(b)** kanari N = 3,200: munasabah. Kelemahan [Inferens]: "ditandakan" boleh dicapai melalui OOD sahaja, jadi ia menunjukkan peraturan **tidak meluluskan** sampler rosak, bukan bahawa ia **menolak** secara statistik. Rekod kedua-dua angka secara berasingan.
- **80 sel kuasa** dalam ruang logit membaiki isu clipping Astra. Tiada kriteria; deskriptif. OK.
- **Manifest dan seed.** Seed null, seed kanari dan bilangan run tidak dibekukan. Tanpa itu, run boleh diulang sehingga lulus ("seed shopping"). Tambah: satu run, seed tetap dalam spec, setiap run (termasuk yang gagal) direkod.
- **B3** [Ukur]: `decide_g4_0` beku (`scripts/run_g4_0.py:128-133`) masih lulus dengan ε = −1 dan NaN. v3 §7 hanya spesifikasi; kod dan ujian negatif belum ada.
- **Tuning/peeking:** tiada akses holdout, PW-EVAL atau SemCor dalam reka bentuk. Iterasi reka bentuk hanya pada null simulasi (dibenarkan). Satu risiko: jika G4-0 gagal pada ρ = .55, keinginan untuk membuang strata itu **selepas** melihat keputusan. Putuskan sekarang.
- **Provenance pilot** [Ukur]: `scripts/modal_g4_null.py` diubah dalam commit yang sama dengan artifak (`514d63d`). Artifak tidak mempunyai medan `x64_after_kernel_import` yang kod sekarang tulis. Jadi artifak dihasilkan oleh versi driver yang lebih awal. SHA kernel sepadan (`f771fd5a…ab41b`). Rekod SHA driver juga.

### 4.4 Status B1–B3 dan N1–N2

| Isu | Status v3 |
|---|---|
| B1 (semua-sifar palsu) | **Selesai** (§2.3) |
| B2 (20/1e8 anggaran titik) | **Selesai untuk aritmetik** (CP Bonferroni-28 betul). **Sebahagian** untuk logik: purata bin ≠ sup (M3) |
| B3 (`decide_g4_0` lulus NaN/ε < 0) | **Dispesifikasikan sahaja**; kod beku masih cacat |
| N1 (z\* tidak terkalibrasi) | **Selesai secara tepat untuk ρ ≤ .46 dan r ∈ [.001, .999]**; bergantung pada penapis di luar itu |
| N2 (kawalan L3 tidak ditakrif) | **Selesai** (baris 57) |

---

## 5. Kritik hipotesis

[Inferens] **Jika G4-0 v3 lulus, apa yang terbukti?** Peraturan A mengawal penolakan palsu bagi rantai Markov dua keadaan dalam domain; replikat IID konsisten dengan envelope; peraturan menandakan sampler rosak yang diketahui. **Apa yang tidak terbukti:** bahawa rantai THRML/PT sebenar berkelakuan seperti Markov dua keadaan; bahawa posterior G4-1 kekal dalam domain; laluan k > 2 atau Z1; sebarang tuntutan semantik atau cip.

**Ramalan yang boleh gagal:** (1) kadar OOD + unresolved pada posterior P48 sebenar di N = 3,200 ≤ 1% (P48: 6/14,400 under-resolved, τ̂ ≤ 3.09); jika jauh lebih tinggi, domain tidak sepadan dengan realiti. (2) Kanari tanpa CF ditandakan ≥ 18/20.

**Hipotesis pesaing terkecil:** sampler hibrid lulus kerana posterior fixture mudah (τ ≈ 1), bukan kerana sampler betul untuk basin jarang. Sampler yang terlepas basin berjisim < ~1% mungkin lulus L1 dan L2.

---

## 6. Lean 4 (Soalan 5)

[Lean] Fail: `theory/P50aV3Critic.lean` (sha256 `0f05583c…1fe5a469`). Arahan: `cd theory && lake env lean P50aV3Critic.lean`. **Exit 0**, 0 ralat (hanya amaran nama `if_pos`/`if_neg` deprecated). Persekitaran: Lean 4.36.0 (`lean-toolchain`), Mathlib `fc4f59e5…` (`lakefile.lean`). `#print axioms`: 14 teorem `[propext, Classical.choice, Quot.sound]`; `family_size` `[propext]`. **Tiada `sorryAx`.**

Model: ruang kebarangkalian terhingga dengan pemberat rasional (sama seperti `P50aCritic.lean`; Mathlib `MeasureTheory`/`Real` tidak dibina dalam `theory/.lake`).

| Teorem | Pernyataan |
|---|---|
| `round_half_up_div4` | ∀ K : ℕ, ⌊K/4 + 1/2⌋ = (K + 2)/4 |
| `two_sided_degenerate_valid` | P(Z) ≤ a, P(O) ≤ b ⇒ P(tolak) ≤ α bagi peraturan faktor 2 |
| `one_sided_degenerate_invalid` | tanpa faktor 2: a < α tetapi 2a > α (a = 2^-32) |
| `filter_only_removes` | P(R_K ∩ T ∩ G) ≤ P(R_K) |
| `conditioning_can_raise_rate` | contoh: P(R) = .01 tetapi P(R \| G) = .5 |
| `adaptive_total_prob` | had bersyarat ≤ u bagi setiap sejarah ⇒ had marginal ≤ u |
| `mixture_average_not_sup` | purata (0 + 2u)/2 ≤ u tetapi 2u > u |
| `union_bound` | m peristiwa, setiap ≤ u ⇒ kesatuan ≤ m·u (tanpa kebebasan) |
| `family_size`, `cp2_le_u`, `cp2_union`, `cp3_union_fails`, `step_null_full_n`, `step_null_half_n_fails`, `nominal_expected_per_stratum` | aritmetik §1 |

**Yang TIDAK dibuktikan:** sebarang kuantil Clopper–Pearson (nilai SciPy diambil sebagai input); had tepat DP §2.1 (Python float64, bukan Lean); monotonik CP (memerlukan fungsi Beta, tiada dalam build); monotonik had dalam ρ (hanya diperhati pada grid); bahawa rantai THRML bebas/tidak bias; kod Python/JAX; sebarang keputusan G4. **Disekat:** kebarangkalian ekor binomial/normal dan CP dalam Lean, kerana `Real` dan teori ukuran tidak dibina dalam persekitaran terpin.

---

## 7. Skor

| Komponen | Markah | Asas |
|---|---:|---|
| Pengukuran / FWER | 2.0/3 | N1 dibaiki dengan tepat untuk ρ ≤ .46; CP betul; tetapi M1, M3, M4 |
| Fail-closed / provenance | 1.25/2 | §7 menyeluruh; kod B3 belum; seed/run tidak dibekukan; SHA driver |
| Fidelity / hipotesis | 1.0/1.5 | Lengan bias setempat dan L4 ditambah; η\* optimistik; LOO Lm berisiko |
| Data / skop | 1.25/1.5 | Tiada bacaan terlarang; FIT-dev didedahkan |
| Operasi / rekod | 0.75/1 | Kernel GPU diukur; kos munasabah; teks pilot basi |
| Sampler / G4-1 | 0.75/1 | Pemisahan G4-1 betul; jambatan ke THRML hanya andaian |
| **Jumlah** | **7.0/10** | |

---

## 8. Keputusan: boleh dibekukan selepas pembetulan berikut

1. **M2 — strata yang menentukan verdict.** Teks pengganti §4: *"Strata nyata yang menentukan verdict: ρ ∈ {0, .2, .4} × 7 bin r. Strata ρ = .55 dilaporkan dengan CP tetapi tidak menentukan verdict. Domain tuntutan FWER ialah 'τ sebenar ≤ τ(ρ = .4) ≈ 2.33'."* **Alternatif yang lebih kuat:** gantikan Monte Carlo dengan had tepat DP (§2.1) atas grid halus r × ρ, bagi ρ ≤ .44 dan r ∈ [3e-4, 1 − 3e-4]. Posterior dengan min(r, 1 − r) < 3e-4 → unresolved (P48: ≤ 11/14,400 baris).
2. **M3 — sup, bukan purata.** Ganti "mana-mana r dalam bin" dan "sebarang campuran" (baris 49–50) dengan: *"Had berlaku untuk purata log-seragam dalam bin. Untuk sup atas r, rujuk had tepat DP pada grid ≥ 200 titik setiap ρ."* Selaraskan baris 83. Takrif had bawah bin hujung (contoh 1e-6).
3. **M1 — penjaga.** Teks pengganti baris 15: *"Penjaga langkah bukan jaminan. Ia tidak mengira posterior yang lulus τ̂ ≤ 4. Tuntutan FWER bersyarat pada andaian bahawa setiap posterior teruji mempunyai τ sebenar dalam domain yang disijilkan."* Tambah L4: kiraan per langkah posterior teruji dengan τ̂ ∈ (3, 4] berbanding jangkaan Markov.
4. **M4 — null langkah.** Sama ada buang, atau: ρ dicampur **per posterior** dalam satu langkah (contoh 46 dalam domain + 2 tekanan); kriteria = CP95 dengan penyebut sebenar ≤ u; letak dalam verdict sebagai `g4_0_rule_fail`.
5. **M5 — L1.** Buang Lm daripada LOO, atau kalibrasi faktor 1.25 pada 20 replikat IID tambahan dengan seed berasingan sebelum beku. Lengan bias guna M = 3,200.
6. **Konsistensi.** Buang baris 7–8 dan 30 yang basi; betulkan "8–55×"; putuskan degenerat (baris 25) = inconclusive **atau** p_deg, bukan kedua-dua; petakan setiap stage dalam §8.
7. **Fail-closed.** Bekukan seed null/kanari; satu run sahaja; ulangan langkah inconclusive dikira dalam m; laksanakan dan uji `decide_g4_0` baharu (NaN, ε < 0, kiraan bukan integer, stage hilang) sebelum run; rekod SHA driver.

---

## 9. Satu tindakan seterusnya

**Repair the measurement:** tulis v4 yang membuat pembetulan 1–7, dengan pilihan "had tepat DP" untuk ρ ≤ .44 sebagai pensijilan utama (CPU laptop, ~2 minit, USD 0), dan Monte Carlo GPU hanya untuk laporan deskriptif strata ρ ≥ .55. Jangan bekukan 50a, ubah kod beku, atau jalankan G4-0 sebelum v4 dikritik.
