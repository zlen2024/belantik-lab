# Kritik bebas DRAF v5 Pindaan 50a (pembaikan G4-0)

Pengkritik: Opus 5.5. Tarikh: 3 Disember 2026. Branch `sense-mechanism-gate`. Draf: `notes/PINDAAN_50A_DRAF_V5.md` (sha256 `e1c3240d…a009`, tidak beku).

Tag: **[Ukur]** = dikira atau dibaca di sini. **[Lean]** = disemak oleh kernel Lean. **[Inferens]** = tafsiran saya.

**Skop dipatuhi [Ukur].** Tiada SemCor (termasuk 70 fail outer-reserved), holdout, PW-EVAL atau `eval_*` dibuka. Kunci `pw4_center`/`pw4_cues` dibaca sekali sahaja untuk mengukur masa satu langkah oracle (tiada metrik dikira). Artifak P48 (`.p48_results.json`, `.p48_rows.json.gz`) diringkaskan sebagai fixture (taburan r oracle, τ̂, hingar ΔL), bukan sebagai ujian. Draf, protokol beku dan kod tidak diubah. Tiada commit atau push. Fail baharu: laporan ini dan `theory/P50aV5Critic.lean`. Tiada Modal, tiada extro-sim. Semua larian tempatan satu proses, < 35 s setiap satu, sudah tamat.

---

## Ringkasan

| | |
|---|---|
| Skor v5 | **8.5/10** (v4: 7.8). Skor menilai reka bentuk, bukan model. |
| 9 pembetulan v4 | **Kesemua 9 dibuat.** Tiga ada cacat kecil baharu (ulangan, lengan bias, stage). |
| Angka DP | **Betul** [Ukur, semak semula]: m = 86,400; u_eff = 1.157e-7; sup ρ = .4, r ≥ 1e-3 = 2.127e-8 (margin 5.44×); ρ = .44 lulus (9.27e-8), ρ = .46 gagal. |
| Ralat angka baharu | §4 masih memakai angka r_lo = 3e-4 (0.0061; "≈ 2,300 ujian") walaupun r_lo = 1e-3 dipilih. Angka betul: 0.0018; ≈ 2,560 ujian pada r ≈ 1e-3; ≈ 4,750 pada r ≈ .026. [Lean] |
| Lubang terbesar | **§9 kos tidak mengira lengan hibrid PT+CF.** P48 mengukur ≈ 2.0 CPU-s setiap posterior, jadi 43,200 bacaan ≈ USD 1.5 nominal / 4.6 had atas. Ini sahaja sudah melebihi pengawal USD 1.5. [Ukur, Lean] |
| Kebolehlaksanaan lain | "Satu run, tiada retry" tanpa peraturan sambung (resume) selepas sambungan Modal putus. P48 memerlukan 4 sambungan semula. Run 300 langkah berurutan berisiko besar menjadi `invalid`. |
| Gate L1 | **Boleh dicapai.** Tanpa faktor 1.25, P(calibration_fail) ≈ 0.57 [Lean]. Dengan 1.25, 0 kegagalan dalam simulasi (k ≥ 8). |
| Penjaga langkah | Pada taburan r P48: tidak pernah tercetus; degenerat λ > 7 dijangka 0.007–0.18 kali sepanjang G4-0. Bukan risiko kebolehlaksanaan. |
| Lean | 14 teorem baharu, exit 0, tiada `sorryAx`. |
| Kos Modal tugas ini | **USD 0** (tiada job Modal). |

---

## 1. Semakan 9 pembetulan v4

| # | Pembetulan v4 | Status v5 | Catatan |
|---|---|---|---|
| 1 | Tuntutan A1 pada setiap ujian, ρ ∈ [0, ρ_dom], τ ≤ 2.33 hanya Markov | **Dibuat** (§1) | Kurang satu frasa: A1 mesti **bersyarat pada sejarah** (θ_t, Adam, keputusan terdahulu). Union bound adaptif memerlukannya (lihat T1). |
| 2 | Ulang sekali, N sama, seed baharu, kemudian henti; m = 86,400 | **Dibuat** (§4) | Cacat baharu: kunci ulangan `[501, 1, seed, t, attempt]` tiada indeks posterior. Jika dipakai terus, 48 posterior berkongsi aliran RNG yang sama. Ia juga bercanggah dengan kunci hibrid `[501, 4, seed, t, posterior]` di §5. Draf tidak menyatakan bacaan attempt mana yang mengemas kini θ. |
| 3 | Had selang, grid ≥ 3,000, titik suis, semak bentuk set tolak | **Dibuat** (§3) | OK. |
| 4 | Pilih margin daripada DP; fallback .35 → .3 → `rule_fail` | **Dibuat** (r_lo = 1e-3) | Kos r_lo = 1e-3 (lebih banyak pengecualian) tidak didedahkan. Saya mengiranya daripada P48 (§3 di bawah): kecil. |
| 5 | Buang angka basi v3 | **Dibuat** (§0) | Tetapi §4 kini ada angka basi baharu (lihat §2). |
| 6 | L4a kegigihan + rujukan P48 beku | **Dibuat** | Nilai ambang amaran tidak ditulis ("direkod dalam manifest"). Ia hanya amaran, jadi kesannya kecil. |
| 7 | Nilai beku: seed, margin Lm, "dikesan", LOO, "3/3 bukan kuasa" | **Dibuat** | Cacat baharu: (a) §7 tulis "7 lengan bias", tetapi §5 mentakrif 8 seragam + 6 setempat = 14 lengan × 2 nilai M = 28 trajektori setiap seed. (b) M replikat kalibrasi tidak dinyatakan. (c) Ambang Lm memakai replikat **kalibrasi**, manakala D/G memakai **envelope**. (d) η\* tidak ditakrif jika tiada η dikesan, atau jika pengesanan tidak monoton. |
| 8 | Senarai stage dan verdict; buang degenerat tekanan daripada `rule_fail` | **Dibuat** (§7) | Kurang: apa berlaku pada stage seterusnya selepas satu stage gagal; isi stage `final`; ruang nama RNG bagi `mc`, L4b dan kuasa. |
| 9 | Satu nama u; slicing; ρ ∈ [0, .4] | **Dibuat** | Slicing dalam working tree: 4/4 ujian `tests/test_g4_vec_jax.py` lulus (unittest, 7.7 s) [Ukur]. `g4_vec_jax.py` sha256 `0c79231c…55e4` (belum dikomit). |

---

## 2. Semakan angka [Ukur][Lean]

Saya membaca semula `dp_cert.json` daripada kritik v4 (3,010 titik r, 14 nilai ρ, had selang; sha256 output `1c071fc8…c0069c`). Saya tidak menjalankan semula DP penuh kerana input dan kod tidak berubah.

| Angka v5 | Nilai semak | Status |
|---|---|---|
| m = 48 × 3 × 300 × 2 | 86,400 | betul [Lean `family_size`] |
| u_eff | 1.1574e-7 | betul [Lean `u_eff_value`] |
| ρ = .4, r ≥ 3e-4: 7.06e-8, margin 1.64× | 7.058e-8 | betul |
| r_lo minimum 2.98e-4 | 2.976e-4 | betul |
| r_lo = 1e-3: margin 5.4× | 2.127e-8 → 5.44× | betul [Lean `rlo1e3_rho04_margin`] |
| ρ sehingga .44 lulus pada r_lo = 1e-3 | 9.273e-8 ≤ u_eff; ρ = .46: 1.858e-7 gagal | betul [Lean] |
| §4 "terburuk 86,400 × 7.06e-8 = 0.0061 (dengan r_lo = 1e-3 lebih kecil)" | dengan r_lo = 1e-3: **0.0018** | separuh betul: nilai sebenar mesti ditulis |
| §4 "≈ 560 ujian pada ρ = .55, r ≈ 5e-4" | betul untuk r_lo = 3e-4 sahaja | kini tidak relevan: r ≈ 5e-4 dikecualikan |
| §4 "pada ρ = .55, r ≈ .026, ≈ 2,300 ujian cukup" | dengan r_lo = 1e-3: **≈ 4,750** | **salah untuk v5** [Lean `v5_r026_count_stale`] |
| (tiada dalam v5) titik luar domain terburuk dengan r_lo = 1e-3 | ρ = .55, r ≈ 1.0e-3, DP 3.19e-6: **≈ 2,560 ujian** | mesti ditambah [Lean `selection_rlo1e3_worst`] |

**Monotonik dalam ρ antara titik grid [Ukur].** Stage `dp` hanya mengira ρ ∈ {0, .05, …, .4}. Tuntutan meliputi ρ ∈ [0, .4]. Saya mengira U(r, ρ) pada 57 nilai ρ ∈ [.30, .44] (langkah .0025) di 5 nilai r (1e-3, 1.015e-3, .0256, .2, .5). U meningkat dengan ρ di setiap satu. Nisbah langkah maksimum 1.18. Ini pemerhatian, bukan bukti. Penampan: U(.44) masih ≤ u_eff. Tambah satu ayat (T1).

**Selang yang mengandungi r_lo.** Sup "r ≥ 1e-3" v4 bermula pada titik grid 1.015e-3. Stage beku mesti bermula **tepat** pada r_lo (v5 §3 sudah menulis "[r_lo, .5]"). Nilai titik U(1e-3, .4) = 1.874e-8 [Ukur], jadi tiada masalah.

**Risiko pemilihan pada taburan r sebenar [Ukur, fixture P48 t < 100; bukan jaminan].** Saya memetakan r oracle P48 (14,400 ujian) kepada had selang DP dan menskalakan kepada 86,400 ujian. Jika **setiap** ujian mempunyai ρ yang sama:

| ρ untuk semua ujian | Jumlah union bound (r_lo = 1e-3) |
|---|---|
| .4 | 1.0e-5 |
| .44 | 5.8e-5 |
| .5 | 7.2e-4 |
| .55 | 5.3e-3 |

[Inferens] Jadi, pada taburan r seperti P48, walaupun semua rantai ρ = .55, jumlah masih < 0.01. Sebabnya: kebanyakan r berada di tengah, di mana U kecil. Ini menenangkan tetapi bukan jaminan, kerana r pada t = 100–300 tidak diketahui dan rantai sebenar bukan Markov dua keadaan.

---

## 3. Lubang baharu

### 3.1 Gate L1 dan kalibrasi: adakah kriteria boleh dicapai? Ya [Ukur][Lean]

Peraturan: replikat kalibrasi c gagal jika D_c > 1.25 × max(D envelope) atau G_c > 1.25 × max(G envelope). Seed gagal jika > 1 daripada 20 gagal. `calibration_fail` jika mana-mana daripada 3 seed gagal.

- **Tanpa faktor 1.25 (f = 1):** "≥ 2 daripada 20 melebihi max 20 envelope" sama dengan "dua nilai terbesar daripada 40 kedua-duanya replikat kalibrasi". Di bawah pertukaran bebas (exchangeable), kebarangkaliannya 20·19/(40·39) = 19/78 = 0.244 setiap seed, dan **0.567** untuk 3 seed. [Lean `allPairs_card`, `calPairs_card`, `no_factor_seed_fail`; formula itu disemak juga oleh simulasi: 0.27 ± 0.02.] Jadi **faktor 1.25 sahaja yang menjadikan kriteria ini boleh dicapai.**
- **G:** rel_err hibrid P48 setiap langkah: purata .027, CV ≈ 0.2, korelasi lag-1 ≈ 0 [Ukur]. Jadi CV(G) merentas replikat ≈ 0.2/√300 ≈ 1%. Faktor 1.25 adalah kira-kira 20 sisihan piawai. Kadar gagal palsu G ≈ 0.
- **D (simulasi, model random walk θ dalam k dimensi berkesan; P48 memberi sisihan nisbah 0.06–0.13, iaitu k ≈ 30–140):**

| k | f = 1.00: P(cal_fail, 3 seed) | f = 1.10 | **f = 1.25** |
|---|---|---|---|
| 8 | 0.62 | 0.10 | **0.000** (purata 0.02 gagal/20) |
| 15 | 0.60 | 0.09 | **0.000** |
| 30 | 0.61 | 0.015 | **0.000** |
| 60 | 0.61 | 0.000 | **0.000** |

(400 simulasi bagi k ≤ 30, 250 bagi k = 60; 29 s, laptop, satu proses.)

[Inferens] Di bawah hingar ringan (Gaussian), kriteria hampir tidak pernah gagal. Ia hanya menangkap ekor berat atau replikat yang tidak boleh tukar. Ini baik untuk kebolehlaksanaan, tetapi tulis jelas bahawa ia **bukan** ujian kuasa.

- **Lm:** hingar ΔL setiap replikat (M = 1,000) ≈ 5e-5 hingga 1.3e-4 pada T = 12 (P40) dan ≈ 7e-4 pada t = 100 (P48, daripada purata 10 replikat) [Ukur]. Pada T = 300, max atas 12 checkpoint dan 20 replikat akan melebihi 1e-3. Jadi lantai 1e-3 hanya penting pada checkpoint awal. Hibrid (ESS ≈ 3,150) lebih senyap daripada M = 1,000, jadi gagal palsu Lm hibrid dijangka kecil [Inferens]. Pemerhatian P48: ΔL hibrid − exact pada t = 100 ialah +1.4e-3, +6.0e-4, +6.2e-4 (ketiga-tiganya positif). Ini mungkin kesan kuadratik, bukan bias. Tetapi ia sudah melebihi lantai 1e-3 pada seed 17. Laporkan, jangan tafsir.
- **Sensitiviti gate (bukan cacat):** envelope M = 1,000 tetapi hibrid ESS ≈ 3,150. Nisbah d hibrid/median P48 = 0.51–0.67 [Ukur]. Jadi hibrid gagal D hanya jika bias menolak d melebihi ~3× hingar hibrid sendiri. Ini yang diukur oleh lengan bias M = 3,200. Reka bentuk konsisten, asalkan η\* dilaporkan dengan jujur.

### 3.2 Penjaga langkah dan degenerat λ > 7 [Ukur, fixture P48]

Saya mengulang penjaga v5 pada 300 langkah × 48 posterior hibrid P48 (t < 100; minibatch `SeedSequence([40, seed, t])` sama seperti G4-0):

| | r_lo = 3e-4 | r_lo = 1e-3 |
|---|---|---|
| Posterior dikecualikan (by-design) | 0.03% | 0.08% |
| Langkah inconclusive | 0/300 | 0/300 |
| Maks. posterior bermasalah setiap langkah | 1 | 1 |
| Degenerat λ > 7 | 0 | 0 |
| τ̂ > 4 / τ̂ > 3 | 0 / 1 | 0 / 1 |

Kebarangkalian degenerat λ > 7 (rantai Markov, r P48, diskala ke T = 300): jangkaan **0.007** kejadian (ρ = 0), 0.034 (ρ = .2), 0.18 (ρ = .4). Satu kejadian hanya memaksa satu ulangan. Henti memerlukan ulangan juga inconclusive (≤ 0.013 setiap posterior). Jadi P(henti kerana degenerat) ≲ 0.002 [Inferens].

**Cacat logik kecil [Lean `design_only_repeat_futile`]:** kiraan unresolved-by-design bergantung pada θ_t sahaja. Jika ia sendiri ≥ 3, ulangan pasti inconclusive juga. Ulangan itu membazir dan mengelirukan. Tulis: tiada ulangan dalam kes itu (T3). Pada P48 ia tidak pernah berlaku.

### 3.3 Kos dan masa: v5 §9 tidak mengira lengan hibrid [Ukur][Lean]

- **Hibrid PT+CF (CPU, seperti P48):** P48 langkah 0–26 di Modal: 7,797 s untuk 27 × 144 posterior = **2.0 CPU-s setiap posterior** [Lean `p48_rate`]. G4-0: 48 × 3 × 300 = 43,200 bacaan → **≈ 86,600 CPU-s ≈ USD 1.52 nominal** (`g23_common.RATE` = 1.754e-5/s) [Lean `hybrid_cost_exceeds_guard`], **≈ USD 4.6 had atas** (`RATE_UPPER` = 3×). Sehingga 2× jika langkah diulang. v5 menganggar jumlah USD 0.6–1.0 dengan pengawal 1.5. **Pengawal akan tercetus sebelum T = 300.**
- **Trajektori klasik:** satu langkah oracle (r_exact + grad, 48 posterior) = **0.013 s** selepas JIT; persediaan 27 s [Ukur, laptop]. Bilangan: 3 × (1 exact + 20 envelope + 20 kalibrasi + 28 lengan bias) = **207**, bukan "84+". Kos kecil (anggaran < USD 0.1 nominal termasuk permulaan bekas) [Inferens].
- **Masa dinding:** 300 langkah hibrid mesti berurutan. Dengan 12 bekas (konfigurasi P48) ≈ 300 × 72 s ≈ 6 jam. Dengan 144 bekas ≈ 300 × (2–10 s) ≈ 10–50 min [Inferens].
- **Tiada retry vs gangguan infrastruktur:** P48 mengalami 4 sambungan semula dan satu attempt hilang (Pindaan 48a). v5 §7 "satu run sahaja, tiada retry" tanpa peraturan sambung bermakna gangguan rangkaian boleh menjadikan G4-0 `invalid` atau memaksa run baharu. Perlu beza "sambung deterministik dengan kunci sama" (dibenarkan, dengan semakan hash) daripada "retry dengan kunci baharu" (dilarang) (T6).

### 3.4 Stage dan verdict

- Tertib stage jelas. Kurang tiga perkara: (a) adakah stage seterusnya dijalankan selepas `dp`/`parity` gagal; (b) adakah `control`/`power`/`mc` dijalankan selepas `traj` berhenti; (c) isi stage `final`.
- `parity` boleh dilaksanakan: `g4_vec_jax.rule_A_core` wujud (`:39`). Untuk setiap K, bina kiraan rantai yang tersebar rata supaya τ̂ = 1 (teruji). [Ukur: fungsi wujud; parity belum ditulis.]
- Ruang nama RNG bagi `mc`, L4b dan kuasa tidak dinyatakan. Terra meminta ruang nama setiap stage.

---

## 4. Lean 4

[Lean] Fail: `theory/P50aV5Critic.lean` (sha256 `88733841…641c`). Arahan: `cd theory && lake env lean P50aV5Critic.lean`. **Exit 0**, tiada amaran. Persekitaran terpin: Lean `v4.36.0`, Mathlib mengikut `lake-manifest.json`. `#print axioms`: semua `[propext, Classical.choice, Quot.sound]`; `design_only_repeat_futile` tiada aksiom. **Tiada `sorryAx`.**

| Teorem | Pernyataan |
|---|---|
| `family_size`, `u_eff_value` | 48·3·300·2 = 86,400; .01/86,400 = 1/8,640,000 |
| `rlo1e3_rho04_margin` | 2.127e-8 ≤ u_eff dan u_eff/2.127e-8 ≥ 5.4 |
| `rlo1e3_rho044_fits_rho046_fails` | 9.273e-8 ≤ u_eff; 1.858e-7 > u_eff |
| `in_domain_worst_rlo1e3` | 86,400 × 2.127e-8 ≤ 0.002 |
| `selection_rlo1e3_worst` | 2,600 ujian (3.185e-6) melepasi .01; 2,500 tidak |
| `v5_r026_count_stale` | 2,300 ujian (1.719e-6) **tidak** melepasi .01 dengan r_lo = 1e-3; 4,800 melepasi |
| `allPairs_card`, `calPairs_card` | pasangan tersusun berbeza: 40 kedudukan → 1,560; 20 kedudukan kalibrasi → 380 (melalui `Finset.offDiag_card`) |
| `no_factor_seed_fail` | 380/1560 = 19/78; 1 − (59/78)³ > 0.56 |
| `two_of_twenty_small` | 190 × (1e-3)² < 2e-4 |
| `design_only_repeat_futile` | jika kiraan by-design ≥ 3, setiap attempt inconclusive |
| `p48_rate`, `hybrid_cost_exceeds_guard` | 7,797/3,888 ≥ 2; 2 × 43,200 × 1.754e-5 > 1.5 |

**Tidak dibuktikan / disekat:** nilai DP (output Python float64); monotonik U dalam ρ (hanya diperhatikan); model random walk bagi kalibrasi; andaian "semua kedudukan (terbesar, kedua terbesar) sama berkemungkinan" (pertukaran bebas tanpa seri) diambil sebagai andaian, bukan diterbitkan daripada taburan pilih atur; angka masa P48 (dibaca daripada artifak); kod Python/JAX; Markov null sebagai model PT+CF; sebarang keputusan G4. Ekor binomial, teori ukuran dan `Real` tidak dibina dalam persekitaran terpin, jadi tiada bukti kebarangkalian berterusan.

---

## 5. Kritik eksperimen dan kritik hipotesis

**Eksperimen [Inferens].** Tiada keputusan G4-0 lagi. Logik statistik v5 kukuh: tuntutan bersyarat, sijil DP dengan margin 5.4×, ulangan dalam m, gate yang boleh dicapai. Risiko utama kini **operasi**: (1) bajet hibrid tidak dikira, jadi pengawal kos akan menghentikan run; (2) tiada peraturan sambung selepas gangguan; (3) kunci ulangan tanpa indeks posterior. Ketiga-tiganya boleh dibaiki dalam teks.

**Hipotesis [Inferens].** Jika G4-0 v5 lulus, yang terbukti: peraturan A mengawal tolak palsu **jika** A1 benar; hibrid konsisten dengan envelope IID; peraturan menandakan sampler rosak yang diketahui; dan bias ≥ η\* dalam arah/bentuk yang diuji dikesan. Yang tidak terbukti: bahawa PT+CF berada dalam kelas Markov; k > 2 atau Z1; semantik; cip. **Ramalan yang boleh gagal:** tiada posterior gigih dalam τ̂ ∈ (3, 4]/OOD ≥ 20% langkah; kanari tanpa CF ditandakan ≥ 18/20. **Pesaing terkecil:** hibrid lulus kerana posterior mudah (τ ≈ 1; P48 median τ̂ 1.016), bukan kerana betul pada basin jarang.

---

## 6. Skor dan semua penghalang 9.5

| Komponen | Markah | Asas |
|---|---:|---|
| Pengukuran / FWER | 2.75/3 | Logik betul; DP betul; tetapi angka §4 basi, A1 tanpa "bersyarat pada sejarah", celah ρ antara grid |
| Fail-closed / provenance | 1.6/2 | Kunci ulangan; tiada peraturan sambung; semantik selepas stage gagal; `final`; ruang nama `mc`/L4b/kuasa |
| Fidelity / hipotesis | 1.3/1.5 | Gate boleh dicapai; tetapi bilangan lengan bercanggah, M kalibrasi, η\* tepi |
| Data / skop | 1.45/1.5 | Tiada bacaan terlarang; pengecualian oleh oracle bebas jejak |
| Operasi / rekod | 0.55/1 | Kos hibrid tiada; "84+" basi; masa dinding tidak dianggar |
| Sampler / G4-1 | 0.85/1 | Pemisahan G4-1 betul; jambatan PT+CF masih andaian (didedahkan) |
| **Jumlah** | **8.5/10** | |

### 6.1 Boleh diperbaiki dalam teks sekarang (teks pengganti tepat)

**T1 — §1 A1 (ganti ayat pertama A1 dan tambah satu ayat):**
> "**Andaian A1.** Bagi setiap ujian (seed, t, attempt a, posterior i) dengan min(r_i, 1 − r_i) ≥ r_lo = 10⁻³, **bersyarat pada sejarah sebelum ujian itu (θ_t, keadaan Adam dan semua bacaan terdahulu)**, 32 rantai ialah rantai Markov dua keadaan pegun yang bebas dengan marginal r_i dan ρ ∈ [0, ρ_dom], ρ_dom = .4. Sijil DP mengira ρ ∈ {0, .05, …, .4}; U didapati meningkat dengan ρ pada grid halus (57 nilai ρ ∈ [.30, .44], 5 nilai r; kritik v5), tetapi ini tidak dibuktikan; U(ρ = .44, r ≥ r_lo) = 9.3×10⁻⁸ ≤ u_eff menjadi penampan."

**T2 — §4 "Senario buruk" (ganti seluruh ayat):**
> "Senario buruk dengan r_lo = 10⁻³ [Ukur DP; Lean `selection_rlo1e3_worst`, `v5_r026_count_stale`]: bahagian dalam domain terburuk 86,400 × 2.13×10⁻⁸ = 0.0018; baki 0.0082. Pada ρ = .55, ≈ 2,560 ujian pada r ≈ 10⁻³ (DP 3.2×10⁻⁶) atau ≈ 4,750 ujian pada r ≈ .026 (DP 1.7×10⁻⁶) cukup untuk melebihi 0.01. Rujukan fixture P48 (t < 100, bukan jaminan): jika setiap ujian pada taburan r P48 mempunyai ρ = .55, jumlah had ≈ 0.0053 (ρ = .5: 0.0007). Risiko ini dilaporkan sebagai tidak ditutup."

**T3 — §4 ulangan (ganti butir pertama):**
> "**Langkah inconclusive** (unresolved-by-design + unresolved + OOD ≥ 3 daripada 48; atau sebarang degenerat λ > 7) diulang **sekali** (cap = 1): semua 48 posterior dibaca semula dengan N = 3,200 dan kunci `[501, 4, seed, t, posterior, attempt]`, attempt ∈ {0, 1} (attempt 0 ialah bacaan asal). θ dikemas kini dengan bacaan attempt yang conclusive. Kedua-dua attempt direkod dan dikira dalam m. Jika kiraan unresolved-by-design sahaja sudah ≥ 3 (deterministik dalam θ_t), tiada ulangan dibuat: terus `step_inconclusive_stop`. Jika attempt 1 masih inconclusive: henti, `g4_0_envelope_fail` (sebab `step_inconclusive_stop`)."
Dan di §5 tukar "lengan hibrid `[501, 4, seed, t, posterior]`" kepada "lengan hibrid `[501, 4, seed, t, posterior, attempt]`".

**T4 — §1 atau §4, dedahkan kos r_lo (tambah):**
> "Kos r_lo = 10⁻³ (fixture P48, 14,400 ujian, t < 100; kritik v5): 0.08% posterior dikecualikan (r_lo = 3×10⁻⁴: 0.03%); paling banyak 1 posterior bermasalah setiap langkah; penjaga tidak pernah tercetus; 0 degenerat λ > 7. Jangkaan degenerat λ > 7 sepanjang T = 300: 0.007 (ρ = 0) hingga 0.18 (ρ = .4)."

**T5 — §5 lengan bias, kalibrasi, Lm, η\* (ganti butir yang berkaitan):**
> "20 replikat IID kalibrasi berasingan, **M = 1,000** (sama dengan envelope)."
> "**Lm:** hibrid lulus jika Lm ≤ max(10⁻³, 1.25 × max Lm merentas 20 replikat **envelope**); replikat kalibrasi tidak dinilai pada Lm."
> "**Lengan bias:** 8 seragam (η ∈ {±.05, ±.1, ±.2, ±.4}) + 6 setempat (η_loc ∈ {±.5, ±1, ±2} pada min(r, 1−r) < .05) = 14 lengan, setiap satu pada M = 3,200 (menentukan η\*) dan M = 1,000 (laporan): 28 trajektori setiap seed."
> "**η\*** (bagi setiap arah dan bentuk) = η terkecil supaya η itu **dan semua η yang lebih besar** dalam arah/bentuk yang sama dikesan pada 3/3 seed. Jika tiada: 'tidak dikesan dalam grid', dan tiada tuntutan pengesanan dibuat."
> "[Kritik v5] Tanpa faktor 1.25, P(calibration_fail) = 1 − (59/78)³ ≈ 0.57 di bawah pertukaran bebas; dengan 1.25 dan model random walk yang dipadankan dengan P48, 0 kegagalan dalam simulasi. Semakan kalibrasi hanya menangkap ekor berat atau replikat tidak boleh tukar; ia bukan ujian kuasa."

**T6 — §7 stage (tambah tiga butir; ganti "7 lengan bias × 3 seed" dengan "28 trajektori lengan bias × 3 seed"):**
> "Jika `dp` atau `parity` gagal, stage seterusnya tidak dijalankan; verdict `g4_0_rule_fail`. Jika `traj` berhenti (`step_inconclusive_stop`) atau gate gagal, `control`, `power` dan `mc` tetap dijalankan dan dilaporkan; verdict tidak berubah. `final` = `decide_g4_0` atas rekod semua stage dan log MLflow; tiada pengiraan baharu."
> "**Gangguan infrastruktur bukan retry:** jika sambungan Modal putus atau bekas mati, run disambung daripada keadaan atomik terakhir dengan kunci RNG yang **sama** (seperti Pindaan 48a). Langkah yang sudah direkod mesti sama hash. Sebarang bacaan semula dengan kunci baharu dilarang. Saat yang hilang dikira dalam kos dan direkod."
> "Ruang nama RNG: `mc` `[501, 7, stratum, chunk]`; L4b `[501, 8, chunk]`; kuasa `[501, 9, cell, rep]`."

**T7 — §9 kos (ganti ayat trajektori dan jumlah):**
> "**Lengan hibrid PT+CF** (CPU, seperti P48): P48 mengukur ≈ 2.0 CPU-s setiap posterior (7,797 s / 3,888). 43,200 bacaan ≈ 86,600 CPU-s ≈ USD 1.5 nominal, ≈ 4.6 had atas (`RATE_UPPER`); sehingga 2× jika semua langkah diulang. **Trajektori klasik:** 3 × (1 + 20 + 20 + 28) = 207; satu langkah oracle 0.013 s selepas JIT; kos < USD 0.1 nominal. **Masa dinding:** 300 langkah hibrid berurutan: ≈ 6 jam dengan 12 bekas, ≈ 10–50 min dengan 144 bekas. **Jumlah dianggar USD 1.7–2.0 nominal, ≤ 5 had atas; pengawal dalaman ditetapkan pada had yang diluluskan pengguna sebelum run.** Jika sampler hibrid GPU digunakan, ia dinamakan di sini dan kosnya diukur dengan smoke bermasa dahulu."

**T8 — §4 L4a (tambah nilai ambang):**
> "Rujukan P48 (14,400 bacaan, t < 100): τ̂ median 1.016, q99 1.82, q99.9 2.23, maks 3.09, 1 bacaan > 3. Amaran jika ≥ 2 posterior dalam τ̂ ∈ (3, 4] pada satu langkah, atau mana-mana posterior gigih ≥ 20% langkah."

### 6.2 Hanya boleh diperbaiki dengan keputusan atau pengiraan

| Perkara | Jenis | Kos |
|---|---|---|
| Bajet hibrid dan nilai pengawal | **Keputusan pengguna** (bukan pengiraan): luluskan ≈ USD 2 nominal / 5 had atas, atau pilih sampler hibrid lain | USD 0 |
| Jika sampler hibrid GPU (A4/T4) dipilih: kos per posterior | Smoke bermasa, 1 langkah × 144 posterior, Modal | ≲ USD 0.05 |
| Skrip `g4_dp_bound.py` + parity DP↔kernel; komit slicing | Kod, selepas pembekuan (sudah dirancang dalam v5 §3, §7) | Modal CPU ≈ USD 0.01–0.04 |

Hanya baris pertama menghalang 9.5. Baris ketiga dirancang selepas pembekuan, jadi ia tidak menghalang pembekuan draf.

### 6.3 Had yang tidak boleh dibuang

- Markov dua keadaan bukan PT+CF; A1 tidak boleh disemak daripada satu jejak; monotonik dalam ρ tidak dibuktikan; 3 seed; FIT-dev; tiada locked test; tiada k > 2, Z1 atau cip.
- [Inferens] Had ini sudah didedahkan dan tuntutan sudah dihadkan kepadanya. **Ia tidak menghalang 9.5.** Saya tidak menolak markah untuk had yang jujur ditulis.

**Unjuran jujur:** dengan T1–T8 dan keputusan bajet hibrid, saya jangka **9.4–9.6**. Tanpa keputusan bajet, maksimum ≈ 9.2, kerana run tidak boleh disiapkan di bawah pengawal semasa.

---

## 7. SATU tindakan seterusnya

**Repair the measurement (bajet):** tulis v6 dengan T1–T8, dan minta pengguna meluluskan bajet hibrid (≈ USD 2 nominal / 5 had atas) atau menamakan sampler hibrid lain. Jangan jalankan G4-0, ubah kod beku atau bekukan 50a sebelum v6 disemak (semakan teks sahaja).

---

## 8. Rekod pengiraan

Skrip dalam `C:\Users\MUHAMA~1\AppData\Local\Temp\claude\f923afe8f7ff3cb5\e10ef8fd-21f3-4ebc-8f76-b0d511baf489\scratchpad\`. Dijalankan dari `projects/word-energy` dengan `.venv/Scripts/python`. Semua tempatan, satu proses, tanpa multiprocessing.

| Skrip | Apa | Masa | Kos |
|---|---|---|---|
| `v4/analyze.py` atas `v4/dp_cert.json` | baca semula sup DP | < 2 s | 0 |
| `v5_rho.py` | U(r, ρ) pada 57 ρ × 5 r (DP penuh) | 2.1 s | 0 |
| `v5_sel.py` | union bound atas taburan r P48 | < 3 s | 0 |
| `v5_guard.py` | penjaga v5 pada baris hibrid P48 | < 3 s | 0 |
| `v5_deg.py` | jangkaan degenerat λ > 7; hingar rel_err/ΔL P48 | < 3 s | 0 |
| `v5_calib.py` | simulasi kalibrasi L1 | 29 s | 0 |
| `v5_time.py` | masa satu langkah oracle (pw4_* sahaja) | 28 s | 0 |
| `unittest tests.test_g4_vec_jax` | 4 ujian kernel | 7.7 s | 0 |
| Lean `P50aV5Critic.lean` | build + axioms | ≈ 35 s | 0 |

**Modal: tiada job. Jumlah USD 0.** Tiada proses tempatan tinggal.
