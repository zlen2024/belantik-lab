# DRAF v4 — Pindaan 50a: pembaikan prospektif G4-0 (BELUM BEKU)

Status: **draf untuk kritik; tidak beku; tiada kod G4-0 diubah; G4-0 belum dijalankan.** 3 Disember 2026, Claude Sonnet 5.5. Menggantikan `PINDAAN_50A_DRAF_V3.md` selepas dua kritik bebas: `OPUS_PINDAAN_50A_V3_CRITIC.md` (7.0/10; laporan lengkap kecuali jadual `[MC_TABLE]` yang tidak sempat diisi apabila agen dihentikan) dan `TERRA_PINDAAN_50A_V3_REVIEW.md` (5.95/10; Astra 5.0). Tag: [Ukur] dikira/dibaca, [Lean] disemak kernel Lean, [Inferens] tafsiran. Draf ini hanya menukar **apa yang dituntut** dan **bagaimana ia disijilkan**; ia tidak menjalankan apa-apa.

## 0. Apa yang kedua-dua kritik bersetuju (asas v4)

1. [Ukur] Keputusan tolak peraturan A bergantung **hanya pada K** (jumlah bacaan 1) untuk kelas teruji; kelas out-of-domain (τ̂ > 4) hanya **membuang** penolakan. Maka kadar penolakan tanpa syarat di bawah null dihadkan **tepat** oleh taburan K, yang boleh dikira dengan DP (satu rantai 100 langkah × 2 keadaan, konvolusi 32 rantai). Opus dan Terra masing-masing mengira ini secara bebas; nilai pada r = .025, ρ = .55 ialah 4.6217×10⁻⁷ (Terra, saya ulang: 4.6217465×10⁻⁷). [Lean] `filter_only_removes`.
2. [Ukur] Had tepat pada α\* = 2×10⁻⁷ (Opus): ρ = 0: ≤ 8.6×10⁻²⁰; ρ = .2: ≤ 1.1×10⁻¹⁰; ρ = .4: ≤ 3.9×10⁻⁷ **hanya** kerana r < 3×10⁻⁴ (4/169 titik grid); ρ = .55: 2.0×10⁻⁵ (103/169 titik melebihi u = 2.31×10⁻⁷). Untuk r ∈ [10⁻³, 1 − 10⁻³], ρ ≤ .46 dijamin ≤ u tanpa bergantung pada penapis τ̂.
3. [Inferens] ρ = .55 **bukan** dalam domain yang boleh disijilkan: kadar melebihi u secara tepat (counterexample Terra r = .025; Opus r = .026, 1.5×10⁻⁶), dan langkah ρ = .55 sudah pun inconclusive (OOD 22–29%). v3 menanggung risiko tanpa faedah.
4. [Inferens] Purata dalam bin ≠ sup atas r ([Lean] `mixture_average_not_sup`, `adaptive_total_prob`); penjaga langkah tidak mengira posterior yang lulus τ̂ ≤ 4 dan kadar bersyarat-pada-penjaga boleh lebih tinggi daripada tanpa syarat ([Lean] `conditioning_can_raise_rate`); penyebut null langkah bukan 9.6×10⁷ selepas langkah dibuang.

## 1. Tuntutan L2 (menggantikan §2.4–2.5 dan §4 v3)

**Tuntutan bersyarat, bukan jaminan mutlak:** *Jika* setiap posterior yang teruji mempunyai kebolehubahan bacaan sejuk yang sepadan dengan kelas null Markov dua keadaan pegun dengan ρ ≤ ρ_dom = **.4** (τ ≤ 2.33) dan oracle r ∈ [r_lo, 1 − r_lo], r_lo = **3×10⁻⁴**, maka kebarangkalian penolakan palsu setiap ujian ≤ u_exact (§2) dan FWER ≤ 0.01 melalui union bound bagi m ujian. Di luar andaian itu **tiada jaminan**; L2 hanya diagnostik. Ini disebut dalam setiap laporan G4-0 dan G4-1.

- **Peraturan A tidak berubah** (τ_max = 4 tetap; binomial n = 800, k = ⌊K/4 + 1/2⌋ = (K + 2)//4 [Lean `round_half_up_div4`]; normal bila n_A·min(r,1−r) ≥ 20; α\* = 2.0×10⁻⁷; degenerat dua hujung p = min(1, 2 p_arah) [Lean `two_sided_degenerate_valid`]).
- **Pelepasan oleh oracle (tiada pemilihan oleh data):** posterior dengan min(r, 1 − r) < r_lo dilabel **unresolved-by-design** sebelum sebarang bacaan dibuat; ia tidak diuji dan dikira dalam bajet langkah. Ini ditentukan oleh r (oracle, tetap pada θ_t), bukan trace.
- **Degenerat:** satu pilihan sahaja, **p_deg** (dua hujung) dengan label unresolved bila λ > 7 dan p_deg ≥ α\*; andaian marginal/kebebasan dinyatakan; tiada ayat "inconclusive jika marginal tidak dapat dijamin" (membuang percanggahan v3 §2.1).
- **Penjaga langkah** (unresolved + out-of-domain ≤ 5% dalam 48): **bukan jaminan**; ia tidak mengira posterior yang lulus τ̂ ≤ 4. Ia kekal sebagai penanda kualiti. Tambah **L4a**: kiraan, setiap langkah, posterior teruji dengan τ̂ ∈ (3, 4] berbanding jangkaan null Markov ρ ≤ .4; sisihan besar dilaporkan sebagai amaran bahawa domain tidak sepadan (tidak mengubah verdict).

## 2. Pensijilan null: had tepat (menggantikan Monte Carlo per stratum sebagai bukti utama)

- **Utama (deterministik, CPU kecil):** untuk grid r × ρ — ρ ∈ {0, .1, .2, .3, .4} dan, bagi sempadan, .44; r pada grid log ≥ **200 titik** setiap ρ dalam [r_lo, .5] dengan simetri r ↔ 1 − r, ditambah semua titik ±1 sekitar suis normal/binomial (λ_A = 20, iaitu r ≈ .025) dan sekitar ambang degenerat/minoriti — hitung had tepat U(r, ρ) = P(K ∈ kawasan tolak) dengan DP (rasional atau float64 dengan pembundaran ke atas yang direkod; kod, SHA, dan `#print`/ujian parity terhadap kernel JAX pada K yang sama). **Lulus jika sup_{r, ρ ≤ .4} U ≤ u_eff** di mana u_eff = 0.01 / m dan m ditetapkan di §6.
- Margin yang dijangka [Ukur, Opus]: sup ≤ 3.9×10⁻⁷ pada ρ = .4 hanya dari r < 3×10⁻⁴ (kini dikecualikan); selebihnya ≤ ~10⁻¹⁰ (ρ ≤ .2). **Jika sup melebihi u_eff pada ρ = .4 untuk r ≥ r_lo, ρ_dom diturunkan kepada .3 sebelum run (bukan selepas melihat keputusan G4-0); keputusan ini hanya bergantung pada DP, tidak pada data.**
- **Strata ρ = .55 dan tekanan (.7, .85):** dilaporkan secara deskriptif (DP dan Monte Carlo GPU `g4_vec_jax`, **tidak** menentukan verdict). Monte Carlo GPU (Modal T4, 0.57 µs/ujian) kekal sebagai semakan silang kernel↔DP (pilot: 120 perbandingan, tiada pelanggaran signifikan, Opus) dan untuk statistik OOD; ia bukan bukti kesahihan.
- **Null peringkat langkah:** dibuang daripada verdict. Digantikan L4b deskriptif: 2×10⁶ langkah, setiap satu 46 posterior dalam domain (ρ ≤ .4) + 2 posterior tekanan (ρ ∈ {.55, .7, .85}), laporan kadar tanpa syarat **dan** bersyarat dengan penyebut sebenar ujian yang layak (sekurang-kurangnya 94,549,616 untuk 14 penolakan jika ingin CP; tidak dituntut).
- [Ukur] Aritmetik CP (Opus, Terra): Bonferroni-28 satu hujung 1 − .05/28, n = 5×10⁷: 0 → 1.2656×10⁻⁷, 1 → 1.7177×10⁻⁷, 2 → 2.1065×10⁻⁷ (× 43,200 = 0.00910), 3 → 2.4644×10⁻⁷ (× 43,200 = 0.01065 > .01) [Lean `cp2_union`, `cp3_union_fails`]. Dikekalkan hanya bagi laporan Monte Carlo deskriptif. **Ambil perhatian [Lean `nominal_expected_per_stratum`]:** jika peraturan tepat pada α\*, 2×10⁻⁷ × 5×10⁷ = 10 penolakan diharapkan per stratum; ambang ≤ 2 hanya lulus jika peraturan ≥ ~5× konservatif — justeru ia tidak lagi menjadi kriteria verdict.

## 3. L1 (tukar daripada v3 §3)

- Bina semula kalibrasi: faktor 1.25 dan peraturan LOO dikalibrasi pada **20 replikat IID tambahan dengan seed berasingan** (tidak digunakan dalam envelope); LOO "semua 60 lulus" dibuang untuk **Lm** (statistik half-normal dengan kadar gagal palsu ~30–75% pada 3 seed [Ukur, simulasi Opus]); Lm kekal sebagai statistik laporan dan kriteria dengan margin praktikal yang dibekukan, bukan peraturan maksimum-LOO.
- **Lengan bias:** IID M = **3,200** (padanan ESS hibrid ≈ 3,150), ditambah M = 1,000 sebagai laporan; arah **positif dan negatif** (η ∈ ±{.05, .1, .2, .4}); setempat η_loc ∈ ±{.5, 1, 2} pada min(r, 1−r) < .05. η\* ialah terkecil yang dikesan merentas ketiga-tiga seed; tuntutan G4-1 dihad kepada "bias ≥ η\* arah itu dikesan oleh gate"; tiada tuntutan untuk bentuk lain.
- Bekukan: definisi `Q.audit`, denominator `rel_err`, lantai ‖g‖ = 1e-3, masa keputusan **sebelum** optimizer update, tindakan pada langkah inconclusive (henti), dan bahawa ralat purata G tidak menjamin setiap update (D dan checkpoint Lm sebagai tambahan).

## 4. L3 (kawalan) dan kuasa

- (a) artifak post-hoc dan (b) kanari N = 3,200 tanpa/dengan CF seperti v3 §5; rekod dua angka berasingan: **ditandakan oleh penolakan statistik** dan **ditandakan oleh OOD/unresolved sahaja**, kerana yang kedua menunjukkan peraturan tidak meluluskan sampler rosak tetapi bukan bahawa ia menolak (Opus).
- 80 sel kuasa (logit) seperti v3 §6; deskriptif; dilaporkan sebagai had tuntutan G4-1.

## 5. Fail-closed dan provenance (tambahan kepada v3 §7)

- **Seed null, kanari dan trajektori dibekukan dalam spec; satu run sahaja** setiap stage; setiap run (termasuk yang gagal) direkod; tiada "seed shopping".
- Langkah inconclusive yang diulang dengan rantai lebih panjang ialah ujian baharu dan **dikira dalam m**. Satu cap ulang dibekukan (contoh ≤ 1 ulang setiap langkah): m = 48 × 3 × T_max × (1 + cap) = 43,200 × 2 = 86,400 jika cap = 1; u_eff = 0.01 / 86,400 = 1.16×10⁻⁷. **Putuskan cap sebelum DP; DP mesti lulus pada u_eff ini.** (Kemungkinan perlu r_lo atau ρ_dom lebih ketat; DP menentukan, bukan data.)
- `decide_g4_0` baharu dan ujian negatif (NaN, ε < 0, kiraan bukan integer, stage hilang, duplikasi, chunk lama) **dilaksanakan dan diuji sebelum sebarang run**; kod beku `scripts/run_g4_0.py:128-133` yang lulus dengan ε = −1 dan NaN **tidak digunakan**.
- `null_cell` dengan array r **tidak digunakan** sehingga slicing `[done:done+b]` (bukan `np.resize` tanpa offset) diperbaiki dan diuji dengan n_tests > chunk, campuran unik dan chunk akhir separa [Ukur, Terra: `scripts/g4_vec_jax.py:73–80`]. Pilot skalar tidak terjejas.
- Rekod SHA kernel, **SHA driver Modal**, medan `x64_after_kernel_import`, backend dan harga; setiap job Modal/GPU: pradaftar, anggaran kos ditunjukkan, kelulusan pengguna.

## 6. Verdict dan keluarga ujian

m = 48 posterior × 3 seed × T_max (300) × (1 + cap ulang) (§5). Tertib: `g4_0_invalid` → `g4_0_rule_fail` (DP sup U > u_eff pada ρ ≤ ρ_dom; atau pelanggaran kod/parity DP↔kernel; atau degenerat dalam strata tekanan menolak) → `g4_0_controls_fail` → `g4_0_envelope_fail` → `g4_0_pass`. Strata ρ ≥ .55, L4a/L4b, kuasa dan kanari-AUC tidak menentukan verdict kecuali yang dinyatakan; mereka tidak boleh dibuang atau diubah selepas melihat keputusan.

## 7. Kos

DP tepat: CPU sahaja, minit (Opus: ~2 minit pada laptop untuk grid yang lebih kasar); **jika grid 200 × 6 × ρ dan parity memakan masa, jalankan pada Modal CPU (anggaran < USD 0.05)** dan bukan laptop. Monte Carlo GPU deskriptif (§2): ≈ 5×10⁸ ujian ≈ 5 min T4 ≈ USD 0.05–0.10. Trajektori 84 kontena Modal CPU: USD 0.3–0.6 (v3 §9). Jumlah dianggar USD 0.5–0.9 dan 30–45 min dinding; pengawal USD 1.5. Setiap jalanan memerlukan kelulusan dan anggaran sendiri.

## 8. Had

Null Markov pegun dua keadaan ialah model stres, bukan PT+CF sebenar (autokorelasi tidak geometri, basin, `hinton_init` tidak pegun); andaian "τ sebenar ≤ τ(ρ_dom) ≈ 2.33" tidak boleh disemak daripada satu jejak dan hanya dipantau oleh L4a; oracle bergantung pada θ_t; FIT-dev digunakan untuk kalibrasi; tiada locked test; L1/L2 memerlukan oracle (k ≤ 2) dan tidak memindahkan kepada k > 2 atau Z1; pesaing terkecil: fixture mudah (τ ≈ 1) — sampler yang terlepas basin berjisim < ~1% mungkin lulus (ditangani sebahagiannya oleh lengan bias setempat dan kanari). Tiada tuntutan semantik atau cip.

## 9. Bukan skop 50a

G4-1, pilihan sampler (A4/T4/CPU), bajet, baseline, locked test, HF: Pindaan 51 dan kelulusan pengguna.

## 10. Kebersihan teks yang dibuang daripada v3

Baris pilot CPU `pilot_g4_0a.py`/`.pilot_g4_0a.json` (tidak wujud; hanya peraturan A dijalankan di Modal), "Pilihan B atau C", "8–55×" (angka sebenar per ujian dihasilkan pada α = 1e-7: ρ = .7: 7.5–8×; ρ = .85, r = .1: 25.5×; Opus), "sebarang campuran", "null agregat".
