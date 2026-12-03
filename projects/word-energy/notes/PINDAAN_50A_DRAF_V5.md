# DRAF v5 — Pindaan 50a: pembaikan prospektif G4-0 (BELUM BEKU)

Status: **draf untuk kritik; tidak beku; tiada kod G4-0 diubah; G4-0 belum dijalankan.** 3 Disember 2026, Claude Sonnet 5.5. Menggantikan `PINDAAN_50A_DRAF_V4.md` selepas `OPUS_PINDAAN_50A_V4_CRITIC.md` (7.8/10; sembilan pembetulan teks, tiada blocker statistik). Tag: [Ukur], [Lean], [Inferens]. Calon berasingan Terra (`TERRA_50A_V4B_CANDIDATE.md`) tidak diubah; elemen yang diambil (ruang nama RNG, ID unik, tulis atomik, `invalid` fail-closed, definisi "flagged" kanari) dinyatakan di §8.

## 0. Keputusan DP yang menjadi asas (Opus, Modal CPU, USD ≈ 0.01) [Ukur]

Kadar tolak peraturan A ialah fungsi K (jumlah bacaan 1) sahaja bagi kelas teruji; penapis out-of-domain hanya membuang penolakan ([Lean] `filter_only_removes`). Had selang DP (3,010 nilai r dalam [1e-4, .5], 14 nilai ρ, pembundaran ke atas; nisbah had selang/titik 1.01; setiap set tolak ialah dua ekor bersambung dan ambang tidak menurun dengan r): **pada u_eff = 1.157×10⁻⁷, ρ = .4, r ≥ 3×10⁻⁴: terburuk 7.06×10⁻⁸ (margin 1.64×); ρ = .42 gagal (1.41×10⁻⁷); r_lo minimum yang lulus pada ρ = .4 ialah 2.98×10⁻⁴.** Dengan r_lo = **10⁻³** (dipilih daripada DP sahaja) margin ialah 5.4× pada ρ = .4 dan ρ sehingga .44 lulus. Nilai v3 (ρ ≤ .44 selamat pada r ≥ 3×10⁻⁴) adalah salah dan **dibuang**; angka v3 dikira pada u = 2.31×10⁻⁷ dan grid kasar, tidak dirujuk.

## 1. Tuntutan L2 (bersyarat)

**Andaian A1.** Bagi setiap ujian (seed, langkah t, percubaan a, posterior i) dengan min(r_i, 1 − r_i) ≥ r_lo = 10⁻³: 32 rantai ialah rantai Markov dua keadaan pegun yang bebas dengan marginal r_i dan ρ ∈ [0, ρ_dom], ρ_dom = **.4**. Kesetaraan dengan "τ ≤ 2.33" berlaku hanya untuk Markov dua keadaan.
**Tuntutan.** Di bawah A1, P(tolak palsu) ≤ U_DP ≤ u_eff bagi setiap ujian, dan FWER ≤ m·u_eff = 0.01 (union bound, [Lean] `union_bound`, tanpa kebebasan antara ujian). Di luar A1 **tiada jaminan**: L2 ialah diagnostik. "Teruji" ialah peristiwa rawak; A1 dikenakan ke atas **setiap** ujian dengan r dalam julat (bukan hanya yang kebetulan teruji), dan syarat r ditentukan oleh oracle pada θ_t, bukan oleh trace.
- Posterior dengan min(r, 1 − r) < r_lo dilabel **unresolved-by-design** sebelum bacaan dibuat; dikira dalam bajet langkah (§4) dan tidak diuji.
- **Margin dan fallback beku sebelum run, hanya daripada DP:** jika sup U_DP > u_eff pada ρ = .4 untuk r ≥ r_lo, ρ_dom turun .35, kemudian .3; jika .3 gagal: `g4_0_rule_fail`. Tiada data G4 digunakan untuk keputusan ini.

## 2. Peraturan A (tidak berubah)

τ_max = 4 tetap; n_A = 800; k = ⌊K/4 + 1/2⌋ = (K + 2)//4 ([Lean] `round_half_up_div4`); normal bila n_A·min(r, 1−r) ≥ 20, jika tidak `binomtest` dua hujung; α\* = 2.0×10⁻⁷; degenerat dua hujung p = min(1, 2·p_arah) ([Lean] `two_sided_degenerate_valid`) dengan label unresolved bila λ > 7 dan p_deg ≥ α\*; N = 3,200 (C = 32, n = 100) **tetap**. Rule A dan sijil DP hanya meliputi N = 3,200.

## 3. Sijil null (kriteria verdict)

- **Stage `dp`:** kod `scripts/g4_dp_bound.py` (belum ditulis; ditulis dan diuji **selepas** spec dibekukan; dikomit sebelum run), had selang untuk grid r ≥ 3,000 titik log dalam [r_lo, .5] (simetri r ↔ 1 − r), mesti termasuk r = .025, titik ±1 sekitar suis normal/binomial (λ_A = 20), r_deg = 1 − (α\*/2)^(1/32) dan ambang minoriti 5; ρ ∈ {0, .05, …, .4}; semak set tolak ialah dua ekor bersambung dan ambang tidak menurun; pembundaran ke atas direkod; sup mesti ≤ u_eff = 0.01/m.
- **Stage `parity`:** set tolak setiap K ∈ {0…3200} pada setiap r grid mesti sama antara DP dan `g4_vec_jax.rule_A_core`/`g4_vec.rule_A`; sebarang perbezaan = `g4_0_rule_fail`.
- Stage `mc` (Modal GPU, deskriptif, tidak menentukan verdict): 5×10⁸ ujian pada strata ρ ∈ {0, .2, .4} (r ≥ r_lo) sebagai semakan silang kernel↔DP (setiap kiraan ≤ had DP + 3σ Poisson), dan strata ρ ∈ {.55, .7, .85} sebagai pelabelan sempadan domain.

## 4. Pengulangan, m dan penjaga langkah

- **Langkah inconclusive** (unresolved-by-design + unresolved + out-of-domain > 5% daripada 48; atau sebarang degenerat λ > 7): **diulang sekali sahaja (cap = 1)** dengan N = 3,200 yang sama dan seed rantai baharu `SeedSequence([501, 1, seed, t, attempt])`. Jika masih inconclusive: **henti**; dalam G4-0 ini ialah `g4_0_envelope_fail` (sebab `step_inconclusive_stop`). Tiada rantai lebih panjang (N lain tidak disijilkan).
- **m = 48 × 3 seed × T_max (300) × (1 + cap) = 86,400; u_eff = 0.01/86,400 = 1.157×10⁻⁷.** Satu nama sahaja: u_eff.
- **Penjaga langkah bukan jaminan** dan tidak mengira posterior yang lulus τ̂ ≤ 4. Senario buruk [Ukur, Opus; Lean `selection_example`]: bahagian dalam domain terburuk 86,400 × 7.06×10⁻⁸ = 0.0061 (dengan r_lo = 10⁻³ lebih kecil); ≈ 560 ujian pada ρ = .55 dan r ≈ 5×10⁻⁴ (DP 6.97×10⁻⁶) cukup untuk melebihi 0.01; r_lo = 10⁻³ membuang kawasan itu; pada ρ = .55 dan r ≈ .026 (DP 1.7×10⁻⁶) ≈ 2,300 ujian cukup — ini dilaporkan sebagai risiko tidak ditutup.
- **L4a (amaran sahaja, tidak menukar verdict):** (i) kegigihan per posterior (indeks tetap): tandakan posterior yang berada dalam τ̂ ∈ (3, 4] atau OOD dalam ≥ 20% langkah, bersama r; (ii) kiraan agregat dibanding **taburan τ̂ P48 yang dibekukan sebelum run** (hash fail dan ambang amaran direkod dalam manifest). [Ukur, Opus]: jalur (3, 4] tidak membezakan ρ = .4 (≈ 11–12%) daripada ρ = .7 (≈ 11–21%), jadi kiraan agregat sahaja tidak bermakna.
- L4b (deskriptif): 2×10⁶ langkah simulasi, 46 posterior dalam domain + 2 tekanan; kadar tanpa syarat dan bersyarat dengan penyebut sebenar; tiada dakwaan CP.

## 5. L1 (envelope) dengan nilai beku

Seed {17, 29, 43}, T = 300, Adam dipulihkan, B = 16, minibatch `SeedSequence([40, seed, t])`; trajektori exact; **20 replikat IID envelope** (M = 1,000; ruang nama `[501, 2, seed, rep, t, posterior]`) dan **20 replikat IID kalibrasi berasingan** (`[501, 3, seed, rep, t, posterior]`, bukan sebahagian envelope); lengan hibrid `[501, 4, seed, t, posterior]` dengan chain-key mengikut §4.
- Statistik: D = max_{t ≥ 10} d(t)/d_ref(t); G = purata_t `rel_err(t)` (`Q.audit`, lantai ‖g‖ = 10⁻³, denominator dibekukan); Lm = max_{12 checkpoint} |L_dev(θ_t) − L_dev(θ_t^exact)|.
- **Gate:** hibrid lulus jika D dan G ≤ 1.25 × max merentas 20 replikat envelope. **Semakan kalibrasi (menggantikan LOO):** setiap replikat kalibrasi dinilai dengan gate yang sama; bagi setiap seed paling banyak 1 daripada 20 boleh gagal (faktor 1.25 tidak diubah), jika tidak `calibration_fail` (di bawah verdict `g4_0_envelope_fail`); **Lm: kriteria praktikal Lm ≤ max(10⁻³, 1.25 × max merentas 20 replikat kalibrasi)**; Lm **tidak** tertakluk kepada LOO (statistik half-normal; kadar gagal palsu ≈ 30–75% pada 3 seed [Ukur, Opus]). Nilai 10⁻³ ialah lantai kejuruteraan (hingar IID ΔL purata ≈ 3×10⁻⁴ dalam P48), bukan had saintifik.
- **Lengan bias:** IID M = **3,200** (padanan ESS hibrid ≈ 3,150) dan M = 1,000 (laporan); arah ±: seragam η ∈ ±{.05, .1, .2, .4}; setempat η_loc ∈ ±{.5, 1, 2} pada min(r, 1−r) < .05; ruang nama `[501, 5, seed, arm, rep, t, posterior]`. **"Dikesan"** pada tahap η = gate hibrid (D atau G atau Lm) dilanggar dalam T = 300 pada **kesemua 3 seed**; η\* = terkecil dikesan. Ini **bukan anggaran kuasa** (3 seed; satu trajektori setiap seed); tuntutan G4-1 dihad: "bias ≥ η\* dalam arah dan bentuk yang diuji dikesan oleh gate"; tiada tuntutan untuk bentuk lain.
- Bekukan juga: keputusan gate dibuat **sebelum** optimizer update pada langkah itu; tindakan pada langkah inconclusive ialah §4.

## 6. L3 (kawalan), kuasa

- (a) artifak post-hoc `.p41/.p43_results.json` (hash direkod, N = 32,000): ≥ 18/20 OLD ditandakan pada T1 dan T2; 0/80 CF ditolak secara statistik.
- (b) kanari baharu N = 3,200 (checkpoint P41, target T1/T2/T3/C0, M3; 20 kunci `[501, 6, target, arm, key]`): tanpa CF ditandakan ≥ 18/20 pada T1 dan T2; dengan CF ditandakan ≤ 4/80. **Rekod dua angka berasingan**: ditandakan oleh penolakan statistik; ditandakan oleh OOD/unresolved/degenerat sahaja (yang kedua menunjukkan peraturan tidak meluluskan sampler rosak, bukan bahawa ia menolak).
- 80 sel kuasa (logit) seperti v3 §6, deskriptif; unresolved/OOD dikira tidak dikesan.

## 7. Fail-closed, stage dan verdict

- **Senarai stage (semua wajib, tertib):** `manifest` (hash spec/kod/env/data pw4, SHA kernel dan SHA driver, backend, harga, seed) → `dp` → `parity` → `traj` (exact + 20 + 20 + 7 lengan bias × 3 seed) → `control` → `power` → `mc` → `final`. Setiap stage: input hash, ID unik `(stage, seed, rep, t, posterior, attempt)`, tulis atomik, satu run sahaja, tiada retry; run gagal direkod; seed null/kanari/trajektori dibekukan dalam spec (tiada "seed shopping").
- `decide_g4_0` baharu dengan ujian negatif (NaN, ε < 0, kiraan bukan integer, stage hilang, duplikasi, chunk lama, ID tidak unik) dilaksanakan dan diuji **sebelum** run; kod beku `run_g4_0.py:128-133` tidak digunakan.
- `null_cell` dengan array r: pembetulan slicing (offset `done`, tiada `np.resize`, padding tidak dikira) wujud dalam working tree (`scripts/g4_vec_jax.py`, `tests/test_g4_vec_jax.py`, belum dikomit pada masa draf ini); mesti dikomit dan diuji (n_tests > chunk, chunk akhir separa) dan SHA direkod sebelum pembekuan.
- **Verdict (tertib):** `g4_0_invalid` → `g4_0_rule_fail` (DP sup > u_eff selepas fallback ρ_dom, atau parity gagal) → `g4_0_controls_fail` → `g4_0_envelope_fail` (termasuk `step_inconclusive_stop`, gate D/G/Lm, `calibration_fail`) → `g4_0_pass`. Degenerat dalam strata tekanan, L4a, L4b, `mc` dan kuasa: laporan sahaja, tidak menentukan verdict.

## 8. Daripada calon Terra v4b (diambil, bukan ditulis semula)

Ruang nama RNG berasingan setiap stage; ID unik; tulis atomik; prefix henti yang sah (bukan `invalid`); kegagalan kalibrasi dikira dalam penyebut; "flagged" kanari = ralat ≥ .02 atau degenerat atau minoriti < 5 atau τ̂ > 4 atau R-hat tak finit. Bukan diambil: L2 laporan sahaja (v5 mengekalkan sijil DP bersyarat), jadual gradient `.05/.99` pada T = 8 (skop berbeza); dua calon boleh dibandingkan selepas kritik.

## 9. Kos

DP selang dan parity: Modal CPU, ≤ USD 0.05 (Opus: dua job ≈ USD 0.01–0.04). `mc`: ≈ 5×10⁸ ujian pada T4 ≈ 5 min ≈ USD 0.05–0.10. Trajektori 84+ kontena CPU ≈ USD 0.3–0.7 (lengan bias M = 3,200 dan 20 kalibrasi menambah; anggaran akan disemak). Jumlah dianggar USD 0.6–1.0; pengawal 1.5. **Setiap run memerlukan pradaftar, anggaran yang ditunjukkan dan kelulusan pengguna.** Tiada extro-sim.

## 10. Had

Markov dua keadaan pegun ialah model stres, bukan PT+CF (autokorelasi tidak geometri, basin, `hinton_init` tidak pegun); A1 tidak boleh disemak daripada satu jejak (hanya L4a); selection effect pada ρ ≥ .5 dengan r kecil tidak ditutup; oracle bergantung pada θ_t; FIT-dev untuk kalibrasi; tiada locked test; L1/L2 memerlukan oracle (k ≤ 2) dan tidak dipindahkan kepada k > 2 atau Z1; pesaing terkecil: fixture mudah (τ ≈ 1) — sampler yang terlepas basin berjisim < ~1% mungkin lulus. Tiada tuntutan semantik atau cip.

## 11. Bukan skop 50a

G4-1, pilihan sampler (A4/T4/CPU), bajet, baseline, locked test, HF: Pindaan 51 dan kelulusan pengguna.
