# DRAF v8 — Pindaan 50a: pembaikan prospektif G4-0 (BELUM BEKU)

Status: **draf untuk kritik; tidak beku; tiada kod G4-0 diubah; G4-0 belum dijalankan.** 3 Disember 2026, Claude Sonnet 5.5. v8 merekod keputusan pengguna tentang pelaksana lengan hibrid (§9) dan menambah stage `smoke`. v7 menerapkan U1–U7 daripada `OPUS_PINDAAN_50A_V6_CRITIC.md` (8.9/10) ke atas v6. v6 menerapkan T1–T8 daripada `OPUS_PINDAAN_50A_V5_CRITIC.md` (8.5/10) ke atas v5. v5 menggantikan `PINDAAN_50A_DRAF_V4.md` selepas `OPUS_PINDAAN_50A_V4_CRITIC.md` (7.8/10; sembilan pembetulan teks, tiada blocker statistik). Tag: [Ukur], [Lean], [Inferens]. Calon berasingan Terra (`TERRA_50A_V4B_CANDIDATE.md`) tidak diubah; elemen yang diambil (ruang nama RNG, ID unik, tulis atomik, `invalid` fail-closed, definisi "flagged" kanari) dinyatakan di §8.

## 0. Keputusan DP yang menjadi asas (Opus, Modal CPU, USD ≈ 0.01) [Ukur]

Kadar tolak peraturan A ialah fungsi K (jumlah bacaan 1) sahaja bagi kelas teruji; penapis out-of-domain hanya membuang penolakan ([Lean] `filter_only_removes`). Had selang DP (3,010 nilai r dalam [1e-4, .5], 14 nilai ρ, pembundaran ke atas; nisbah had selang/titik 1.01; setiap set tolak ialah dua ekor bersambung dan ambang tidak menurun dengan r): **pada u_eff = 1.157×10⁻⁷, ρ = .4, r ≥ 3×10⁻⁴: terburuk 7.06×10⁻⁸ (margin 1.64×); ρ = .42 gagal (1.41×10⁻⁷); r_lo minimum yang lulus pada ρ = .4 ialah 2.98×10⁻⁴.** Dengan r_lo = **10⁻³** (dipilih daripada DP sahaja) margin ialah 5.4× pada ρ = .4 dan ρ sehingga .44 lulus. Nilai v3 (ρ ≤ .44 selamat pada r ≥ 3×10⁻⁴) adalah salah dan **dibuang**; angka v3 dikira pada u = 2.31×10⁻⁷ dan grid kasar, tidak dirujuk.

## 1. Tuntutan L2 (bersyarat)

**Andaian A1.** Bagi setiap ujian (seed, t, attempt a, posterior i) dengan min(r_i, 1 − r_i) ≥ r_lo = 10⁻³, **bersyarat pada sejarah sebelum ujian itu (θ_t, keadaan Adam dan semua bacaan terdahulu)**, 32 rantai ialah rantai Markov dua keadaan pegun yang bebas dengan marginal r_i dan ρ ∈ [0, ρ_dom], ρ_dom = .4. Sijil DP mengira ρ ∈ {0, .05, …, .4}; U didapati meningkat dengan ρ pada grid halus (57 nilai ρ ∈ [.30, .44], 5 nilai r; kritik v5), tetapi ini tidak dibuktikan; U(ρ = .44, r ≥ r_lo) = 9.3×10⁻⁸ ≤ u_eff menjadi penampan. Kesetaraan dengan "τ ≤ 2.33" berlaku hanya untuk Markov dua keadaan.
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

- **Langkah inconclusive** (unresolved-by-design + unresolved + OOD ≥ 3 daripada 48; atau sebarang degenerat λ > 7) diulang **sekali** (cap = 1): semua 48 posterior dibaca semula dengan N = 3,200 dan kunci `[501, 4, seed, t, posterior, attempt]`, attempt ∈ {0, 1} (attempt 0 ialah bacaan asal). θ dikemas kini dengan bacaan attempt yang conclusive. Kedua-dua attempt direkod dan dikira dalam m. Jika kiraan unresolved-by-design sahaja sudah ≥ 3 (deterministik dalam θ_t), tiada ulangan dibuat: terus `step_inconclusive_stop`. Jika attempt 1 masih inconclusive: henti, `g4_0_envelope_fail` (sebab `step_inconclusive_stop`).
- **Penolakan pada lengan hibrid:** jika mana-mana posterior teruji pada mana-mana attempt memberi p < α\*, ia direkod sebagai `hybrid_reject`. Ulangan tidak memadamnya, dan langkah dengan `hybrid_reject` tidak diulang. Run berhenti sebelum update langkah itu.
- **m = 48 × 3 seed × T_max (300) × (1 + cap) = 86,400; u_eff = 0.01/86,400 = 1.157×10⁻⁷.** Satu nama sahaja: u_eff.
- **Penjaga langkah bukan jaminan** dan tidak mengira posterior yang lulus τ̂ ≤ 4. Senario buruk dengan r_lo = 10⁻³ [Ukur DP; Lean `selection_rlo1e3_worst`, `v5_r026_count_stale`]: bahagian dalam domain terburuk 86,400 × 2.13×10⁻⁸ = 0.0018; baki 0.0082. Pada ρ = .55, ≈ 2,560 ujian pada r ≈ 10⁻³ (DP 3.2×10⁻⁶) atau ≈ 4,750 ujian pada r ≈ .026 (DP 1.7×10⁻⁶) cukup untuk melebihi 0.01. Rujukan fixture P48 (t < 100, bukan jaminan): jika setiap ujian pada taburan r P48 mempunyai ρ = .55, jumlah had ≈ 0.0053 (ρ = .5: 0.0007). Risiko ini dilaporkan sebagai tidak ditutup.
- Kos r_lo = 10⁻³ (fixture P48, 14,400 ujian, t < 100; kritik v5): 0.08% posterior dikecualikan (r_lo = 3×10⁻⁴: 0.03%); paling banyak 1 posterior bermasalah setiap langkah; penjaga tidak pernah tercetus; 0 degenerat λ > 7. Jangkaan degenerat λ > 7 sepanjang T = 300: 0.007 (ρ = 0) hingga 0.18 (ρ = .4).
- **L4a (amaran sahaja, tidak menukar verdict):** (i) kegigihan per posterior (indeks tetap): tandakan posterior dalam τ̂ ∈ (3, 4] atau OOD dalam ≥ 20% langkah, bersama r; (ii) Rujukan P48 (14,400 bacaan, t < 100): τ̂ median 1.016, q99 1.82, q99.9 2.23, maks 3.09, 1 bacaan > 3. Amaran jika ≥ 2 posterior dalam τ̂ ∈ (3, 4] pada satu langkah, atau mana-mana posterior gigih ≥ 20% langkah. Hash fail rujukan direkod dalam manifest.
- L4b (deskriptif): 2×10⁶ langkah simulasi, 46 posterior dalam domain + 2 tekanan; kadar tanpa syarat dan bersyarat dengan penyebut sebenar; tiada dakwaan CP.

## 5. L1 (envelope) dengan nilai beku

Seed {17, 29, 43}, T = 300, Adam dipulihkan, B = 16, minibatch `SeedSequence([40, seed, t])`; trajektori exact; **20 replikat IID envelope** (M = 1,000; ruang nama `[501, 2, seed, rep, t, posterior]`) dan **20 replikat IID kalibrasi berasingan, M = 1,000** (`[501, 3, seed, rep, t, posterior]`, bukan sebahagian envelope); lengan hibrid `[501, 4, seed, t, posterior, attempt]`.
- Statistik: D = max_{t ≥ 10} d(t)/d_ref(t); G = purata_t `rel_err(t)` (`Q.audit`, lantai ‖g‖ = 10⁻³, denominator dibekukan); Lm = max_{12 checkpoint} |L_dev(θ_t) − L_dev(θ_t^exact)|.
- d(t) = ‖θ_t − θ_t^exact‖₂; d_ref(t) = median d_k(t) atas 20 replikat envelope, sama untuk semua lengan. Lm dinilai pada 12 checkpoint t ∈ {25, 50, …, 300}. Gate D/G/Lm dinilai selepas t = 300. 'Sebelum optimizer update' hanya merujuk kepada keputusan langkah dalam §4 dan U1.
- **Gate:** hibrid lulus jika D dan G ≤ 1.25 × max merentas 20 replikat envelope. **Semakan kalibrasi (menggantikan LOO):** setiap replikat kalibrasi dinilai dengan gate yang sama; bagi setiap seed paling banyak 1 daripada 20 boleh gagal (faktor 1.25 tidak diubah), jika tidak `calibration_fail` (di bawah verdict `g4_0_envelope_fail`); **Lm:** hibrid lulus jika Lm ≤ max(10⁻³, 1.25 × max Lm merentas 20 replikat **envelope**); replikat kalibrasi tidak dinilai pada Lm. Lm **tidak** tertakluk kepada semakan kalibrasi atau LOO (statistik half-normal). Nilai 10⁻³ ialah lantai kejuruteraan (hingar IID ΔL purata ≈ 3×10⁻⁴ dalam P48), bukan had saintifik.
- [Kritik v5] Tanpa faktor 1.25, P(calibration_fail) = 1 − (59/78)³ ≈ 0.57 di bawah pertukaran bebas; dengan 1.25 dan model random walk yang dipadankan dengan P48, 0 kegagalan dalam simulasi. Semakan kalibrasi hanya menangkap ekor berat atau replikat tidak boleh tukar; ia bukan ujian kuasa.
- **Lengan bias:** 8 seragam (η ∈ {±.05, ±.1, ±.2, ±.4}) + 6 setempat (η_loc ∈ {±.5, ±1, ±2} pada min(r, 1−r) < .05) = 14 lengan, setiap satu pada M = 3,200 (menentukan η\*) dan M = 1,000 (laporan): 28 trajektori setiap seed. Ruang nama `[501, 5, seed, arm, M, t, posterior]`.
- "Dikesan" = gate hibrid (D, G atau Lm) dilanggar dalam T = 300. **η\*** (bagi setiap arah dan bentuk) = η terkecil supaya η itu **dan semua η yang lebih besar** dalam arah/bentuk yang sama dikesan pada 3/3 seed. Jika tiada: 'tidak dikesan dalam grid', dan tiada tuntutan pengesanan dibuat. Ini **bukan anggaran kuasa** (3 seed); tuntutan G4-1 dihadkan kepada arah dan bentuk yang diuji.
- Bekukan juga: keputusan gate dibuat **sebelum** optimizer update pada langkah itu; tindakan pada langkah inconclusive ialah §4.

## 6. L3 (kawalan), kuasa

- (a) artifak post-hoc `.p41/.p43_results.json` (hash direkod, N = 32,000): ≥ 18/20 OLD ditandakan pada T1 dan T2; 0/80 CF ditolak secara statistik.
- (b) kanari baharu N = 3,200 (checkpoint P41, target T1/T2/T3/C0, M3; 20 kunci `[501, 6, target, arm, key]`): tanpa CF ditandakan ≥ 18/20 pada T1 dan T2; dengan CF ditandakan ≤ 4/80. **Rekod dua angka berasingan**: ditandakan oleh penolakan statistik; ditandakan oleh OOD/unresolved/degenerat sahaja (yang kedua menunjukkan peraturan tidak meluluskan sampler rosak, bukan bahawa ia menolak).
- 80 sel kuasa (logit) seperti v3 §6, deskriptif; unresolved/OOD dikira tidak dikesan.

## 7. Fail-closed, stage dan verdict

- **Senarai stage (semua wajib, tertib):** `manifest` (hash spec/kod/env/data pw4, SHA kernel dan SHA driver, backend, harga, seed) → `dp` → `parity` → `smoke` (§9) → `traj` (setiap seed: exact + 20 envelope + 20 kalibrasi + 28 lengan bias = 69 trajektori klasik, dan 1 trajektori hibrid; jumlah 207 klasik + 3 hibrid) → `control` → `power` → `mc` → `final`. Setiap stage: input hash, ID unik (butir di bawah), tulis atomik, satu run sahaja, tiada retry; run gagal direkod; seed null/kanari/trajektori dibekukan dalam spec (tiada "seed shopping").
- ID unik `(stage, lane, seed, arm, M, rep, t, posterior, attempt)`, dengan lane ∈ {exact, env, cal, bias, hyb, canary, mc, l4b, power}. Medan yang tidak berkenaan = null. Ruang nama `[501, 1, …]` tidak digunakan.
- **Pengawal kos:** sebelum setiap langkah hibrid, unjuran kumulatif dikira sebagai p90 masa langkah × langkah berbaki × 1.25. Jika unjuran melebihi had yang diluluskan, run berhenti sebelum langkah itu dengan status `paused_cost` (bukan verdict). Run hanya boleh disambung dengan kunci yang sama selepas kelulusan baharu pengguna. Jika tidak disambung: `g4_0_invalid`.
- `decide_g4_0` baharu dengan ujian negatif (NaN, ε < 0, kiraan bukan integer, stage hilang, duplikasi, chunk lama, ID tidak unik) dilaksanakan dan diuji **sebelum** run; kod beku `run_g4_0.py:128-133` tidak digunakan.
- `null_cell` dengan array r: pembetulan slicing (offset `done`, tiada `np.resize`, padding tidak dikira) wujud dalam working tree (`scripts/g4_vec_jax.py`, `tests/test_g4_vec_jax.py`, belum dikomit pada masa draf ini); mesti dikomit dan diuji (n_tests > chunk, chunk akhir separa) dan SHA direkod sebelum pembekuan.
- Jika `dp` atau `parity` gagal, stage seterusnya tidak dijalankan; verdict `g4_0_rule_fail`. Jika `traj` berhenti (`step_inconclusive_stop`) atau gate gagal, `control`, `power` dan `mc` tetap dijalankan dan dilaporkan; verdict tidak berubah. `final` = `decide_g4_0` atas rekod semua stage dan log MLflow; tiada pengiraan baharu.
- **Gangguan infrastruktur bukan retry:** jika sambungan Modal putus atau bekas mati, run disambung daripada keadaan atomik terakhir dengan kunci RNG yang **sama** (seperti Pindaan 48a). Langkah yang sudah direkod mesti sama hash. Sebarang bacaan semula dengan kunci baharu dilarang. Saat yang hilang dikira dalam kos dan direkod.
- Ruang nama RNG: `mc` `[501, 7, stratum, chunk]`; L4b `[501, 8, chunk]`; kuasa `[501, 9, cell, rep]`.
- **Verdict (tertib):** `g4_0_invalid` → `g4_0_rule_fail` (DP sup > u_eff selepas fallback ρ_dom, atau parity gagal) → `g4_0_controls_fail` → `g4_0_envelope_fail` (termasuk `hybrid_reject`, `step_inconclusive_stop`, gate D/G/Lm, `calibration_fail`) → `g4_0_pass`. Degenerat dalam strata tekanan, L4a, L4b, `mc` dan kuasa: laporan sahaja, tidak menentukan verdict.

## 8. Daripada calon Terra v4b (diambil, bukan ditulis semula)

Ruang nama RNG berasingan setiap stage; ID unik; tulis atomik; prefix henti yang sah (bukan `invalid`); kegagalan kalibrasi dikira dalam penyebut; "flagged" kanari = ralat ≥ .02 atau degenerat atau minoriti < 5 atau τ̂ > 4 atau R-hat tak finit. Bukan diambil: L2 laporan sahaja (v5 mengekalkan sijil DP bersyarat), jadual gradient `.05/.99` pada T = 8 (skop berbeza); dua calon boleh dibandingkan selepas kritik.

## 9. Kos

DP selang dan parity: Modal CPU ≤ USD 0.05. `mc`: ≈ 5×10⁸ ujian pada T4 ≈ USD 0.05–0.10. Hibrid PT+CF CPU (sampler rasmi, tanpa cache ladder): 43,200 bacaan × 2.0–2.45 CPU-s (P48: 7,797 s bersih; 9,517 s termasuk kehilangan retry) ≈ USD 1.5–1.9 nominal, 4.6–5.6 had atas, dan ≤ 11.1 jika setiap langkah diulang. Trajektori klasik, `dp` dan `parity` dijalankan secara lokal (USD 0, seperti P48). Kos kanari kecil (≲ USD 0.02 had atas). **Masa dinding:** 300 langkah hibrid berurutan: ≈ 6 jam dengan 12 bekas, ≈ 10–50 min dengan 144 bekas, ≈ 11–16 jam lokal (Pindaan 48c).

**Pelaksana lengan hibrid (keputusan pengguna, 3 Disember 2026: "Modal CPU + cache"):** Modal CPU, sampler rasmi (`fast_pt.pt_cf_cached`, setting M3) tidak ditukar, ditambah cache ladder (`cached_classical`, `gpu_port/src/batch_harness.py`; ujian `gpu_port/tests/test_ladder_cache.py`). Anggaran [Inferens, kritik v6]: ≈ USD 1.0 nominal / ≈ 3.1 had atas, ≈ 3.8 dengan kehilangan retry. **Had G4-0 yang dicadangkan: USD 4.0 had atas untuk semua stage Modal CPU** (baki di bawah pengawal 9.50 ≈ 4.43); nombor ini disahkan pengguna bersama anggaran selepas smoke. Jika setiap langkah diulang, had ini tidak cukup dan pengawal memberi `paused_cost`.

**Stage `smoke` (selepas `parity`, sebelum `traj`; memerlukan pradaftar dan kelulusan sendiri; anggaran ≈ USD 0.02, had 0.10):** satu langkah hibrid (48 posterior, seed 17, t = 0) di Modal CPU dengan dan tanpa cache pada kunci yang sama. Kriteria: bacaan sejuk bitwise sama untuk 48/48 (jika tidak: cache ditolak, `g4_0_invalid`, kembali kepada pengguna); unjuran kos penuh = masa langkah dengan cache × 300 × 3 × 1.25, pada `RATE_UPPER`; jika unjuran melebihi had yang diluluskan, `traj` tidak dimulakan. SHA kod cache direkod dalam `manifest`. Kunci smoke ialah kunci attempt 0 langkah itu, dan `traj` mesti menghasilkan bacaan yang sama hash. GPU (`mc`) tertakluk kepada kelulusan berasingan. Tiada extro-sim.

## 10. Had

Markov dua keadaan pegun ialah model stres, bukan PT+CF (autokorelasi tidak geometri, basin, `hinton_init` tidak pegun); A1 tidak boleh disemak daripada satu jejak (hanya L4a); selection effect pada ρ ≥ .5 dengan r kecil tidak ditutup; oracle bergantung pada θ_t; FIT-dev untuk kalibrasi; tiada locked test; L1/L2 memerlukan oracle (k ≤ 2) dan tidak dipindahkan kepada k > 2 atau Z1; pesaing terkecil: fixture mudah (τ ≈ 1) — sampler yang terlepas basin berjisim < ~1% mungkin lulus. Tiada tuntutan semantik atau cip.

## 11. Bukan skop 50a

G4-1, baseline, locked test, HF: Pindaan 51. **50a meminda Pindaan 50 §6 (lokal, USD 0) untuk lengan hibrid G4-0 sahaja.** Pelaksana lengan hibrid ialah Modal CPU + cache ladder dan hadnya di §9. Pilihan sampler G4-1 kekal dalam Pindaan 51.
