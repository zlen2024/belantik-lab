# DRAF v3 — Pindaan 50a: pembaikan prospektif G4-0 (BELUM BEKU)

Status: **draf untuk kritik; tidak beku; tiada kod G4-0 diubah; G4-0 belum dijalankan.** 2 Disember 2026, Claude Sonnet 5.5. Menggantikan `notes/PINDAAN_50A_DRAF_V2.md` selepas `notes/OPUS_PINDAAN_50A_CRITIC.md` (5.75/10; BLOCKER N1, N2; MAJOR N3–N7; lapan perubahan wajib). Pindaan 50 (`6812c81`) dan kod (`9fdb51d`) kekal dalam sejarah; 50a v3, jika dibekukan, menggantikan §1, §2, §3 dan §5 Pindaan 50 secara prospektif.

## 0. Pilot yang menentukan peraturan "boleh diuji" (dijalankan sebelum draf ini dibekukan; bukan G4-0)

Skrip `scripts/pilot_g4_0a.py`, hasil `.pilot_g4_0a.json`. 16 sel (ρ ∈ {0, .2, .4, .55} × r ∈ {.003, .01, .1, .5}) × 4×10⁵ ujian (percubaan pertama 10⁶/sel dihentikan kerana ~2.5 ms/ujian membuat ia > 1 jam; tiada keputusan dilihat daripadanya) Markov dua keadaan (32 rantai × 100), tiga peraturan pada data yang sama: R2 (draf v2), A (τ_max = 4 tetap) dan B (rujukan t₃₁).
**Peraturan pemilihan ditulis sebelum keputusan penuh dilihat** (tetapi selepas ujian asap 4,000/sel yang menunjukkan B tidak terkalibrasi pada r = .01): pilih A jika untuk setiap sel dengan ≥ 2×10⁵ ujian teruji, kiraan penolakan pada α ∈ {1e-3, 1e-4, 1e-5} ≤ 1.5·α·n_teruji + 3·√(α·n_teruji); jika tidak, pilih B jika ia memenuhi syarat yang sama; jika tidak, L2 menjadi deskriptif sahaja (pilihan C).

**Keputusan pilot (dijalankan di Modal T4, `scripts/modal_g4_null.py`, kernel `scripts/g4_vec_jax.py` SHA-256 `f771fd5a…ab41b`, `.g4_null_pilot.json`; pilot, bukan bukti G4-0; kos USD 0.081 konservatif / 0.056 nominal):**
- Skrip percubaan CPU 10⁶/sel dihentikan (2.5 ms/ujian) dan 4×10⁵/sel tidak lagi diperlukan: kernel JAX berasaskan bilangan (bacaan sejuk binari, jadi semua statistik `chain_stats` ialah fungsi bilangan setiap rantai dan separuh) memproses **0.57 µs/ujian** di T4 (smoke 10⁷ ujian dalam 12.9 s termasuk kompilasi). Pilot sebenar: 24 sel × 2×10⁷ = 4.8×10⁸ ujian dalam 274 s.
- Kernel disahkan terhadap kernel NumPy pada jejak yang sama (`tests/test_g4_vec_jax.py`), dan kernel NumPy terhadap kod rujukan per jejak (`tests/test_g4_vec.py`), 5/5 lulus. Nota rekod: medan `x64: false` dalam `info` dibaca **sebelum** `import g4_vec_jax` yang menghidupkan float64; run berikut merekod selepas import.
- **Peraturan pemilihan (ditulis dahulu) ⇒ A dipilih.** Pada strata nyata (ρ ≤ .55; 16 sel), tiada sel melanggar had 1.5·α·n + 3√(α·n) pada α ∈ {1e-3, 1e-4, 1e-5}. Rejection pada α = 1e-5: ρ = 0: 0; ρ = .2: 0; ρ = .4: ≤ 3; ρ = .55: 21–64 daripada 1.3–1.6×10⁷ teruji (nominal 125–160), jadi **konservatif** (0.15–0.4× nominal). Pada 1e-6: ρ = .55: 0–6 (nominal 12–16); pada 1e-7: 0–2 (nominal 1.3–1.6), kiraan terlalu kecil untuk kesimpulan.
- **Kuasa rendah dijangka:** pada ρ = 0, 0 penolakan walaupun pada 1e-3 daripada 2×10⁷ ujian (varians digandakan 4×). Kuasa mesti dikira dalam G4-0 (80 sel) dan dilaporkan sebagai had tuntutan G4-1.
- **Kesan pemilihan pada ρ tinggi (Terra: τ̂ ≤ 4 memilih penganggar kecil):** strata tekanan ρ = .7 dan .85 menunjukkan penolakan palsu 8–55× nominal setiap ujian dihasilkan (cth. ρ = .85, r = .1: 220 pada 1e-5 daripada 2×10⁷; hanya 3,723 teruji, 99.98% out-of-domain). Peraturan A **tidak sah di luar domain**; perlindungan ialah penjaga domain **peringkat langkah** (§2.5: pecahan unresolved + out-of-domain ≤ 5%, jika tidak langkah inconclusive); pada ρ ≥ .7 pecahan itu 85–99.98%, jadi langkah sebegitu tidak dikira. Pada ρ = .55 pecahan out-of-domain 22–29%, jadi langkah juga inconclusive; domain berkesan ialah ρ ≲ .4.
- Kadar unresolved pada ρ = 0, r = .003 ialah 3.9% (minoriti < 5 bacaan); sel dengan r < .005 menghampiri bajet 5%.

## 1. Seni bina (tidak berubah daripada v2)

L1 (primer) ralat gradien dan trajektori tepat dengan oracle (k ≤ 2); L2 (sekunder) ujian bias per posterior; L3 kawalan pada artifak dan kanari baharu; **L4 (baharu, deskriptif)** diagnostik tanpa oracle. Verdict hanya bergantung pada L1 (envelope), L2 (null) dan L3 (kawalan); L4 tidak menentukan verdict tetapi mesti direkod.

## 2. Peraturan posterior R3 (menggantikan R2)

Untuk bacaan sejuk x (C = 32 × n = 100; N = 3,200), oracle r, `stats_fc`:
1. **Degenerat** (semua bacaan sama): p_deg = **min(1, 2 × p_arah)** dengan p_arah = (1 − r)^C (semua 0) atau r^C (semua 1) (dua hujung; Terra: tanpa faktor 2 p bukan super-uniform kerana arah dipilih selepas melihat output). **Asas yang sah:** jangkaan bacaan setiap rantai = r (selepas warm-up) dan rantai bebas (kunci dan init berasingan, kebebasan disemak dalam kod); **tidak** memerlukan pegun atau Markov. Jika marginal selepas warm-up tidak dapat dijamin (init `hinton_init`, basin jarang; P41), jejak degenerat dilabel **inconclusive**, bukan lulus (`theory/P50aCritic.lean`: `all_zero_le_of_mean`, `indep_all_zero_le_pow`). Jika λ = N·min(r, 1 − r) > 7 dan p_deg ≥ α\*, kelaskan **unresolved** (bukan lulus; dikira dalam bajet langkah).
2. **Unresolved**: minoriti < 5 bacaan, atau degenerat di atas.
3. **Out-of-domain**: τ̂ = N/ESS > 4. Bukan lulus.
4. **Boleh diuji** (varians **τ_max = 4 tetap**, tiada anggaran τ̂ dalam statistik): n_A = N/4 = 800; jika n_A·min(r, 1 − r) ≥ 20: z = (m − r)/√(r(1 − r)·4/N), p = erfc(|z|/√2); jika tidak: `scipy.stats.binomtest(k = ⌊K/4 + 1/2⌋, n = 800, p = r)` dua hujung, dengan K = jumlah bacaan 1 (aritmetik integer; elak kekaburan pembundaran separuh ke genap).
5. Penolakan: p < **α\* = 2.0e-7** (lihat §4). Pecahan unresolved + out-of-domain setiap (seed, langkah) ≤ 5%; jika dilanggar langkah itu `inconclusive`; G4-1 tidak boleh membuat update atas langkah inconclusive tanpa keputusan yang dibekukan (ulang dengan rantai lebih panjang atau henti).
6. (Pilihan B atau C menggantikan perkara 4 jika pilot menetapkannya.)

## 3. L1: envelope berasaskan kedudukan (menggantikan peraturan 1% langkah)

Setiap seed ∈ {17, 29, 43}, T = **300**, Adam dipulihkan, B = 16, minibatch `SeedSequence([40, seed, t])`, trajektori exact dan **K = 20** replikat IID (M = 1,000) classical.
Tiga statistik skalar bagi setiap trajektori (hibrid dan IID):
- **D** = max_{t ≥ 10} d(t)/d_ref(t); d(t) = ‖θ_t − θ_t^exact‖, d_ref(t) = median_k d_k(t).
- **G** = purata_t `rel_err(t)` (`Q.audit`, lantai ‖g‖ 1e-3).
- **Lm** = max_{t dalam 12 checkpoint} |L_dev(θ_t) − L_dev(θ_t^exact)| (setiap 25 langkah, FIT-dev).
**Gate hibrid:** D, G dan Lm masing-masing ≤ **1.25 × maksimum** statistik yang sama merentas 20 replikat IID. Tiada toleransi pelanggaran per langkah.
**Pengesahan leave-one-out:** setiap replikat IID j mesti lulus peraturan yang sama terhadap 19 yang lain (d_ref dikira tanpa j); semua 60 (3 seed × 20) lulus, jika tidak `g4_0_envelope_fail`. Di bawah kebolehtukaran, kebarangkalian satu replikat melebihi maksimum 19 yang lain ≤ 1/20; dengan faktor 1.25 kadar sebenar direkod.
**Sensitiviti bias (kuasa)**, hingar IID M = 1,000 dalam semua lengan bias:
- seragam: r′ = σ(logit r + η), η ∈ {.05, .1, .2, .4};
- **setempat** (mod kegagalan P41): η_loc ∈ {.5, 1, 2} hanya pada posterior dengan min(r, 1 − r) < .05.
Direkod sama ada gate hibrid dilanggar dalam T = 300, dan η\* seragam dan setempat (terkecil yang dikesan untuk ketiga-tiga seed). G4-1 hanya boleh menuntut "tiada bias ≥ η\* dikesan"; bias setempat di bawah η\*_loc tidak dikesan.

## 4. Null R3 (menggantikan §2 Pindaan 50)

Kernel GPU (§0: 0.57 µs/ujian) membolehkan pensijilan **per stratum** yang tidak dapat dicapai di laptop.
- **Strata nyata:** ρ ∈ {0, .2, .4, .55} × 7 bin r: (0, .001), [.001, .01), [.01, .1), [.1, .9], (.9, .99], (.99, .999], (.999, 1); dalam bin, r diambil **log-seragam** (seragam dalam bin tengah) supaya had berlaku untuk mana-mana r dalam bin, bukan nilai tetap. 28 strata × **5×10⁷ ujian = 1.4×10⁹** (≈ 15 min, ≈ USD 0.25 pada T4).
- **Kriteria (per stratum, bukan pooled):** m = 144 × T_max = 43,200 (T_max = 300) ⇒ had marginal yang diperlukan u ≤ 0.01/43,200 = 2.31e-7. Dengan α\* = 2.0e-7 dan keyakinan serentak Bonferroni 28 (CP satu hujung pada 1 − 0.05/28), **lulus jika setiap stratum mempunyai ≤ 2 penolakan** daripada 5×10⁷ (had atas CP serentak: 0 → 1.27e-7, 1 → 1.72e-7, **2 → 2.107e-7**, 3 → 2.46e-7 ✗; 2.107e-7 × 43,200 = 0.0091 ≤ 0.01). Maka FWER ≤ 0.01 untuk **sebarang** campuran strata nyata yang berada dalam domain, dan bukan hanya campuran yang dijana.
- **Strata tekanan** ρ ∈ {.7, .85} × 7 bin: 2×10⁷ setiap sel (dilaporkan; dijangka gagal kalibrasi; hanya melabelkan sempadan domain); kelas degenerat mesti sifar penolakan.
- **Null peringkat langkah (baharu):** 2×10⁶ langkah simulasi, setiap satu 48 posterior (r daripada kolam P48 dan set tekanan; ρ langkah ∈ {0, .2, .4, .55, .7, .85} seragam, bersama untuk satu langkah); rekod pecahan langkah yang lulus penjaga domain (§2.5), dan kadar penolakan palsu **bersyarat pada langkah yang lulus penjaga**; mesti ≤ 14 daripada 2×10⁶ × 48 = 9.6×10⁷ ujian dalam langkah-langkah lulus (CP95 ≈ 2.2e-7).
- Union bound sah tanpa kebebasan (`union_bound`, Lean) tetapi memerlukan had marginal ≤ u bersyarat pada θ_t adaptif: andaian dinyatakan, tidak dibuktikan.

## 5. L3: kawalan

Takrif "ditandakan" = (p < α\*) ∨ unresolved ∨ out-of-domain ∨ degenerat dengan λ > 7.
- **(a) Artifak (post-hoc, N = 32,000, bukan rejim G4, sudah pernah dilihat):** `.p43_results.json` dan `.p41_results.json`; hash artifak direkod. Mesti ditandakan: ≥ 18/20 OLD pada T1 dan pada T2; kes P41 E seed 0 T1. Tidak boleh ditandakan pada p < α\*: 0/80 CF.
- **(b) Kanari baharu pada N = 3,200:** θ P40 pada t5/t6 (`run_p41.reconstruct`), sasaran T1/T2/T3/C0 (`run_p41.targets`), sampler `fast_pt.pt_cf_cached` setting M3, 20 kunci setiap sasaran: **tanpa CF** (cf_rng None) lawan **dengan CF**. Mesti: tanpa CF ditandakan ≥ 18/20 pada T1 dan T2; dengan CF ditandakan ≤ 4/80 (T1–T3 dan C0). Hasil direkod walaupun kriteria gagal (`g4_0_controls_fail`).
- **(c) L4 deskriptif:** daripada kanari, AUC pengesanan tanpa oracle (R-hat, ESS, τ̂, kadar swap, kadar CF) terhadap label ditandakan oleh L1/L2.

## 6. Kuasa (80 sel)

r ∈ {.01, .1, .5, .9, .99} × anjakan logit ∈ {±.1, ±.2, ±.4, ±.8} × ρ ∈ {0, .4} = 80 sel × 20,000 ujian; unresolved dan out-of-domain dikira tidak dikesan. Wajib 80 sel ada.

## 7. Fail-closed dan provenance

Seperti v2 §7, dengan tambahan: hash artifak kawalan (`.p41/.p43_results.json`), kebebasan init/kunci antara rantai disemak dalam kod kanari, lengan exact G4-0 mesti sama bitwise dengan trajektori exact P48 pada langkah sepunya (t < 100), tindakan langkah `inconclusive` direkod, `decide_g4_0` menolak kiraan bukan integer atau NaN, ε negatif, margin tidak lengkap, chunk lama atau duplikasi, dan semua stage (`traj`, `bias`, `null`, `stress`, `control`, `power`, `final`) wajib.

## 8. Verdict

`g4_0_invalid` → `g4_0_rule_fail` (null agregat, strata tekanan degenerat) → `g4_0_controls_fail` → `g4_0_envelope_fail` → `g4_0_pass`.

## 9. Kos dan masa (Modal; kelulusan pengguna "Ya, Modal", 3 Disember 2026 untuk pilot; G4-0 sebenar memerlukan kelulusan dan anggaran sendiri)

- **Null per stratum (1.4×10⁹ + tekanan 2.8×10⁸ + langkah 9.6×10⁷) pada Modal T4:** ≈ 1.8×10⁹ ujian × 0.57 µs ≈ 17 min GPU ≈ **USD 0.2–0.3 nominal, ≤ 0.4 konservatif**.
- **Kuasa (80 sel × 20,000)** dan kanari: minit, ≈ USD 0.02.
- **Trajektori** (exact + 20 IID + 7 lengan bias = 28 setiap seed × 3 seed × 300 langkah, classical): Modal CPU selari 84 kontena × ~2–3 min ≈ **USD 0.3–0.6 nominal** (CPU 2 teras, 4 GiB), masa dinding ≈ 5 min.
- **Jumlah ≈ USD 0.6–1.2**, masa dinding ≈ 30–45 min termasuk persediaan; laptop hanya mengatur dan mengumpul. Pengawal berhenti sendiri pada USD 1.5. Hanya kunci `pw4_*`; tiada extro-sim.

## 10. Had

FIT-dev digunakan untuk kalibrasi; tiada locked test; penjana Markov ialah model stres; kalibrasi ekor hanya sehingga α\* = 2e-7; FWER sah untuk campuran dijana sahaja; L1 dan L2 memerlukan oracle (k ≤ 2) dan **tidak memindahkan** kepada k > 2 atau Z1: lulus hanya melesenkan "sampler sepadan exact di mana exact wujud"; pesaing terkecil: fixture mudah (τ ≈ 1) — sampler yang terlepas basin berjisim < ~1% mungkin lulus L1, ditangani sebahagiannya oleh lengan bias setempat dan kanari; tiada tuntutan semantik atau cip.

## 11. Bukan skop 50a

G4-1, pilihan sampler (A4/T4/CPU), bajet, baseline setara, locked test, muat naik HF: Pindaan 51 dan kelulusan pengguna.


## 12. Tambahan selepas semakan Terra (`notes/TERRA_PINDAAN_50A_REVIEW.md`, 5.75/10; Astra 6.0)

- Terra membina counterexample IID untuk R2 (r = .01, ρ = 0: peristiwa Σb = 63, max b ≤ 5, Σb² ≤ 183 memberi p normal 3.6e-8 < 5e-8; kadar marginal 1.74e-7 > 1.39e-7). Peraturan **A** (varians τ_max = 4, binomial n = 800 bila n_A·min(r, 1−r) < 20) menyelesaikan kes ini kerana varians digandakan empat kali (z ≈ 2.8 untuk peristiwa itu); pilot dan null G4-0 mesti mengesahkan secara empirik, bukan hujah.
- "Ditandakan" dalam L3 = reject statistik **ATAU** unresolved/out-of-domain/degenerat (inconclusive); inconclusive **tidak pernah dikira lulus** dan, dalam G4-1, menahan update sehingga ada keputusan dibekukan.
- Bekukan juga: definisi `Q.audit`, denominator rel_err, lantai ‖g‖ (1e-3) dan masa keputusan **sebelum** optimizer update; bias negatif, setempat dan bentuk lain dalam lengan bias; kalibrasi peraturan seluruh trajektori atas seed IID yang berasingan (bukan hanya LOO 9-daripada-10 yang bersandar).
- Masa: ukur throughput multiproses sebenar (stage 0) sebelum anggaran; kerja ini juga boleh dijalankan pada Modal CPU secara selari (lihat nota pelaksanaan).
