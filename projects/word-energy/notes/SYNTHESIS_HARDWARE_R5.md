# Sintesis jalur hardware: IB2 → THRML (R5 hingga R5g)

Tarikh: 30 November 2026. Branch `sense-mechanism-gate`. Nota ini meringkaskan, dan tidak menggantikan, rekod asal:
- [SENSE_MECHANISM_GATE_PROTOCOL.md](SENSE_MECHANISM_GATE_PROTOCOL.md) (Pindaan 23–29);
- [ISING_B_RESULTS.md](ISING_B_RESULTS.md) (keputusan, pindaan critic, pembetulan Terra);
- ulasan `R5_CRITIC.md`, `R5C_CRITIC.md` dan `TERRA_R5_REVIEW.md` hingga `TERRA_R5F_REVIEW.md`.

**Tier** (dibetulkan selepas `TERRA_SYNTHESIS_HARDWARE_REVIEW.md`). Kerja sampling R5, R5b, R5c, R5d, R5f dan R5g ialah **simulator THRML 0.1.4** (`execution_tier = thrml_simulator`) di CPU tempatan atau kontena CPU Modal (`remote_simulator`), berserta oracle klasik tepat. Kalibrasi R5e/R5f/R5d-K1 ialah klasik (`execution_tier = classical`), dan PT R5e tidak dijalankan. **Tiada cip, Extropic atau hardware digunakan.** Data sintetik sahaja.

## 1. Soalan

Bolehkah model IB2 (selector Ising dengan kod cue Ising6) dijalankan dengan setia sebagai program block-Gibbs THRML? Program jenis ini dipetakan ke cip probabilistik/thermodynamic. Jika ya, apakah yang diperlukan?

## 2. Rantai bukti

| Langkah | Soalan | Verdict beku | Bukti utama [Ukur] |
|---|---|---|---|
| R5 (P23) | Adakah pemetaan IB2 → graf Ising tepat? Adakah THRML sepadan dengan exact? | `sampler_not_converged` | Pemetaan tepat (brute-force lawan formula ≤ 8e-16). 6 toy κ kuat tidak bercampur (R-hat sehingga ∞). Slice P21 sepadan. Tanpa normalizer, posterior tersasar sehingga .78. |
| Critic R5 | Bug atau pencampuran sebenar? | — | Halangan block Gibbs sebenar. Pemacunya κ (calon dominan, bukan hukum; Terra). |
| R5b (P24) | Adakah parallel tempering (tangga κ) membetulkannya? | `pt_matches_exact` | 6 toy, 21 perbandingan, max \|z\| 1.96. Satu replika dengan bajet yang sama masih gagal. |
| R5c (P25) | Adakah PT berpindah ke 60 window checkpoint P21 yang dilatih? | `pt_not_converged_realistic` | 9 gagal kerana posterior ekstrem: gate tidak dapat mengesahkan kejadian jarang. Ada pepijat seed (60 window berkongsi satu seed) dan titik mula tersebar yang tidak berkesan. |
| R5d (P26) | Dengan pengukuran yang dibaiki dan dikalibrasi? | `pt_mostly_equivalent` | 35/42 window boleh diukur setara dalam odds × 2, 0 di luar margin, 18 tidak boleh diukur. Baseline terkunci pada window keras; PT tidak. |
| R5e (P27) | Adakah kurang-anggaran massa minoriti pada window keras W\* berulang? | `measurement_not_calibrated` | Kalibrasi gagal tipis (.072 berbanding had .07). PT tidak dijalankan. |
| R5f (P28) | Soalan yang sama, dengan kalibrasi lebih besar? | `no_minority_bias_detected` | 20 run bebas: selang ralat log-odds [−.073, +.038]. |
| R5g (P29) | Adakah selang per-window R5d boleh dipercayai antara run? | `r5d_intervals_reliable_on_subset` | 90/90 selang meliputi exact (CP [.960, 1]) pada 9 window. Tetapi keputusan ialah **46 pass, 44 inconclusive, 0 fail**: liputan tidak sama dengan keputusan kesetaraan. |

## 3. Apa yang kini disokong

1. **[Ukur, Lean] Pemetaan tepat.** Satu window IB2 dengan cue tetap ialah **graf Ising bintang**:
   - h (1 spin) disambung ke k blok daun K6;
   - bias, gandingan h–daun κ dan gandingan dalam daun dinyatakan secara eksplisit;
   - β = 1, spin {−1, +1}.

   Normalizer emisi yang bergantung pada h, iaitu `−k log Z_w(h)`, **tepat sama dengan bias tambahan pada h** kerana h ialah satu spin binari (`theory/R5Mapping.lean`). Brute-force graf lawan formula IB2 ≤ 8e-16.
2. **[Ukur] Block Gibbs biasa gagal apabila κ kuat.** Rantai terkunci pada satu mod, dengan R-hat sehingga ∞. Ini berlaku pada toy dan pada window keras checkpoint dilatih. Ia satu **halangan pensampelan sebenar**, bukan bug (critic R5, batas Lean `R5Critic.lean`).
3. **[Ukur] Parallel tempering (Hamiltonian replica exchange) pada tangga κ** dengan swap tenaga penuh **memperbaiki pencampuran dan pemilihan mod yang diperhatikan, pada fixture dan jadual yang diuji**:
   - toy: 21/21 perbandingan memenuhi kriteria (6 O1 + 15 O2 hibrid, dengan emisi O2 dikira klasik);
   - checkpoint dilatih: 35/42 window boleh diukur memberi keputusan prosedur setara dalam odds × 2. Ada 0 `fail_outside`, tetapi ini tidak bermakna 7 baki berada dalam margin. Mod majoriti yang betul pada 18 window ekstrem tidak mengesahkan massa minoriti;
   - window keras W\*: tiada bias **besar** yang berulang dikesan merentas 20 run bebas. Selang masih termasuk bias kecil, jadi ini bukan bukti bias sifar.
4. **[Ukur] Pengukuran.** Selang per-run R5d meliputi exact dalam 90/90 run pada subset 9 window, tetapi 44/90 keputusan ialah inconclusive.
   - [Inferens] Ini menyokong liputan empirikal pada subset dan kriteria beku. Ia **bukan** jaminan liputan nominal, kuasa atau kesetaraan sampler.
   - Di bawah kebebasan dengan kadar nominal .99881, peluang mendapat 90/90 ≈ .898, jadi hasil ini serasi dengan nominal tetapi tidak mengesahkannya dengan ketepatan tinggi.
   - Window 22 (exact P(h = +1) = .999) memberi ralat negatif pada h = +1. Maksudnya minoriti h = −1 sedikit **terlebih** anggar, bukan terkurang.

## 4. Kaveat dan pembetulan yang direkod

- **Semuanya simulator, dengan swap di host.** Ia bukan bukti tempering on-chip, kelajuan atau tenaga.
- **Bukan validasi buta.** Grid R5c hingga R5g sudah dilihat; ini replikasi pembangunan.
- **"Dikalibrasi"** bermaksud lulus K1/K2 pada keluarga rujukan sahaja. Tiga sel K1 kosong, dan K2 hanya toy (Terra R5d).
- **Liputan:** 35/42 ialah keputusan prosedur, bukan jaminan liputan. Merentas seluruh grid, hanya **35/60** window lulus; 18 tidak boleh diukur dan 7 inconclusive.
- **Seed R5c** berkongsi satu seed merentas window. Ini dibaiki dalam R5d.
- **R5f** tidak membuktikan bahawa selang R5d anti-konservatif atau bahawa isyarat R5d pasti hingar. **R5g** pula tidak membuktikan liputan pada 42 window.
- **Kaveat tambahan (Terra):**
  - setara palsu R5f sebenarnya ≈ .021 (dua kelas), bukan 0;
  - kesetaraan tempatan lawan Modal R5f hanya membandingkan min, manakala R5g membandingkan 32 `chain_means`;
  - aturan R5b tidak fail-closed bagi input kosong atau NaN, walaupun run sebenar lengkap;
  - nilai R5d W\* berada di bawah semua 20 run R5f;
  - kod R5g menerima ±∞ pada medan yang disemak, tetapi ini tidak menjejaskan run yang direkod.
- **Kos simulator:** PT ≈ 40 s setiap job, berbanding ≈ 8–12 s bagi satu replika; ≈ 50% daripada masa PT ialah kompil THRML. Pada window mudah dalam grid dan bajet ini, satu replika dengan lebih banyak kerja sudah mencukupi; ini bukan dasar routing umum. PT bernilai pada window keras.

## 5. Keperluan backend yang tersirat (keperluan, bukan dakwaan)

1. **Graf:** 1 + 6k nod; darjah h = 6k; 21k tepi (6k tepi h–daun dan 15k tepi dalam K6); 7 blok bebas.
2. **Ketepatan parameter:** bias, J dan Δ_s mesti boleh diwakili dengan julat dan ketepatan yang cukup. Ini belum diukur.
3. **Normalizer klasik:** `log Z_w(±1)` bagi setiap center, k dan replika dikira di host, kemudian dimuatkan sebagai bias h. O2 (held-out-cue) masih memerlukan emisi klasik.
4. **Tempering:**
   - lima replika (atau kapasiti selari yang setara);
   - **baca dan tulis state penuh** setiap replika, atau operasi swap replika yang setara;
   - pengiraan tenaga silang dan penerimaan Metropolis dengan RNG;
   - penyegerakan dan penjejakan slot.
5. **Belum diukur:** kos I/O host, latency, tenaga, ketepatan bias/J, dan skala V = 2000 atau k besar.
6. **Untuk perbincangan dengan pemegang backend** (Terra):
   - julat k/V sebenar;
   - kapasiti serentak berbanding time-multiplexing;
   - kos embedding nod berdarjah tinggi;
   - tanda, julat, resolusi, quantization, drift kalibrasi dan β berkesan;
   - semantik dan susunan block update; inisialisasi dan pengekalan state;
   - swap atomik, sync, RNG, latency dan throughput;
   - memuat semula bias/J bagi setiap rung atau window;
   - siapa mengira O2, tenaga silang dan penerimaan;
   - kos amortisasi hujung ke hujung.

   "Tujuh blok" ialah jadual semasa, bukan syarat perkakasan.

## 6. Yang masih terbuka

- 18 window dengan ekor ekstrem (massa minoriti < ~1e-3) tidak dapat dinilai pada bajet ini. Ia memerlukan bridge, MBAR atau bajet lebih besar.
- Pengiraan normalizer pada perkakasan, atau model emisi tanpa normalizer yang bergantung pada h.
- Swap on-chip berbanding host, kos sebenar, dan ketepatan parameter.
- Scaling ke checkpoint penuh dan teks sebenar (pw3b/SemCor).
- Kelebihan semantik IB berbanding baseline. D23 menunjukkan skor merentas skorer sebahagian besarnya dikongsi, iaitu sensitiviti yang mungkin terhad, atau perbezaan model yang kecil; benchmark semantik Astra masih **ditangguh**.

## 7. Pilihan arah seterusnya (keputusan pengguna)

1. **Benchmark semantik** (cadangan Astra, ditangguh sejak D23): bukti kelebihan IB berbanding baseline, kerana jalur hardware tidak menjawab soalan semantik.
2. **Ekor ekstrem:** estimator bridge/MBAR merentas replika bagi 18 window yang tidak boleh diukur. Ia memerlukan validasi kecil berasingan dahulu.
3. **Emisi tanpa normalizer bergantung-h:** mengurangkan keperluan host, tetapi mengubah model dan memerlukan latihan semula serta validasi R3/R4.
4. **Profil kos / persediaan backend:** ukur kos normalizer, swap dan I/O tanpa kompil berulang, sebagai persediaan sebelum akses perkakasan sebenar. Ia memerlukan kebenaran berasingan bagi sebarang perkakasan.
5. **PT adaptif:** guna PT hanya pada window keras. Peraturan routing mesti dibekukan dahulu dan diuji pada sasaran bebas.

## 8. Artifak

- **Run keputusan MLflow:**
  - R5 `f6e81d05…`
  - critic R5 `fb1e29e6…`
  - R5b `f0961d2a…`
  - R5c `db1a0a9c…`
  - critic R5c `ae2d6df2…`
  - R5d `f1a6e798…`
  - R5e `13453e93…`
  - R5f `9a5681ae…`
  - R5g `a7fd3df5…`
- **Lean:** `theory/R5Mapping.lean`, `R5Critic.lean`, `R5bSwap.lean`, `R5cCritic.lean`. Semua exit 0, axiom standard sahaja.
- **Kod:**
  - `scripts/run_r5_thrml.py`, `run_r5b_pt.py`, `run_r5c.py`, `run_r5d.py`, `run_r5e.py`, `run_r5f.py`, `run_r5g.py`;
  - `modal_r5b.py` hingga `modal_r5g.py`;
  - fixture `tests/test_r5*.py`.
