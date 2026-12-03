# Kritik bebas DRAF v6 Pindaan 50a (semakan teks)

Pengkritik: Opus 5.5. Tarikh: 3 Disember 2026. Branch `sense-mechanism-gate`. Draf: `notes/PINDAAN_50A_DRAF_V6.md` (tidak beku).

Tag: **[Ukur]** = dibaca atau dikira di sini. **[Inferens]** = tafsiran saya.

**Skop dipatuhi [Ukur].** Saya hanya membaca draf v5/v6, kritik v5, calon Terra (tidak diubah), `gpu_port/README.md` dan `BENCHMARKS.md`, protokol P48/48a–c/50, serta medan kos dalam `.p48_results.json`. Tiada SemCor, holdout, PW-EVAL atau `eval_*` dibuka. Tiada Modal, GPU, extro-sim atau kerja berbayar. Satu kiraan Python tempatan (< 2 s). Draf, kod dan protokol tidak diubah. Tiada commit.

---

## Ringkasan

| | |
|---|---|
| Skor v6 | **8.9/10** (v5: 8.5). Skor menilai reka bentuk, bukan keputusan. |
| T1–T8 | **Kesemua 8 diterapkan dengan betul** (kebanyakannya kata demi kata). |
| Lubang baharu atau lama yang ditemui | 7 isu teks (U1–U7 di bawah). Dua daripadanya penting: (1) penolakan Rule A pada lengan hibrid tiada kesan dalam verdict; (2) lengan hibrid tiada dalam senarai stage. |
| Bajet | Laluan CPU rasmi **tidak muat** dalam baki pengawal (4.6–5.6 had atas lawan baki ≈ 4.43). Ada tiga pilihan murah yang sah (lihat §4). |
| Lean | **Tidak berkenaan.** v6 tiada tuntutan matematik baharu. Angka DP dan kalibrasi sudah disemak dalam `theory/P50aV5Critic.lean`. Kiraan bajet hanya darab mudah. |

---

## 1. Semakan T1–T8 [Ukur, `diff` v5↔v6]

| T | Lokasi v6 | Status |
|---|---|---|
| T1 A1 bersyarat pada sejarah + monotonik ρ + penampan .44 | §1 | Betul, kata demi kata |
| T2 senario buruk dengan r_lo = 10⁻³ (0.0018; 2,560; 4,750; 0.0053) | §4 | Betul, kata demi kata. Angka v3/v5 yang basi sudah dibuang |
| T3 ulangan dengan kunci `[501, 4, seed, t, posterior, attempt]`; tiada ulangan jika by-design ≥ 3 | §4 dan §5 | Betul. "> 5% daripada 48" kini "≥ 3 daripada 48": maksudnya sama, kerana 5% × 48 = 2.4 |
| T4 kos r_lo | §4 | Betul |
| T5 M kalibrasi, Lm guna envelope, 14 lengan / 28 trajektori, η\*, nota kalibrasi | §5 | Betul. Ruang nama lengan bias ditukar kepada `[501, 5, seed, arm, M, t, posterior]` dan ia konsisten |
| T6 semantik stage, resume tanpa retry, ruang nama `mc`/L4b/kuasa | §7 | Betul |
| T7 kos hibrid, 207 trajektori, masa dinding | §9 | Betul. Perenggan keputusan bajet juga ditambah |
| T8 ambang L4a | §4 | Betul. Nota v5 bahawa jalur (3, 4] tidak membezakan ρ = .4 daripada ρ = .7 telah hilang. Kehilangan ini kecil, tetapi baik dikembalikan |

**Semakan konsistensi [Ukur].**
- **Kunci RNG:** minibatch `[40, seed, t]` dan ruang nama `[501, 2…9]` tidak bertindih. `[501, 1]` (kunci ulangan v5) kini tidak digunakan, tetapi draf tidak menyebutnya (lihat U3).
- **Bilangan trajektori:** 3 × (1 + 20 + 20 + 28) = 207 trajektori klasik. Angka ini konsisten antara §5, §7 dan §9.
- **Nilai m dan cap:** m = 48 × 3 × 300 × 2 = 86,400. Nilai ini konsisten dengan cap = 1 dan attempt ∈ {0, 1}.
- **Resume lawan "tiada retry":** kedua-dua peraturan kini dibezakan dengan jelas.

---

## 2. Lubang yang tinggal (teks pengganti tepat)

**U1 — Penolakan pada lengan hibrid tiada kesan dalam verdict (penting).** Sejak v4, draf tidak menyatakan apa yang berlaku jika Rule A menolak posterior hibrid (p < α\*), walaupun m dan FWER dikira untuk ujian-ujian itu. Akibatnya [Inferens]: (a) tuntutan FWER tidak mempengaruhi sebarang keputusan; (b) jika langkah yang sama juga inconclusive, attempt 1 boleh "memadam" penolakan itu, kerana θ dikemas kini dengan attempt yang conclusive. Tambah butir ini di §4, selepas butir pertama:
> "**Penolakan pada lengan hibrid:** jika mana-mana posterior teruji pada mana-mana attempt memberi p < α\*, ia direkod sebagai `hybrid_reject`. Ulangan tidak memadamnya, dan langkah dengan `hybrid_reject` tidak diulang. Run berhenti sebelum update langkah itu."

Di §7 Verdict, tukar kepada: "`g4_0_envelope_fail` (termasuk `hybrid_reject`, `step_inconclusive_stop`, gate D/G/Lm, `calibration_fail`)". Jika pengguna mahu penolakan ini menjadi laporan sahaja, tulis itu secara eksplisit. Pilihan itu sah, tetapi tuntutan FWER kemudiannya menjadi deskriptif.

**U2 — Lengan hibrid tiada dalam senarai stage (penting).** Senarai `traj` dalam §7 hanya menyenaraikan trajektori klasik. Ganti kurungan selepas `traj` dengan:
> "(setiap seed: exact + 20 envelope + 20 kalibrasi + 28 lengan bias = 69 trajektori klasik, dan 1 trajektori hibrid; jumlah 207 klasik + 3 hibrid)"

**U3 — ID unik tidak membezakan lengan.** Tuple `(stage, seed, rep, t, posterior, attempt)` memberi ID yang sama kepada 28 lengan bias, dan juga kepada envelope lawan kalibrasi. Calon Terra memasukkan arm/target dalam ID. Ganti dengan:
> "ID unik `(stage, lane, seed, arm, M, rep, t, posterior, attempt)`, dengan lane ∈ {exact, env, cal, bias, hyb, canary, mc, l4b, power}. Medan yang tidak berkenaan = null. Ruang nama `[501, 1, …]` tidak digunakan."

**U4 — d_ref dan checkpoint Lm tidak ditakrif sejak v4.** Kedua-duanya hanya ditakrif dalam v3. Tambah di §5 Statistik:
> "d(t) = ‖θ_t − θ_t^exact‖₂; d_ref(t) = median d_k(t) atas 20 replikat envelope, sama untuk semua lengan. Lm dinilai pada 12 checkpoint t ∈ {25, 50, …, 300}. Gate D/G/Lm dinilai selepas t = 300. 'Sebelum optimizer update' hanya merujuk kepada keputusan langkah dalam §4 dan U1."

**U5 — Tiada peraturan untuk pengawal kos.** Bajet sangat ketat, jadi pengawal kos mungkin tercetus. Tambah di §7:
> "**Pengawal kos:** sebelum setiap langkah hibrid, unjuran kumulatif dikira sebagai p90 masa langkah × langkah berbaki × 1.25. Jika unjuran melebihi had yang diluluskan, run berhenti sebelum langkah itu dengan status `paused_cost` (bukan verdict). Run hanya boleh disambung dengan kunci yang sama selepas kelulusan baharu pengguna. Jika tidak disambung: `g4_0_invalid`."

**U6 — §9 memandang rendah kos.** P48 kehilangan 1,720 s kerana retry, di atas 7,797 s bersih (+22%) [Ukur, `.p48_results.json`]. Selain itu, "≤ 5 had atas" tidak mengira ulangan. Ganti ayat "Lengan hibrid … diulang" dan ayat "Jumlah dianggar …" dengan:
> "Hibrid PT+CF CPU (sampler rasmi, tanpa cache ladder): 43,200 bacaan × 2.0–2.45 CPU-s (P48: 7,797 s bersih; 9,517 s termasuk kehilangan retry) ≈ USD 1.5–1.9 nominal, 4.6–5.6 had atas, dan ≤ 11.1 jika setiap langkah diulang. Trajektori klasik, `dp` dan `parity` dijalankan secara lokal (USD 0, seperti P48). Kos kanari kecil (≲ USD 0.02 had atas)."

**U7 — Skop bercanggah.** §11 meletakkan "pilihan sampler (A4/T4/CPU), bajet" dalam Pindaan 51. Tetapi §9 menjadikan keputusan bajet dan sampler GPU sebagai penghalang pembekuan 50a. Pindaan 50 §6 pula menetapkan G4-0 sebagai lokal dengan kos USD 0. Ganti §11 dengan:
> "G4-1, baseline, locked test, HF: Pindaan 51. **50a meminda Pindaan 50 §6 (lokal, USD 0) untuk lengan hibrid G4-0 sahaja.** Pelaksana lengan hibrid dan hadnya ditetapkan di §9 sebelum pembekuan. Pilihan sampler G4-1 kekal dalam Pindaan 51."

---

## 3. Skor

| Komponen | Markah | Asas |
|---|---:|---|
| Pengukuran / FWER | 2.8/3 | T1/T2 betul; tetapi U1 |
| Fail-closed / provenance | 1.7/2 | Resume dan ruang nama baik; tetapi U2, U3, U5 |
| Fidelity / hipotesis | 1.4/1.5 | T5 betul; tetapi U4 |
| Data / skop | 1.4/1.5 | Tiada bacaan terlarang; tetapi U7 |
| Operasi / rekod | 0.75/1 | Kos dikira; tetapi U6 dan bajet belum diputuskan |
| Sampler / G4-1 | 0.85/1 | Seperti v5 |
| **Jumlah** | **8.9/10** | |

[Inferens] Dengan U1–U7 diterapkan dan satu pilihan bajet dibuat, saya jangka **9.4–9.6**. Tanpa keputusan bajet, markah maksimum ≈ 9.2. Saya tidak menaikkan markah untuk mencapai sasaran 9.5.

---

## 4. Aritmetik bajet dan pilihan paling murah yang sah

**Fakta [Ukur]:**
- Kumulatif Modal CPU selepas P48 = 5.027 (`.p48_results.json`).
- Kerja DP kritik v4 menambah ≤ 0.04 had atas.
- Baki di bawah pengawal 9.50 ≈ **4.43**.
- Kadar CPU (`g23_common.RATE`) = 1.754e-5/s, dan had atas = 3× kadar itu.
- P48 menggunakan N_SEG 100 (N = 3,200), sama dengan G4-0. Jadi kadar 2.0 s setiap posterior boleh dipakai.
- GPU: kumulatif `gpu_port` 0.62–0.67, ditambah pilot G4-0a T4 0.081, jadi ≈ 0.70–0.75. Angka ≈ 0.78 yang disebut pengguna lebih konservatif. Invois tidak disemak. Baki di bawah siling 5 ≈ 4.2.
- Kadar T4 (`modal_tier_b.py`) ialah 1.94e-4/s nominal dan 2.82e-4/s had atas.

| Pilihan | Kos lengan hibrid | Muat? | Syarat |
|---|---|---|---|
| A. CPU, sampler rasmi, seperti v6 | 1.5–1.9 nominal / **4.6–5.6 had atas** [Ukur] | **Tidak** (> 4.43) | Siling perlu dinaikkan ≥ USD 11 (pengawal ≈ 10.45) |
| B. CPU, sampler rasmi + **cache ladder** | ≈ 1.0 nominal / **≈ 3.1 had atas** (≈ 3.8 dengan +22% retry) [Inferens: ladder 98 s → 6.1 s setiap langkah di Modal, `BENCHMARKS.md`] | Ya, tetapi margin 0.6–1.3. Tidak muat jika banyak langkah diulang | Cache ini bitwise sama dan diuji (`gpu_port/tests/test_ladder_cache.py`), dan sampler tidak bertukar. Perlu smoke bermasa 1 langkah (≈ USD 0.02) dan SHA cache dalam manifest |
| C. GPU A4 di T4 (144 posterior = 48 × 3 seed setiap langkah) | 300 × 10.4–13.5 s ≈ 0.66–0.84 nominal / **0.96–1.22 had atas**; ≤ 2.4 jika semua langkah diulang [Inferens daripada `BENCHMARKS.md`] | Ya, dalam bajet GPU | A4 "belum layak digunakan untuk G4" (README). Tier C hanya diuji untuk 2 update. Perlu klausa penggantian sampler, audit cap jari terhadap `pt_cf_cached` CPU, dan digest kod setiap job |
| D. Lokal (laptop) | **USD 0**; 300 × 135–190 s ≈ 11–16 jam setiap laluan [Ukur, Pindaan 48c] | Ya | Selaras dengan Pindaan 50 §6 dan duluan 48c. Bertentangan dengan pilihan lalai pengguna "latihan di Modal". Laptop mesti hidup, dan peraturan resume diperlukan |

**Cadangan [Inferens]:** pilihan sah paling murah ialah **D (USD 0)**. Jika Modal mesti digunakan, pilih **B**. B tidak menukar sampler, tidak memerlukan siling dinaikkan, dan hanya memerlukan smoke bermasa. C paling murah dalam USD untuk awan, tetapi ia menukar objek yang diuji dan memerlukan pindaan sampler. Elakkan A melainkan siling dinaikkan.

---

## 5. Kritik eksperimen dan hipotesis

**Eksperimen [Inferens].** Tiada keputusan G4-0 lagi. Logik statistik kukuh. Risiko yang tinggal ialah pengendalian penolakan hibrid (U1), kelengkapan stage dan ID (U2, U3) dan bajet (U5–U7). Semuanya boleh dibaiki dalam teks.

**Hipotesis.** Tiada perubahan daripada kritik v5 §5. Jika G4-0 lulus, ia tidak membuktikan bahawa PT+CF berada dalam kelas Markov. Pesaing terkecil kekal: hibrid lulus kerana posterior mudah (τ ≈ 1).

## 6. SATU tindakan seterusnya

**Repair the measurement (teks + keputusan):** tulis v7 dengan U1–U7, dan minta pengguna memilih pelaksana lengan hibrid (D atau B, atau A dengan siling dinaikkan). Jangan jalankan G4-0 atau bekukan 50a sebelum itu.

**Rekod:** Modal USD 0; Lean tidak berkenaan; satu skrip Python tempatan (aritmetik kos, < 2 s); tiada proses tinggal.
