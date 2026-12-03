# Kritik bebas DRAF v4 Pindaan 50a (pembaikan G4-0) — BOLEH DIBEKUKAN SELEPAS PEMBETULAN

Pengkritik: Opus 5.5. Tarikh: 3 Disember 2026. HEAD `55d40be` (branch `sense-mechanism-gate`). Draf: `notes/PINDAAN_50A_DRAF_V4.md` (tidak beku).

Tag: **[Ukur]** = dikira atau dibaca di sini. **[Lean]** = disemak oleh kernel Lean. **[Inferens]** = tafsiran saya.

**Skop dipatuhi [Ukur].** Tiada SemCor (termasuk 70 fail outer-reserved), holdout, PW-EVAL, `eval_*` atau `pw4_*` dibuka. Tiada data G4 wujud atau dibaca. Protokol, kod dan draf tidak diubah. Tiada commit atau push. Fail baharu dalam repo: laporan ini dan `theory/P50aV4Critic.lean`. Tiada extro-sim. Semua proses tempatan dan Modal telah tamat.

---

## Ringkasan

| | |
|---|---|
| Skor v4 | **7.8/10** (v3: Opus 7.0, Terra 5.95, Astra 5.0). Skor menilai reka bentuk, bukan model. |
| Keputusan | **Boleh dibekukan selepas 9 pembetulan teks (§6).** Tiada BLOCKER statistik. Logik L2 bersyarat betul. |
| Penemuan utama | **DP tepat pada grid halus dengan had selang LULUS pada u_eff = 1.157e-7:** sup U(r, ρ = .4) untuk r ∈ [3e-4, .5] = **7.06e-8** (margin 1.64×). [Ukur, Modal CPU] |
| Tetapi margin nipis | ρ = .42 sudah gagal (1.41e-7). r_lo = 3e-4 hampir tepat di sempadan: r_lo minimum yang lulus ialah **2.98e-4**. |
| MAJOR baharu | (1) §3 kata "henti" bila inconclusive; §5 kata "ulang dengan rantai lebih panjang". Bercanggah. (2) Ulangan dengan N lain **tidak diliputi** oleh DP N = 3,200. (3) cap, seed, margin Lm, senarai stage masih tiada nilai. |
| Pembetulan kendiri | Kritik v3 saya menulis "ρ ≤ .44 selamat untuk r ≥ 3e-4" pada u = 2.31e-7. Grid halus menunjukkan **salah**: sup 2.73e-7 > 2.31e-7. Grid kasar 169 titik terlepas puncak. [Ukur][Lean `v3_rho044_claim_fails`] |
| Lean | 14 teorem baharu, exit 0, tiada `sorryAx`, termasuk **coupling monoton** rantai dua keadaan (asas had selang). |
| Kos Modal | 2 job CPU, ≈ USD 0.01 nominal, ≤ USD 0.04 had atas (daripada masa × harga senarai; bukan invois). |

---

## 1. Soalan 1: tuntutan L2 bersyarat

### 1(b) Adakah kawasan tolak fungsi K sahaja? Ya [Ukur]

Saya semak setiap cabang peraturan A dalam kod:

| Cabang | `scripts/g4_vec.py` | `scripts/g4_vec_jax.py` | Bergantung pada |
|---|---|---|---|
| Degenerat | `:28`, `:44-45` (p_deg = min(1, 2 p_dir)) | `:36`, `:42-43` | K dan r |
| Minoriti < 5 → unresolved | `:42`, `:46` | `:41`, `:43` | K |
| OOD τ̂ > 4 | `:47` | `:44` | statistik lain, tetapi **hanya membuang** ujian |
| Normal (λ_A ≥ 20) | `:48-49` | `:46-47` | K (m = K/N) dan r |
| Binomial (λ_A < 20), k = (K+2)//4, n = 800 | `:50-52` | `:48`, `:52-57` | K dan r |

Jadi "tolak" = (K dalam set R(r)) DAN (teruji). "Teruji" hanya membuang. Maka P(tolak) ≤ P(K ∈ R(r)). Itulah yang DP kira. [Lean `reject_K_only_bound`] menyemak logik ini, termasuk: posterior yang dikecualikan oleh oracle tidak pernah diuji, jadi sumbangannya 0.

Butiran kecil [Ukur]:
- `g4_vec.py:23` mengira m sebagai purata purata-rantai, bukan K/N tepat. Beza float ≈ 1e-16. Ia hanya penting jika z betul-betul di ambang. Parity DP↔kernel patut menguji K di ambang.
- DP saya memanggil `g4_vec.binom_two_sided_p` projek sendiri (SHA `6c30e71d…e2c0`), dengan toleransi 1e-7 yang sama. Cabang binomial DP = kod.

### 1(a) Pelepasan oracle dan "label domain" [Inferens]

- **Pelepasan r < r_lo: betul.** r dikira oleh oracle pada θ_t **sebelum** bacaan dibuat. Keputusan "jangan uji" tidak bergantung pada jejak semasa, hanya pada sejarah. Itu dibenarkan ([Lean v3 `adaptive_total_prob`]). Ujian yang dikecualikan masih dikira dalam m, jadi had m·u tidak berubah ([Lean `exempt_union_bound`]).
- **ρ ≤ .4 bukan label.** Tiada apa-apa dalam G4-0 yang mengukur ρ. Ia andaian yang tidak boleh disemak. Ini tidak salah, asalkan ditulis sebagai andaian.
- **Masalah ayat.** Baris 14: "jika setiap posterior **yang teruji** mempunyai ... ρ ≤ .4". "Teruji" ialah peristiwa rawak (bergantung pada τ̂). Andaian tentang peristiwa rawak bukan pernyataan kebarangkalian yang jelas. Tulis andaian pada **semua** ujian yang tidak dikecualikan (teks di §6).
- **"(τ ≤ 2.33)" mengelirukan.** Bagi Markov dua keadaan, ρ = .4 ⇔ τ = 1.4/.6 = 2.33. Tetapi bagi rantai lain, τ ≤ 2.33 **tidak** sama dengan "dalam kelas null". Rantai dengan τ kecil tetapi basin (ekor berat) tidak diliputi. Kelas null sebenar: "32 rantai bebas, Markov dua keadaan pegun, ρ ∈ [0, .4]".
- **ρ negatif.** "ρ ≤ .4" termasuk ρ < 0, tetapi DP dan hujah coupling saya hanya untuk ρ ≥ 0. Tulis ρ ∈ [0, .4].

### 1(c) Grid r berhingga lawan sup sebenar [Ukur][Lean][Inferens]

**Masalah.** U(r) melompat setiap kali satu nilai K masuk atau keluar dari kawasan tolak. Puncak berlaku tepat sebelum lompatan. Grid kasar boleh terlepas puncak. Contoh nyata: kritik v3 saya (169 titik) terlepas puncak pada ρ = .44, dan membuat tuntutan yang salah (lihat Ringkasan).

**Penyelesaian yang saya laksanakan: had selang, bukan grid titik.**
1. **K meningkat secara stokastik dengan r (ρ ≥ 0 tetap).** Bukti: pandu dua rantai dengan nombor rawak yang sama. Kebarangkalian peralihan p01 = r(1−ρ) dan p11 = r + ρ(1−r) kedua-duanya meningkat dengan r, dan p01 ≤ p11 bila ρ ≥ 0. Jadi rantai pada r sentiasa ≤ rantai pada r' ≥ r, langkah demi langkah. [Lean `trans_mono_state`, `trans_mono_r`, `path_mono`, `count_mono_in_r`: versi laluan (pathwise) untuk satu rantai. Langkah daripada susunan laluan kepada pernyataan kebarangkalian ialah hujah coupling standard; ia tidak diformalkan.]
2. **Ambang tolak L(r) dan H(r) tidak menurun dalam r.** Cabang normal: terbukti secara analitik untuk r ∈ [.025, .5] (derivatif positif; kira tangan). Cabang binomial: disemak pada 5 titik dalam setiap selang: **0 pelanggaran** [Ukur]. Ini bukti numerik, bukan bukti matematik.
3. **Had selang.** Untuk r ∈ [a, b] dalam satu rejim: U(r) ≤ P_a(K ≤ L(b)) + P_b(K ≥ H(a)). [Lean `interval_bound`] menyemak langkah logik.
4. **Titik suis dimasukkan sebagai titik grid:** r = .025 (λ_A = 20) dan r_deg = 1 − (α\*/2)^(1/32) = .3957 (K = 0 mula ditolak), dengan rejim dalam selang ditentukan oleh titik tengah. Ambang minoriti bergantung pada K, bukan r, jadi tiada titik suis r.

**Keputusan [Ukur, Modal CPU, 3,010 titik r dalam [1e-4, .5], 14 nilai ρ]:**
- Nisbah had-selang / had-titik = **1.01–1.03** untuk ρ ≥ .1. Maknanya grid 3,000 titik sudah cukup halus. Grid 200 titik v4 **tidak cukup** untuk ρ = .4 tanpa had selang.
- Semua 3,010 set tolak berbentuk dua ekor bersambung (0 kegagalan). 0 pelanggaran monotonik ambang.
- U meningkat dengan ρ pada setiap titik r (0 pelanggaran pada 14 nilai ρ). Jadi sup atas ρ ∈ [0, .4] berada pada ρ = .4 **pada grid ini**. Ini pemerhatian, bukan bukti; titik ρ antara grid tidak diperiksa.
- Ketepatan: float64, konvolusi terus (bukan FFT). |Σ pmf − 1| ≤ 2.1e-13. Tiada pembundaran ke atas. Dengan margin 1.64×, ralat float tidak relevan, tetapi v4 meminta pembundaran ke atas yang direkod. Itu masih perlu dalam pelaksanaan beku.

### 1(d) Union bound pada u_eff = .01/86,400 = 1.157e-7 [Ukur][Lean]

**Had selang tepat, sup atas r ∈ [r_lo, .5] (simetri r ↔ 1 − r), α\* = 2e-7:**

| ρ | sup, r ≥ 3e-4 | di r | sup, r ≥ 1e-3 | Lulus u_eff pada r_lo = 3e-4? | r_lo minimum untuk u_eff |
|---|---|---|---|---|---|
| 0 | 1.1e-19 | .0256 | 1.1e-19 | ya | (semua r ≥ 1e-4) |
| .2 | 6.9e-12 | 4.9e-4 | 1.1e-12 | ya | (semua r ≥ 1e-4) |
| .3 | 1.3e-9 | 4.9e-4 | 2.9e-10 | ya | (semua r ≥ 1e-4) |
| .35 | 1.1e-8 | 4.9e-4 | 2.8e-9 | ya | (semua r ≥ 1e-4) |
| **.4** | **7.06e-8** | **4.9e-4** | 2.1e-8 | **ya (margin 1.64×)** | **2.98e-4** |
| .42 | 1.41e-7 | 4.9e-4 | 4.5e-8 | **tidak** | 4.9e-4 |
| .44 | 2.73e-7 | 4.9e-4 | 9.3e-8 | tidak | 7.3e-4 |
| .46 | 5.17e-7 | 4.9e-4 | 1.9e-7 | tidak | 1.3e-3 |
| .5 | 1.73e-6 | 4.9e-4 | 6.9e-7 | tidak | .043 |
| .55 | 6.97e-6 | 4.9e-4 | 3.2e-6 | tidak | .13 |

Nilai titik untuk semakan silang (ρ = .55, r = .025): 1.62e-6 ≥ batas bawah Terra 4.62e-7. Konsisten [Ukur].

**Kesimpulan:**
- [Ukur][Lean `dp_rho04_fits`] **v4 lulus pada u_eff dengan ρ_dom = .4 dan r_lo = 3e-4.** Sup 7.06e-8 ≤ 1.157e-7. Walaupun semua 86,400 ujian duduk di r terburuk, jumlah ≤ 86,400 × 7.06e-8 = **0.0061**.
- [Inferens] **Tetapi kedua-dua margin nipis.** Dalam ρ: .42 gagal ([Lean `dp_rho042_fails`]). Dalam r: r_lo minimum ialah 2.98e-4, iaitu 0.8% di bawah 3e-4. Ada puncak tepat di bawah 3e-4 yang melebihi u_eff.
- **Cadangan (dipilih HANYA daripada DP, tanpa data G4):** naikkan **r_lo kepada 1e-3**. Dengan r_lo = 1e-3, sup pada ρ = .4 ialah 2.1e-8 (margin 5.4×), dan ρ sehingga .44 masih lulus (9.3e-8). Kosnya: lebih banyak posterior dikecualikan, yang menggunakan bajet penjaga langkah. Kos ini boleh dianggar daripada medan `oracle` P48 (bukan data G4), dan pemeriksaan itu mesti didedahkan. Jika r_lo kekal 3e-4, ia sah, tetapi draf mesti menyebut margin nipis ini.
- Tiada keperluan menukar α\* atau ρ_dom.

---

## 2. Soalan 2: kesan pemilihan (selection)

**Formula yang betul [Inferens].** FWER ≤ Σ setiap ujian U(r_i, ρ_i), dengan ρ_i sebenar (tidak diketahui). Tuntutan bersyarat hanya menjamin bahagian dalam domain.

**Senario terburuk yang realistik secara logik [Ukur DP, Inferens campuran]:**
- Bahagian dalam domain, terburuk: 86,400 × 7.06e-8 = 0.0061. Baki bajet: 0.0039.
- Ujian luar domain pada ρ = .55 dan r ≈ 5e-4 (DP 6.97e-6): **≈ 560 ujian** (0.65% daripada m) sudah melebihi 0.01. [Lean `selection_example`: 86,400 × 7.06e-8 + 600 × 6.97e-6 > 0.01.]
- Pada ρ = .55 dan r ≈ .026 (DP 1.7e-6): ≈ 2,300 ujian (2.6%).
- Pada ρ = .55 dan r ∈ [.1, .5] (DP ≤ 1.4e-7): tidak berbahaya; perlu > 27,000 ujian.
- Penapis τ̂ hanya membuang ≈ 22% pada ρ = .55 (MC di bawah), jadi angka di atas hampir tidak berubah.

**Adakah penjaga langkah menghadkannya? Sebahagian sahaja [Ukur, MC kecil].** Pada ρ = .55, P(OOD) ≈ .22. Satu langkah dengan 10 posterior ρ = .55 masih lulus penjaga (≤ 2 ditandakan) dengan peluang ≈ .62. Jadi 10 posterior ρ = .55 yang berterusan pada r kecil sepanjang 900 langkah boleh memberi ≈ 10 × 900 × .62 × 7e-6 ≈ 0.04 > 0.01. Bagi ρ = .7, P(OOD) ≈ .87, jadi penjaga menyekat langkah dengan ≥ 3 posterior seperti itu kebanyakan masa.

**Dalam senario P48 [Inferens].** P48: τ̂ maksimum 3.09, median 1.016 (dari kritik v2/v3). τ̂ = 3.09 konsisten dengan ρ ≈ .4 (anggaran bising). Gabungan berbahaya ialah **ρ tinggi DAN r kecil (≈ 3e-4 hingga 1e-3)**. Saya tidak tahu sama ada P48 mempunyai posterior seperti itu; saya tidak membuka baris τ̂ per posterior. Jika r_lo = 1e-3 dipakai, kawasan paling berbahaya itu dibuang. Kesimpulan: FWER sebenar > 0.01 memerlukan ratusan ujian dengan ρ ≥ .5 pada r kecil. Itu tidak dijangka daripada P48, tetapi tidak dijamin.

**Adakah L4a bermakna? Tidak seperti yang ditulis [Ukur, MC tempatan 4,000 replikat setiap sel].**

| ρ | P(teruji) | P(τ̂ ∈ (3, 4]) | jangkaan setiap 48 |
|---|---|---|---|
| 0 / .2 | 1.00 | 0.000–0.004 | 0–0.2 |
| **.4** | .97–.99 | **.11–.12** | **5.3–5.7** |
| .55 | .77–.79 | .30–.44 | 14–21 |
| .7 | .13–.35 | .11–.21 | 5.3–9.9 |
| .85 | 0–.08 | 0–.05 | 0–2.2 |

[Inferens] Rujukan "jangkaan null ρ ≤ .4" membenarkan sehingga ≈ 5.7 posterior dalam jalur setiap langkah. Beberapa posterior buruk tidak kelihatan dalam angka itu. Lebih buruk: ρ = .7 memberi kadar jalur yang **sama** dengan ρ = .4, kerana kebanyakannya OOD. Jadi L4a tidak membezakan ρ = .4 daripada ρ = .7.

**Cadangan L4a yang boleh dilaksanakan:**
1. **Kegigihan per posterior:** tandakan posterior (indeks tetap) yang berada dalam jalur atau OOD dalam ≥ 20% langkah. ρ sebenar tinggi muncul berulang kali; hingar tidak.
2. **Rujukan beku daripada P48** (bukan G4): taburan τ̂ P48 dibekukan sebelum run, dengan ambang amaran beku.
3. Laporkan juga **r** bagi posterior yang ditandakan, kerana bahaya ialah ρ tinggi + r kecil.

---

## 3. Soalan 3: L1, L3, kuasa, fail-closed, verdict

### 3.1 Percanggahan dan butiran hilang [Ukur]

1. **Ulangan lawan henti (MAJOR).** §3 baris 33: tindakan pada langkah inconclusive = **henti**. §5 baris 43: langkah inconclusive **diulang** (cap ≤ 1). Bercanggah.
2. **"Rantai lebih panjang" tidak diliputi oleh DP (MAJOR).** Peraturan A ditakrif untuk N = 3,200 tepat (`g4_vec.py:9`: C = 32, n = 100; N_A = 800 tetap). Rantai lebih panjang mengubah N, N_A, ambang λ_A dan taburan K. DP v4 hanya untuk N = 3,200. Ujian ulangan tiada sijil.
3. **cap belum diputuskan.** Baris 43 "contoh ≤ 1". Mesti nombor beku. (DP saya menggunakan cap = 1, m = 86,400.)
4. **Nama u.** §1 baris 14 "u_exact (§2)"; §2 "u_eff". Guna satu nama.
5. **Angka basi.** §0 baris 8: "ρ = .4: ≤ 3.9e-7 hanya kerana r < 3e-4" dan "ρ ≤ .46 dijamin ≤ u" dikira pada u = 2.31e-7. Ganti dengan jadual §1(d).
6. **Grid 200 titik tidak cukup tanpa had selang** (§1(c)). Baris 23 perlu "had selang" atau grid ≥ 3,000 titik.
7. **Senarai stage hilang.** §6 memberi tertib verdict tetapi tidak menyenaraikan stage. `decide_g4_0` tidak boleh menguji "stage hilang" tanpa senarai.
8. **Seed:** baris 42 kata "dibekukan dalam spec", tetapi nilai tiada.
9. **Fallback ρ_dom tidak lengkap.** Baris 24: jika .4 gagal, turun ke .3. Kemudian? Dan §6 menyebut `g4_0_rule_fail` bila DP gagal. Kini DP saya menunjukkan .4 lulus, tetapi spec beku masih perlu tertib penuh dan deterministik.
10. **Pembaikan slicing sudah ada, belum dicommit.** `git diff`: `scripts/g4_vec_jax.py:96-98` guna `raw_r[done:done+b]` dengan pad `edge`; `tests/test_g4_vec_jax.py` +33 baris. Baris 45 v4 masih kata "belum diperbaiki". Rujuk SHA versi baharu selepas commit.
11. **Degenerat dalam strata tekanan → `g4_0_rule_fail` (baris 50).** Strata tekanan dikatakan deskriptif, tetapi cabang ini menentukan verdict. Tidak berbahaya (P(semua 3,200 bacaan sama) pada ρ = .85, r = .4 ≈ 1e-92, kira tangan), tetapi tidak konsisten.
12. **Kebolehlaksanaan penjaga pada ρ = .4 [Ukur MC].** P(OOD | ρ = .4) = 0.6–2.8%. Jika banyak posterior hampir ρ = .4, langkah kerap inconclusive dan, dengan "henti", G4-0 berhenti. Bagi P48 (τ̂ median 1.016) ini tidak dijangka. Sebut sebagai risiko kuasa, bukan kesahan.

### 3.2 L1 [Inferens]

- **Kalibrasi 20 replikat IID berasingan: baik.** Menjawab M5 v3.
- **Lm: "margin praktikal yang dibekukan" tiada nilai.** Tanpa nombor atau formula beku, ia boleh dipilih selepas melihat data. Ini ruang tuning.
- **LOO untuk D dan G kabur.** Adakah "semua lulus" masih dipakai, dengan faktor dikalibrasi semula? Nyatakan.
- **η\* "dikesan merentas ketiga-tiga seed".** "Dikesan" tidak ditakrif. Dan 3/3 bukti lemah: jika kuasa sebenar hanya .37, 3/3 masih berlaku dengan peluang > .05 [Lean `three_of_three_weak`]. Tulis: "dikesan dalam 3/3 seed pada grid ini; kuasa tidak dianggar."
- **Lengan bias M = 3,200 dan dua arah: baik.**

### 3.3 L3 dan kuasa [Inferens]

- Dua angka L3 berasingan: baik.
- Kanari: v4 kata "seperti v3 §5". Sahkan ambang ≥ 18/20 ditandakan kekal.
- Kuasa 80 sel: deskriptif. OK.

### 3.4 Status blocker lama

| Isu | Status v4 |
|---|---|
| B1 (semua-sifar palsu) | Selesai (v3) |
| B2 (purata ≠ sup) | **Selesai** dengan DP sup. Lulus pada grid halus + had selang (§1(c)). |
| B3 (`decide_g4_0` lulus NaN/ε < 0) | Spesifikasi sahaja (baris 44). Kod beku `scripts/run_g4_0.py:128-133` masih cacat; v4 betul kata ia tidak akan digunakan. Perlu dilaksanakan sebelum run. |
| N1 (z\* tidak terkalibrasi) | Selesai dalam domain ρ ∈ [0, .4], r ∈ [3e-4, 1 − 3e-4]. |
| N2 (kawalan L3) | Selesai. |
| Terra 1 (counterexample r = .025, ρ = .55) | **Selesai** dengan mengeluarkan ρ = .55 daripada domain. |
| Terra 2 (purata / campuran) | Selesai (sup, bukan purata). |
| Terra 3 (slicing array r) | Kod dibaiki dalam working tree (belum commit); v4 belum mengemas kini teks. |
| Terra 4 (null langkah, penyebut) | Selesai: dibuang daripada verdict; L4b deskriptif. |
| M1 Opus (penjaga bukan jaminan) | **Selesai dalam teks.** L4a ditambah tetapi lemah (§2). |
| M2 (ρ = .55 dalam verdict) | Selesai. |
| M3 (sup vs purata) | Selesai. |
| M4 (null langkah) | Selesai. |
| M5 (L1 LOO, M bias) | Sebahagian: margin Lm dan definisi "dikesan" masih tiada. |
| v3 konsistensi (pilot basi, "8–55×") | Selesai (§10). |
| Jadual `[MC_TABLE]` v3 | **Tidak diisi.** Reka bentuk MC per-stratum itu sudah dibuang daripada verdict oleh v4; DP tepat (§1(d)) menggantikannya. Mengisi jadual itu tidak lagi mengubah sebarang keputusan. |

---

## 4. Soalan 4: Lean 4

[Lean] Fail: `theory/P50aV4Critic.lean` (sha256 `8d108475…24922346`). Arahan: `cd theory && lake env lean P50aV4Critic.lean`. **Exit 0.** Hanya amaran nama deprecated. Persekitaran terpin: Lean `v4.36.0` (`lean-toolchain`), Mathlib mengikut `lake-manifest.json`. `#print axioms`: 13 teorem `[propext, Classical.choice, Quot.sound]`; `family_size_cap1` `[propext]`. **Tiada `sorryAx`.** Model: ruang kebarangkalian terhingga dengan pemberat rasional (sama seperti fail v3).

| Teorem | Pernyataan | Andaian |
|---|---|---|
| `reject_K_only_bound` | P(K ∈ R ∧ teruji) ≤ P(K ∈ R); dan = 0 jika dikecualikan | posterior dikecualikan tidak pernah teruji |
| `exempt_union_bound` | m ujian; dikecualikan = ∅, lain ≤ u ⇒ P(mana-mana tolak) ≤ m·u | u ≥ 0; tiada kebebasan diperlukan |
| `trans_mono_state` | p01 ≤ p11 | ρ ≥ 0 |
| `trans_mono_r` | p01, p11 tidak menurun dalam r | ρ ≤ 1 |
| `path_mono` | dengan nombor rawak yang sama, rantai pada r ≤ rantai pada r', setiap langkah | 0 ≤ ρ ≤ 1, r ≤ r' |
| `count_mono_in_r` | bilangan bacaan 1 (satu rantai) ≤ bagi r' | sama |
| `interval_bound` | set tolak ⊆ {K ≤ L} ∪ {K ≥ H} ⇒ P(tolak) ≤ P(K ≤ L) + P(K ≥ H) | — |
| `family_size_cap1`, `u_eff_value` | 48·3·300·2 = 86,400; .01/86,400 = 1/8,640,000 | — |
| `dp_rho04_fits` | 7.06e-8 ≤ u_eff dan 86,400 × 7.06e-8 ≤ .01 | nilai DP diambil sebagai input |
| `dp_rho042_fails` | 1.409e-7 > u_eff | sama |
| `v3_rho044_claim_fails` | 2.734e-7 > .01/43,200 (membetulkan kritik v3 saya) | sama |
| `selection_example` | 86,400 × 7.06e-8 + 600 × 6.97e-6 > .01 | sama |
| `three_of_three_weak` | .37³ > .05 | — |

**Yang TIDAK dibuktikan dalam Lean:** sebarang nilai DP (Python float64); taburan ekor binomial/normal; langkah daripada coupling laluan kepada susunan stokastik dalam kebarangkalian (memerlukan teori ukuran, tidak dibina dalam `theory/.lake`); monotonik ambang binomial minlike dalam r (hanya disemak numerik); monotonik dalam ρ; kod Python/JAX; null Markov sebagai model PT+CF; sebarang keputusan G4. **Disekat:** tail binomial, CP dan pembundaran float dalam Lean, kerana `Real` dan teori ukuran tidak tersedia dalam build terpin.

---

## 5. Kritik eksperimen dan kritik hipotesis

**Kritik eksperimen [Inferens].** Tiada keputusan G4-0 lagi. Risiko utama reka bentuk bukan kebocoran atau holdout, tetapi: (1) ulangan dengan N lain tanpa sijil; (2) nilai beku yang hilang (cap, seed, margin Lm, stage), yang membuka ruang tuning selepas melihat data; (3) margin nipis r_lo dan ρ_dom. Semua boleh dibaiki dalam teks.

**Kritik hipotesis [Inferens].** Jika G4-0 v4 lulus, yang terbukti ialah: peraturan A mengawal penolakan palsu **jika** setiap rantai berkelakuan seperti Markov dua keadaan dengan ρ ≤ .4; replikat IID konsisten dengan envelope; peraturan menandakan sampler rosak yang diketahui. Yang tidak terbukti: bahawa rantai PT+CF sebenar berada dalam kelas itu; k > 2 atau Z1; sebarang tuntutan semantik atau cip.

**Ramalan yang boleh gagal:** (1) kegigihan L4a: tiada posterior dalam jalur/OOD dalam ≥ 20% langkah; (2) kanari tanpa CF ditandakan ≥ 18/20. **Pesaing terkecil:** sampler lulus kerana posterior mudah (τ ≈ 1), bukan kerana sampler betul pada basin jarang (berjisim < ~1%).

---

## 6. Skor, keputusan dan teks pengganti

| Komponen | Markah | Asas |
|---|---:|---|
| Pengukuran / FWER | 2.4/3 | Logik bersyarat betul; DP lulus pada u_eff; tetapi ulangan N lain, ayat "teruji", L4a lemah |
| Fail-closed / provenance | 1.3/2 | cap, seed, stage belum bernilai; `decide_g4_0` belum ditulis; henti vs ulang |
| Fidelity / hipotesis | 1.1/1.5 | Lm margin tiada; "dikesan" tidak ditakrif |
| Data / skop | 1.4/1.5 | Tiada bacaan terlarang; pelepasan oracle bebas jejak |
| Operasi / rekod | 0.8/1 | Angka basi pada u lama; nama u; slicing belum dikemas kini |
| Sampler / G4-1 | 0.8/1 | Pemisahan G4-1 betul; jambatan PT+CF masih andaian |
| **Jumlah** | **7.8/10** | |

**Keputusan: BOLEH DIBEKUKAN SELEPAS PEMBETULAN BERIKUT.**

1. **Tuntutan (baris 14).** *"Andaian: bagi setiap ujian (langkah, posterior, seed, percubaan) dengan min(r, 1 − r) ≥ r_lo, 32 rantai ialah rantai Markov dua keadaan pegun yang bebas, dengan marginal r dan ρ ∈ [0, ρ_dom]. Di bawah andaian ini, P(tolak palsu) ≤ U_DP ≤ u_eff bagi setiap ujian, dan FWER ≤ m·u_eff = 0.01. Kesetaraan dengan τ ≤ 2.33 hanya bagi Markov dua keadaan."*
2. **Ulangan (baris 33 dan 43).** *"Langkah inconclusive diulang sekali sahaja (cap = 1) dengan N = 3,200 yang sama dan seed rantai baharu yang ditentukan oleh (seed, t, percubaan). Jika masih inconclusive: henti. m = 48 × 3 × 300 × 2 = 86,400; u_eff = 1.157e-7."*
3. **Pensijilan (baris 23).** *"Had selang: bagi grid r ≥ 3,000 titik log dalam [r_lo, .5], termasuk r = .025 dan r_deg = 1 − (α\*/2)^(1/32), U(r) ≤ P_a(K ≤ L(b)) + P_b(K ≥ H(a)) untuk setiap selang [a, b]. Semak bahawa setiap set tolak ialah dua ekor bersambung dan ambang tidak menurun pada sub-titik. ρ ∈ {0, .05, …, .4}, pembundaran ke atas direkod."*
4. **Margin (baris 24).** Pilih satu, sebelum run, berdasarkan DP sahaja: (a) **r_lo = 1e-3** (disyorkan; margin 5.4× pada ρ = .4, lulus hingga ρ = .44), atau (b) kekal r_lo = 3e-4 dengan ayat: *"margin 1.64× pada ρ = .4; ρ = .42 gagal; r_lo minimum 2.98e-4."* Fallback tertib penuh: *"jika gagal: ρ_dom = .35, kemudian .3; jika .3 gagal, `g4_0_rule_fail`."*
5. **Angka basi (§0 baris 8).** Ganti dengan jadual §1(d) laporan ini, dengan nota bahawa nilai v3 adalah pada u = 2.31e-7 dan grid kasar.
6. **L4a (baris 19).** *"L4a: (i) kegigihan per posterior: tandakan posterior yang berada dalam τ̂ ∈ (3, 4] atau OOD dalam ≥ 20% langkah, dengan r dilaporkan; (ii) kiraan agregat dibandingkan dengan taburan τ̂ P48 yang dibekukan sebelum run. Amaran sahaja; tidak menukar verdict."*
7. **Nilai beku (baris 31–32, 42).** Tulis nilai seed null/kanari/trajektori; margin Lm (nombor atau formula); definisi "dikesan" bagi η\*; sama ada LOO kekal untuk D dan G; dan ayat *"3/3 seed bukan anggaran kuasa"*.
8. **Senarai stage dan verdict (§6).** Senaraikan setiap stage, input, kriteria dan cabang verdict. Buang "degenerat dalam strata tekanan menolak" daripada `g4_0_rule_fail`, atau jelaskan.
9. **Kebersihan.** Satu nama u (u_eff). Kemas kini baris 45: slicing telah dibaiki dalam working tree; rujuk SHA selepas commit. Tulis ρ ∈ [0, .4], bukan ρ ≤ .4.

**SATU tindakan seterusnya — repair the measurement:** tulis v5 dengan 9 pembetulan teks di atas. Kemudian commit skrip DP had selang dan ujian parity DP↔kernel (set tolak per K pada r grid) ke dalam repo sebagai stage G4-0 beku. Jangan jalankan G4-0, ubah kod beku, atau bekukan 50a sebelum v5 disemak secara ringkas (hanya teks; tiada pengiraan baharu diperlukan kerana DP di sini sudah lulus).

---

## 7. Rekod pengiraan

Semua skrip dalam scratchpad sesi: `C:\Users\MUHAMA~1\AppData\Local\Temp\claude\f923afe8f7ff3cb5\e10ef8fd-21f3-4ebc-8f76-b0d511baf489\scratchpad\v4\`. Dijalankan dari `projects/word-energy` dengan `.venv/Scripts/python`.

| Job | Di mana | SHA | Masa | Kos |
|---|---|---|---|---|
| `probe.py` (ρ = .4, 120 titik r dekat r_lo) | laptop, 1 proses | — | 2.5 s | USD 0 |
| `l4a_mc.py` (τ̂ MC, 18 sel × 4,000) | laptop, 1 proses | — | 1.6 s | USD 0 |
| `modal_dp_cert.py` smoke (n_r = 40) | Modal CPU, 2 teras, 2 GiB, tiada GPU | skrip `7778eb40…d34c`; `dp_core.py` `e3e41ad0…dbd0`; `g4_vec.py` `6c30e71d…e2c0` (disemak di jauh) | 6.2 s | anggaran ≤ USD 0.001 + permulaan |
| `modal_dp_cert.py` utama (n_r = 3,000 → 3,010 titik, 14 ρ) | Modal CPU, sama | sama; output `dp_cert.json` sha256 `1c071fc8…c0069c` | 336 s (dinding 344 s) | unjuran sebelum run ≤ USD 0.083 (had USD 0.30); had atas sebenar 336 s × 3 × harga senarai = **USD 0.031** |

Jumlah Modal: ≈ USD 0.01 nominal, **≤ USD 0.04** had atas (termasuk anggaran permulaan bekas dan bina imej). Ini anggaran, bukan invois. Skrip Modal menyemak: tiada GPU kelihatan, SHA fail yang dihantar sama dengan fail tempatan, bajet masa dalaman (780 s), dan unjuran kos ≤ had sebelum pelancaran. Kedua-dua app Modal tamat sendiri (`ap-WjsDm5pJzTIIVpsC2aNxEA`, `ap-OqIBjcHd1OlLOQkXUuK7H8`). Tiada proses latar belakang tempatan tinggal.
