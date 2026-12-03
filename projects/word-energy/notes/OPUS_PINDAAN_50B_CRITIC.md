# Kritik Opus: DRAF Pindaan 50b (kriteria stage `control`, G4-0)

Tarikh: 3 Disember 2026. Pengkritik: Opus (bebas). Branch `sense-mechanism-gate`, HEAD `c3e3e17` (working tree kotor; draf belum dikomit).
Skop: `notes/PINDAAN_50B_DRAF.md` disemak terhadap Pindaan 50a (`notes/SENSE_MECHANISM_GATE_PROTOCOL.md` §2, §6, §7, §8, §9), `scripts/g4_0_core.py`, `scripts/run_g4_0a.py`, `scripts/modal_g4_0a.py`, `scripts/g4_vec.py`, `scripts/run_p41.py`, `scripts/run_p43.py`, `scripts/fast_pt.py`, dan artifak `.p41_results.json`, `.p43_results.json` (serta `.p46_results.json`, `.p47_results.json`; lihat §1.5).

Tiada stage G4-0 dijalankan. Tiada sampling baharu. Tiada kunci `[501, …]` digunakan. Tiada Modal, GPU atau extro-sim. Tiada data SemCor, holdout, PW-EVAL atau `eval_*` dibuka. Satu-satunya pengiraan ialah analisis ringkas ke atas JSON yang sudah direkod (beberapa saat, `OMP_NUM_THREADS=2`) dan satu fail Lean.

Tag: **[Ukur]** = dikira daripada fail/kod yang ada; **[Lean]** = disemak kernel Lean; **[Inferens]** = penaakulan atau anggaran dengan andaian yang dinyatakan.

---

## Ringkasan

- **Skor reka bentuk: 6/10.** Draf ini membetulkan dua jurang sebenar dalam 50a dan jujur tentang hadnya. Tetapi ia salah mentafsir apa yang dibuat oleh gate langkah G4, tidak disambungkan kepada `decide_g4_0`, ada jurang provenance dan kos, dan tidak mendedahkan bahawa hasilnya sudah hampir boleh diramal daripada data yang sudah dilihat.
- **Blocker (5):** B1 tafsiran "gate tidak meluluskan" salah; B2 fail-closed tidak disambungkan ke `decide_g4_0`; B3 fail input tidak di-hash dalam `manifest`; B4 susun atur dan had kos `control` tidak dibekukan; B5 P46 tidak didedahkan dan ramalan tidak dinyatakan.
- **Tindakan seterusnya:** tulis semula draf sebagai v2 dengan teks pengganti B1–B5 (§5), tambah perubahan kod dan ujian negatif yang disebut di situ, kemudian semakan semula pendek. Tiada run.

---

## 1. Kritik eksperimen

### 1.1 Adakah pindaan ini perlu? Ya.

- [Ukur] 50a §2 menyatakan Rule A dan sijil DP hanya meliputi N = 3,200. 50a §6(a) meminta "0/80 CF ditolak secara statistik" pada artifak N = 32,000. Tiada ujian beku untuk N itu. Jurang 1 dalam draf adalah betul.
- [Ukur] 50a §8 mentakrifkan "flagged" kanari sebagai ralat ≥ .02, degenerat, minoriti < 5, τ̂ > 4 atau R-hat tidak finit. Takrif ini tiada "penolakan statistik", tetapi §6(b) meminta kiraan itu diasingkan. Jurang 2 juga betul.

### 1.2 (a) menjadi deskriptif: adakah ini melemahkan 50a?

- [Ukur] Di bawah sebarang bacaan munasabah, 50a §6(a) sudah pasti lulus pada artifak yang telah dilihat:
  - OLD T1: min 0.549–0.714 lawan oracle 0.409 (20/20 ralat ≥ .02).
  - OLD T2: min 0.109–0.183 lawan oracle 0.0263 (20/20).
  - CF: |z| maks 2.34 (P43). Tiada peraturan munasabah akan menolaknya.
- [Inferens] Jadi kriteria (a) yang lama tidak mempunyai kandungan bukti. Menjadikannya deskriptif hanya melemahkan 50a secara nama sahaja, dan ia lebih jujur. **Bukan blocker.** Peraturan "fail hilang atau hash berbeza → `g4_0_invalid`" boleh diterima sebagai peraturan provenance, tetapi ia belum dilaksanakan (lihat B3).

### 1.3 Takrif "ditandakan" dan risiko lulus secara kosong (vacuous)

- [Ukur] Dalam `read_posterior` dan `rule_A`, label bukan "tested tanpa penolakan" termasuk OOD (τ̂ > 4), unresolved (minoriti < 5, atau degenerat dengan λ > 7 dan p_deg ≥ α\*) dan penolakan (p < 2.0×10⁻⁷). Butiran "degenerat λ > 7" dalam draf adalah lebihan: ia sentiasa sudah jatuh dalam "penolakan" atau "unresolved". Tidak berbahaya.
- Adakah gate yang menandakan semua perkara akan lulus secara kosong? **Tidak.** Lengan CF (≤ 4/80) menghalang gate yang menandakan segala-galanya. Jadi kawalan ini tidak kosong dalam erti kata remeh.
- Tetapi untuk OLD, hampir semua tanda akan datang daripada OOD (τ̂ > 4), bukan daripada ujian statistik (§1.4). Maka yang diuji ialah **penapis mixing**, bukan **pengesan bias**. Draf mengakui ini dalam "Tafsiran" dan "Had", dan itu betul.
- **Masalah sebenar (B1):** dalam `step_decision` [Ukur `g4_0_core.py:59-70`], satu langkah hanya berhenti jika:
  - ada penolakan, atau
  - ada degenerat λ > 7, atau
  - ≥ 3 daripada 48 posterior tidak teruji.

  Satu atau dua posterior OOD dalam satu langkah tetap memberi `update`. Dalam `hybrid()`, `r_hat = x.mean()` digunakan untuk **semua** 48 posterior, termasuk yang OOD [Ukur `modal_g4_0a.py:181-182`]. Jadi ayat draf "gate G4 tidak meluluskan sampler tanpa CF pada dua sasaran ini" adalah **salah** pada peringkat langkah. Label per posterior bukan keputusan gate. Bacaan OLD yang OOD pada satu posterior akan diterima dan min biasnya masuk ke dalam gradien. Penghalang sebenar ialah L1 (D/G/Lm).

### 1.4 Kuasa Rule A pada N = 3,200 terhadap bias OLD yang diketahui (hanya artifak N = 32,000 dan analitik)

Ambang dua hujung pada α\* = 2.0×10⁻⁷ ialah z = 5.199. Dengan τ_max = 4, sd_A = √(4 r(1 − r)/3200). Semua empat sasaran berada dalam cabang normal (λ_A ≥ 20; T2 hampir sempadan, λ_A = 21.1). [Ukur]

| Sasaran | r | sd_A | \|m − r\| minimum untuk ditolak | Bias OLD (N = 32,000; 20 + 5 run) | τ̂ OLD pada N = 32,000 |
|---|---|---|---|---|---|
| T1 | .4092 | .01738 | .0904 | +.14 hingga +.30 | 115–190 |
| T2 | .0263 | .00566 | .0294 | +.083 hingga +.156 | 93–203 |
| T3 | .1845 | .01371 | .0713 | +.021 hingga +.069 | 10–44 |
| C0 | .6915 | .01633 | .0849 | ≈ 0 | 1.0–1.8 |

- [Ukur] **Jika diuji**, bias OLD pada T1 dan T2 melebihi ambang. Ujian statistik akan menolaknya.
- [Inferens] **Tetapi hampir pasti ia tidak diuji.** Andaikan proses pegun dengan autokovarians tidak negatif dan tidak menaik. Maka Var(min n sampel) tidak menaik dengan n, kerana jarak |i − j| antara pasangan sampel menjadi lebih besar secara stokastik apabila n bertambah. Akibatnya τ₁₀₀ ≥ τ₁₀₀₀/10:
  - T1: τ₁₀₀ ≥ 11.5
  - T2: τ₁₀₀ ≥ 9.3

  Gunakan anggaran min-rantai Gaussian, τ̂ ≈ τ₁₀₀ · χ²₃₁/31. Maka P(τ̂ ≤ 4) ≲ 2.8×10⁻⁴ (T1) dan ≲ 2.4×10⁻³ (T2). P(≥ 3/20 tidak ditandakan) ≲ 2.4×10⁻⁸ (T1) dan ≲ 1.5×10⁻⁵ (T2); sempadan union C(20,3)q³ disemak dalam Lean, §4.
- **Ramalan:** OLD T1/T2 ditandakan 20/20, hampir semuanya OOD. Kiraan (i) "penolakan statistik" ≈ 0. Warm 50 dengan `hinton_init` yang tidak pegun hanya menambah serakan antara rantai, jadi OOD menjadi lebih mungkin.
- Andaian yang mungkin gagal: autokovarians negatif (contohnya kesan swap PT), atau satu mod tersekat yang dikongsi semua rantai. Mod dikongsi akan memberi serakan antara rantai yang rendah, jadi τ̂ rendah walaupun bias besar. Ini kes bahaya sebenar untuk gate (lihat §2).
- **T3 ialah sel yang paling bermaklumat.** [Ukur/Inferens] Bias OLD T3 (purata +.042, z_A ≈ 3.1) **di bawah** ambang .0713. Sempadan τ₁₀₀ ≥ 1.04–4.4 tidak menjamin OOD. Jadi Rule A berkemungkinan **mengesahkan** sebahagian bacaan T3 OLD yang berbias. Draf menjadikan T3 "laporan sahaja". Itu wajar, tetapi ramalan ini patut dinyatakan dahulu (lihat cadangan N2).
- [Ukur] Rujukan untuk "bias kecil tetapi mixing baik": P41 lengan E (init pegun, tanpa CF) memberi bias T2 −.0008 hingga −.0034 pada τ ≈ 1–1.5, iaitu |z_A| ≤ 0.6. Rule A pada N = 3,200 langsung tiada kuasa terhadap bias sebesar ini. Stage `power` (sel Markov) ialah tempat yang betul untuk menyatakan perkara ini. Kanari tidak boleh menunjukkannya.

### 1.5 Kebarangkalian kegagalan palsu lengan CF (≤ 4/80)

- [Ukur, penting] **Rejim ini sudah dijalankan.** P46 set H lengan M3 ialah PT+CF dengan θ P40 seed 17 yang dibina semula, sasaran T1/T2/T3/C0, warm 50, 100 segmen, C = 32 (N = 3,200), 20 kunci setiap sasaran. Kuncinya `(46, …)`, bukan `[501, …]`.
  - P47 menunjukkan `pt_cf_cached` bitwise sama dengan `pt_cf` (116/116).
  - Saya mengira label Rule A daripada `mean`/`ess` yang direkod. Formula `chain_stats` sama dengan `chain_stats_batch`, dan tiada baris degenerat.
  - Hasil: **80/80 `tested`, 0 penolakan, τ̂ maks 1.95 (median 1.00–1.14), |z| maks 3.66.**
  - SHA-256 `.p46_results.json`: `e037cdae8bac9bb8b40fe47c424bf7f674c53c34cf7e44d32c581b77ee534c96`.
- Draf menyatakan "kanari belum pernah dijalankan pada rejim ini". Ini **tidak betul untuk lengan CF**. Ia hanya betul untuk lengan OLD.
- [Inferens] Gunakan model χ²₃₁ dengan τ = 2 (melebihi semua τ̂ yang dilihat):
  - q = P(τ̂ > 4) ≈ 7.8×10⁻⁴.
  - P(≥ 5/80) ≈ 6.6×10⁻⁹.
  - Penolakan palsu memerlukan |z_sebenar| ≳ 10.4/√τ, jadi boleh diabaikan.
- [Lean] Sempadan union: P(≥ 5 daripada 80) ≤ C(80,5) q⁵. Ini ≤ 2.5×10⁻⁸ jika q ≤ 10⁻³, dan ≤ 2.5×10⁻³ jika q ≤ 10⁻².
- [Ukur] Tanpa model, 0/80 hanya memberi had atas 95% Clopper-Pearson q ≤ .0368. Ini membawa kepada P(≥ 5/80) ≤ .17. Jadi jaminan yang kuat bergantung pada model χ² [Inferens].
- **Kesimpulan:** kriteria CF hampir pasti lulus jika pelaksanaan sama dengan P46/P47. Ia berfungsi sebagai ujian regresi pelaksanaan (imej Modal, pin, `pt_cf_cached`, `read_posterior`), bukan ujian kalibrasi baharu.

### 1.6 Pengekodan kunci

- [Ukur] `[501, 6, target, arm, key]`, dengan `key(501)` dilipat berturut-turut, `SeedSequence` senarai yang sama, dan `cf_rng` = senarai + [7]. Ini sepadan dengan corak `_sample` hibrid (`modal_g4_0a.py:35-38`).
- Elemen kedua (6) tidak bertembung dengan 2, 3, 4, 5, 7, 8 atau 9 dalam 50a, sama ada untuk `fold_in` mahupun `SeedSequence`.
- Kod sasaran C0 = 0, T1 = 1, T2 = 2, T3 = 3 sepadan dengan elemen pertama tuple `run_p41.targets`.
- Lengan OLD dan CF tidak berpasangan (arm dalam laluan). Ini boleh diterima.
- **Kurang:** pemetaan ID `make_id` tidak dinyatakan (dimasukkan dalam B2).

### 1.7 Provenance

- [Ukur] `HASHED` dalam `run_g4_0a.py:24-26` **tidak** mengandungi:
  - `scripts/run_p41.py` (`reconstruct`, `targets`), yang dihantar ke imej Modal;
  - `.p40_results.json` (input `reconstruct`);
  - `.p41_results.json`, `.p43_results.json` (artifak (a));
  - `.p46_results.json` (jika dirujuk).

  Peraturan "hash berbeza → invalid" dalam draf tidak mempunyai pelaksanaan. → **B3.**
- [Ukur] Hash dalam draf sepadan dengan fail sekarang: `.p41` `5dd3b472…a7f`, `.p43` `299d461a…830`.

### 1.8 Fail-closed dan konsistensi dengan `decide_g4_0`

- [Ukur] `decide_g4_0` hanya membaca `ctl['passed']` (bool) dan `ctl['status']`. Jika `status != 'ok'` atau `passed` bukan True, keputusannya `g4_0_controls_fail` (`g4_0_core.py:201-205`).
- Akibatnya, jika stage `control` menulis `status='fail'` kerana baris hilang, NaN atau kunci berganda, verdict menjadi **`g4_0_controls_fail`, bukan `g4_0_invalid`** seperti yang diminta draf. Kiraan tidak disemak semula, dan bilangan baris tidak disemak.
- Nota: status di luar `('ok', 'fail', 'paused_cost')` sudah menjadi `g4_0_invalid` dalam gelung awal. Jadi menulis `status='invalid'` untuk masalah skema sudah berfungsi dengan kod sekarang, tetapi draf tidak menyatakannya.
- Exception daripada `read_posterior` (trace bukan binari atau bentuk salah) tidak boleh dikira sebagai "ditandakan". Jika ia dikira begitu, lengan OLD yang ranap akan "lulus". → **B2.**
- Susunan verdict draf (`invalid → rule_fail → controls_fail → envelope_fail`) konsisten dengan 50a §7.

### 1.9 Kos

- [Ukur] 160 × 2.0–2.45 s × `RATE_UPPER` 5.262×10⁻⁵ = USD 0.017–0.021. Draf betul untuk masa sampling sahaja.
- [Inferens] Modal membilkan seluruh hayat bekas: mula, import JAX dan kompilasi (≈ 3.7–7.2 s bagi setiap struktur). Kos sebenar bergantung pada susun atur:
  - 160 bekas × ~30 s ≈ USD 0.25, iaitu 5× rizab 0.05;
  - 4–8 bekas ≈ USD 0.03–0.05.
- Rizab USD 0.05 hanya dilindungi oleh pengawal kos lengan hibrid (`cost_projection`). Tiada pengawal untuk `control` sendiri: tiada had masa job, tiada semakan sebelum hantar dan tiada sempadan kes terburuk. → **B4.**
- Persoalan ladder cache (`cached_classical`) juga tidak dinyatakan. Smoke menunjukkan dengan/tanpa cache sama bitwise, jadi ini hanya isu spesifikasi.

---

## 2. Kritik hipotesis

**Hipotesis yang diuji (secara tersirat):** "Gate G4 (Rule A + label) tidak mengesahkan sampler rosak yang diketahui, dan mengesahkan sampler yang baik."

**Jika lulus**, ia menunjukkan [Inferens]:
1. Pada T1/T2 (dipilih post-hoc kerana sukar), label Rule A tidak mengesahkan bacaan PT tanpa CF. Ini hampir pasti melalui τ̂ > 4, iaitu diagnostik mixing.
2. Pada empat posterior, PT+CF M3 dalam imej Modal memberi bacaan yang disahkan. Ini mengulangi P46.

Ia **tidak** menunjukkan:
- bahawa ujian statistik Rule A mengesan bias (ramalan: (i) ≈ 0);
- bahawa gate langkah menghalang update berbias (1–2 OOD setiap langkah tetap `update`);
- bahawa gate mengesan sampler yang **berbias tetapi kelihatan bercampur baik**, contohnya mod tersekat yang dikongsi semua rantai, atau bias kecil seperti P41-E;
- apa-apa tentang posterior lain.

**Jika gagal:**
- *OLD tidak ditandakan ≥ 3/20.* Ini bercanggah dengan ramalan τ₁₀₀ ≥ 9 dan merupakan hasil yang **paling bermaklumat**. Ia bermaksud OLD pada warm 50 / 100 segmen menghasilkan τ̂ ≤ 4 walaupun berbias, iaitu bias dengan serakan antara rantai yang rendah. Itulah mod kegagalan yang tidak dapat dilihat oleh penapis OOD. Jika |m − r| < ambang, Rule A juga akan meluluskannya.
- *CF ditandakan ≥ 5/80.* Ini bercanggah dengan P46 (80/80 tested). Ia menunjuk kepada regresi pelaksanaan atau imej (pin, `cached_classical`, pembinaan semula θ), bukan kepada sifat sampler. Ia mesti disiasat, bukan ditafsir semula.

**Pesaing terkecil:** "Gate ini ialah penapis mixing (τ̂), bukan pengesan bias." Kanari tidak boleh membezakan pesaing ini daripada hipotesis asal. Pemisahan kiraan (i)/(ii) dan stage `power` boleh melakukannya secara separa. Bukti yang akan mengubah kesimpulan ialah sampler berbias dengan τ̂ ≤ 4 yang ditolak oleh Rule A. T3 OLD mungkin memberi contoh yang **bertentangan** (bias +.042 di bawah ambang .071).

---

## 3. Adakah ada kriteria yang lebih baik?

- Takrif per posterior (Rule A) lebih sesuai daripada takrif §8 (ralat oracle ≥ .02) untuk soalan "adakah gate menangkapnya". Saya bersetuju dengan pilihan draf.
- Kriteria lulus/gagal boleh kekal. Kebarangkalian gagal palsu sangat rendah (§1.4, §1.5), dan itu sifat yang baik untuk kawalan wajib.
- Nilai tambah yang sebenar datang daripada tiga perubahan tanpa kos tambahan:
  1. **Tafsiran per langkah** (B1). Nyatakan bahawa OOD tunggal tidak menghentikan langkah.
  2. **Ramalan dinyatakan sebelum run** (B5). Kemudian kegagalan OLD (τ̂ ≤ 4) dilaporkan sebagai penemuan tentang penapis, bukan sebagai kebetulan.
  3. **Sel T3 sebagai bacaan deskriptif berdaftar** (N2). Kira berapa run T3 OLD yang "tested tanpa penolakan" dengan |m − r| ≥ .02, iaitu "bias yang disahkan oleh Rule A". Ini satu-satunya sel yang boleh menunjukkan jurang kuasa pada sampler sebenar.
- Kriteria yang menuntut "penolakan statistik ≥ 18/20" untuk OLD **tidak** disyorkan. Ia hampir pasti gagal kerana OOD, dan itu menukar kawalan kepada ujian yang diketahui akan gagal.

---

## 4. Lean

**Tuntutan yang boleh diformalkan:** Ambil n run bebas. Run i ditandakan dengan kebarangkalian q_i ∈ [0, 1], dan q_i ≤ q_max. Maka P(sekurang-kurangnya k ditandakan) ≤ C(n, k) · q_maxᵏ. Ini digunakan untuk lengan CF (n = 80, k = 5) dan lengan OLD (n = 20, k = 3, dengan "tidak ditandakan" sebagai peristiwa).

- Fail: `C:\Users\MUHAMA~1\AppData\Local\Temp\claude\f923afe8f7ff3cb5\e10ef8fd-21f3-4ebc-8f76-b0d511baf489\scratchpad\P50bCritic.lean`.
  - SHA-256 `1bda3e628ec850ce059fb8af62b43db64c334e2ac106e6eab5a3afb82bfd5a29`.
  - Ia berada dalam scratchpad (tidak kekal). Cadangan: salin ke `theory/P50bCritic.lean` jika rekod kekal diperlukan.
- Model: ruang terhingga `Fin n → Bool` dengan berat hasil darab rasional, mengikut gaya `P50aCritic.lean`. Teori ukuran Mathlib tidak dibina dalam `theory/`.
- Deklarasi utama [Lean]:
  ```
  P50bCritic.at_least_k_le : ∀ {n : ℕ} (q : Fin n → ℚ) (qmax : ℚ),
    (∀ i, 0 ≤ q i) → (∀ i, q i ≤ 1) → (∀ i, q i ≤ qmax) →
    ∀ k, (∑ x, if k ≤ #(succ x) then wt q x else 0) ≤ ↑(n.choose k) * qmax ^ k
  ```
  Lema sokongan:
  - `sum_wt`: jumlah berat = 1;
  - `sum_wt_subset`: P(semua dalam S ditandakan) = ∏_{i∈S} q_i;
  - `wt_nonneg`.

  Akibat berangka:
  - `cf_arm_q_1e3`: C(80,5)·10⁻¹⁵ ≤ 1/40,000,000;
  - `cf_arm_q_1e2`: C(80,5)·10⁻¹⁰ ≤ 1/400;
  - `old_arm_q`: C(20,3)·(3/1000)³ ≤ 31/1,000,000.
- Arahan: `lake env lean <fail>` dari `projects/word-energy/theory`. Toolchain `leanprover/lean4:v4.36.0`, Mathlib terpin dalam `lake-manifest.json`. Exit 0. Hanya amaran nama usang, tiada `sorry`.
- Audit aksiom (`#print axioms`, probe berasingan): keempat-empat teorem bergantung hanya pada `[propext, Classical.choice, Quot.sound]` (standard).
- Status: **teorem disemak kernel di bawah andaian yang dinyatakan.**
- **Yang tidak dibuktikan:**
  - nilai q, iaitu model χ²₃₁ dan andaian pegun;
  - tuntutan monoton τ₁₀₀ ≥ τ₁₀₀₀/10 (boleh diformalkan, tetapi tidak dibuat kerana had masa; kekal [Inferens]);
  - kebebasan antara run, yang benar secara reka bentuk kerana kunci berbeza dan θ tetap;
  - tingkah laku sampler atau pelaksanaan.

---

## 5. Blocker dan teks pengganti tepat

**B1 (tafsiran salah tentang gate).** Gantikan perenggan "**Tafsiran yang dibenarkan.**" dengan:

> **Tafsiran yang dibenarkan.** Lulus bermaksud: pada T1 dan T2, label Rule A (`read_posterior`) tidak mengesahkan bacaan sampler tanpa CF, dan pada T1, T2, T3 dan C0 bacaan PT+CF M3 disahkan. Ia **tidak** bermaksud gate langkah G4 menghalang update. `step_decision` hanya berhenti jika ada penolakan (p < α\*), degenerat λ > 7, atau ≥ 3/48 posterior tidak teruji. Satu atau dua posterior OOD atau unresolved dalam satu langkah tetap memberi `update`, dan min bacaannya digunakan dalam gradien. Perlindungan terhadap bias pada minoriti posterior ialah L1 (D/G/Lm), bukan kanari ini. Kanari juga tidak menunjukkan bahawa Rule A mengesan bias secara statistik, melainkan kiraan (i) sendiri menunjukkannya. Ramalan [Inferens] ialah (i) ≈ 0 pada T1 dan T2 kerana τ̂ > 4 hampir pasti.

**B2 (fail-closed tidak disambungkan).** Gantikan butir "Denominator tetap 20 setiap sel. …" dengan:

> - Denominator tetap: 8 sel (4 sasaran × 2 lengan) × 20 kunci = 160 baris. ID setiap baris: `make_id('control', 'canary', arm=arm, rep=key, posterior=target)`.
> - Stage `control` menulis `status='ok'` hanya jika semua syarat ini dipenuhi:
>   - 160 baris lengkap dengan ID unik;
>   - setiap `read_posterior` selesai tanpa exception;
>   - setiap nilai p dan τ̂ yang digunakan adalah finit;
>   - oracle remote berbeza daripada oracle F1 ≤ 10⁻¹⁰;
>   - hash artifak (a) sepadan.
>
>   Jika mana-mana syarat gagal, ia menulis `status='invalid'`, dan `decide_g4_0` sedia ada memetakannya kepada `g4_0_invalid`. Exception, NaN atau baris hilang **tidak pernah** dikira sebagai "ditandakan".
> - Rekod mengandungi `n_rows` dan `counts[target][arm] = {flag, reject, flag_no_reject, err02}` (integer).
> - `decide_g4_0` dipinda sebelum `manifest`, dengan ujian negatif:
>   - `n_rows != 160`, kiraan bukan integer atau di luar [0, 20], atau `passed` yang tidak sama dengan nilai yang dikira semula daripada `counts` → `g4_0_invalid`;
>   - `passed is False` → `g4_0_controls_fail`.
> - Jika kriteria gagal: `g4_0_controls_fail`. Nombor tidak diubah dan tiada run semula.

**B3 (provenance).** Tambah butir dalam §3 Pelaksanaan:

> - Sebelum `manifest`, tambah ke `HASHED` (`scripts/run_g4_0a.py`): `scripts/run_p41.py`, `.p40_results.json`, `.p41_results.json`, `.p43_results.json`, `.p46_results.json`. `manifest` gagal jika hash `.p41_results.json` ≠ `5dd3b4729fc70cd7d5aaf89e32cbef35fdffc53c6d7c0837e65b46f0b1930a7f` atau hash `.p43_results.json` ≠ `299d461a17cb1a24c5c9fd0536340c6603a07166df8881db4579efb0c423b830`. θ dibina semula secara lokal (F1) dan dihantar ke Modal seperti lengan hibrid.

**B4 (kos dan susun atur).** Gantikan butir pertama §3 dengan:

> - Modal CPU, susun atur beku: 4 job, satu bagi setiap sasaran. Setiap job menjalankan 40 bacaan (2 lengan × 20 kunci) secara berurutan dalam satu proses, di dalam satu blok `with cached_classical():`. Tetapan: `cpu=1.0, memory=2048, retries=0, timeout=230, max_containers=4`.
> - Kes terburuk: 4 × 230 s × `RATE_UPPER` = USD 0.048, dalam rizab USD 0.05.
> - Sebelum dihantar: jika kos had atas Modal CPU 50a sejak `manifest` + 0.048 > 4.0, atau kumulatif projek + 0.048 > 9.50, keputusannya `paused_cost`.
> - Job yang tamat masa atau ranap: `g4_0_invalid` (gangguan infrastruktur mengikut 50a §7: kunci yang sama sahaja).
> - Saat dibilkan (termasuk mula bekas dan kompilasi) direkod.
> - Anggaran [Inferens]: USD 0.02–0.04 had atas.

**B5 (pendedahan dan ramalan).** Gantikan butir kedua "Had" dengan:

> - Ramalan sebelum run [Inferens, daripada artifak yang sudah dilihat]:
>   1. Lengan dengan CF pada rejim ini **sudah diukur** dalam P46 set H lengan M3: θ, sasaran, setting dan N yang sama, kunci `(46, …)` berbeza, dan `pt_cf` = `pt_cf_cached` bitwise (P47). Label Rule A daripada min/ESS yang direkod ialah 80/80 `tested`, 0 penolakan, τ̂ maks 1.95.
>   2. Untuk lengan tanpa CF, τ̂ pada N = 32,000 ialah 93–203 (T1/T2, 25 run). Dengan andaian autokovarians tidak negatif dan tidak menaik, τ pada 100 segmen ≥ 9.3. Jadi OOD hampir pasti, dan kiraan (i) dijangka ≈ 0. Pada T3, bias purata +.042 berada di bawah ambang penolakan .071, dan OOD tidak dijamin.
>
>   Oleh itu kanari ini terutamanya ujian regresi pelaksanaan (imej Modal, `pt_cf_cached`, `read_posterior`) dan ujian penapis τ̂, bukan ujian kuasa. `g4_0_controls_fail` dijangka hanya jika pelaksanaan berbeza daripada P46/P47, atau jika OLD menghasilkan τ̂ ≤ 4. Kes kedua mesti dilaporkan sebagai penemuan tentang penapis OOD.

---

## 6. Bukan blocker (cadangan)

- **N1.** Tambah had per sasaran untuk lengan CF (≤ 2/20 setiap sasaran) di samping ≤ 4/80. Ini menghalang empat tanda tertumpu pada satu sasaran. Kosnya hampir sifar dari segi kuasa (§1.5).
- **N2.** Bacaan deskriptif berdaftar untuk T3 OLD: bilangan run "tested tanpa penolakan" dengan |m − r| ≥ .02, dilabel "bias disahkan oleh Rule A". Tidak mengubah verdict, tetapi wajib dalam bahagian had laporan akhir.
- **N3.** Pertimbangkan untuk menjalankan `control` **sebelum** `traj` (selepas `smoke`). Kawalan positif yang gagal akan menjimatkan bajet hibrid. Ini memerlukan pindaan susunan stage dalam 50a §7 dan pengendalian `traj` yang tiada dalam `decide_g4_0`. Ia keputusan pengguna, bukan syarat.
- **N4.** Nyatakan bahawa takrif "flagged" dalam 50a §8 (Terra) digantikan untuk verdict kanari dan dikekalkan sebagai kiraan (iii) deskriptif. Draf sudah hampir menyatakannya.

---

## 7. Skor

**6/10** untuk reka bentuk draf (bukan untuk sebarang hasil).

- (+) Dua jurang spesifikasi yang sebenar dikenal pasti dengan betul.
- (+) Takrif Rule A untuk "ditandakan" adalah pilihan yang tepat.
- (+) Kebarangkalian kegagalan palsu rendah, dan kunci konsisten.
- (+) Had dan alternatif dinyatakan dengan jujur.
- (−) Tafsiran gate salah pada peringkat langkah (B1).
- (−) Fail-closed hanya wujud dalam teks (B2).
- (−) Provenance dan kos tidak dilaksanakan (B3, B4).
- (−) Data P46 yang sudah meramal separuh hasil tidak didedahkan (B5).

Selepas B1–B5 diselesaikan, saya jangka 8.5–9/10. Hadnya ialah sifat kawalan itu sendiri: ia hanya menguji penapis mixing pada dua posterior post-hoc.

---

## 8. Satu tindakan seterusnya (terhad)

**Baiki pengukuran (spesifikasi sahaja):**

1. Tulis `notes/PINDAAN_50B_DRAF_V2.md` dengan teks pengganti B1–B5 secara verbatim.
2. Laksanakan dan uji (ujian negatif, tanpa run) perubahan berikut, sebelum `manifest`:
   - perubahan `decide_g4_0` (B2);
   - penambahan `HASHED` (B3);
   - fungsi `control` dengan susun atur B4.
3. Hantar v2 untuk semakan semula pendek.

Tiada stage G4-0, tiada kanari dan tiada Modal sehingga v2 dibekukan dan pengguna meluluskan kos `control` secara berasingan.
