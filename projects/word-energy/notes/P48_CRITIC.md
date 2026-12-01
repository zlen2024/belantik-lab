# P48 critic: `p48_invalid` dalam latihan hibrid IB2 T = 100 (PT+CF M3)

Tarikh: 2026-12-02. Spec P48 `cef9e27` (Pindaan 48/48a/48b/48c), keputusan `6387009`, HEAD semasa semakan `338203d`. MLflow P48 `2779509f245141e69c700ff1cf1f029e`.

Skop: CPU tempatan sahaja. Tiada Modal, extro-sim, cloud atau hardware. Hanya `pw4_center` dan `pw4_cues` dibaca (`load_pw4` → `keys_read = ['pw4_center', 'pw4_cues']`). Tiada SemCor (termasuk 70 fail outer-reserved), holdout, PW-EVAL atau `eval_*`. Protocol beku, `run_p48.py`, `modal_p48.py`, `run_p48_local.py` dan artifak P48 **tidak diubah**. Semua diagnostik di bawah **eksploratori dan post hoc**; ia **tidak** mengubah verdict `p48_invalid`.

Tag: **[Ukur]** = dikira di sini atau dibaca daripada artifak; **[Lean]** = disemak kernel Lean; **[Inferens]** = tafsiran.

Skrip diagnostik disimpan di scratchpad sesi (tidak di-commit): `a1.py` (kalibrasi baris), `a2.py` (null simulasi penganggar), `a3.py` (struktur state, kunci, trace berganda), `a4.py` (trace bitwise Modal/lokal), `a5.py` (replay trajektori), `a6.py`/`a7.py` (kawalan kunci bebas pada 7 baris bermasalah). Fail Lean baharu: `theory/P48Critic.lean` (sha256 `f6cbbf6d…aba620`).

## Ringkasan

1. [Ukur] `p48_invalid` ialah akibat **penganggar**, bukan bias sampler. Di bawah sampler *exact* i.i.d. dengan oracle P48 yang sama, penganggar SE P48 menggagalkan `rows_ok` atau gate |z| ≤ 4.96 dalam **400/400** simulasi. Jangkaan bilangan baris se = 0 ialah 4.1 (kuantil 5–95%: 2–6); P48 memerhati 6.
2. [Ukur] Kawalan kunci bebas (20 kunci M3 bagi setiap satu daripada 7 baris bermasalah): jumlah hit sisi jarang 459 berbanding jangkaan 461.5 (z = −0.12). Baris |z| = 5.44: 364 berbanding 363.85.
3. [Ukur] **Penjelasan dalam `ISING_B_RESULTS.md` perlu dibetulkan.** SE P48 bukan Wald √(p̂(1−p̂)/n). Ia ialah sisihan piawai 32 min rantai / √32, jadi z mengikut kira-kira **t dengan 31 df**. Ekor |z| > 3 sebanyak 0.61% sebahagian besarnya (82/88) datang daripada baris *bukan* ekstrem, dan dijelaskan oleh t₃₁ (P(|t₃₁| > 3) = 0.53%), bukan oleh SE kecil pada kebarangkalian ekstrem.
4. [Ukur] Modal↔lokal, resume Adam, kunci dan kebocoran data: semuanya bersih (bitwise; replay jarak 0.0).
5. [Inferens] Hipotesis "trajektori hibrid kekal pada trajektori exact selama 100 update" **disokong secara deskriptif tetapi belum diuji oleh gate yang sah**. Nisbah kesetiaan purata 0.565 sepadan dengan ramalan hingar sahaja √(1000/ESS) ≈ 0.563.

## A. Kritik eksperimen

### A1. Bagaimana `mean`, `se`, `z` dikira (pemetaan kod)
- [Ukur] `run_r5_thrml.chain_stats(x)` dengan x berbentuk (C = 32, n = 100):
  - `mean` ialah purata semua sampel;
  - `se = std(m, ddof=1)/√32`, dengan m ialah 32 min rantai;
  - ESS ialah batch-means dengan rantai sebagai batch, dihadkan pada 3,200;
  - jika `m.var() = 0`, ESS = 3,200 dan R-hat = 1.0 secara takrif.
- [Ukur] `run_z1gpt.score_z` memberi NaN jika se ≤ 0. `converged` memerlukan `not degenerate` dan z finite.
- [Ukur] `run_p48.rows_ok` memerlukan se > 0. `run_p48_local.main` menghantar `integrity = rows_ok(rows) and complete` kepada `decide`. Inilah punca `p48_invalid`.
- [Inferens] Ralat penerangan: `ISING_B_RESULTS.md` (bahagian P48) menyebut "penganggar Wald (se = √(p̂(1−p̂)/n))". SE sebenar ialah SE min rantai. Kedua-duanya menjadi 0 apabila semua sampel sama, tetapi tabiat ekornya berbeza (lihat A3).
- [Inferens] Ayat "posterior tersebut converge (R-hat ~1, τ ~1)" bagi baris degenerate juga ialah artifak takrif: baris degenerate mendapat R-hat = 1 dan ESS = 3,200 secara automatik, dan `converged = False`. Ia bukan bukti mixing.

### A2. Enam baris se = 0 dan baris |z| = 5.44

| (seed, t, post) | oracle r | λ = 3200·min(r, 1−r) | hit sisi jarang | P(semua sama \| iid) = e^(−λ) lebih kurang |
|---|---|---|---|---|
| (43, 13, 27) | 2.08e-4 | 0.67 | 0 | 0.51 |
| (43, 47, 6) | 3.49e-4 | 1.12 | 0 | 0.33 |
| (17, 50, 45) | 0.99991 | 0.28 | 0 | 0.76 |
| (43, 60, 12) | 0.99990 | 0.31 | 0 | 0.73 |
| (43, 82, 27) | 1.00e-4 | 0.32 | 0 | 0.73 |
| (17, 96, 12) | 0.99932 | 2.18 | 0 | 0.11 |

- [Ukur] Terdapat 10 baris dengan λ < 3, dan 6 daripadanya degenerate. Jumlah Σ[(1−r)^3200 + r^3200] atas 14,400 baris ialah **4.13**.
  - Di bawah Poisson, P(≥ 6) = 0.24.
  - Simulasi penuh penganggar (32 × 100 Bernoulli(oracle), 400 ulangan) memberi purata 4.11 dan P(≥ 6) = 0.13.
  - Dengan τ = 2, jangkaan menjadi 6.9.
  - Bilangan 6 adalah **konsisten dengan sampler tidak bias**.
- [Ukur] Baris (43, 75, 6): r = .99431, mean = .998125, iaitu 6 miss berbanding jangkaan 18.2.
  - z berasaskan oracle = 2.87.
  - Ekor Poisson satu hujung P(X ≤ 6) = 9.1e-4. Selepas Bonferroni atas 14,400 baris, ini jauh daripada signifikan.
  - SE min rantai ialah .00070, iaitu 0.53 × SE oracle .00133. Penganggar memang terlalu kecil di sini kerana kiraan miss rendah.
- [Ukur] Ujian binomial exact dua hujung (n = 3200) atas semua 14,400 baris memberi p minimum 6.0e-5 (setara z 4.01). Ambang Bonferroni ialah 6.9e-7, jadi **tiada baris yang gagal** di bawah ujian yang dikalibrasi (post hoc).
- [Ukur] **Kawalan kunci bebas.** θ_t dibina semula melalui replay (A4); 20 kunci baharu `(4899, seed, t, post, k)` digunakan pada M3; ini lokal dan eksploratori.

  | Baris | hit pooled / jangkaan | p Poisson 2 hujung | kunci tanpa hit / jangkaan iid |
  |---|---|---|---|
  | (43,13,27) | 15 / 13.3 | .72 | 10 / 10.3 |
  | (43,47,6) | 21 / 22.3 | .89 | 7 / 6.6 |
  | (17,50,45) | 6 / 5.6 | .97 | 14 / 15.1 |
  | (43,60,12) | 11 / 6.3 | .11 | 13 / 14.6 |
  | (43,82,27) | 7 / 6.4 | .92 | 15 / 14.5 |
  | (17,96,12) | 35 / 43.7 | .21 | 4 / 2.2 |
  | (43,75,6) | 364 / 363.9 | 1.00 | 0 / 0 |

  Jumlah keseluruhan ialah 459 berbanding 461.5 (z = −0.12), dengan τ purata 1.00–1.15. Kunci asal `(48, …)` bagi ketujuh-tujuh baris menghasilkan semula trace bitwise (`sha` sama).

### A3. Ekor |z| (0.61% berbanding 0.27%): t₃₁, bukan ekstrem
- [Ukur] Pecahan |z| > 3 mengikut λ:

  | λ | baris | z P48 | z oracle (τ baris) |
  |---|---|---|---|
  | < 3 | 4 | 0 | 0 |
  | [3, 10) | 13 | 1 | 0 |
  | [10, 30) | 34 | 2 | 0 |
  | [30, 100) | 159 | 2 | 0 |
  | [100, 300) | 661 | 1 | 0 |
  | ≥ 300 | 13,523 | **82 (0.61%)** | 38 (0.28%) |

  Keseluruhan z oracle: sd .974, max |z| 3.94, pecahan > 3 ialah 0.26%.
- [Ukur] Di bawah t₃₁: P(|t| > 3) = 0.53%, dengan sd √(31/29) = 1.034. P48 memerhati 0.61% dan sd 1.041. Simulasi null penganggar memberi pecahan 0.54% (5–95%: 0.44–0.65%) dan sd 1.035.
- [Inferens] Ekor yang lebih berat dijelaskan oleh **taburan t₃₁ akibat SE yang dianggar daripada 32 min rantai**. Ia tidak dijelaskan oleh SE kecil pada kebarangkalian ekstrem, kecuali baris 5.44 itu sendiri. Ini bercanggah dengan penjelasan dalam `ISING_B_RESULTS.md`.
- [Ukur] Akibat reka bentuk: ambang normal 4.96 (α = .01/14,400) di bawah t₃₁ memberi P(|t| > 4.96) = 2.4e-5. Jangkaan 0.35 baris melepasinya, dan **FWER ≈ 0.29**, bukan 0.01. Simulasi memberi P(≥ 1 baris > 4.96) = 0.34; max |z| null mempunyai median 4.77 dan q95 5.67, jadi 5.44 adalah biasa.
- [Ukur] Isu yang sama menyentuh ambang sejarah. P44 (4.45 atas 1,152 baris) mempunyai FWER t₃₁ ≈ 0.11; P40 (4.53 atas 1,728) ≈ 0.13. [Inferens] Kesilapan ini menjadikan gate **terlalu ketat**: lebih mudah gagal palsu, bukan lulus palsu. Oleh itu `p44_pass` tidak dilemahkan, tetapi α yang dinyatakan (E3, ≤ 0.02) tidak tepat.

### A4. Isu lain yang diperiksa
- [Ukur] **Kebocoran data:** F1 `keys_read` hanya `pw4_*` (artifak dan semakan semula di sini). Tiada pembacaan eval.
- [Ukur] **Penggunaan semula kunci:** 14,400 kunci `(seed, t, post)` unik. Laluan `(48, seed, t, pi)` unik mengikut binaan. 14,396 trace sha unik; 2 sha berganda ialah trace semua-0 (3 baris) dan semua-1 (3 baris), iaitu baris degenerate, dan ini dijangka. Minibatch `SeedSequence([40, seed, t])` dikongsi dengan P40/P44 mengikut spec.
- [Ukur] **Modal ↔ lokal (F4):**
  - F4 rasmi (3/3) menggunakan warm 5 dan n 20.
  - Di sini, 3 posterior Modal t = 0 pada M3 penuh (17/0/0, 29/0/13, 43/0/47) dijana semula di laptop dengan `XLA_FLAGS` pekerja 48c. Trace sha **sama bitwise**.
  - 3 posterior lokal t = 27 dijana semula dalam proses utama (flag lalai) daripada `step_t27_modal_backup.pkl`, juga **sama bitwise**.
- [Ukur] **Resume Adam:** daun `sts` dalam kedua-dua pickle ialah float64/int32.
  - Replay deterministik dari θ_s + `st0` dengan min yang dilog (satu proses optax berterusan) memberi jarak **0.0** kepada θ backup t = 27 (sempadan Modal→lokal), kepada `Ph` pada t = 25/50/75/100, kepada `Ps` akhir dan kepada `.p48_train/IB2_*_hyb_t100.npz`.
  - Oracle dalam baris = `r_exact` pada θ replay (≤ 1.9e-15).
  - [Inferens] Isu float32 P49a tidak berlaku dalam P48c.
- [Ukur] **audits_ok:** True (300 audit). |z_d| > 3 berlaku 6/1,800 kali (0.33%; jangkaan normal 0.27%). Max 3.86 dan min kos .9987.
- [Ukur] **Verdict kontrafaktual** (deskriptif, tidak mengubah verdict):
  - jika integrity = True → `p48_mixing_fail` (6 baris tidak converge);
  - jika 6 baris dibuang → `p48_bias` (baris 5.44);
  - jika baris itu juga dibuang → `p48_pass`.
  - Ketiga-tiga halangan berpunca daripada penganggar.
- [Inferens] **Kuasa gate kesetiaan:**
  - Had 3 × median d_iid adalah longgar. Hanyutan bias perlu ≈ 3 kali skala hingar IID M = 1,000 untuk dikesan.
  - Semakan yang lebih tajam (post hoc): jika hibrid hanya hingar dengan ESS ≈ 3,150 (median), nisbah dijangka ≈ √(1000/3150) = 0.563. Purata 12 nisbah yang diukur ialah **0.565** (julat .51–.67).
  - Ini konsisten dengan tiada bias terkumpul, tetapi bukan gate yang dipradaftar.
- [Ukur] **Perakaunan kos:**
  - Modal 7,797 s + 1,720 s (retry) pada 3× ⇒ USD 0.50, dengan caj konservatif cubaan 2 sebanyak USD 0.10 menjadikannya 0.60. Kumulatif 5.03 ≤ had 6.93 dan ≤ 9.50.
  - Had yang diakui: saat dalam fungsi tidak termasuk permulaan kontena.
  - **Disekat:** bil sebenar Modal tidak disemak (Modal dilarang dalam skop critic ini).
  - `run_p48_local` menetapkan `cost_ok = True`; ini wajar kerana langkah 27–99 berkos USD 0.
- [Ukur] **Rekod MLflow:** `device_class` = `remote_simulator+cpu_gpu_simulator` bukan salah satu daripada tiga nilai kontrak dalam `AGENT.md`. [Inferens] Ini isu kecil; tag langkah (`steps_0_26`, `steps_27_99`) mengekalkan maklumat. Ia boleh dibetulkan dalam rekod susulan, bukan dalam run beku.
- [Ukur] `python -m unittest tests.test_p48`: 4 ujian OK.

## B. Kritik hipotesis

Hipotesis: "latihan hibrid IB2 dengan gadget PT+CF kekal pada trajektori exact sepanjang 100 update".

- **Apa yang ditunjukkan** [Ukur]:
  - Bagi setiap 3 seed, pada t = 25/50/75/100, d_hib/median d_iid ialah .51–.67 (had 3).
  - ΔL_dev hibrid berada dalam band IID: pada t = 100, beza hibrid − exact ialah +.0014/+.0006/+.0007, setanding dengan IID − exact (+.0002/−.0001/−.0012).
  - Audit gradien lulus.
  - Posterior pada baris bermasalah tidak bias bila diuji semula (A2).
- **Apa yang belum ditunjukkan** [Inferens]:
  1. Verdict beku ialah `p48_invalid`. Tiada gate pradaftar yang sah telah lulus. Sokongan di atas adalah deskriptif dan post hoc.
  2. Simulator sahaja (THRML JAX di Modal dan laptop). CF ialah langkah MH di host, bukan Gibbs asli; laluan Z1/cip tidak diuji.
  3. Satu trajektori hibrid bagi setiap seed, B = 16, k ≤ 2, satu dataset (WikiText-2 FIT pw2), tiada ujian semantik.
  4. Fidelity diukur terhadap IID M = 1,000. Hibrid (ESS ~3,150) lebih tepat daripada rujukan, jadi gate menguji "tidak lebih buruk daripada IID M = 1,000", bukan kesetaraan dengan exact.
  5. Basin yang memerlukan lebih daripada flip satu kluster cue tidak diuji; tiada window sedemikian dikesan dalam 14,400 posterior ini.
- **Ramalan yang masih boleh gagal:** di bawah ujian per-posterior yang dikalibrasi (A3/A2) dan kunci baharu, sampler M3 akan memberi ≤ 1% pelanggaran FWER dengan nisbah kesetiaan ≈ √(1000/ESS) ≤ ~0.7 pada t = 100. Jika bias kecil yang sistematik wujud, nisbah akan meningkat dengan t; pada P48 nisbah t = 100 (.55–.67) belum menunjukkan trend jelas.
- **Hipotesis bersaing terkecil:** PT+CF M3 mempunyai bias kecil pada posterior ekstrem (r < 1e-3 atau > .999) yang tidak dapat dilihat oleh 3,200 sampel, dan bias itu terlalu kecil untuk menggerakkan θ. [Ukur] Kawalan kunci bebas (64,000 sampel bagi setiap baris) tidak mengesannya: hit 459 berbanding 461.5. [Inferens] Kesannya terhadap gradien dihadkan oleh berat baris ekstrem dalam `Q.coef`, dan ini tidak dikira di sini.

## Lean

- **Projek:** `theory/` (Lean `v4.36.0`, Mathlib `fc4f59e…`, pinned).
- **Arahan:** `cd theory && lake env lean P48Critic.lean`
- **Exit code:** **0**. Satu amaran linter: `h0` tidak dirujuk dalam `no_degenerate_le`; hipotesis itu memang tidak diperlukan. Tiada `sorry`.
- **Cubaan pertama yang gagal** (direkod): timeout `whnf` pada literal `(1 − 0.00020839)^3200`, dan `MulLeftMono ℝ` dengan `Finset.prod_le_prod`. Dibetulkan dengan pemboleh ubah n, p berhipotesis dan `Finset.prod_le_prod₀`.
- **`#print axioms`:** kelima-lima teorem bergantung hanya pada `[propext, Classical.choice, Quot.sound]`.

Pernyataan [Lean]:
- `prob_all_false n p : weight p (fun _ : Fin n => false) = (1 - p)^n`. Berat produk Bernoulli bagi konfigurasi semua-0.
- `all_false_lower n p (0 ≤ p) (p ≤ 1) : 1 - n·p ≤ (1 - p)^n`. Ketaksamaan Bernoulli.
- `row4313_lower n p (n = 3200) (p = 0.00020839) : 33/100 ≤ (1 - p)^n`. Bagi baris (43, 13, 27), P(semua 3,200 sampel = 0 | iid, oracle) ≥ 0.33.
- `sumsq_eq_zero_iff m μ : ∑ (m i − μ)^2 = 0 ↔ ∀ i, m i = μ`. SE min rantai = 0 tepat apabila semua min rantai sama dengan purata; maka z = NaN.
- `no_degenerate_le q (0 ≤ q i ≤ 1) : ∏ (1 − q i) ≤ exp(−∑ q i)`. Dengan ∑ q = 4.13 [Ukur, Python, bukan Lean], P(tiada baris degenerate | sampler exact iid, baris bebas) ≤ e^(−4.13) ≈ 0.016.

**Had Lean:** bukti ini hanya menyemak tuntutan yang dikodkan, bagi model Bernoulli i.i.d. ideal. Ia tidak membuktikan bahawa sampler THRML/PT+CF i.i.d. atau terkalibrasi, tidak membuktikan ekor t₃₁, tidak membuktikan nilai 4.13 dan tidak berkata apa-apa tentang trajektori latihan. Tuntutan t₃₁ tidak diformalkan kerana taburan Student-t dan kenormalan min rantai berada di luar skop praktikal Mathlib bagi critic ini.

## Ringkasan bukti

| Soalan | Jawapan | Tag |
|---|---|---|
| p48_invalid disebabkan bias sampler? | Tidak. Penganggar gagal 400/400 di bawah sampler exact; kawalan kunci bebas tiada bias | [Ukur] |
| 6 baris NaN konsisten dengan sampler tidak bias? | Ya (jangkaan 4.1, P(≥ 6) .13–.24) | [Ukur], [Lean] |
| Baris 5.44? | SE min rantai 0.53 × SE oracle; z oracle 2.87; pooled 364/363.9 | [Ukur] |
| Ekor 0.61%? | t₃₁ daripada 32 min rantai (pukal λ ≥ 300), bukan ekstrem | [Ukur] |
| Modal = lokal, resume Adam, kunci, kebocoran | Bersih (bitwise, jarak 0.0) | [Ukur] |
| Hipotesis 100 update | Disokong secara deskriptif; belum diuji oleh gate sah | [Inferens] |

## Satu tindakan seterusnya (terhad)

**Baiki ukuran dengan peraturan yang dinyatakan** (Pindaan baharu; P48 kekal `p48_invalid`; protocol beku tidak diubah):

1. Bagi run hibrid seterusnya, gantikan z min-rantai dengan **ujian skor berasaskan oracle**: z* = (r̂ − r) / √(r(1−r)·max(1, τ̂)/3200).
2. Apabila λ = 3200·min(r, 1−r)/max(1, τ̂) < 20, gunakan p-value **binomial exact dua hujung** (n_eff = ⌊3200/max(1, τ̂)⌋) yang ditukar kepada z.
3. Kekalkan ambang Bonferroni norm.isf(.005/N). Buang syarat se > 0 daripada `rows_ok` dan `converged`, tetapi kekalkan R-hat/ESS bagi baris tidak degenerate.
4. Sebelum digunakan, sahkan peraturan ini pada null simulasi (32 × 100 Bernoulli(oracle P48), τ = 1 dan rantai Markov τ = 2): FWER mesti ≤ 0.01. Kemudian gunakannya **secara prospektif** pada run dengan akar kunci baharu.
5. Analisis semula baris P48 dengan peraturan ini boleh dilaporkan hanya sebagai deskriptif post hoc. [Ukur] Hasilnya: z* max 3.94; binomial exact p_min 6e-5 > 6.9e-7.
