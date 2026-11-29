# Critic Opus: Pindaan 30 / S1 (benchmark semantik V4)

Tarikh: 30 November 2026. Skop: run `s1-decision` = `5b9230d902e244428a81889ff90ae045`, fixture `s1-v4-fixture` = `c706698cfca24d9cb675e43580de258c`, spec `e9bdca6`, kod `84b6608`/`b2806a3`, checkpoint `.s1_train/*.npz` (hash dalam `manifest.json`).
Diagnostik post hoc: run `s1-critic-diagnostics` = `c7403b65e1204e739926a7c6ed080c91` (tag `posthoc=true`; artifact `posthoc/rows.json`, `diag.json`, `ce.json`, skrip, dan `lean/S1Critic.lean`). Lean: `theory/S1Critic.lean`.

**Batasan yang dipatuhi:**
- Tiada SemCor, holdout, GATE atau window mentah PW-TRAIN dibaca. Hanya `results.json`, `fixture.json` dan `validation.json` yang dilog, serta `eval_*` daripada npz fixture S1 (untuk statistik deskriptif per sasaran sahaja).
- Tiada latihan baharu, Modal, cloud atau hardware.
- Verdict beku dan spec tidak diubah. Semua angka di bawah yang bukan daripada `results.json` ialah **POST HOC** (CPU tempatan, kira-kira 2 min).

Tag: [Ukur] = diukur daripada artifact atau kod; [Lean] = dibuktikan dalam Lean (hanya dakwaan yang dikodkan); [Inferens] = tafsiran.

---

## 1. Kritik eksperimen dan pengukuran

### 1.1 Logik keputusan, bootstrap dan margin

- [Ukur] `decide_rule` sepadan dengan jadual §S1.4. Δ = −.0146, CI [−.0292, −.0003], margin .02, jadi verdict `ib_b2_inconclusive` dikira dengan betul.
- [Lean] `verdict_indep_of_hi`: bila fixture sah dan kedua-dua model lulus primary, jika `−m < mean` dan `lo < −m`, aturan beku memberi `inconclusive` bagi **semua** nilai `hi`. `s1_instance` mengesahkan bahawa nilai S1 yang dilog memenuhi andaian itu. `b2_adv_needs_mean`: `b2_advantage` memerlukan `mean ≤ −m`, jadi "CI mengecualikan 0" (hi < 0) tidak pernah mencukupi.
- [Ukur, POST HOC] **"CI mengecualikan 0" tidak robust.** UB yang dilog (−.0003) berada dalam ralat Monte Carlo bootstrap 1000 sampel:
  - bootstrap sasaran 10,000 sampel: CI [−.0292, **+.0004**];
  - bootstrap dua aras (sasaran × seed): [−.0305, **+.0012**];
  - Wilcoxon berpasangan p = .062; tanda 13+/22−;
  - buang satu sasaran paling negatif (`few/chart`, −.110): Δ = −.0118 [−.026, +.002].
- [Inferens] Bacaan yang jujur ialah "B2 cenderung lebih baik sedikit (≈ −.015). Perbezaan dari 0 berada di sempadan kebolehpercayaan, dan kesetaraan dalam ±.02 juga tidak terbukti (LB −.029)." Hasil Lean menunjukkan kerapuhan UB **tidak boleh** mengubah verdict. Ayat "B2 lebih baik secara statistik" dalam `ISING_B_RESULTS.md` patut dilembutkan menjadi "di sempadan; tidak robust kepada bilangan resample". Ini erratum tafsiran, bukan perubahan verdict.

### 1.2 Kuasa

- [Ukur] SD per sasaran bagi Δ ialah **.045**, lebih tinggi daripada .036 yang diandaikan sebelum data. Kesannya SE = .0076 dan separuh lebar CI ≈ .015 (bukan .012).
- [Inferens] Dengan n = 35, benchmark ini hanya dapat membezakan |Δ| ≈ .02 daripada 0 secara marginal. Inconclusive adalah hasil yang dijangka bagi kesan sebenar sekecil −.015. Ini kekangan reka bentuk, bukan pepijat.

### 1.3 Pemilihan (PW-TRAIN sahaja, sukar dahulu, PREV 40–60%, pengecualian)

- [Ukur] `select_v4` mematuhi spec, dan ujian `tests/test_s1.py` merangkumi pengecualian, keunikan, prevalens dan tertil. Pool tertil berukuran 3122/3121/3122 dan hanya 72 daripada 190 perkataan dipakai, jadi pencabutan "sukar dahulu" hampir tidak menghadkan tertil lain.
- [Ukur] Band PREV .40–.60 lebih luas daripada STRATA lama (.45–.55), tetapi ia ditetapkan dalam spec beku, dan r_train yang dipilih berada dalam .51–.60. ρ(Δ, |r_train − .5|) = .05 (p = .77), jadi tiada kesan.
- [Ukur] **Prevalens PW-EVAL tidak 50:50.** 10/35 sasaran berada di luar .40–.60 pada PW-EVAL; julatnya .18–.72, contohnya `guitar/television` 40:183 dan `time/album` 1260:487. ρ(Δ, ketakseimbangan EVAL) = −.07, jadi ia tidak memacu Δ. AUC_bal juga menyeimbangkan pasangan.
- [Ukur] Satu sasaran dikecualikan: `dylan/said`, dengan support EVAL [3, 542], daripada tertil sukar (jadi sukar n = 11). [Inferens] Pemilihan PW-TRAIN sahaja boleh memilih perkataan yang tertumpu dalam sedikit artikel. Ini had kecil.

### 1.4 Proksi kesukaran d

- [Ukur, POST HOC] d **berkait kuat dengan support**: ρ(d, log support EVAL) = −.50 dan ρ(d, min support) = −.44. Pasangan "mudah" (topik berbeza) mempunyai support yang lebih rendah.
- [Ukur] d meramal AUC (ρ dengan B2 .62, IB2 .44, mssg .58). Jadi tertil benar-benar memisahkan pasangan boleh-pisah daripada yang tidak.
- [Ukur] **Tertil sukar berada pada lantai.** Purata B2 = .515, IB2 = .530 dan mssg = .531. Δ_sukar = +.014 didorong oleh dua sasaran yang B2-nya **di bawah peluang**: `war/major` (B2 .432, Δ +.114) dan `final/off` (B2 .480, Δ +.074). Median Δ_sukar = **−.002**, dengan 6/11 negatif.
- [Inferens] Δ positif pada pasangan sukar ialah hingar di sekitar AUC ≈ .5, bukan isyarat "Ising membantu pada pasangan sukar". Benchmark ini tidak dapat menguji hipotesis itu kerana tiada model yang memisahkan pasangan sukar.
- [Ukur] Δ berkait dengan log support (ρ +.54, p < .001) dan d (ρ −.43). OLS Δ ~ d + log support memberi pekali −.060 bagi d dan +.038 bagi log support, jadi kedua-duanya menyumbang.
- [Inferens] Defisit "mudah" tidak boleh dipisahkan sepenuhnya kepada "topik berbeza" berbanding "support rendah" pada n = 35.
- [Inferens] mssg menggunakan keluarga vektor PPMI yang sama dengan d. Gradien mssg merentas tertil sebahagiannya terbina oleh reka bentuk.

### 1.5 Kepadanan latihan dan kapasiti

- [Ukur] IB2, B2 dan B1w dilatih dengan `optimise_portable` yang sama (Adam .01, clip 5, 6000 update, batch 128, jadual batch dan seed yang sama, pw4 200k). R4 menggunakan loop berasingan. Identiti penilai lawan R4 lulus ≤ 1e-12, tetapi itu menyemak penilai, bukan kesetaraan loop latihan R4 lawan S1.
- [Ukur, Lean] **Kapasiti tidak dipadankan:**

  | Model | Jumlah parameter | Per cue | Per center |
  |---|---|---|---|
  | IB2 | **70,000** | 22 (biases 6, internal 15, b 1) | 13 (a 6, κ 6, π 1) |
  | B2 | **132,000** | 22 (e 21, b 1) | 44 (t 2 × 21, π 2) |
  | B1w | 132,000 | — | — |

  Sisi cue sama (22). Sisi center, iaitu tempat kontras sense tinggal, ialah 13 lawan 44. Kontras sense IB2 ialah satu vektor κ berdimensi 6. Kontras B2 ialah t₁ − t₀ berdimensi 21.
- [Ukur] Spec §S1.2 menyatakan "input, bajet, seed dipadankan", tetapi **tidak** menyatakan bilangan parameter. Jadi ini bukan pelanggaran spec. Ia tetap pengeliru bagi tafsiran "selector Ising lawan campuran".
- [Ukur, POST HOC] CE held-out-cue pada kejadian sasaran PW-EVAL (purata 3 seed):

  | | IB2 | B2 | B1w |
  |---|---|---|---|
  | semua | 7.126 | 7.123 | 7.194 |
  | sukar | 7.142 | 7.157 | 7.206 |
  | sederhana | 7.142 | 7.148 | 7.213 |
  | mudah | 7.094 | 7.068 | 7.165 |

  - IB2 **tidak underfit secara umum** pada sasaran ini.
  - Hanya pada tertil mudah CE IB2 lebih teruk (+.026).
  - Jurang posterior origin |E[r|o=0] − E[r|o=1]| pada tertil mudah: IB2 .282, B2 .359.
  - Entropi posterior IB2 lebih tinggi di semua tertil (.303 lawan .255).
  - ρ(Δ, beza jurang) = .70.
  - ρ(Δ, beza CE) = −.06: AUC dan CE tidak selari per sasaran.
- [Ukur] `loss_first_last` dalam manifest ialah loss **satu minibatch**, jadi ia hingar. Nilai akhir IB2 (6.88–6.96) > B1w (6.84–6.86) > B2 (6.69–6.77) tidak boleh dibaca sebagai fit global tanpa penilaian penuh. Penilaian itu tidak dibuat di sini kerana ia memerlukan window PW-TRAIN.
- [Ukur] Δ ~ (AUC_B2 − .5) mempunyai cerun −.34. Nisbah lebihan IB2/B2 ialah .80 keseluruhan dan .66 pada tertil mudah. IB2 berkelakuan seperti versi B2 yang **dilemahkan**: semakin besar isyarat B2, semakin besar kekurangan IB2. Spearman IB2–B2 per sasaran = .76.

### 1.6 Selang per tertil (n = 11–12)

- [Ukur] SD per tertil ialah .033–.042, jadi SE ≈ .010–.013. Bootstrap persentil dengan n ≈ 11 cenderung **terlalu sempit**, dan tiada pembetulan untuk 3 tertil.
- [Ukur] Mudah: 10/12 negatif (ujian tanda p ≈ .04) dan julat leave-one-out [−.051, −.038]. Corak ini agak stabil secara deskriptif.
- [Ukur] Sukar: julat leave-one-out [+.004, +.019], didorong oleh dua sasaran.
- [Inferens] Bacaan tertil adalah deskriptif dan kasar, seperti yang dinyatakan dalam spec. Hanya defisit mudah yang mempunyai sokongan sederhana.

### 1.7 Artikel PW-EVAL digunakan semula

- [Inferens] Sasaran S1 baharu, tetapi artikelnya sama dengan V3b/R4. Tiada model dilatih pada PW-EVAL, dan pemilihan sasaran tidak menggunakan PW-EVAL. Risiko leakage langsung adalah rendah.
- [Inferens] Risiko yang tinggal ialah reka bentuk: pilihan Modal/resipi diambil selepas melihat R4 pada artikel yang sama. Ini tidak menerangkan Δ negatif. Kesannya terutamanya pada generalisasi ke korpus lain.

### 1.8 Ringkasan kritik eksperimen

- [Inferens] Tiada bukti pepijat, leakage, ralat tanda atau penilai yang rosak.
- Verdict `ib_b2_inconclusive` adalah betul dan robust (Lean: tidak bergantung pada UB).
- Tiga isu tafsiran:
  - (a) "CI mengecualikan 0" berada di sempadan Monte Carlo;
  - (b) tertil sukar berada pada lantai, jadi ia tidak menguji hipotesis sukar;
  - (c) kapasiti sisi center tidak dipadankan (13 lawan 44), jadi defisit pada pasangan mudah tidak boleh diatribusikan kepada "selector Ising" itu sendiri.

---

## 2. Kritik hipotesis

- [Inferens] **S1 tidak menyangkal "selector Ising memberi kelebihan semantik"; ia tidak menyokongnya.** Ramalan "IB2 > B2 sebanyak ≥ .02" gagal: titik anggaran ke arah bertentangan, dan UB95 ≈ 0. Ramalan sekunder "Ising membantu pasangan sukar" tidak diuji dengan bermakna kerana semua model berada pada AUC ≈ .5 di situ.
- [Inferens] Bersama R4/D23 (+.003 [−.014, +.020]), bukti terkumpul pada pseudoword ialah: **IB2 berada dalam ≈ .02 daripada B2 atau sedikit di bawahnya, dan tiada tanda kelebihan.** Hipotesis kelebihan semantik umum kini lemah pada tier klasik ini.
- [Inferens] **Corak tertil** paling ringkas diterangkan oleh H_cap, iaitu kapasiti kontras sisi center. IB2 boleh memisahkan topik hanya melalui κ berdimensi 6 yang ditapis oleh kod cue Ising6. B2 menggunakan beza t berdimensi 21 yang linear pada embedding cue. Pada pasangan mudah, dua topik berbeza dalam banyak arah, jadi B2 mendapat lebih banyak isyarat. Ini sejajar dengan:
  - jurang posterior IB2 yang lebih kecil;
  - entropi IB2 yang lebih tinggi;
  - CE IB2 yang lebih teruk hanya pada tertil mudah;
  - cerun −.34.
- [Inferens] **Pesaing terkecil (H_supp):** IB2 lebih lemah pada sasaran bersupport rendah kerana pengoptimuman. R3 P10/P11 menunjukkan IB dari kosong sukar dioptimumkan. Ini bukan sifat topik. d dan support berkorelasi (−.50), jadi S1 tidak memisahkan H_cap daripada H_supp.
- [Inferens] **Bukti yang akan mengubah kesimpulan:**
  - (i) **Arm B2 berkapasiti sepadan** (K = 2, d = 6, iaitu 14 parameter per center ≈ IB2 13), dilatih dengan resipi yang sama. Jika B2-d6 ≈ IB2 pada tertil mudah (|Δ| < .02), H_cap disokong, dan defisit itu bukan sifat selector Ising. Jika B2-d6 masih mengatasi IB2 ≥ .03 walaupun sisi cue-nya lebih kecil (7 < 22), H_cap lemah, dan sesuatu yang khusus pada parametrisasi Ising (kod Ising6/logsumexp) merugikan.
  - (ii) Set sasaran segar yang mengimbangkan support dalam setiap tertil d, untuk memisahkan H_supp.
  - (iii) Untuk kelebihan IB: Δ ≥ .02 dengan LB > 0 pada benchmark yang mempunyai isyarat bukan lantai bagi pasangan sukar.
- [Inferens] **Implikasi untuk laluan hardware (Z1 gadget):**
  - S1 ialah tier klasik. Ia tidak berkata apa-apa tentang cip.
  - Ia menghilangkan satu motivasi semantik ("Ising lebih baik daripada klasik") bagi arm gadget Z1. Motivasi yang tinggal ialah **kebolehlaksanaan**: model Ising yang hampir setara B2 (≈ .80 lebihan B2) boleh dipetakan ke cip.
  - `Z1_CLAIMS_CHECK.md` menunjukkan penempatan gadget hanya untuk k ≤ 2. Kebolehprogram gandingan per tepi belum disahkan (nota 215,904 parameter). PT on-chip tiada.
  - Jadi laluan hardware patut dirangka sebagai "pelaksanaan setara, bukan kelebihan", dan tidak patut dilancarkan atas dasar S1.
  - Jika H_cap benar, meningkatkan dimensi kod (D > 6) menambah spin daun dan darjah h (6k → D·k). Ini **bertembung** dengan had darjah 16 Z1. Ia satu ketegangan reka bentuk yang perlu diukur, bukan diandaikan.

---

## 3. Matematik dan Lean

- **Fail:** `theory/S1Critic.lean`, dengan import gaya `R5Mapping.lean` (Mathlib yang di-pin, toolchain `leanprover/lean4:v4.36.0`).
- **Arahan:** `cd theory && lake env lean S1Critic.lean`, exit 0, kira-kira 13 s, tiada `sorry`.
- **Dakwaan** [Lean]:
  1. `verdict_indep_of_hi`: bagi m > 0, −m < mean dan lo < −m, `rule m mean lo hi = inconclusive` bagi semua hi.
  2. `s1_instance`: kes khusus m = .02, mean = −.0146, lo = −.0292.
  3. `b2_adv_needs_mean`: `rule … = b2Advantage → mean ≤ −m`.
  4. `ib2_count` = 70,000; `b2_count` = 132,000; `b1w_count` = 132,000; `per_cue_equal` (22 = 22); `per_center_ratio` (13 lawan 44).
- **`#print axioms`:** (1)–(3) bergantung pada `[propext, Classical.choice, Quot.sound]`, iaitu axiom standard. Kiraan parameter tidak bergantung pada sebarang axiom.
- **Had:**
  - `rule` ialah cerminan tulisan tangan bagi `decide_rule` selepas gate kesahan/primary. Kesetaraannya dengan kod Python disemak dengan membaca kod, bukan dibuktikan.
  - Formula kiraan parameter disemak lawan bentuk tensor checkpoint [Ukur: IB2 70,000; B2/B1w 132,000].
  - Lean tidak menyemak bootstrap, nilai AUC atau kod JAX.

---

## 4. Fakta lawan inferens (ringkas)

- **Diukur:**
  - verdict betul;
  - UB95 sempadan (+.0004 pada 10k resample);
  - SD Δ .045;
  - tertil sukar pada lantai, dengan Δ positif daripada 2 sasaran yang B2-nya < .5;
  - d berkait dengan support (−.50);
  - CE IB2 ≈ B2 kecuali pada tertil mudah;
  - kapasiti center 13 lawan 44.
- **Inferens:**
  - H_cap sebagai penjelasan utama defisit mudah;
  - H_supp sebagai pesaing;
  - tiada kelebihan semantik Ising pada tier klasik;
  - laluan Z1 dirangka sebagai pelaksanaan setara.

---

## 5. Satu tindakan seterusnya (terhad)

**Tambah kawalan tertentu:** draf dan bekukan (tanpa run sehingga pengguna setuju) satu pindaan kecil **eksploratori**. Ia melatih arm **B2-d6** (campuran klasik K = 2, d = 6) dengan resipi `optimise_portable` yang sama pada pw4 V4, 3 seed (17/29/43), dan menilainya dengan penilai S1 yang sama. Ramalan dibekukan sebelum run:

- H_cap disokong jika Δ_mudah(IB2 − B2-d6) berada dalam ±.02;
- H_cap ditolak jika B2-d6 − IB2 ≥ .03 pada tertil mudah.

Label **eksploratori**, kerana PW-EVAL V4 sudah dilihat. Verdict S1 kekal `ib_b2_inconclusive`. Kos: CPU tempatan kira-kira 3 × 40 s latihan dan kira-kira 20 min penilaian. Tiada Modal diperlukan.
