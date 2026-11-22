# Kritik bebas: protokol gate mekanisme sense (DRAF v2)

22 November 2026. Critic bebas (Claude Opus 5.5). Objek yang disemak: [SENSE_MECHANISM_GATE_PROTOCOL.md](SENSE_MECHANISM_GATE_PROTOCOL.md) DRAF v2, `scripts/audit_sense_mechanism_posthoc.py` dan run MLflow `63ba435a0478407193b1b63bb90d59d7` (experiment `word-energy-sense-mechanism-gate`). Semakan ini read-only. Tiada latihan, tiada data SemCor dibuka (termasuk 70 fail outer-reserved), dan tiada job cloud atau hardware. Semua kenyataan di bawah ialah simulasi CPU klasik atau matematik. Label **[Ukur]** bermaksud saya mengira atau memeriksanya sendiri. Label **[Inferens]** bermaksud tafsiran.

## Ringkasan keputusan

Bound G1 dalam §2 adalah **betul**, dan kini **kernel-checked dalam Lean 4** untuk posterior star penuh (lihat §1.1). Kod audit sepadan dengan matematik. Saya mengira semula nombor utama secara bebas, dan semuanya sepadan.

Walau bagaimanapun, reka bentuk Stage 1 mempunyai tiga masalah material:

1. **Faktor U (τ=0.25) bukan satu pemboleh ubah yang bersih.** Bagi G1, ia setara tepat dengan menggandakan coupling ×4. Ia juga meratakan mesej cue, dan G1 lulus hampir secara automatik.
2. **Tiada positive control.** Protokol tidak menunjukkan bahawa tugasan synthetic boleh diselesaikan oleh kelas model ini, dan tidak menyatakan apa maksudnya jika arm A lulus.
3. **Readout ridge yang di-standardize boleh membaca anjakan posterior yang sangat kecil.** Kawalan λ=0 terlalu lemah untuk mengesan masalah ini.

Hipotesis "U + O" belum disokong lebih kuat daripada hipotesis pesaing "bajet coupling" (λ≤1.5, `g/k`, coupling diagonal).

---

## 1. Kritik eksperimen/protokol

### 1.1 Bound G1: matematik dan Lean

**Derivasi [Ukur, semakan tangan].** Untuk spin `s, s', u ∈ {±1}^d`, kita ada `Σ_i (g_i/k) u_i (s_i − s'_i) ≤ Σ_{i∈D} 2|g_i|/k`, kerana `|s_i − s'_i| = 2·[s_i≠s'_i]` dan `|u_i| = 1`. Oleh itu:

- `m_c(s) ≤ e^{B/k} m_c(s')` untuk sebarang `q_c ≥ 0`.
- Hasil darab `k` cue memberi faktor `e^{B}`.
- `Z` dan `q_t ∝ e^{L_t}` terbatal dalam nisbah.

Arah ketaksamaan, faktor 2 dan pembahagian `/k` betul. Ini sepadan dengan `posterior()`: `kernel=exp((STATES*(lam*relative/k))@STATES.T)`, dengan `messages = q@kernel.T`.

**Pembetulan kecil pada teks §2:** kesamaan tidak memerlukan `q_c` menjadi point mass. Ia hanya memerlukan `q_c` disokong pada set pemaksimum `{u : u_i = sign(g_i(s_i−s'_i)), i∈D}`, iaitu `2^{d−|D|}` state. Dakwaan "ketat" tetap benar untuk `λ>0` dan `s≠s'`, kerana softmax memberi jisim positif kepada bukan-pemaksimum. Ketatnya ini **tidak** dibuktikan dalam Lean.

**Lean 4: kernel-checked di bawah andaian yang dilaporkan.**

- Fail: `C:\Users\MUHAMA~1\AppData\Local\Temp\claude\f923afe8f7ff3cb5\e10ef8fd-21f3-4ebc-8f76-b0d511baf489\scratchpad\lean\SenseGateBound.lean` (scratch di luar repo; sha256 `5bbffab2d2e9e4af513fb69988fecb8b68f24a153e92d6cbe0e4f64463eb3cfe`; 0 kemunculan `sorry`).
- Environment: Lake root `projects/word-energy/theory`, toolchain `leanprover/lean4:v4.36.0` (Lake 5.0.0), Mathlib `fc4f59e577feb1a4956671bc04ac18aaaf8cd842` daripada `lake-manifest.json`. Semua olean Mathlib sudah dibina secara lokal, tiada muat turun.
- Arahan: `cd projects/word-energy/theory && lake env lean <path>/SenseGateBound.lean` memberi **EXIT 0**, tanpa error atau warning.
- Deklarasi utama, `WordEnergy.SenseGateCritic.posterior_logratio_le`: untuk `d n : ℕ`, `0 < n`, sebarang `L : (Fin d → ℝ) → ℝ`, sebarang jenis finite `ι` bagi state leaf `u : ι → Fin d → ℝ` (setiap `u j` spin), `q : Fin n → ι → ℝ` dengan `q c j ≥ 0` dan `Σ_j q c j = 1`, sebarang `g : Fin d → ℝ` (bertanda dibenarkan), `Z > 0`, dan `s, s'` spin, kita ada

  `log[(e^{L s}·Π_c m_c(s)/Z) / (e^{L s'}·Π_c m_c(s')/Z)] − (L s − L s') ≤ Σ_i [s_i≠s'_i]·2|g_i|`

  dengan `m_c(s) = Σ_j q_c j · exp(Σ_i (g_i/n) s_i u_{j,i})`.
- Lema pendukung: `message_le` (`m(s) ≤ exp(B/k)·m(s')`, `k>0` real), `product_le` (`Π_c m_c(s) ≤ e^{B} Π_c m_c(s')`), `message_pos`.
- Non-vacuity: satu `example` dengan `d=1, n=1`, point mass `u=+1`, `g=1` dan `s=+1, s'=−1` membuktikan `m(s) = e^{B}·m(s')`, iaitu bound dicapai dan tidak boleh diketatkan secara seragam.
- `#print axioms` bagi `message_le`, `product_le` dan `posterior_logratio_le`: `[propext, Classical.choice, Quot.sound]`. Ini standard Mathlib, **tiada `sorryAx`** dan tiada axiom projek.
- **Apa yang tidak dibuktikan:**
  - ketatnya ketaksamaan;
  - kesetaraan kod NumPy dengan formula (hanya fixture berangka, `5.6e-16`), termasuk tertib state dan rounding floating-point;
  - akibat G1 terhadap readout sense.

  Teorem ini menyemak claim yang dikodkan, bukan tafsiran eksperimen.

### 1.2 Pengiraan semula bebas [Ukur]

Saya menulis NumPy sendiri dan tidak memanggil `posterior`, `q_unary` atau `displaceable`. Enumerasi state memakai tertib `itertools` yang berbeza. Semua 6 checkpoint dalam `RUNS` dibaca daripada `mlruns/35/<run>/artifacts/results/checkpoint.npz`, dan sha256 disemak terhadap `config.json`.

| Checkpoint | λ | H median | jisim teratas | jurang top−kedua | G1 (/2000) | TV k=2 / k=4 (cue rawak, RNG lain) |
|---|---:|---:|---:|---:|---:|---|
| 17 fixed | 0.800 | 0.441 | 0.918 | 3.237 | 106 | .0083 / .0061 |
| 17 learned | 1.346 | 0.401 | 0.926 | 3.343 | 165 | .0126 / .0095 |
| 29 fixed | 0.800 | 0.458 | 0.913 | 3.182 | 119 | .0085 / .0066 |
| 29 learned | 1.329 | 0.401 | 0.926 | 3.344 | 189 | .0119 / .0093 |
| 43 fixed | 0.800 | 0.452 | 0.914 | 3.208 | 125 | .0083 / .0066 |
| 43 learned | 1.351 | 0.417 | 0.922 | 3.217 | 180 | .0129 / .0101 |

- G1, entropy, jisim teratas dan jurang sepadan tepat dengan run `63ba435a…`. TV sepadan dalam ralat Monte-Carlo pensampelan cue.
- G1 pada λ=0 bersamaan 0 (logik bound).
- Penemuan tambahan:
  - State kedua terbaik ialah jiran **satu-flip** bagi 98–99% perkataan. Bound yang relevan ialah `2g_i ≤ 2·max g = 0.39–0.66` nat, jauh lebih kecil daripada `2λ` yang dipetik dalam §4.
  - `|tanh(b)|` median ≈ 0.19–0.20 dan tiada yang > 0.95. Parameter unary **jauh di bawah had** skala 2.5/2.
  - λ learned naik secara monotonik (0.87 → 1.19 → 1.35 bagi seed 43; raw sigmoid ≈ 2.2), dan loss masih menurun. **Had λ hampir mengikat.**

### 1.3 Ketepatan kod dan audit

- `displaceable()` betul sebagai syarat perlu. Untuk `s'` mengatasi atau menyamai `s*`, kita perlukan `gap ≤ −Δ < B`. Jadi `gap < B` ialah syarat perlu yang tepat. Perkataan "setanding" dalam §2 patut diganti dengan "mengatasi atau menyamai".
- Fixture bebas `joint_two_cue` memang bebas daripada `posterior()` (enumerasi bersama `64³`), tetapi hanya untuk `k=2`. `k=3,4` tidak diuji secara bebas.
- **G3 adalah tautologi dalam kod sedia ada [Ukur].** `posterior()` memulangkan `q[target]` secara terus apabila `lam==0`, jadi semakan `tv['zero'] < 1e-12` tidak melalui laluan kernel. G3 rasmi mesti memanggil laluan kernel dengan `g=0`, atau λ kecil bukan sifar.
- **Hazard untuk Stage 1 [Ukur, membaca kod]:**
  - `posterior()` hanya memproses `k ∈ {2,3,4}`. Window dengan 1 atau ≥5 cue (mungkin berlaku dengan "cue noise" dalam generator) **senyap-senyap menerima prior tanpa konteks**.
  - Cache dikunci `(lam,k)` sahaja, bukan checkpoint atau `r`. Ia selamat hanya jika cache dicipta semula bagi setiap checkpoint.

  Kedua-duanya perlu assertion atau diperluas sebelum digunakan semula.
- Kontrak run `63ba435a…`:
  - Medan AGENT.md ada: execution_tier, device_class, model_family, encoding, β, sampler, seed, graph, git commit `dbe346d` dan dirty hash, serta had.
  - Kekurangan kecil:
    - `data_hash` mendakwa "six checkpoint sha256 in results.json", tetapi `results.json` tidak menyimpan sha256 itu (ia hanya di-assert semasa run).
    - `dirty_tree_sha256` (iaitu `git diff HEAD`) tidak meliputi fail untracked, termasuk skrip audit itu sendiri. `source_snapshot` mengimbanginya.
    - Versi SciPy tidak dicatat, sedangkan JAX dicatat walaupun tidak dipakai.

### 1.4 Adakah random-cue TV proksi yang adil?

Sebagai rujukan, ya: bound G1 bersifat global dan tidak bergantung pada taburan cue. Tetapi TV daripada cue rawak **bukan bound atas** bagi TV cue semula jadi. Cue semula jadi condong kepada perkataan kerap, mungkin dengan `q_c` lebih tajam dan berkorelasi. Protokol sudah betul menyatakannya sebagai rujukan, bukan G2. Tiada kitaran label, kerana audit tidak membaca data berlabel. Namun diagnosis ini dibentuk selepas banyak kegagalan, jadi ia eksploratori.

### 1.5 Stage 1 faktorial 2×2

**(a) Faktor U mengelirukan (masalah utama) [Ukur + Inferens].**

- G1 hanya bergantung pada nisbah `gap/B`. Pada parameter yang sama, τ=0.25 memberi G1 **tepat sama** dengan coupling ×4, dan sama juga dengan membuang pembahagian `/k` pada k=4. Pengiraan saya: 17 fixed 1380/2000, 29 fixed 1357, 43 fixed 1394; ketiga-tiga learned 2000/2000, iaitu G1 ≥ 0.69.
- Jadi **G1 untuk arm C/D lulus hampir secara automatik**. G1 tidak memberi maklumat dalam U1. Hanya G2 dan sense yang membawa maklumat.
- τ juga meratakan `q_c` bagi cue, dan ini **melemahkan mesej**. Pada 17 fixed, TV median k=2 ialah: native .0085, τ=0.25 .0208, coupling ×4 .0385. Pada 17 learned: .0131 / .0356 / .0731.
- Jadi U1 mencampurkan dua kesan bertentangan: jurang target menyempit, tetapi mesej konteks menjadi lebih lemah.
- Aritmetik §4 ("3.2 → 0.8 < 2λ") mengandaikan parameter tidak berubah. Oleh kerana `|tanh|` hanya ≈0.2, latihan dalam U1 boleh menajamkan semula `q_w` hingga had baharu (0.625 per bias), jadi kesan selepas latihan tidak dapat diramal.
- U juga tidak memisahkan "unary terlalu kuat" daripada "coupling terlalu lemah".

**(b) O0 vs O1 bukan satu pemboleh ubah.**

- Faktor ini menukar bentuk loss (softplus margin 1 vs log-softmax) **dan** set negatives (5 tetap vs semua center).
- Itu boleh diterima sebagai "keluarga objective", tetapi perlu dinamakan begitu.
- Nota matematik [Inferens]: untuk satu pasangan, skor `log q_wᵀKq_c` adalah linear dalam `q_w`, jadi optimumnya pada titik ekstrem. Namun jumlah `log` merentas banyak konteks adalah concave dalam `q_w` bagi kedua-dua O0 dan O1, jadi campuran dalaman boleh optimum dalam kedua-duanya.
- Lebih penting: bahagian konteks skor terhad pada `[−λ, λ]`. Tekanan bimodality dalam **mana-mana** objective berskala dengan λ, yang dihadkan pada 1.5.

**(c) Arity sepadan.** Ya. O0 dan O1 kedua-duanya dilatih pada window multi-cue dengan `g/k`, jadi arity konteks sepadan. Tetapi ini bermakna A **tidak sama** dengan sejarah (pasangan k=1 tanpa `/k`). Tiada arm yang mewakili kegagalan sejarah.

**(d) Tiada positive control atau existence witness.**

- Protokol tidak menunjukkan bahawa parameter yang lulus G1/G2/sense **wujud** dalam kelas model ini untuk generator tersebut. Audit toy-227 sebelum ini melakukannya.
- Contoh yang boleh dibina: center ferromagnet simetri (mod antipodal `±1`, jadi `B=2λ`), dan cue point mass sejajar dengan setiap mod. Dengan λ=0.8, nisbah posterior ≤ e^{1.6} ≈ 5, iaitu p≈0.83 dan TV≈0.33. Ini memerlukan semakan berangka.
- Tiada oracle cue-bag (NB/ridge pada cue) untuk menunjukkan bahawa threshold 0.80 boleh dicapai.
- Tiada matched vector dalam Stage 1.
- Tanpa kawalan ini, kegagalan D tidak dapat membezakan "U+O tidak cukup" daripada "kapasiti 6-spin diagonal tidak cukup" atau "generator terlalu sukar".

**(e) Jadual tafsiran tidak lengkap.** Jadual tidak menyatakan maksud jika **A lulus**. Itu bermakna synthetic tidak mereplikasi kegagalan, dan menyokong hipotesis data/cue. Ia juga tidak menyatakan maksud jika B dan C kedua-duanya lulus. Syarat kesahan "A mesti gagal" patut dibekukan.

**(f) G2 mengukur perkara yang salah untuk sense.**

- TV `p(s|ctx)` vs `q_t` boleh besar walaupun semua konteks menolak ke arah yang sama, contohnya kesan topik atau kekerapan.
- Untuk mekanisme sense, ukuran yang lebih tepat ialah **TV antara posterior dua window bagi target yang sama**. Pada synthetic, ini boleh diukur antara kluster. Pada teks semula jadi tanpa label, guna pasangan window rawak.
- Juga, "bimodality palsu monosemous" hanya deskriptif. Ia patut menjadi **selektiviti** (polysemous > monosemous), kerana meratakan `q_w` meningkatkan G1/G2 untuk semua perkataan.

**(g) Kebocoran readout dan amplifikasi.**

- Ridge di-standardize per koordinat dengan lantai std `1e-6` (draf linear readout). Ini menguatkan anjakan TV ~0.01.
- Untuk g kecil, `log p(s|ctx) ≈ L_t(s) + Σ_i (g_i/k) s_i Σ_c E_{q_c}[u_i] − log Z`. Jadi posterior ter-standardize kira-kira ialah unjuran linear purata spin cue. Ridge kemudian menguji maklumat sense dalam **purata spin 6-dimensi cue**, bukan kerja center.
- Kawalan λ=0 memberi pemalar (selalu 0.5), jadi ia tidak menangkap masalah ini.
- Peraturan AND dengan G2 mengurangkan risiko ini, tetapi kawalan perlu dinamakan: λ=ε (contohnya `1e-3·λ`, melalui laluan kernel) **dan** ridge pada ciri `Σ_c E_{q_c}[u]` (6-d).
- Tiada kebocoran label semasa latihan ditemui dalam reka bentuk: label hanya untuk readout fit-only.

**(h) Threshold.**

- 0.50 / 0.10 / 0.80 boleh dipertahankan sebagai cadangan, tetapi belum dijustifikasikan.
- G1 tidak bermakna dalam U1 (lihat (a)).
- 0.80 patut dikaitkan dengan siling oracle synthetic, dan dibekukan sebelum Stage 1.

### 1.6 Stage 2

- Outer-reserved kekal tertutup dalam teks. Ridge alpha 1.0 tanpa tuning. G1–G3 pada window fit dahulu. Semua ini baik.
- Masalah:
  1. ID run data window belum dinamakan. Ia mesti dibekukan, dan vocabulary 2,000 mesti sepadan dengan hash vocabulary SemCor.
  2. SemCor inner-development sudah dipakai berulang kali (critic sebelum ini), jadi "sekali" tetap eksploratori dan bukan ujian buta.
  3. Siling cue NB .5513 menunjukkan isyarat cue pada window 2–4 cue SemCor memang lemah. Mekanisme sempurna pun mungkin tidak jauh melepasinya. Ini perlu dinyatakan sebagai had tafsiran.

### 1.7 Kontrak AGENT.md

- §6 meliputi semua medan wajib.
- Perlu ditambah:
  - hash array generator synthetic dan versi `planted_polysemy.py`;
  - darjah graph yang tepat: setiap spin center ada 5 coupling dalaman + k coupling silang, iaitu darjah 5+k, bukan "k";
  - versi SciPy;
  - sha256 checkpoint dalam `results.json`;
  - snapshot fail untracked.
- Nota hardware [Inferens]: `g/k` bermaksud kekuatan coupling bergantung pada bilangan jiran setiap window. Ini konfigurasi semula program per window, bukan graph Ising tetap. Ia perlu disebut untuk laluan THRML kelak.

## 2. Kritik hipotesis

**Fakta yang diukur:**

1. ≥90.5% perkataan tidak boleh ditukar argmax oleh sebarang konteks.
2. Jurang jiran satu-flip ≈3.2 nat, berbanding bound ≤0.66 nat.
3. Parameter unary tidak tepu (`|tanh|` ≈0.2).
4. λ learned meningkat ke arah had 1.5, dan learned arm menjadikan `q_w` **lebih tajam** (H 0.40 vs 0.45).
5. Faktor konteks keseluruhan terhad pada `e^{2λ} ≤ e^{3}`, tanpa mengira bilangan cue, kerana `/k`.

**Tafsiran:**

- (U) "skala unary mengatasi secara struktur" **tidak disokong** dalam bentuk struktur. Had unary tidak mengikat. Jurang itu dipilih oleh latihan, bukan dipaksa oleh skala.
- (O) masih munasabah. Fakta 4 serasi dengan objective yang menggalakkan kod tajam, tetapi juga serasi dengan latihan pendek (237 update).
- Hipotesis pesaing yang sama kuat atau lebih kuat ialah **(W) bajet coupling**: had λ≤1.5, pembahagian `/k` dan coupling diagonal 6 saluran menghadkan pengaruh konteks. Fakta 4 (λ menekan had) dan fakta 5 menyokong W secara langsung.
- Kapasiti (6 spin): belum diuji, kerana tiada existence witness.
- Kelemahan cue/data: disokong separa oleh siling NB .55 pada SemCor, tetapi tidak menerangkan G1 yang bebas data.

**Ramalan yang membezakan:**

- Jika W benar, menaikkan had λ (contohnya 6.0) dengan unary dan objective O0 tetap akan menaikkan G2 dan sense pada synthetic.
- Jika O benar, ia tidak membantu tanpa O1.

**Hipotesis pesaing terkecil yang patut diuji:** "had bajet coupling (λ≤1.5 dengan `/k`), bukan skala unary, yang menghalang anjakan posterior". Ujiannya: arm O0 + U0 + had λ 6.0. Pada parameter tetap, arm ini memberi G1 yang sama dengan τ=0.25 tetapi TV hampir 2×. Ia satu pemboleh ubah sahaja dan tidak meratakan cue.

## 3. Satu tindakan seterusnya (bounded)

**Semak item yang dinyatakan, kemudian bekukan. Jangan jalankan Stage 1 sebelum itu.**

1. Gantikan faktor U (τ=0.25) dengan faktor **W: had λ 1.5 vs 6.0**, dengan unary 2.5/2 tetap. Jika τ dikekalkan, tambah W sebagai arm kelima bagi O0 dan O1.
2. Tambah dua kawalan:
   - **existence witness / oracle**: parameter yang dibina tangan lulus G1/G2/sense pada generator, dan NB/ridge cue-bag ≥ 0.80 dengan selesa;
   - **kawalan readout λ=ε dan ridge purata-spin cue 6-d**.
   Bekukan juga syarat kesahan "A mesti gagal".
3. Tukar G2 kepada TV antara window (antara kluster pada synthetic) dan jadikan selektiviti polysemous > monosemous sebagai syarat. Jalankan G3 melalui laluan kernel.
4. Tambah assertion `k∈{2,3,4}` (atau perluaskan `posterior()`) dan cache per checkpoint. Namakan ID data Stage 2 dan lengkapkan medan kontrak §1.7.

Tiada tuning terhadap dev atau outer. Laporan ini tidak mengubah protokol.
