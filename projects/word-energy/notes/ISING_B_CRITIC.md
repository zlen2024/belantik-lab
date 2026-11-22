# Critic checkpoint: Pindaan 10 R3 (Ising B), `ib_cannot_recover_known_senses`

23 November 2026. Critic ini dipanggil di bawah peraturan critic checkpoint dalam AGENT.md dan Pindaan 10 §10.4. Dalam [R3](ISING_B_RESULTS.md), gate (i) gagal 0/3 (IB2 AUC_bal 50:50 .62–.66, ambang .747) dan gate (ii) gagal 0/3 (CE IB1 − IB2 = −.004 hingga −.009).

- **Skop:** baca checkpoint beku, ditambah fit diagnostik kecil dalam scratch terhadap taburan **sebenar** generator sintetik (`true_dist`, `true_prev`). Tiada latihan gate beku baharu. SemCor (termasuk 70 fail outer-reserved), holdout dan PW-EVAL tidak dibaca. Protokol beku dan fail projek sedia ada tidak diubah. **Verdict R3 kekal `ib_cannot_recover_known_senses`; R4/R5 tidak dijalankan.**
- **Run yang disemak:** gate IB R3 `c40657b8…`, checkpoint `ising-b-r3-{IB2,IB1,B1m}-seed{17,29,43}`, gate B R3 `0774e369…` dan `sense-b-r3-B2-seed*`, data `949e3308…` (hash disemak semasa dimuat).
- **Persekitaran:** classical, `cpu_gpu_simulator`, enumerasi tepat 2^d state. Tiada THRML, Torx atau hardware.
- **Label:** [Ukur] = diukur dalam run ini; [Lean] = kernel-checked; [Inferens] = tafsiran critic. **Semua diagnostik ialah post hoc dan deskriptif**, dan tidak boleh digunakan untuk mengubah verdict R3.

## 1. Apa yang dijalankan

| Fail (scratch, dilog sebagai artifact) | Tujuan |
|---|---|
| `common.py` | Pemuat bersama (data, checkpoint dengan semakan sha256, `history.json`) |
| `diagnostics.py` / `diagnostics_results.json` | (a) semakan score, (c) lengkung latihan dan ketepuan `tanh`, (d) degenerasi komponen, pada checkpoint beku |
| `family_fit.py` / `family_fit_results_6000.json` | (b) siling ekspresiviti: setiap keluarga emisi difit terus kepada 50 taburan sense sebenar |
| `ceiling_auc.py` / `ceiling_auc_results.json` | Siling AUC (emisi sebenar-fit) dan latihan **data tak terhingga** (objektif LOO k = 2 tepat) daripada init beku |
| `landscape.py` / `landscape_results.json` | Nilai objektif tepat pada titik IB yang sejajar dengan sense, dan sama ada turunan tanpa label kekal di situ |
| `IsingBCritic.lean` / `lean_check.log` | Claim C1–C3 (§5) |

```
.venv/Scripts/python <scratch>/s7critic/diagnostics.py
.venv/Scripts/python <scratch>/s7critic/family_fit.py 6000
.venv/Scripts/python <scratch>/s7critic/ceiling_auc.py
.venv/Scripts/python <scratch>/s7critic/landscape.py
cd theory && lake env lean <scratch>/s7critic/IsingBCritic.lean        # exit 0
```

**Nota pelaksanaan.** `family_fit.py` dihentikan oleh critic semasa IB10 (bajet masa CPU). Keputusan B0–B50, IB6, IB6raw dan IB8 lengkap; IB10, IB6x2 dan IB6x3 tidak dijalankan. Selepas run, blok utama `family_fit.py` dibalut `if __name__ == '__main__'` supaya boleh diimport; kandungan pengiraan tidak berubah. Window segar (`ceiling_auc.py`, `landscape.py`) dijana daripada generator sebenar dengan seed 99991, 300 occurrence setiap center, k ∈ {2, 3, 4}; window EVAL R3 tidak digunakan untuk diagnostik ini.

## 2. Kritik eksperimen: bug, ketidakpadanan spec, pengoptimuman, atau kapasiti?

### (a) Bug pengiraan score. Tiada.

[Ukur] Pada ketiga-tiga checkpoint IB2, `scores` (exp-matmul dengan anjakan max) lawan logsumexp langsung atas 64 state: beza mutlak maksimum **7e-15**; `|Σ_c p − 1| ≤ 2e-15`. Identiti topik C1 (§5) juga disemak secara numerik: beza maksimum 2e-16. Ini menyokong R2 (e) pada parameter terlatih, bukan sahaja pada fixture.

### (c) Ketepuan `tanh`, Adam, 6000 update. Bukan punca utama.

| [Ukur] Ukuran (julat atas seed) | IB2 | B2 |
|---|---|---|
| Pecahan `|tanh(bias)| > .95` / `|tanh(internal)| > .95` | .015–.017 / .027–.030 | — |
| Loss latihan, purata 100 update terakhir | 4.337–4.344 | 4.134–4.143 |
| Cerun 2000 update terakhir (per 1000) | −.010 hingga −.012 | −.010 hingga −.012 |
| Pecahan update yang di-clip (norma > 5) | 0 | |
| Median norma gradient, 1000 terakhir | .41–.42 | |

[Inferens] Ketepuan `tanh` jarang (≤ 3%). Kedua-dua model masih menurun perlahan pada kadar yang sama, jadi IB2 tidak "kurang dilatih" berbanding B2 di bawah bajet yang sama. Siling IB6 tanpa had `tanh` (IB6raw) hanya memperbaiki KL sebenar .146 → .097 (§2b), dan kedua-duanya memberi AUC siling ≈ .99. Had `tanh` bukan penghalang.

### (b) Siling ekspresiviti pada taburan sebenar. Kapasiti IB6 **mencukupi** untuk memisahkan sense.

[Ukur] Setiap keluarga difit terus kepada 50 taburan sense sebenar (10 satu-sense + 2 × 20 dua-sense), dengan medan `t_s` bebas bagi setiap sense (IB `a ± κ` ialah reparametrisasi bebas dua `t`). Min KL(true ‖ model), terbaik daripada 3 restart, 6000 langkah Adam penuh-batch. AUC: posterior dengan emisi siling dan prior sebenar, pada window segar.

| Keluarga | Dimensi medan / sense | KL min (nats) | AUC_bal 50:50 | AUC_bal 90:10 | AUC_bb 90:10 |
|---|---:|---:|---:|---:|---:|
| B0 (bias sahaja) | 0 | 1.504 | — | — | — |
| B6 | 6 | .761 | .934 | .960 | .843 |
| **IB6 (beku, `tanh`)** | 6 | **.146** (restart .146–.182) | **.985** | .995 | .967 |
| IB6raw (tanpa had) | 6 | .097 | .989 | .996 | .975 |
| B17 | 17 | .087 | .987 | .994 | .967 |
| B21 | 21 | .052 | .988 | .996 | .977 |
| IB8 | 8 | .014 | — | — | — |
| B50 (semakan pengoptimum: boleh diwakili tepat) | 50 | 1e-9 | — | — | — |
| **Oracle** | | 0 | **.992** | .997 | .983 |

[Inferens] Keluarga emisi Ising6 jauh lebih ekspresif daripada log-linear berdimensi sama (B6), tetapi lebih lemah daripada B17/B21 (KL .146 lawan .052–.087). Yang penting untuk gate (i), **emisi IB6 yang betul memberi AUC .985, hampir oracle**. Kapasiti code Ising6 tidak menerangkan AUC .62–.66.

### Data tak terhingga daripada init beku. Kegagalan **kekal**, jadi bukan saiz data.

[Ukur] IB2 dan B2 diinit dengan fungsi init beku masing-masing, kemudian dilatih atas objektif LOO **tepat** untuk window k = 2 di bawah generator, iaitu `J = Σ_{c1,c2} P(c1,c2)[−log Σ_z r(z|c1) p(c2|z)]` (tiada hingar sampel, tiada label). Adam .01, 6000 langkah penuh-batch. Oracle: J = 4.109.

| Seed init | IB2 J | IB2 AUC_bal 50:50 | IB2 ρ dominan 50:50 | B2 J | B2 AUC_bal 50:50 | B2 ρ dominan |
|---|---:|---:|---:|---:|---:|---:|
| 17 | 4.278 | .506 | .95 | 4.149 | .965 | .53 |
| 29 | 4.279 | .553 | .81 | 4.152 | .957 | .53 |
| 43 | 4.261 | .629 | .75 | 4.153 | .961 | .53 |

[Inferens] Dengan data tak terhingga, B2 naik daripada .81–.83 (R3) kepada .96. IB2 tidak naik: .51–.63, dan satu komponen mendominasi (ρ .75–.95, sebenar .5). Kegagalan IB2 bukan disebabkan data terhingga.

### (d) Landskap: titik sejajar-sense lebih baik dalam objektif yang sama. Punca utama ialah **basin pengoptimuman**.

[Ukur] Emisi siling IB6 dipetakan kepada parameter IB2 (`a = (t₀+t₁)/2`, `κ = (t₀−t₁)/2`, π = logit prevalens sebenar):

| Titik | J tepat (k = 2) | AUC_bal 50:50 | ρ dominan 50:50 |
|---|---:|---:|---:|
| IB2 daripada init beku (3 seed, di atas) | 4.261–4.279 | .51–.63 | .75–.95 |
| IB2 sejajar-sense (siling) | **4.258** | .984 | .50 |
| + 3000 langkah tanpa label daripada titik itu | **4.223** | .983 | .52 |

[Inferens] Objektif LOO itu sendiri **lebih suka** penyelesaian yang memisahkan sense, dan penyelesaian itu stabil di bawah turunan tanpa label. Init beku (`κ = .01·N`, code rawak daripada `initial()`, `b_c = 0`) jatuh ke basin degenerate yang lebih buruk: satu komponen menyerap marginal, komponen kedua digunakan untuk perpecahan kecil. Merentas lima titik, J yang lebih rendah sejajar dengan AUC yang lebih tinggi.

[Ukur] Tanda-tanda degenerasi pada checkpoint R3 sebenar (julat atas seed):

| Ukuran | IB2 | B2 | Sebenar |
|---|---|---|---|
| TV antara dua komponen, 50:50 | .49–.53 | .75–.76 | .72 |
| KL(sebenar ‖ komponen padan) / (‖ komponen salah), 50:50 | .76–.91 / 1.52–1.73 | .66–.79 / 2.77–2.86 | |
| KL marginal (campuran sebenar ‖ campuran model), 50:50 | .26–.32 | .11 | |
| KL marginal IB1 (satu komponen) / B1m, 50:50 | .22–.26 / .11 | | |
| \|korelasi\| LLR per-cue model lawan LLR sebenar, 50:50 | .15–.20 | .36–.37 | |
| Perpecahan palsu satu-sense: TV komponen, ρ dominan | .56–.61, .97–.98 | .55–.62, .87–.92 | |

[Inferens] IB2 menggunakan selector **kurang** baik daripada tiadanya untuk marginal: KL marginal IB2 lebih buruk daripada IB1. Ini menerangkan gate (ii): CE IB2 ≈ IB1. Komponen IB2 tidak sejajar dengan sense sebenar (beza KL padan lawan salah ~.7, berbanding ~2.1 bagi B2). Bound C2 dicapai: nisbah max `|Δscore| / 2‖κ‖₁` = .9997–1.000, iaitu sekurang-kurangnya satu cue mempunyai code yang tertumpu pada sudut yang sejajar dengan κ. Ia bukan had yang mengikat, kerana ‖κ‖ siling tidak lebih besar daripada ‖κ‖ terlatih.

### Ringkasan kritik eksperimen

[Inferens] Kegagalan R3 **bukan** bug (a), bukan ketepuan `tanh` atau clip (c), bukan kapasiti code Ising6 untuk pemisahan (b), dan bukan saiz data (data tak terhingga). Punca yang disokong bukti: **pengoptimuman/init membawa IB2 ke basin degenerate**, walaupun objektif yang sama mempunyai titik sejajar-sense yang lebih baik dan stabil. Kapasiti ialah punca kedua yang kecil untuk CE (siling KL IB6 .146 lawan B21 .052; pada data tak terhingga, IB sejajar 4.223 lawan B2 4.15), tetapi bukan untuk AUC.

**Had diagnostik.**
- Objektif tak terhingga hanya k = 2, bukan k ∈ {2,3,4}.
- Titik "sejajar" dibina dengan label sense sebenar; ia hanya membuktikan wujudnya titik yang lebih baik, bukan cara mencapainya.
- Fit siling tidak cembung (restart .146–.182). Hanya 3 seed init.
- Window segar 300 setiap center.
- Spec "kod dan `b_c` daripada `initial()`" berbanding `b_c = 0` (nota R2) ialah butiran init yang mungkin menyumbang kepada basin; ia tidak diuji secara berasingan.

## 3. Kritik hipotesis

**Ramalan yang gagal.** "IB2, dilatih mengikut resipi beku Pindaan 10, memulihkan sense yang diketahui" (gate i) dan "selector memperbaiki held-out-cue CE" (gate ii).

**[Inferens] Apa yang disangkal dan apa yang tidak.**
- **Tidak disangkal:** "selector spin Ising boleh membawa pemboleh ubah sense". [Lean] IB-L2 menyatakan bahawa marginal selector star Ising **sama** dengan posterior campuran bagi sebarang emisi berbentuk jumlah leaf. Bacaan ini betul: selector itu sendiri tepat, jadi soalannya hanya sama ada emisi yang baik boleh dipelajari. [Ukur] Dengan emisi IB6 yang betul, posterior selector memberi AUC .985.
- **Tidak disangkal juga:** "code Ising6 mencukupi untuk pemisahan" (siling .985).
- **Disangkal (di bawah resipi beku):** "pengoptimuman IB2 daripada init Pindaan 10 menemui penyelesaian sense". Ini kegagalan **kebolehpelajaran**, bukan kapasiti, dan bukan mekanisme selector.
- Calon awal ISING_B_RESULTS "code Ising6 sebagai bottleneck kapasiti" **tidak disokong** sebagai punca utama kegagalan AUC. Ia hanya menerangkan sebahagian kecil jurang CE.

**Hipotesis pesaing terkecil.** *H_opt:* family IB2 dan objektif beku betul; kegagalan disebabkan basin init. Contohnya, κ init terlalu kecil berbanding a, dan code cue rawak dengan `b_c = 0`, jadi komponen pertama menyerap marginal sebelum code menjadi informatif sense. Lawannya ialah *H_cap:* had kapasiti code Ising6 menghalang pemisahan.

**Bukti yang membezakan.** Di bawah *H_opt*, perubahan pengoptimuman sahaja (family, objektif, data dan gate tidak berubah) melepasi R3 gate (i) dan (ii). Di bawah *H_cap*, ia tetap gagal, dan hanya code yang lebih besar (contohnya IB8, siling KL .014) membantu. Bukti post hoc di sini (siling .985, titik sejajar lebih rendah J dan stabil) sudah condong kuat kepada *H_opt*, tetapi ia bukan ujian pradaftar.

## 4. Peta matematik ke kod

| Objek | Kod |
|---|---|
| `score(c|t) = b_c + log Σ_u q_c(u) exp(t·u)` | `ising_selector_b.make_functions.scores` (exp-matmul), `cue_code` (`2.5 tanh`, `2 tanh`) |
| `t_± = a ± κ`, z = 0 ↔ h = +1 | `comp_t` |
| Topik `P(c|u) = g(c,u)/G(u)`, `g = e^{b_c} q_c(u)`; berat `π_t(u) ∝ G(u) e^{t·u}` | Tiada dalam kod; dibina dalam `diagnostics.py` dan disemak sama dengan `exp(scores − lse)` (2e-16) |
| LOO CE, posterior | `per_position_loss`, `posterior` (sama dengan B) |

## 5. Lean

[Lean] Fail `IsingBCritic.lean`, namespace `WordEnergy.IsingBCritic`, `import WordEnergy.Boltzmann`.
- **Persekitaran:** Lean 4.36.0, Mathlib `fc4f59e5`. Root projek HEAD `84d4c92`; pokok kerja kotor dengan fail yang tidak berkaitan.
- **Arahan:** `cd theory && lake env lean <scratch>/s7critic/IsingBCritic.lean`, exit 0, tanpa amaran. Versi pertama mempunyai satu ralat `simp` (dibuang) dan amaran pemboleh ubah tidak digunakan dalam `example` (dinamakan semula).

| Id | Pernyataan (U, C terhingga) | Andaian |
|---|---|---|
| C1 `topic_mixture` | `(Σ_u g c u · w u) / Σ_{c'} Σ_u g c' u · w u = Σ_u π(u) · g c u / G u`, dengan `G u = Σ_c g c u`, `π(u) = G u w u / Σ_v G v w v` | `G u ≠ 0` |
| C1 `mix_weights_sum`, `mix_weights_nonneg` | `Σ_u π(u) = 1`; `π(u) ≥ 0` | partition ≠ 0; `g ≥ 0`, `w > 0` |
| C2 `field_lipschitz` | `Σ_u q u e^{t·s_u} ≤ e^{Σ_i |t_i − t'_i|} Σ_u q u e^{t'·s_u}` | `q ≥ 0`, `|s u i| ≤ 1` |
| C2 `free_energy_lipschitz` | `F(t) − F(t') ≤ ‖t − t'‖₁` | ditambah kedua-dua jumlah > 0 |
| C2 `selector_score_gap` | `|F(a+κ) − F(a−κ)| ≤ 2 Σ_i |κ_i|` | sama |
| C3 `identical_codes_ratio` | Jika `g c u = λ g c' u` untuk semua u, maka `p(c|t)/p(c'|t) = λ` untuk setiap medan | partition dan `num c'` ≠ 0 |

**Semakan bukan-vakum.** C2 dicapai tepat pada satu spin (jisim titik pada s = +1, t = 1, t' = 0). C1 `mix_weights_sum` dikenakan pada contoh Fin 2 × Fin 2. Kedua-duanya diperiksa sebagai `example`.

**`#print axioms`.** Ketujuh-tujuh teorem hanya bergantung pada `propext`, `Classical.choice` dan `Quot.sound`. Tiada `sorryAx` dan tiada axiom projek.

**Apa yang dibuktikan dan apa yang tidak.**
- C1 membuktikan bahawa setiap emisi IB, bagi setiap center dan kedua-dua nilai selector, ialah campuran cembung `|U|` = 64 taburan topik yang **dikongsi** oleh semua center. Hanya berat campuran yang bergantung pada medan. Ini struktur kapasiti yang tepat, dan ia menerangkan mengapa keluarga ini terletak di antara B6 dan B17.
- C2 membuktikan bahawa selector hanya boleh menggerakkan score cue sebanyak `2‖κ‖₁`. [Ukur] Bound ini dicapai dalam checkpoint, tetapi ia tidak menghalang siling (§2b).
- C3 membuktikan bahawa cue dengan code sama tidak boleh dipisahkan oleh selector.
- Lean **tidak** meliputi dinamik Adam, basin init, ralat sampel atau AUC. Punca utama (basin) ialah tuntutan empirikal post hoc, bukan teorem.

## 6. Satu tindakan seterusnya: **cabang dengan pindaan pradaftar baharu yang mengubah pengoptimuman sahaja**

[Inferens] Pengguna perlu memutuskan sama ada menulis Pindaan 11 ("IB2-opt"), dibekukan sebelum kod:
- **Tidak berubah:** family IB2 (Ising6, `tanh`), objektif LOO, data R3 `949e3308…`, pasangan, gate R3 (i)–(iii), seed 17/29/43, dan bajet update setiap restart.
- **Berubah (pengoptimuman sahaja):**
  - Warm start: code cue dan `b_c` daripada IB1 terlatih (seed yang sama, data TRAIN).
  - Pecah simetri lebih besar: contohnya κ init .5·N.
  - R restart tetap (contohnya 4). Pilihan per seed dibuat mengikut **loss TRAIN** sahaja, bukan EVAL.
- **Preflight:** jalankan objektif tepat k = 2 (seperti `ceiling_auc.py`) sebelum R3 sebagai semakan kebolehpelajaran.
- **Peraturan keputusan:**
  - Jika R3 lulus, *H_opt* disokong dan R4 boleh diteruskan mengikut Pindaan 10.
  - Jika gagal, *H_cap* atau keluarga yang lebih besar (IB8, atau berbilang blok leaf) menjadi pindaan berasingan.

Critic **tidak** melaksanakan ini, tidak mengubah Pindaan 10 dan tidak menjalankan R4. Code leaf yang lebih besar (IB8) tidak disyorkan sebagai langkah pertama, kerana bukti tidak menunjukkan kapasiti sebagai punca kegagalan AUC.

## 7. Rekod

| Run | Id |
|---|---|
| `ising-b-r3-critic` (nota ini, diagnostik, Lean) | `25757e201ec7410c97a59a57b8d8022f` (eksperimen `word-energy-sense-mechanism-gate`, tag `linked_gate_run = c40657b8…`) |

## Ringkasan bahasa mudah

- Model Ising B gagal mengenal pasti dua makna tersembunyi dalam data sintetik apabila kedua-dua makna sama kerap (50:50).
- Kami menyemak empat kemungkinan punca:
  - **bug kod:** tiada;
  - **had nombor (`tanh`):** jarang berlaku dan tidak penting;
  - **kod 6-spin terlalu kecil:** tidak. Jika diberi taburan yang betul, kod itu memisahkan makna hampir sempurna (.985 lawan sempurna .992);
  - **data tidak cukup:** tidak. Dengan data tak terhingga pun, model jatuh ke penyelesaian yang sama buruk, manakala model klasik B berjaya.
- Penyelesaian yang baik memang wujud dan dinilai lebih baik oleh objektif latihan. Masalahnya ialah **titik permulaan latihan** membawa model ke "lembah" yang salah, iaitu satu komponen membuat hampir semua kerja.
- Jadi, idea "spin selector Ising boleh membawa makna" belum disangkal. Yang gagal ialah resipi latihan.
- Langkah wajar: pindaan baharu yang hanya mengubah cara latihan dimulakan (warm start, beberapa restart dipilih ikut loss latihan), dengan ujian dan ambang yang sama.
