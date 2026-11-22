# Kritik bebas: Stage 2 gate mekanisme sense (teks semula jadi WikiText)

22 November 2026. Critic bebas (Claude Opus 5.5), mengikut checkpoint critic dalam AGENT.md. Pemicu: gate pra-daftar Pindaan 6 gagal (`gate_passing_arms = []`).

**Objek yang disemak:**
- [SENSE_MECHANISM_GATE_PROTOCOL.md](SENSE_MECHANISM_GATE_PROTOCOL.md) v3 + Pindaan 1–6 (Pindaan 6 = spesifikasi Stage 2 dan peraturan berhenti).
- Branch `sense-mechanism-gate`, HEAD `186cd9d` (dirty tree: hanya fail untracked yang tidak berkaitan dengan Stage 2, lihat git status).
- MLflow `word-energy-sense-mechanism-gate`:
  - data `3ee7af80e7734913a622d451a349a6c0` (200k TRAIN / 20k GATE, 540 artikel fit, vocabulary 2,000);
  - 12 run `stage2-{C,D,V0,V1}-seed{17,29,43}`;
  - ringkasan gate `2355fddcbd1d47eba2ceef9e02a10225`.
- Kod: `word_energy/star_posterior.py`, `word_energy/sense_gate_training.py`, `scripts/build_sense_gate_windows.py`, `scripts/train_sense_gate_stage2.py`, `scripts/run_sense_gate_stage2.py`, `tests/test_sense_gate_stage2.py`.

**Batasan semakan:**
- Tiada latihan semula. Tiada kod beku atau protokol diubah. Checkpoint hanya dibaca.
- SemCor (`data/semcor`) dan artikel holdout tidak disentuh. Hanya window TRAIN/GATE daripada artikel fit dibaca.
- Semua angka ialah simulasi CPU klasik (enumerasi tepat 64 state). Tiada THRML, Torx atau hardware.
- Skrip scratch (di luar repo), dilampirkan pada run MLflow critic sebagai `critic/scratch/`:
  `C:\Users\MUHAMA~1\AppData\Local\Temp\claude\f923afe8f7ff3cb5\e10ef8fd-21f3-4ebc-8f76-b0d511baf489\scratchpad\s2critic\` — `runs.py`, `diag.py`, `diag2.py`, `diag3.py`, `qstar.py`, `tied.py`, output JSON, dan `lean\SenseGateStage2Critic.lean`.

**Label:** **[Ukur]** dikira atau diperiksa sendiri; **[Lean]** kernel-checked di bawah hipotesis yang dinyatakan; **[Inferens]** tafsiran.

## Ringkasan keputusan

1. **Pengukuran sah** [Ukur]. G2 dikira semula secara bebas dan sepadan tepat (contohnya C17 `S_native` .0015516 berbanding log .00155). Parity posterior JAX dengan `StarPosterior` ≤2.2e-16 dalam keenam-enam run Ising. λ dibaca dengan betul (`g.sum()` = λ, kerana softmax menjumlah 1). Konvensyen `/k` sama dalam latihan dan gate. G3 ≈1e-18. Kegagalan G2 **bukan** bug pengukuran.
2. **Kegagalan konsisten merentas seed** [Ukur]. C: 0/3, D: 0/3, dengan margin besar (C ≤.0018, D ≤.046 berbanding ambang .10). Seed tambahan tidak akan mengubah keputusan.
3. **Mekanisme kegagalan: center code tajam yang sejajar dengan medan konteks tipikal**, bukan cue yang rata [Ukur]:
   - Cue q_c hampir point mass (entropy .08 nats bagi C, .73–.88 bagi D; maksimum 4.16).
   - Medan konteks besar (osc median 6.6–7.6 nats, iaitu 55–65% daripada bound 2λ).
   - Tetapi kelebihan medan ke atas state teratas target hanya .005–.13 nats (median). State teratas target ialah argmax medan konteks bagi kebanyakan window.
   - Counterfactual: cue ditajamkan → `S` tidak berubah; prior target diratakan → `S` ≈ .42–.49.
4. **G2 pada teks semula jadi ialah saringan negatif yang sah, tetapi tidak cukup sebagai saringan positif** [Ukur]. Parameter **awal** yang belum dilatih (q hampir seragam) sudah memberi `S` ≈ .15 dan lulus G2. Latihan menurunkannya kepada .001 (C) dan .02–.05 (D).
5. **Hipotesis bersaing terkecil, R (role-tying)** [Ukur + Inferens]. Setiap perkataan memakai satu code `q_w` untuk dua peranan: prior center dan sumber mesej cue. Ujian relaksasi (seed 17) menunjukkan:
   - Jika hanya peranan center bagi target dioptimumkan, loss arm itu sendiri turun dan `S` naik ke .13 (C) / .18–.21 (D).
   - Jika code yang sama dimasukkan ke kedua-dua peranan, loss O1 penuh **naik** bagi 9/12 target (D).
   - Jadi konflik peranan dalam code yang dikongsi menghalang anjakan ini. Bajet optimisasi kurang mungkin menjadi punca.

## 1. Fakta yang diukur

### 1.1 Gate akhir (update 6000, window GATE)

| Run | Arm | Seed | λ | G1 | `S_native` | p90 per-target | `S_zero` | Loss 100 terakhir |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `eb4a6d230a35…` | C | 17 | 5.834 | .988 | .00155 | .208 | 2e-19 | .616 |
| `eb5fbe59fef5…` | C | 29 | 5.707 | .976 | .00176 | .107 | 3e-19 | .627 |
| `f915c3ab4d1b…` | C | 43 | 5.827 | .986 | .00107 | .084 | 2e-19 | .622 |
| `26058866…` | D | 17 | 5.9996 | .9995 | .0360 | .196 | 3e-18 | 6.341 |
| `6a37900f…` | D | 29 | 5.9997 | .9995 | .0460 | .221 | 4e-18 | 6.351 |
| `2b228bd8…` | D | 43 | 5.9994 | .9995 | .0175 | .146 | 2e-18 | 6.395 |
| V0 (`c02358f2…`, `92c1dc5d…`, `b4261390…`) | vector O0 | 17/29/43 | – | – | – | – | – | .359/.367/.364 |
| V1 (`2bf48fca…`, `07776250…`, `c84102ea…`) | vector O1 | 17/29/43 | – | – | – | – | – | 5.444/5.443/5.474 |

- Fakta ringkasan dalam permintaan disahkan daripada artifact `results.json` dan `gate_trajectory.json`.
- Trajektori `S_native` (setiap 1000 update): C **menurun** (.0055 → .0016 bagi seed 17; corak sama bagi 29/43). D mendatar pada .017–.059.
- Loss mendatar: purata per 1000 update bagi C17 .702, .649, .636, .622, .623, .618; bagi D17 6.449, 6.369, 6.360, 6.344, 6.347, 6.347. Ini 3.84 epoch atas 200k window.
- λ C berhenti di bawah had (5.7–5.8, setelah naik dari 5.13 pada update 1000). λ D tepu pada had 6.0.
- Rung pra-latihan (dalam `config.json` setiap run): autodiff berbanding finite difference sepadan hingga ≈1e-9 relatif, dan parity posterior ≤2.2e-16.

### 1.2 Set target G2

- [Ukur] Penapis "≥20 window GATE, bukan 30 teratas" memilih tepat **80 target** dengan ID 30–188. Inilah 80 perkataan bukan-stop yang paling kerap, dengan 2,673 window GATE.
- Contoh: they, not, one, its, also, after, her, two, or, have, has, been, who … like, end, states, people, back, received, single. Kebanyakannya function word atau perkataan sangat kerap.
- Penapis ini dibekukan dalam Pindaan 6 dan dilaksanakan dengan betul. Tetapi kesannya ialah G2 diukur pada perkataan yang tidak dipilih kerana polisemi.

### 1.3 Diagnostik checkpoint (median atas window GATE bagi 80 target, kecuali dinyatakan)

| Kuantiti | C (17/29/43) | D (17/29/43) |
|---|---|---|
| Entropy `q_t` target (nats; maks 4.16) | .038/.033/.030 | .55/.51/.35 |
| Jisim teratas `q_t` | .995/.995/.996 | .845/.844/.922 |
| Jurang unary teratas−kedua bagi target | 5.81/5.68/6.00 | 2.18/2.00/2.96 |
| Entropy `q_c` pada kejadian cue | .093/.081/.081 | .73/.73/.88 |
| ‖E_q[u]‖ cue (maks √6 = 2.449) | 2.434/2.436/2.436 | 2.230/2.231/2.177 |
| Osc medan konteks Σ_c log m_c (nats) | 7.52/7.37/7.57 | 6.99/6.94/6.64 |
| … sebagai pecahan bound 2λ | .64/.65/.65 | .58/.58/.55 |
| Kelebihan medan ke atas state teratas target, `max_s f(s) − f(s*_t)` (q10/q50/q90, seed 17) | 0/.014/1.90 | 0/.036/1.55 |
| Pecahan cue yang berkongsi state teratas target | .24/.27/.28 | .25/.24/.19 |
| Bilangan state teratas berbeza (bukan-stop) | 58/61/59 | 56/59/63 |
| \|tanh b\| > .95 atau \|tanh J\| > .95 | 0 | 0 |
| Counterfactual: cue → point mass di argmax, `S` | .0016/.0017/.0010 | .045/.055/.024 |
| Counterfactual: `q_t` seragam, `S` | .487/.477/.489 | .438/.435/.424 |
| Bilangan target dengan TV ≥ .1 (/80) | 13/9/6 | 27/24/14 |

**Bacaan [Ukur]:**
- Tiada collapse global: 56–63 daripada 64 state dipakai sebagai state teratas, dan perkongsian 5 teratas ≤6.4%.
- Had unary tidak mengikat.
- Cue **tidak** rata. Code cue hampir deterministik, jadi mesejnya besar.
- Medan konteks tidak lemah (≥55% daripada bound). Tetapi arahnya hampir selalu menyokong state teratas target. Kelebihan median ≈0, walaupun hanya 19–28% cue berkongsi state teratas yang sama. Majoriti tanda per spin cue cenderung sama dengan code target.
- Pada C, prior target sangat tajam (jurang 5.8 nats), jadi kelebihan medan yang kecil tidak menganjakkan posterior.

### 1.4 Kawalan init dan kebergantungan pada frekuensi (deskriptif, bukan gate)

- **Parameter awal** (`init_params(seed, 2000, 6.0, 5.5)`, tanpa latihan; entropy median 3.74 nats): `S` atas 80 target = **.156/.152/.149**. Init sudah **lulus** G2. Ini berlaku dalam semua band frekuensi (.147–.166).
- **Set target lebih luas** pada window GATE (≥8 window, mengikut band ID):

  | Band ID | n | C `S` (17/29/43) | D `S` (17/29/43) |
  |---|---:|---|---|
  | 30–200 | 166 | .008/.004/.006 | .081/.082/.068 |
  | 200–600 | 157 | .012/.012/.011 | .156/.112/.161 |
  | 600–2000 | 27 | .015/.011/.024 | .213/.185/.240 |

- Spearman antara TV per-target dan kiraan train: C −.16 hingga −.29; D −.21 hingga −.43 (p ≤ .003). Semakin jarang perkataan, semakin kurang ia dilatih dan semakin dekat ia dengan init yang rata, maka TV-nya semakin tinggi.
- Window TRAIN memberi corak yang sama (`diag.json`, `train_window_bands`).

### 1.5 Ujian relaksasi peranan center (seed 17, 80 target G2, deskriptif)

Bagi setiap target t, semua parameter lain dibekukan, termasuk peranan t sebagai cue, `g` dan prior. Hanya **peranan center** `q_t` dioptimumkan untuk loss arm itu sendiri atas 200k window TRAIN (O1 tepat; O0 sebagai jangkaan atas negative seragam). L-BFGS dimulakan dari `q_t` learned dan dari keadaan seragam; yang terbaik diambil. Kemudian `S` dikira semula pada window GATE.

| Arm / keluarga | Δloss per window positif t (median) | `S` learned → relaksasi | Pecahan ≥ .1 | Entropy `q_t` → |
|---|---:|---|---:|---|
| D, `q_t` bebas 64 state | −.092 | .038 → .176 | .78 | .55 → 1.35 |
| D, keluarga Ising6 (21 param) | −.095 | .038 → .208 | .88 | .55 → 1.35 |
| C, `q_t` bebas 64 state | −.015 | .0017 → .132 | .54 | .04 → .64 |

**Ujian tied** (D17, 12 target, setiap target ke-7): `q_t*` Ising6 daripada relaksasi dimasukkan ke **kedua-dua** peranan, dan loss O1 penuh atas 200k window dikira semula.
- Δ tied median **+.062** nats per window positif. Loss naik bagi 9/12 target. Sebaliknya Δ untied median −.079.
- Target dengan kejadian cue paling banyak (they 4,607; two 4,083; new 3,204) semuanya rugi apabila tied.
- Tiga target dengan Δ tied < 0 (ID 65, 92, 147; −.013 hingga −.042) menunjukkan sedikit ketakpegunan yang tinggal.

**Had:** satu seed; 12 target bagi ujian tied; dan titik tied yang diuji ialah optimum untied, bukan optimum tied. Ia menunjukkan arah, bukan optimum global.

## 2. Kritik eksperimen (soalan 1)

| Calon punca | Status | Bukti |
|---|---|---|
| Ralat definisi statistik G2 / pensampel | **Ditolak** [Ukur] | Pengiraan semula bebas sepadan; `between_window_tv` memilih pasangan berbeza; median-of-median sama seperti spesifikasi Pindaan 6. |
| Penapis target | **Kelemahan reka bentuk, bukan punca kegagalan C** [Ukur] | 80 target paling kerap. C gagal dalam semua band (≤.024). D melepasi .10 dalam band jarang, tetapi berkorelasi negatif dengan kiraan latihan dan berada pada tahap init (.15), jadi tidak boleh diatribusikan kepada mekanisme yang dipelajari. |
| Pembinaan window GATE | **Ditolak** [Ukur] | `windows_for` dan ujian tertib cue lulus; k∈{2,3,4}; GATE disjoint daripada TRAIN; hash data diperiksa oleh `load_windows`. |
| Ketakpadanan parameterisasi latihan dengan posterior gate | **Ditolak** [Ukur] | Parity ≤2.2e-16; `unary_logits` 2.5/2 sama dengan `logq` JAX; `/k` sama. |
| Mesej cue hampir rata kerana q_c berentropi tinggi | **Ditolak** [Ukur] | Entropy cue .08 (C) / .73–.88 (D); ‖E u‖ ≈ 2.2–2.44; menajamkan cue tidak mengubah `S`. |
| λ dibaca di tempat salah / tanda / `/k` | **Ditolak** [Ukur] | λ = `g.sum()` = 6σ(a); bound 2λ tidak dilanggar; G3 ≈1e-18. |
| Bajet update terlalu kecil | **Tidak mungkin bagi C, tidak konklusif bagi D** [Ukur + Inferens] | Loss mendatar sejak update ≈3000; `S` C menurun dengan latihan. Bagi D, ujian tied menunjukkan arah anjakan TV meningkatkan loss penuh, jadi lebih banyak update dengan objective yang sama tidak dijangka menaikkan TV. |
| Seed tidak cukup | **Ditolak** | 3/3 gagal bagi setiap arm, dengan margin ≥2×. |
| Kawalan lemah | **Sebahagian** [Ukur] | G2 tanpa selektiviti boleh dilepasi oleh init yang tidak dilatih. Jadi G2 ialah saringan negatif yang sah (gagal = konteks hampir tidak menganjakkan posterior), tetapi lulus G2 tidak akan membuktikan mekanisme. Matched vector V0/V1 mencapai loss lebih rendah (V0 .36 berbanding C .62; V1 5.45 berbanding D 6.36). Ising6 tiada kelebihan ramalan pada teks ini. |
| G1 | **Lulus secara remeh** [Ukur] | Bound `B = Σ 2|g_i|` ≈ 11.4–12 nats ialah kes terburuk (cue sejajar sempurna melawan mod). Kelebihan sebenar ≈0, jadi G1 = .98–.9995 tidak bermakna di sini, seperti yang telah diberi amaran oleh §4. |

**Kesimpulan eksperimen [Inferens]:** Kegagalan G2 Stage 2 adalah sah dan bukan artefak pengukuran. Satu-satunya kelemahan yang bermakna ialah reka bentuk G2 pada teks semula jadi: set target kerap, dan tiada null yang menolak init. Kedua-duanya tidak menyelamatkan C atau D.

## 3. Kritik hipotesis (soalan 2)

**Ramalan yang gagal.** Ising6 star, dengan code `q_w` yang dikongsi, dilatih dengan ramalan center O0/O1 pada λ≤6 (λ awal 5.5), diramal memberi median TV antara window ≥.10 bagi target bukan-stop yang kerap pada teks WikiText. Ramalan ini gagal. Sebaliknya, latihan **mengurangkan** kebergantungan konteks berbanding init (.15 → .001–.05).

**Adakah ini menyangkal hipotesis?** [Inferens]
- **Menyangkal** versi operasi ini: mekanisme star dengan code dikongsi dan objective ramalan center, pada data ini dan bajet ini, tidak menghasilkan anjakan bergantung konteks yang besar bagi perkataan kerap. Penjelasannya diukur: center code tajam sejajar dengan medan konteks purata, iaitu penyelesaian unimodal "kompromi". Ini sejajar dengan penemuan Stage 1 v1 (Q): objective sendiri memilih penyelesaian buta-sense apabila tiada struktur yang memaksa bimodality.
- **Tidak menguji** dakwaan khusus polisemi:
  - tiada label sense;
  - target G2 kebanyakannya function word;
  - SemCor kekal tertutup mengikut peraturan berhenti.
  Kejayaan Stage 1 (ujian P) berlaku dalam generator yang direka supaya Bi menang (Pindaan 3). Teks semula jadi tiada jaminan itu.

**Bukti yang akan mengubah kesimpulan:**
- Arm dengan satu perubahan (code center dan cue dipisahkan) melepasi G2 pada 80 target yang sama, dengan `S` jelas di atas init (.15) dan loss tidak lebih buruk. Ini menyokong R dan menunjukkan mekanisme star masih berupaya di bawah code yang tidak dikongsi.
- Sebaliknya, jika arm itu kekal ≤ .05, hipotesis mekanisme star dengan objective ramalan center patut ditolak bagi teks semula jadi.

**Hipotesis bersaing terkecil — R (role-tying):**
- Satu code 6-spin `q_w` berfungsi sebagai prior center dan sumber mesej cue.
- Peranan cue memberi ganjaran kepada code yang tajam (mesej informatif). Peranan center memberi ganjaran kepada `q_t` yang lebih luas atau berbilang mod.
- Objective bersama memilih code tajam, jadi posterior center tidak beranjak.
- Bukti: ujian relaksasi dan tied (§1.5). Untied menurunkan loss dan menaikkan `S` ke .13–.21; tied menaikkan loss bagi 9/12 target.
- R berbeza daripada Q (objective ramalan center sendiri buta-sense). Dalam relaksasi untied, objective yang **sama** memilih `q_t` yang lebih bergantung konteks. Jadi kekangan perkongsian peranan lebih mengikat daripada bentuk objective.

## 4. Status Lean 4

**Claim matematik yang dikenal pasti:**
1. Bound G1 `log ratio − ΔL ≤ Σ_{i∈D} 2|g_i|`: sudah kernel-checked oleh critic terdahulu (`WordEnergy.SenseGateCritic.posterior_logratio_le`). Tidak diulang. Di sini ia hanya menjelaskan mengapa G1 remeh.
2. **Baharu (menerangkan kegagalan G2): bound target-tegar.** Jika state `s0` mempunyai jisim prior `q0`, dan kelebihan medan konteks setiap window ke atas `s0` ≤ Δ, maka TV antara dua window ≤ `(1−q0)e^Δ / (q0 + (1−q0)e^Δ)`.

**Pernyataan [Lean]** (fail `SenseGateStage2Critic.lean`, namespace `WordEnergy.SenseGateStage2Critic`):
- `top_mass_ge`: bagi jenis terhingga ι, `q ≥ 0`, `q s0 > 0`, `∀ s, f s ≤ f s0 + Δ`, kita ada `q s0 / (q s0 + (Σq − q s0) e^Δ) ≤ q s0 e^{f s0} / Σ_s q s e^{f s}`.
- `tv_le_of_common_mass`: jika `p, r ≥ 0`, `Σp = Σr = 1`, dan `a ≤ p s0`, `a ≤ r s0`, maka `(Σ|p − r|)/2 ≤ 1 − a`.
- `window_tv_le`: gabungan, dengan `Σq = 1` dan dua medan `f, g` yang masing-masing memenuhi kelebihan ≤ Δ.
- **Andaian:** set state terhingga; β=1 diserap; medan `f` sebarang fungsi nyata (jadi meliputi `Σ_c log m_c(s)` dengan sebarang `g`, `/k` dan `q_c`). Bound **tidak** bergantung pada struktur Ising.

**Arahan dan keputusan:**
- Root: `projects/word-energy/theory`. Lean 4.36.0 (commit `611c117`), Lake 5.0.0, Mathlib `fc4f59e5` (pin sedia ada). Fail diimport melalui `WordEnergy.Boltzmann`; `import Mathlib` penuh tidak dibina dalam cache, jadi ia ditukar.
- `lake env lean …/SenseGateStage2Critic.lean` → **EXIT 0**, tanpa `sorry` (grep = 0).
- Probe `AxiomProbe.lean` (salinan + `#print axioms`) → EXIT 0. Ketiga-tiga teorem bergantung hanya pada `propext, Classical.choice, Quot.sound`.
- sha256 fail: `62921b2e77faa470f2f9664505c1b81beea69feb7c12888cab36d987a5a070d9`. Dilampirkan pada run critic sebagai `critic/lean/`.

**Kaitan numerik [Ukur]:**
- Komponen per-window (`1 − p(s*_t) ≤ (1−q0)e^Δ/(q0+(1−q0)e^Δ)`) disemak atas semua 2,673 window GATE bagi setiap checkpoint: **0 pelanggaran**.
- Median bound: C .004–.006 (realisasi .001); D .047–.143 (realisasi .011–.041). Jadi, pada C, `q0 ≈ .995` dan Δ ≈ .01 secara kuantitatif mengehadkan TV pada ≪ .10.

**Had:** Lean menyemak ketaksamaan yang dikodkan sahaja. Ia tidak menyemak bahawa NumPy mengira `f` dan `q` dengan betul (parity dan ujian projek meliputinya), tidak menyemak hipotesis R, dan tidak menyemak tingkah laku latihan.

## 5. Tindakan seterusnya (satu, terhad)

**Branch hipotesis: pra-daftar satu ujian R, dengan satu pemboleh ubah.** Pelaksanaan memerlukan keputusan pengguna; peraturan berhenti Pindaan 6 kekal (SemCor tertutup).

- **Satu-satunya perubahan:** arm D-u = arm D Stage 2 dengan code center `q_w^ctr` dan code cue `q_w^cue` yang berasingan. Unary Ising6 kedua (21 param) bagi setiap perkataan; init kedua-duanya sama dengan init D.
- **Kekal:** data `3ee7af80…`, seed 17/29/43, 6000 update, batch 128, Adam .01, clip 5, λ_max 6, λ awal 5.5, O1 tepat, prior, G1/G2/G3 dan 80 target yang sama.
- **Laporan deskriptif wajib** bersama G2:
  - `S` pada parameter init (rujukan ≈.15);
  - counterfactual `q_t` seragam;
  - matched vector V1 (loss).
- **Ramalan R:** D-u lulus G2 dalam ≥2/3 seed, dengan `S` > `S_init`.
- **Tafsiran beku:**
  - D-u lulus → R disokong. Barulah keputusan SemCor sekali boleh dipertimbangkan, dengan keputusan pengguna.
  - D-u gagal (≤.05) → tolak mekanisme star dengan ramalan center bagi teks semula jadi. Jangan buat lelaran lanjut tanpa perubahan objective yang dipra-daftar.
- **Had yang mesti dinyatakan:**
  - Pemisahan code menggandakan parameter unary, jadi V1 perlu dibandingkan pada bilangan parameter yang setara (42 dimensi), atau perbezaan ini mesti dinyatakan.
  - Pada laluan THRML, code berasingan bermaksud nod center dan leaf bagi perkataan yang sama mempunyai bias berlainan; ia masih star tetap per window.
  - Semuanya simulasi CPU klasik.

Lelaran ini tidak boleh menukar ambang, penapis target atau definisi G2 secara retroaktif. Jika pengguna mahu penapis polisemi atau null init dijadikan gate, ia mesti menjadi pindaan bertarikh sebelum sebarang latihan.
