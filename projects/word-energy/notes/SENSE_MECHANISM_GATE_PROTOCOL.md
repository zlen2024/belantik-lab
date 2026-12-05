# Gate mekanisme sense dan bajet coupling: protokol DRAF

**Status: v3 DIBEKUKAN (protokol), 22 November 2026. Belum ada kod latihan.**

- v2 disemak oleh [critic bebas](SENSE_MECHANISM_GATE_PROTOCOL_CRITIC.md). Pengguna menerima keempat-empat item semakannya, dan v3 melaksanakannya.
- Pengguna bersetuju dengan threshold §4/§5 dan `λ_max = 6.0` (lihat §8).
- Pembekuan berlaku dalam **dua langkah**:
  1. Commit ini membekukan reka bentuk, gate, threshold, arm dan tafsiran.
  2. Commit kedua membekukan kod `star_posterior.py`, `planted_polysemy.py` (termasuk nilai N dan nisbah noise), ujian §3, oracle dan witness, sebelum sebarang latihan model.
- Perubahan reka bentuk selepas ini memerlukan pindaan bertarikh yang eksplisit, bukan suntingan senyap.
- **Pindaan 1** (di hujung dokumen): kawalan λ=ε menjadi deskriptif, dengan persetujuan pengguna. Langkah kedua dibekukan bersamanya.

**Perubahan daripada v2:**
1. Faktor U (τ) digantikan dengan faktor W (had λ).
2. Tambah oracle, existence witness, kawalan λ=ε, readout purata-spin cue, dan arm sejarah H. Syarat kesahan "H dan A mesti gagal" dibekukan.
3. G2 ditakrif semula sebagai TV antara window dengan syarat selektiviti. G3 kini melalui laluan kernel.
4. Pelaksanaan posterior baharu dengan assertion k dan cache per checkpoint.
5. Data Stage 2 ditentukan.
6. Medan kontrak dilengkapkan.

## 1. Bukti yang mencetuskan protokol ini

Semua probe sense 19–22 November (TWSI, SWORDS, WiC, SemCor centroid, learned W) memakai posterior star tepat yang sama:

`p(s|ctx) ∝ q_t(s) Π_{c=1..k} m_c(s)`, `m_c(s) = Σ_u q_c(u) exp(Σ_i (g_i/k) s_i u_i)`, `q_w(s) ∝ exp(L_w(s))`, `L_w(s) = 2.5 tanh(b_w)·s + 2 tanh(J_w)·(s_i s_j)_{i<j}`, `g = λ softmax(r)`, `λ = 1.5 sigmoid(a)`.

Audit post-hoc tanpa label, dalam MLflow `word-energy-sense-mechanism-gate`, run `63ba435a0478407193b1b63bb90d59d7` (`scripts/audit_sense_mechanism_posthoc.py`). Critic mengira semula semua angka secara bebas dengan tertib state lain, dan semuanya sepadan:

| Checkpoint | λ | H median | jisim teratas | jurang top−kedua | G1 (/2000) | TV cue rawak k=2/4 |
|---|---:|---:|---:|---:|---:|---|
| 17 fixed | 0.80 | 0.441 | 0.918 | 3.24 | 106 | .0082/.0062 |
| 17 learned | 1.35 | 0.401 | 0.926 | 3.34 | 165 | .0126/.0099 |
| 29 fixed | 0.80 | 0.458 | 0.913 | 3.18 | 119 | .0084/.0064 |
| 29 learned | 1.33 | 0.401 | 0.926 | 3.34 | 189 | .0122/.0095 |
| 43 fixed | 0.80 | 0.452 | 0.914 | 3.21 | 125 | .0093/.0063 |
| 43 learned | 1.35 | 0.417 | 0.922 | 3.22 | 180 | .0140/.0112 |

Fakta tambahan daripada critic:
- State kedua terbaik ialah jiran satu-flip bagi 98–99% perkataan. Bound berkesan ialah `2g_i ≤ 0.39–0.66` nat, berbanding jurang ≈3.2.
- `|tanh b|` median ≈0.19, dan tiada yang >0.95. Had unary **tidak mengikat**.
- λ learned naik secara monotonik ke arah had 1.5 (contohnya 0.87 → 1.19 → 1.35), dan loss masih turun.

**Had audit `63ba435a…`:**
- Semakan λ=0 di sana tautologi, kerana `posterior()` memulangkan prior sebelum laluan kernel.
- Teks `data_hash` menyatakan sha256 checkpoint ada dalam `results.json`, sedangkan ia hanya di-assert semasa run.
- Versi SciPy tidak dicatat.
- Cue rawak bukan bound atas bagi cue semula jadi.

Kegagalan serupa dilihat pada corpus toy 227 ([audit feasibility](ISING_CAPACITY_FEASIBILITY_AUDIT_RESULTS.md), [galakan entropy](ISING_ENTROPY_INTERVENTION_RESULTS.md)).

**Hipotesis bersaing (semuanya inferens):**
- **W, bajet coupling (utama):** had λ≤1.5, pembahagian `/k` dan coupling diagonal menghadkan jumlah pengaruh konteks pada `e^{2λ}`, tak kira bilangan cue. λ yang menekan had ialah bukti langsung.
- **O, objective:** pair margin dengan negatives tetap tiada tekanan untuk bimodality `q_w`. Ini munasabah, tetapi belum ditunjukkan. Ia juga serasi dengan latihan yang pendek (237 update).
- **U, unary dominance struktur:** **tidak disokong**, kerana had unary tidak mengikat. Ia digugurkan sebagai faktor.
- **Kapasiti 6-spin diagonal, atau data/cue lemah:** belum diuji. Ini dikawal oleh oracle, witness dan arm H/A dalam Stage 1.

Draf [SEMCOR_LINEAR_READOUT_PROTOCOL.md](SEMCOR_LINEAR_READOUT_PROTOCOL.md) tidak dijalankan sebagai run berasingan. Reka bentuk ridge fit-only itu diserap ke Stage 2, berserta kawalan §5.

## 2. Kad claim matematik: bound G1 (Lean kernel-checked)

- **Jenis:** ketaksamaan matematik tepat.
- **Domain:** spin `{-1,+1}^d`; `q_c ≥ 0` dengan `Σ q_c = 1` pada sebarang set state leaf terhingga; `g ∈ ℝ^d` (bertanda dibenarkan); `n ≥ 1` cue, setiap satu berkekuatan `g/n`; β=1 diserap; `Z > 0`.
- **Pernyataan:** `log[p(s|ctx)/p(s'|ctx)] − [L(s) − L(s')] ≤ B(s,s') := Σ_{i: s_i≠s'_i} 2|g_i|`.
- **Akibat:** jika `L_t(s*) − L_t(s') ≥ B(s*,s')` untuk setiap `s'≠s*`, tiada konteks boleh menjadikan `s'` **mengatasi atau menyamai** `s*`. G1 mengira perkataan yang tidak dikecualikan; ia syarat perlu sahaja.
- **Kesamaan:** dicapai apabila `q_c` disokong pada set pemaksimum `{u : u_i = sign(g_i(s_i−s'_i)), i∈D}` (`2^{d−|D|}` state), tidak semestinya point mass. Dengan softmax positif, λ>0 dan `s≠s'`, ketaksamaan adalah ketat. Ketatnya ini **tidak** dibuktikan dalam Lean.
- **Lean:** `WordEnergy.SenseGateCritic.posterior_logratio_le` disemak dalam `projects/word-energy/theory` (Lean v4.36.0, Mathlib `fc4f59e5`):
  - `lake env lean SenseGateBound.lean` EXIT 0, tanpa `sorry`.
  - `#print axioms` = `propext, Classical.choice, Quot.sound`.
  - Lema `message_le` dan `product_le`, serta satu contoh yang menunjukkan bound dicapai.
  - Fail (sha256 `5bbffab2…3cfe`) dilampirkan pada run `63ba435a…` sebagai `critic/lean/`.
  - Lean **tidak** mengesahkan bahawa kod NumPy sepadan dengan formula.
- **Kod:** `kernel = exp((STATES*(lam*relative/k))@STATES.T)` dalam `scripts/evaluate_learnable_w_semcor.py`. Fixture enumerasi bebas `k=2` sepadan sehingga `5.6e-16`. Latihan pasangan memakai `k=1` tanpa `/k`. Jika cue tidak dinormalkan, bound menjadi `k·B`.

## 3. Pelaksanaan posterior baharu (sebelum mana-mana stage)

Tulis `word_energy/star_posterior.py`. Jangan ubah evaluator sejarah. Syarat:
- **Tiada jalan pintas λ=0:** g=0 tetap melalui kernel.
- **Assert `k ∈ {2,3,4}`:** window lain ditolak dengan error, bukan diberi prior secara senyap.
- **Cache per checkpoint:** dikunci oleh `(checkpoint sha256, λ, k)`.
- **Ujian bebas:**
  - enumerasi bersama penuh untuk `d=6, k=2` (64³) dan `k=3` (64⁴);
  - untuk `k=4`, enumerasi pada model rawak `d=3` (8⁵);
  - toleransi `1e-12`;
  - g=0 mesti memberi `p(s|ctx) = q_t` dan TV antara window = 0 melalui laluan kernel.
- Ujian-ujian ini di-commit bersama pembekuan.

## 4. Gate mekanisme (Stage 0 definisi)

Semua gate tanpa label dan dikira pada window **fit** sahaja.

- **G1, flippability:** pecahan perkataan sasaran yang tidak dikecualikan oleh bound §2 pada kekuatan native. Lulus ≥ **0.50**. G1 ialah syarat perlu. Ia boleh lulus secara remeh, jadi ia tidak pernah cukup sendirian.
- **G2, TV antara window dengan selektiviti:**
  - Bagi setiap target, ambil 200 pasangan window rawak bagi target yang sama, dan kira median `TV(p(s|ctx₁), p(s|ctx₂))`.
  - `S_poly` = median merentas target polysemous; `S_mono` = median bagi monosemous.
  - Lulus: `S_poly ≥ 0.10` **dan** `S_poly ≥ 2·S_mono`.
  - Pada synthetic, lapor juga TV antara kluster bagi polysemous.
  - Pada teks semula jadi tanpa label sense, hanya TV antara window keseluruhan dilapor (§6).
- **G3, kawalan laluan kernel:** g=0 melalui kernel mesti memberi TV=0 dan G1=0 sehingga `1e-12`. Gagal G3 bermaksud bug.
- **Deskriptif:** entropy `q_w`, jisim teratas, jurang satu-flip, dan pecahan ≥2 mod tempatan bagi poly berbanding mono.

## 5. Stage 1 — synthetic planted polysemy

### 5.1 Generator, oracle dan witness (sebelum latihan model)

- **Generator** (`word_energy/planted_polysemy.py`, deterministik):
  - N center: separuh polysemous (dua kluster konteks berasingan), separuh monosemous (satu kluster).
  - Setiap window ada tepat 2–4 cue, termasuk cue noise. Nisbah noise ditetapkan dalam kod sebelum pembekuan. Window dengan k di luar {2,3,4} tidak boleh dijana.
  - Split train/validation/test.
  - Latihan model tanpa label sense.
- **Oracle:** NB dan ridge pada cue-bag (alpha 1.0) pada validation, dilatih fit-only.
  - Syarat: kedua-duanya ≥ **0.90** sense balanced accuracy.
  - Jika tidak, generator terlalu sukar. Revise **generator sahaja**, sebelum sebarang latihan model, berdasarkan oracle sahaja. Rekod setiap versi.
- **Existence witness:** parameter dibina tangan dalam kelas model yang sama.
  - Center polysemous: ferromagnet simetri dengan mod antipodal `±1`, jadi `B = 2λ`.
  - Cue: point mass sejajar dengan setiap mod.
  - Mesti lulus G1, G2 dan sense ≥0.80 bagi **kedua-dua** had λ (1.5 dan 6.0).
  - Jika witness gagal pada λ≤1.5, kelas model dengan had itu tidak berupaya secara prinsip. Rekod ini sebagai keputusan tersendiri; ia menyokong W.

### 5.2 Arm latihan

Enam spin, seed 17/29/43, 15 run. Unary kekal 2.5/2 dalam semua arm.

| Arm | Data latihan | Objective | Had λ |
|---|---|---|---|
| H, rujukan sejarah | pasangan k=1, tanpa `/k` | O0 | 1.5 |
| A | window 2–4 cue, `g/k` | O0 | 1.5 |
| B | sama | O1 | 1.5 |
| C | sama | O0 | **6.0** |
| D | sama | O1 | **6.0** |

- **Faktor W:** `λ = λ_max sigmoid(a)` dengan `λ_max ∈ {1.5, 6.0}`. λ awal sama (0.8) dalam semua arm. Ini satu pemboleh ubah sahaja: cue tidak diratakan dan unary tidak berubah.
- **Faktor O, keluarga objective** (bentuk loss dan set negatives berubah bersama, dinamakan begitu):
  - O0: softplus margin 1 dengan 5 noise center tetap, seperti `train_learnable_w_strength.py`.
  - O1: likelihood bersyarat ternormal tepat, `log p(w|ctx) = prior_w + log Σ_s q_w(s) Π_c m_c(s) − logsumexp_{w'}(…)`.
- **Risiko collapse yang dinamakan:** normalisasi O1 merentas perkataan, bukan state. Tiada apa yang menghalang `q_w` menjadi point mass secara langsung. Bahagian konteks setiap skor terhad pada `[−λ, λ]`, jadi tekanan bimodality dalam mana-mana objective berskala dengan λ.
- **Rung pengesahan sebelum latihan:**
  - gradient autodiff vs finite difference bagi O0 dan O1 pada batch fit sebenar;
  - ujian §3;
  - initial params, skor dan urutan data serupa merentas arm bagi setiap seed.

### 5.3 Kawalan readout

Ridge fit-only, alpha 1.0, tanpa tuning, standardize dengan lantai std `1e-6`. Kawalan bagi setiap checkpoint:
- **λ=ε** (`1e-3·λ_native`, melalui laluan kernel). **Deskriptif sahaja, bukan gate** (Pindaan 1). Sense dan `S_poly` pada λ=ε dilapor bersebelahan dengan nilai native. Syarat anjakan bermakna dibawa oleh G2.
- **Ridge pada purata spin cue 6-d,** `Σ_c E_{q_c}[u]/k`. Ini dilapor, bukan gate. Jika ia menyamai readout posterior, maklumat sense berada dalam kod cue, dan pemilihan basin center tidak ditunjukkan. Tafsiran mesti menyatakannya.
- **g=0** melalui kernel. Ia memberi ramalan tetap.

### 5.4 Keputusan dan tafsiran (validation synthetic)

- **Syarat kesahan:**
  - **H dan A mesti gagal** (G2 atau sense) dalam ≥2/3 seed.
  - Jika H atau A lulus, synthetic tidak mereplikasi kegagalan sejarah. Kesimpulannya: hipotesis data/cue disokong, dan kesimpulan tentang W/O tidak dibuat. Berhenti dan picu critic.
- **Lulus arm:** G1, G2 (dengan selektiviti) dan sense ≥ **0.80**, dalam ≥2/3 seed. G2 dan sense mesti lulus pada seed yang sama. Test synthetic dibuka sekali sahaja untuk arm terpilih.
- **Tafsiran yang dibekukan (jika syarat kesahan dipenuhi):**
  - C lulus, B gagal: W cukup, O tidak.
  - B lulus, C gagal: O cukup, W tidak.
  - D sahaja lulus: kedua-dua W dan O diperlukan.
  - B dan C lulus: kedua-duanya cukup secara berasingan.
  - Semua gagal tetapi witness lulus: latihan tidak menemui penyelesaian yang wujud (optimisasi atau kapasiti latihan).
  - Witness juga gagal: kelas model tidak berupaya.
- Jika tiada arm lulus, critic checkpoint dipicu mengikut AGENT.md. Jangan tala λ_max, threshold atau generator selepas latihan model bermula.

## 6. Stage 2 — teks semula jadi (hanya jika Stage 1 lulus)

**Data.** Tiada set sedia ada yang sesuai:
- `f1b7db5231ed4a5788b566e388f8e731` (window 200k) memakai vocabulary sha `da8e3793…`, berbeza daripada vocabulary SemCor `49d34305…`, jadi ia ditolak.
- `3387fc4fb99646f1b7aacd518f39bf10` hanya mengandungi pasangan.

Bina dataset baharu `build_sense_gate_windows.py`:
- Artikel **fit** `3387fc…` sahaja, vocabulary sha `49d34305ba735823dbaacdbcc86732ba6284a80715c16c20c88092a5b50f46a6`.
- Peraturan cue sama seperti `collect` SemCor: ±8 token, 4 cue terdekat dalam vocabulary dan bukan stopword (30 teratas), ≥2 cue unik.
- Artikel holdout `3387fc…` tidak dibaca.

Run binaan data dijalankan selepas pembekuan, dan ID runnya direkod dalam pindaan protokol **sebelum** latihan Stage 2 bermula.

**Latihan dan gate:**
- Arm terpilih ditambah matched vector (objective, budget dan bilangan parameter sepadan), 3 seed.
- G1 dan G3 pada window fit. G2 hanya sebagai TV antara window keseluruhan, kerana label sense tiada; ambang 0.10 dikekalkan, tanpa syarat selektiviti.
- Jika gate gagal, berhenti dan jangan sentuh SemCor.

**SemCor:**
- Inner-development sekali, dengan split 225/57 dan 1,279 baris run `70f04e462a774756915b9fe0951c8686`.
- Readout ridge fit-only bersama kawalan §5.3.
- Bandingkan dengan g=0, λ=ε, matched vector, NB .5513, ridge cue-bag dan centroid lama.
- Bootstrap dokumen 2,000, seed 20261122.
- Had tafsiran: inner-dev sudah dipakai berulang kali, jadi ia eksploratori. Siling NB .55 menunjukkan isyarat cue SemCor lemah, jadi mekanisme yang betul pun mungkin tidak jauh melepasinya.
- 70 fail outer-reserved **kekal tertutup**.

## 7. Kontrak rekod (setiap run, mengikut AGENT.md)

MLflow experiment `word-energy-sense-mechanism-gate`, URI SQLite daripada [TRACKING_DECISION.md](../TRACKING_DECISION.md). Medan wajib:

- `execution_tier=classical`, `device_class=cpu_gpu_simulator`; backend JAX CPU; versi JAX/Optax/NumPy/**SciPy**/sklearn.
- Git commit pembekuan atau dirty-tree snapshot, **dan** hash fail untracked yang dipakai (source snapshot setiap skrip dan modul).
- `model_family` per arm (H/A/B/C/D, witness, oracle, matched vector). Energy convention: skor tinggi bermaksud tenaga rendah, `q_w ∝ exp(L_w)`. Encoding `{-1,+1}`; β=1 diserap; `λ_max`; unary 2.5/2.
- Sampler: enumerasi tepat 64 state, tiada sampler. `chain_count`, `burn_in` dan `sample_count` dicatat sebagai tidak berkenaan. Optimizer: Adam .01, clip 5, batch, epoch, bilangan update.
- Graph: star, 1 center + k≤4 leaf, 6 spin setiap node. Setiap spin ada 5 coupling dalaman dan k coupling silang (center) atau 1 (leaf). **Darjah spin center = 5+k.**
- Nota THRML: `g/k` bermaksud kekuatan coupling dikonfigurasi semula setiap window, bukan graph Ising tetap. Ini perlu ditangani sebelum laluan THRML.
- Seed; hash array generator synthetic dan versi `planted_polysemy.py`; hash data/split; pemilihan negatives; **sha256 checkpoint disimpan dalam `results.json`**; config/environment artifact.
- Metrik: G1, G2 (`S_poly`, `S_mono`, antara kluster), G3, deskriptif, sense dan semua kawalan, loss train, norm gradient, trajektori λ, dan peak RAM numerik.
- Had yang diketahui; semua run FAILED dikekalkan.

CPU sahaja, ≤900 s dan ≤2 GiB setiap run.

Di luar skop: faktor τ/unary (calon Stage 3 hanya jika W gagal tetapi witness lulus), W padat/bertanda, bilangan spin, Gaussian joint, parity THRML, Torx, cip fizikal, vocabulary 10k, dan dakwaan pengganti embedding. Semua keputusan ialah simulasi CPU klasik.

## 8. Keputusan pengguna (22 November 2026)

1. **Diterima:** threshold
   - G1 0.50; G2 `S_poly` 0.10 dan selektiviti 2×;
   - sense 0.80; oracle 0.90.
   - Ambang λ=ε ≤0.60 asal ditarik balik oleh Pindaan 1.
2. **Diterima:** `λ_max = 6.0` untuk faktor W.
3. **Ditetapkan dalam langkah kedua:** generator `planted-polysemy-v1`:
   - N_POLY=20, N_MONO=20;
   - 8 cue setiap kluster, 40 perkataan noise, NOISE=0.25;
   - 60/20/20 window bagi setiap (center, sense);
   - k ∈ {2,3,4}, seed 20261122.

## Pindaan 1 (22 November 2026): kawalan λ=ε menjadi deskriptif

**Bukti.** Run pra-latihan `625db83cad404377b51cfaf038fd7429` (`stage1-oracle-witness-planted-polysemy-v1`) menjalankan semakan pra-latihan sahaja; tiada model dilatih dan split test synthetic tidak dibaca. Keputusannya:
- Oracle NB dan ridge cue-bag: .989 dan .990 (lulus ≥0.90).
- Witness yang dibina tangan lulus G1, G2 dan sense pada kedua-dua had:
  - λ≤1.5: `S_poly` .377, `S_mono` 4e-7, sense .990;
  - λ≤6.0: `S_poly` .500, sense .991.
- Tetapi pada λ=ε, witness memberi sense **.991** walaupun `S_poly` hanya .0005.

**Sebab.** Posterior adalah tepat dan bebas noise. Anjakan sekecil 1e-3 masih membawa maklumat sense yang lengkap, dan ridge yang di-standardize membacanya sepenuhnya. Ambang ≤0.60 itu akan menggagalkan **setiap** model yang mempunyai isyarat konteks, termasuk witness. Kawalan itu tidak membezakan apa-apa, jadi ia cacat reka bentuk.

**Pindaan.**
- λ=ε dilapor secara deskriptif sahaja.
- Syarat anjakan bermakna kekal dalam G2 (`S_poly ≥ 0.10` dan selektiviti 2×). G2 memang gagal pada λ=ε, seperti yang dikehendaki.
- Medan `lambda_eps_control_pass` dalam run `625db83…` ditafsir sebagai deskriptif.
- Tiada threshold lain, arm atau tafsiran yang berubah.

**Penemuan berkaitan.** Witness lulus pada λ≤1.5, jadi had 1.5 bukan halangan prinsip dalam kelas model ini untuk generator ini. Jika H atau A gagal, tafsirannya ialah baris "witness lulus" dalam §5.4: latihan atau objective tidak menemui penyelesaian yang wujud.

Pindaan ini dibuat sebelum sebarang latihan model.

## Pindaan 2 (22 November 2026): spesifikasi trainer Stage 1

Pindaan ini menetapkan butiran pelaksanaan yang tidak dinyatakan dalam §5.2. Ia dibekukan sebelum sebarang latihan. Kodnya ialah `word_energy/sense_gate_training.py`, `scripts/train_sense_gate.py`, `scripts/run_sense_gate_stage1.py` dan `scripts/summarize_sense_gate_stage1.py`.

**Bajet latihan**
- 600 update bagi setiap arm.
- Batch 128.
- Adam .01, global-norm clip 5.
- Urutan data datang daripada permutasi berturut-turut dengan `SeedSequence([seed,7])`. Arm A–D bagi satu seed berkongsi urutan yang sama.
- Bajet update yang sama dipakai untuk H, walaupun H dilatih pada ≈10.5k pasangan dan arm lain pada 3,600 window.

**Prior dan negatives**
- Prior center `0.25·log count` daripada train, sama dalam semua arm (nilai sejarah).
- O0 memakai 5 negative center seragam, berbeza daripada center sebenar, daripada `SeedSequence([seed,8])`.
- O1 ternormal tepat atas 40 center.

**Inisialisasi**
- Unary dan `r` sama merentas arm bagi seed yang sama: `initial('ising6', seed, V)`, dengan `r=0`.
- `a = log(0.8/(λ_max−0.8))`, jadi λ awal ialah 0.8 dalam semua arm.

**Rung pra-latihan, diperiksa dalam setiap run**
- Autodiff dibanding directional finite difference (rtol 1e-5).
- Skor awal sama di bawah kedua-dua had λ (1e-12), dan hash param bukan-`a` sama.
- Posterior JAX sepadan dengan `StarPosterior` (≤1e-10).

**Penilaian**
- Readout guna konvensyen window `g/k` untuk semua arm, termasuk H.
- Metrik dikira pada validation dengan `evaluate()` daripada skrip oracle/witness yang dibekukan.
- g=0 mesti memberi `S_poly=0` dan G1=0.

**Keputusan**
- `summarize_sense_gate_stage1.py` melaksanakan §5.4.
- Split test synthetic hanya dibuka selepas ringkasan, sekali sahaja, untuk arm yang lulus.

## Pindaan 3 (22 November 2026): Stage 1 v1 tidak sah dari segi reka bentuk; generator v2 dan semakan keutamaan leksikal

**Status v1.** Kesemua 15 run `stage1-{H,A,B,C,D}-seed{17,29,43}` gagal. Ringkasannya ialah run `0400e5e6791443b6b3b78dcf5e5e44d5`: `S_poly` ≈2e-5 hingga 8e-5 dalam setiap arm, termasuk C/D yang mencapai λ≈5.2–5.5.

[Critic bebas](SENSE_GATE_STAGE1_CRITIC.md) (rekod MLflow `2fba13ea05504e1bbb1b069486d0d737`) mengesahkan perkara berikut:
- Prosedur sah: source snapshot sepadan, hash init sama, parity ≈1e-16, dan test tidak dibaca.
- Objective sendiri memilih penyelesaian yang buta-sense. Pada setiap arm, loss train mengikut susunan: unimodal U < checkpoint learned < bimodal Bi < witness.
- Menyalin parameter kluster s0 ke s1 menurunkan loss.
- Lean menyemak lema `exchange_le` dan `no_two_context_attain`.

Oleh itu v1 **tidak sah untuk atribusi W/O**. Ia tidak menguji W mahupun O. Kesemua run dan ringkasan itu dikekalkan tanpa suntingan. Tafsiran §5.4 dalam ringkasan v1 ("latihan tidak menemui penyelesaian yang wujud") digantikan dengan pindaan ini: latihan menemui penyelesaian yang **lebih baik menurut objective-nya sendiri**. Pemalar v1 tidak berubah.

**Jurang protokol yang ditutup.** Oracle dan witness hanya menunjukkan bahawa sense boleh dipisahkan dan bahawa penyelesaian wujud. Kedua-duanya tidak menunjukkan bahawa objective lebih memilih penyelesaian pemisah-sense.

**Generator v2** `planted-polysemy-v2-shared` (`make_corpus_v2`):
- Setiap N_POLY center poly ada dua kluster sense dengan 8 cue setiap satu.
- Setiap kluster itu juga satu-satunya kluster bagi anchor monosemous miliknya sendiri, jadi terdapat 2·N_POLY anchor. Tiada kluster eksklusif.
- Pemalar lain sama seperti v1: noise .25, 40 perkataan noise, k∈{2,3,4}, 60/20/20 window bagi setiap (center, sense), seed 20261122 dengan aliran `SeedSequence([seed,2,N_POLY])`.
- `S_mono` dikira atas anchor.

**Semakan keutamaan leksikal** (`scripts/check_sense_gate_v2_preference.py`, prasyarat sebelum latihan):
- Parameter dibina tangan, near point mass (`tanh=.999`), `g` seragam, dengan kod max-min Hamming tamak.
- Pada λ=5.5 (had 6.0), Bi mesti memberi loss train lebih rendah daripada setiap alternatif beku U_own, U_merge dan U_merge3, bagi kedua-dua O0 (jangkaan tepat atas semua negative) dan O1.
- Kriteria: batas atas bootstrap berpasangan 95% atas window (2,000 resample, seed 20261122) bagi `loss_Bi − min_U loss_U` < 0.
- Pada λ=1.4 (had 1.5), keputusan yang sama dilapor secara deskriptif sahaja. Ramalan berdaftar: unimodal menang.
- N_POLY = nilai terbesar dalam {8, 6, 4} yang lulus. Semua calon dilapor.

**Untuk N_POLY terpilih,** dua syarat mesti dipenuhi:
- oracle cue-bag (NB dan ridge) ≥0.90;
- witness Bi lulus G1, G2 dan sense ≥0.80 pada λ=5.5.

Jika tiada calon lulus, atau oracle/witness gagal, v2 tidak sah dari segi reka bentuk dan latihan tidak dijalankan.

**Yang tidak berubah:** arm H/A/B/C/D, threshold, bajet 600 update, kawalan readout dan Pindaan 2. Run dinamakan `stage1v2-{arm}-seed{seed}`, dan ringkasannya dibuat oleh `summarize_sense_gate_stage1.py v2 <check_run>`.

**Tambahan pada §5.4:**
- Syarat kesahan: semakan keutamaan pada λ=5.5 mesti lulus. "H dan A mesti gagal" kekal.
- Ramalan berdaftar: A, B dan H gagal; C dan/atau D boleh lulus.

**Pendedahan dan had:**
- Probe reka bentuk critic (scratch `v2_probe.py`, dilampirkan pada `2fba13ea…`) sudah dilihat sebelum pindaan ini. Pada λ≈5.5, Bi menang hanya untuk N_POLY ≤8.
- N_POLY ≤8 memberi kuasa statistik yang rendah untuk gate berasaskan median.
- Senarai alternatif unimodal adalah terhingga. Ia semakan perlu, bukan bukti optimum global.
- Semuanya simulasi CPU klasik.

Pengguna mengarahkan agent supaya meneruskan tanpa meminta keputusan (22 November 2026). Oleh itu pindaan ini dan langkah seterusnya dibuat atas pertimbangan agent, dan direkod di sini.

## Pindaan 4 (22 November 2026): lanjutan bajet 6000 update dan peraturan berhenti keras

**Keputusan Stage 1 v2** (ringkasan `081f8dce544948ddbd473c8c9c56bb2a`, semakan `bf81a580c5314d439bbe85b5e79a8225`, N_POLY=8):
- Bilangan lulus: H 0, A 0, B 0, C 0, D 1.
- `S_poly`: C .095/.0004/.0006; D .214/.0004/.019. H/A/B semuanya ≤4e-4.

[Critic v2](SENSE_GATE_STAGE1_V2_CRITIC.md) (rekod MLflow `ceed0662362d4515ab21e6939780a84f`) mendapati run ini sah. Penemuannya:
- Loss train penuh bagi checkpoint C/D masih **di atas** Bi pada `g` yang sama. C: learned .276–.291 berbanding Bi .227–.234 (O0). D: 1.294–1.354 berbanding 1.166–1.212 (O1).
- Loss masih menurun pada update 600, dan λ belum tepu.
- A/B dekat plateau dan konsisten dengan ramalan "unimodal menang pada λ≤1.5".
- Ambang λ\* datang daripada kesesakan kod. Ia bukan sifat dalaman pemisahan sense (Lean: model ideal tiga-center, Bi menang untuk setiap λ>0).
- Ringkasan beku v2 menggabungkan A/B (had W yang diramal) dengan C/D (optimisasi belum selesai).

**Satu-satunya perubahan:** `UPDATES=6000` (`generator=v2x6k` dalam `train_sense_gate.py`). Run dinamakan `stage1v2x6k-{H,A,B,C,D}-seed{17,29,43}`, 15 run. Yang lain semuanya kekal: generator `planted-polysemy-v2-shared` dengan N_POLY=8, batch 128, Adam .01, clip 5, λ awal 0.8, λ_max {1.5, 6.0}, prior, negatives, init, readout dan threshold §5.4. Gate hanya pada checkpoint akhir (update 6000). Pemilihan checkpoint pertengahan dilarang.

**Rung reproduksi.** Aliran `batches()` untuk 6000 update mengandungi aliran 600 sebagai prefix (disemak bagi ketiga-tiga seed). Pada update 600, parameter mesti sama dengan checkpoint `stage1v2-{arm}-seed{seed}` (max abs ≤1e-10). Jika tidak, run gagal dan dianggap tidak sah.

**Diagnostik deskriptif setiap 600 update** (bukan gate):
- loss O0/O1 train penuh bagi learned, Bi dan U_merge3 pada `g` learned;
- median `S_poly` dan pecahan ≥.10 atas 100 seed pensampel pasangan;
- bilangan target dengan TV antara sense ≥.1;
- λ.

**Ramalan:** C dan/atau D lulus §5.4 dalam ≥2/3 seed; A, B dan H gagal.

**Tafsiran yang dibekukan sebelum larian:**
- **(i)** C/D lulus dan A/B/H gagal: guna jadual §5.4. Laporan wajib menyatakan bahawa W perlu **untuk generator ini**, kerana kesesakan kod. Buka test synthetic sekali sahaja, kemudian berhenti untuk keputusan pengguna sebelum Stage 2.
- **(ii)** C/D gagal dengan loss learned < Bi: menyokong Q (objective memilih penyelesaian buta-sense di luar senarai U). Semakan keutamaan Pindaan 3 tidak mencukupi.
- **(iii)** C/D gagal dengan loss ≥ Bi dan loss masih menurun: tidak konklusif. P (histeresis λ) atau optimisasi kekal sebagai penjelasan.
- **(iv)** A, B atau H lulus: ramalan semakan keutamaan pada λ=1.4 salah bagi trainer. Lapor "O cukup" atau INVALID mengikut §5.4.

**Peraturan berhenti (keras).** Ini lelaran latihan synthetic yang **terakhir** di bawah pertimbangan agent. Jika keputusan (ii), (iii) atau (iv) berlaku, atau rung reproduksi gagal:
- hentikan latihan synthetic: tiada v3, dan tiada perubahan LR, init, λ awal, bajet atau N_POLY;
- rekod Stage 1 sebagai tidak lulus, bersama sebabnya;
- jangan mulakan Stage 2;
- kembalikan keputusan kepada pengguna.

Ujian P (contohnya λ awal 5.5) hanya boleh dibuat dengan keputusan eksplisit pengguna.

Bajet dijangka kira-kira 300 s setiap run, di bawah had 900 s dan 2 GiB. Test synthetic belum dibuka, dan SemCor tidak terlibat.

## Pindaan 5 (22 November 2026): ujian P, histeresis λ (keputusan eksplisit pengguna)

Selepas Stage 1 ditolak ([keputusan](SENSE_GATE_STAGE1_RESULTS.md), rekod `ff05523fd42e4f44bf39f7f5b8cdf5bd`), pengguna memilih ujian P secara eksplisit. Ini ujian yang dinamakan oleh critic v2 dan dibenarkan oleh peraturan berhenti Pindaan 4 hanya dengan keputusan pengguna.

**Hipotesis P.** Kod yang terbentuk semasa λ < λ\* (λ\* ≈3.58 untuk O0 dan ≈2.56 untuk O1, mengikut critic v2) terkunci, lalu menghalang penyelesaian pemisah-sense.

**Satu-satunya perubahan berbanding v2x6k:** λ awal = **5.5**, dan bukan 0.8.
- Arm **C dan D sahaja** (had 6.0; λ awal 5.5 tidak mungkin di bawah had 1.5).
- Seed 17/29/43, jadi 6 run `stage1v2p-{C,D}-seed{seed}`.
- Kekal sama: generator v2 N_POLY=8, 6000 update, batch 128, Adam .01, clip 5, prior, negatives, unary dan `r` awal, readout, threshold §5.4, dan diagnostik deskriptif setiap 600 update.
- Rung pra-latihan: hash param awal bukan-`a` mesti sama dengan run `stage1v2x6k` yang sepadan. Rung reproduksi update 600 tidak berkenaan, kerana laluan λ sengaja berbeza.
- Gate hanya pada checkpoint akhir.

**Ramalan P:** C dan/atau D lulus §5.4 dalam ≥2/3 seed.

**Tafsiran beku, per arm** (`scripts/run_sense_gate_p.py`):
- **(a)** ≥2/3 seed lulus → P disokong. Laluan λ (histeresis) ialah punca kegagalan v2x6k bagi arm itu.
- **(b)** Gagal, dengan loss learned < Bi dalam ≥2/3 seed → Q disokong. Walaupun bermula di atas λ\*, objective memilih penyelesaian tanpa pemisahan sense.
- **(c)** Gagal dalam keadaan lain → tidak konklusif.

**Peraturan berhenti:** selepas ujian ini, latihan synthetic berhenti semula tanpa mengira keputusan. Test synthetic dibuka hanya jika (a) berlaku, dan hanya dengan keputusan pengguna. Stage 2 tidak dimulakan tanpa keputusan pengguna.

## Pindaan 6 (22 November 2026): spesifikasi Stage 2 pada teks semula jadi (keputusan pengguna)

Stage 1 lulus melalui ujian P: validation 6/6 dan test synthetic 6/6 (`4d2ee9411a254f088c16ee9638d16fa5`). Pengguna memilih untuk memulakan Stage 2. Pindaan ini menggantikan butiran §6 yang belum ditetapkan, dan dibekukan sebelum data dibina.

**Data** (`scripts/build_sense_gate_windows.py`):
- Sumber: 540 artikel fit `3387fc4fb99646f1b7aacd518f39bf10` sahaja, vocabulary sha `49d34305…`. Artikel holdout tidak ditokenkan.
- Peraturan cue sama seperti `collect` SemCor: ±8 token, tertib (|d|, d>0), dalam vocabulary, bukan 30 perkataan teratas, bukan center, ambil 4 pertama, sekurang-kurangnya 2 cue unik. Unitnya **perenggan** WikiText; SemCor memakai ayat.
- Setiap token vocabulary ialah calon center.
- 200,000 window TRAIN dan 20,000 window GATE, disampel tanpa penggantian (seed 20261123). Kedua-dua set disjoint.
- ID run data direkod dalam pindaan ini **sebelum** latihan.

**Arm** (`scripts/train_sense_gate_stage2.py`, seed 17/29/43, 12 run):
- C: Ising6, O0.
- D: Ising6, O1 dengan softmax tepat atas 2,000 center.
- Kedua-dua C dan D memakai λ_max 6.0 dan λ awal 5.5 (tetapan ujian P).
- V0/V1: matched vector dengan 21 dimensi bagi setiap perkataan (sama dengan bilangan parameter unary Ising per perkataan). Satu embedding dikongsi untuk center dan konteks: `score = prior + 6σ(a)·e_w·mean_c e_c`. Objective O0/O1.

**Latihan:** 6000 update, batch 128, Adam .01, clip 5, 5 negative seragam (O0). Prior ialah `0.25·log(count+1)` daripada kiraan center dalam pool. Had masa dinaikkan kepada **1800 s/run** kerana vocabulary 2,000 (had memori kekal 2 GiB).

**Rung pra-latihan:**
- autodiff dibanding finite difference (rtol 1e-5);
- posterior JAX sepadan dengan `StarPosterior` (≤1e-10);
- λ awal 5.5.

**Gate tanpa label** (arm Ising; dikira pada window GATE setiap 1000 update; keputusan pada update 6000):
- **G1:** pecahan perkataan bukan-stop yang boleh beralih ≥0.50.
- **G2:** median, atas target dengan ≥20 window GATE, bagi median TV antara 200 pasangan window rawak ≥0.10. Selektiviti tidak dipakai, kerana label sense tiada (§6).
- **G3:** g=0 melalui kernel memberi TV=0.
- Arm lulus jika G1, G2 dan G3 lulus dalam ≥2/3 seed (`scripts/run_sense_gate_stage2.py`).
- Jika tiada arm Ising yang lulus, berhenti: SemCor tidak disentuh.

**SemCor** (`scripts/evaluate_sense_gate_stage2_semcor.py`, sekali sahaja, hanya untuk arm yang lulus):
- Split inner 225/57, 146 target dan 1,279 baris, disemak baris demi baris terhadap `70f04e462a774756915b9fe0951c8686`.
- Readout ridge fit-only, standardized, alpha 1.
- Ciri yang dibandingkan:
  - posterior Ising pada `g` native, 1e-3·g (deskriptif) dan g=0;
  - purata embedding konteks vector;
  - ridge cue-bag;
  - rujukan NB .5513.
- Bootstrap dokumen 2,000 (seed 20261122) bagi Ising native dibanding g=0, ridge cue-bag dan vector sepadan (C↔V0, D↔V1).
- 70 fail outer-reserved kekal tertutup.

**Had tafsiran:**
- SemCor inner-dev sudah dipakai berulang kali, jadi keputusan ini eksploratori.
- Siling NB .55.
- Domain WikiText berbeza daripada SemCor.
- Readout standardized boleh membaca anjakan kecil (Pindaan 1), jadi tafsiran mesti merujuk G2.
- Ini bukan dakwaan pengganti embedding. Tiada THRML atau hardware.

**Pindaan 6, ID data (direkod sebelum latihan):** `3ee7af80e7734913a622d451a349a6c0`.
- Pool: 1,114,382 window daripada 540 artikel fit, dengan 0 artikel holdout ditokenkan.
- Kiraan k dalam TRAIN: k=2: 6,272; k=3: 14,156; k=4: 179,572.
- Semua 2,000 perkataan muncul sebagai center dalam pool.

## Pindaan 7 (22 November 2026): arm D-u, iaitu code center dan cue diasingkan (ujian hipotesis R; keputusan pengguna)

Stage 2 gagal: C 0/3 dan D 0/3 (`2355fddcbd1d47eba2ceef9e02a10225`). Critic (`4b87b63bca1348b691cccaafe2e35b6f`, [SENSE_GATE_STAGE2_CRITIC.md](SENSE_GATE_STAGE2_CRITIC.md)) mencadangkan hipotesis R. Hipotesis R: code tunggal per perkataan dipakai untuk dua peranan, iaitu prior center dan mesej cue, dan konflik kedua-dua peranan inilah yang menghalang anjakan konteks. Pengguna memilih untuk menguji R ("Ya, buat D-u"). Pindaan ini dibekukan sebelum kod D-u ditulis dan dijalankan. Keputusan Stage 2 bagi C dan D tidak diubah.

**Arm baharu** (`scripts/train_sense_gate_stage2.py`, seed 17/29/43):
- **Du:** sama dengan arm D. Satu-satunya perubahan ialah dua unary Ising6 bagi setiap perkataan:
  - `q_w^ctr` (`biases`, `internal`), untuk prior center dalam skor dan posterior;
  - `q_w^cue` (`cue_biases`, `cue_internal`), untuk mesej `m_c`.
  - Kedua-duanya bermula dengan nilai init D yang sama, disalin. Jadi pada update 0, skor dan posterior Du sama tepat dengan D.
- **V1u:** matched vector V1 dengan embedding center dan embedding konteks yang berasingan (21+21 = 42 dimensi/perkataan, setara dengan 42 parameter unary Du). Kedua-duanya bermula dengan nilai init V1 yang sama, disalin. Tiada gate.
- **Kekal:** data `3ee7af80…`, 6000 update, batch 128, Adam .01, clip 5, λ_max 6, λ awal 5.5, O1 tepat, prior, had 1800 s / 2 GiB, dan definisi G1/G2/G3 (80 target yang sama, ≥20 window GATE, 200 pasangan, seed 20261123).
- **G1** dikira atas `q^ctr`, iaitu code yang perlu beralih.

**Laporan deskriptif wajib (Du):**
- `S_init`: G2 pada update 0, parameter init (rujukan ≈.15).
- Trajektori G2 setiap 1000 update.
- `S` counterfactual dengan `q_t^ctr` seragam pada checkpoint akhir.
- Loss Du berbanding D (Stage 2), dan loss Du berbanding V1u.

**Ramalan R dan peraturan keputusan (beku):**
- **Du lulus:** dalam ≥2/3 seed, G1, G2 (`S_native` ≥ .10) dan G3 lulus, **dan** `S_native` akhir > `S_init` dalam seed yang sama. Ini bermaksud R disokong. SemCor sekali boleh dipertimbangkan, tetapi hanya dengan keputusan pengguna yang berasingan, dan reka bentuk evaluator mesti dipinda dan dibekukan sebelum dijalankan.
- **Du gagal:** median `S_native` atas 3 seed ≤ .05. Tolak mekanisme star dengan objective ramalan center bagi teks semula jadi. Tiada lelaran lanjut tanpa objective baharu yang dipradaftar.
- **Selain itu, termasuk G2 lulus tetapi `S` ≤ `S_init`:** keputusan ambigu. Panggil checkpoint critic dan jangan buka SemCor.

**Had:**
- Pemisahan code menggandakan parameter unary.
- Pada laluan THRML, nod center dan leaf bagi perkataan yang sama akan mempunyai bias berlainan. Ia masih star tetap per window.
- Semuanya simulasi CPU klasik. Tiada THRML atau hardware.
- Ambang, penapis target dan definisi G2 tidak diubah secara retroaktif.

## Pindaan 8 (22 November 2026): Du-f, iaitu prior penuh α = 1 (langkah 4 RESEARCH_SUPPORT_PLAN §7.4)

**Latar.** Du ambigu (`cd0730d5…`). Critic (`b6ac455a…`) dan audit R4a (`7c19a1a9…`) menunjukkan *frequency hijack*: cerun bias Du ialah .68–.77, sepadan dengan ramalan Lean L1 `1 − α` = .75. Langkah 3 (pseudoword V3b + V2b, `de1e0710…` / `1bfefd21…`) telah mengesahkan ujian AUC dengan skop terhad. Pengguna memilih untuk meneruskan ke langkah 4. Pindaan ini dibekukan sebelum sebarang run Du-f. Keputusan Pindaan 7 tidak diubah.

**Arm (satu pemboleh ubah sahaja).** Duf = Du dan V1uf = V1u, dengan prior `1.0·log(pool_count+1)` menggantikan `0.25·log(pool_count+1)`. Data, init, update, optimizer, λ dan seed 17/29/43 tidak diubah.
- Kodnya: `PRIOR_BY_ARM` dalam `scripts/train_sense_gate_stage2.py`.
- Prior masih berasaskan pool count (termasuk GATE), sama seperti Du, supaya kontras kekal satu pemboleh ubah.

**A1: ramalan kekerapan** (Stage 2 `3ee7af80…`, [audit_sense_gate_duf.py](../scripts/audit_sense_gate_duf.py))
- **P1:** cerun bias Duf terhadap log(count TRAIN + 1) berada dalam [−.25, .25] dalam ≥ 2/3 seed.
- **P2:** had bawah 95% bootstrap artikel GATE bagi W(Duf) − W(Du) > 0.
- **Deskriptif:** P3 (W mengikut kuintil kekerapan), P4 (`L_real − L_uni`, dan kontras V1uf − V1u) serta gate Pindaan 7. G2 bukan ukuran sense (Lean L2).
- `F_pass = P1 ∧ P2`.

**A2: ramalan sense pada pseudoword** ([build_pseudoword_training_windows.py](../scripts/build_pseudoword_training_windows.py) dan [evaluate_pseudoword_models.py](../scripts/evaluate_pseudoword_models.py))
- **Data.** Du dan Duf × 3 seed dilatih pada 200k window PW-TRAIN bergabung V3b (seed 20261128). Gate deskriptif menggunakan subsampel 20k PW-EVAL. Pool ialah PW-TRAIN sahaja.
- **Skor.** Posterior tepat 64 state bagi setiap occurrence target PW-EVAL, dengan similarity `1 − TV`. AUC `bal`/`aa`/`bb` diukur pada pasangan yang sama dengan kawalan k-means K=2. Null ialah 200 permutasi dalam target, dan bootstrap 1,000 atas target.
- **Skop (V3b + V2b):**

  | Strata | Sel dalam skop |
  |---|---|
  | 50:50 | `bal`, `aa`, `bb` |
  | 70:30 | `bal`, `bb` |
  | 90:10 | `bb` |

  Sel lain hanya deskriptif.
- **Ramalan:**
  - `S_primary`: had bawah Duf `bal` 50:50 − null > 0.
  - `S_skew`: dilapor sel demi sel.
  - `S_vs_Du`: had bawah Duf − Du (`bal` 50:50) > 0.
  - Semakan kewarasan g = 0: setiap AUC mesti tepat .5.
- `S_pass = S_primary ∧ g0`.

**Peraturan keputusan beku** ([run_duf.py](../scripts/run_duf.py)):

| Keadaan | Keputusan | Tafsiran dan tindakan |
|---|---|---|
| `F_pass ∧ S_pass` | `hijack_cause_and_sense_signal` | Teruskan ke perbandingan B (R0–R3) dengan fixture yang sama |
| `F_pass ∧ ¬S_pass` | `hijack_removed_no_sense_signal` | Star posterior dengan prior penuh tidak memisahkan asal. Pindah ke B (pemboleh ubah sense eksplisit), tanpa lelaran Du lanjut |
| `¬F_pass` | `frequency_prediction_failed` | Checkpoint critic sebelum A2 ditafsir |

SemCor kekal tertutup dalam semua kes.

**Had:**
- Skala 200k window. GATE dan PW-EVAL ialah data pembangunan.
- Majoriti 90:10 ialah kata fungsi.
- Semuanya simulasi CPU klasik; tiada THRML, Torx atau hardware.

## Pindaan 9 (22 November 2026): pradaftar B, iaitu pemboleh ubah sense eksplisit sense → cue (keputusan pengguna "Ya, pradaftar B")

**Latar.** Langkah 4 telah siap ([DUF_RESULTS.md](DUF_RESULTS.md), critic `079b5c0b…`).
- Frequency hijack telah dibaiki pada skor center.
- Posterior Du-f masih hampir sama dengan code center: pseudoword 50:50 `bal` .515, iaitu ≈⅙ kawalan K=2. Du-f − Du tidak signifikan.
- Hipotesis bersaing terkecil ialah **center-code bottleneck**.
- RESEARCH_SUPPORT_PLAN §5 dan §7.4 menetapkan B melalui R0–R3 sebelum pseudoword (R4).

Pindaan ini dibekukan sebelum sebarang kod atau latihan B. Keputusan Pindaan 1–8 tidak diubah.

### 9.1 Soalan dan tier

**Soalan.** Jika sense dijadikan **punca** cue, seperti dalam AdaGram dan MSSG, adakah model dua komponen memisahkan asal pseudoword lebih baik daripada satu komponen, pada objektif dan data yang sama?

**Tier.** B ialah **rujukan klasik** (enumerasi tepat atas K komponen, JAX/numpy CPU). Pemetaan Ising (selector spin `h·s_i`, §5 pelan) dan THRML **bukan sebahagian** pindaan ini. Ia hanya dipertimbangkan selepas rujukan klasik B lulus, dengan pindaan baharu, mengikut urutan AGENT.md: classical, kemudian THRML/Torx, kemudian hardware.

**Sebab arah sense → cue.**
- Dalam star O1, keadaan center hanya meramal identiti center. Konteks hanya pembolehubah bersyarat, jadi likelihood tidak memberi ganjaran untuk memecahkan sense (kad AdaGram F3).
- Dalam B, setiap komponen meramal cue yang berlainan, jadi pemecahan sense memberi likelihood secara langsung.

### 9.2 Model (beku)

Bagi center `w`, komponen `z ∈ {1..K}`:
- **Prior komponen:** `ρ_w(z) = softmax(π_w)_z`.
- **Taburan cue:** `p(c | w, z) = softmax_c(e_c · t_{w,z} + b_c)`, dinormalkan tepat atas semua cue V. Vector output cue `e_c` diasingkan daripada vector sense `t_{w,z}`.
- **Posterior bagi set cue X:** `r(z | w, X) ∝ ρ_w(z) Π_{c∈X} p(c | w, z)`.
- **Objektif latihan.** Bagi setiap window (k ∈ {2,3,4} cue) dan setiap posisi j, `y = c_j` ialah sasaran dan `X = cue lain`. Loss bagi setiap window ialah `mean_j −log Σ_z r(z | w, X) p(y | w, z)`, iaitu leave-one-out predictive. Kes ulangan leksikal (`y ∈ X`) kekal dalam loss, tetapi pecahannya dilapor.
- **Bacaan sense.** Posterior `r(z | w, semua cue window)`. Similarity pasangan ialah `1 − TV` atas K komponen.

**Arm (seed 17/29/43):**

| Arm | K | d (e dan t) | Parameter / perkataan (≈) | Peranan |
|---|---:|---:|---:|---|
| **B2** | 2 | 21 | 21 + 2·21 + 2 + 1 = 66 | Ujian |
| **B1** | 1 | 21 | 21 + 21 + 1 = 43 | Lantai: posterior malar, jadi AUC = .5 tepat |
| **B1w** | 1 | 32 | 32 + 32 + 1 = 65 | Kawalan parameter-matched (Li & Jurafsky, AdaGram Tab. 2) |

**Init.** Init normal 0.1 berseed bagi e, t dan b. π = 0.
- **B2:** `t_{w,2} = t_{w,1} + 0.01·ε` (ε normal berseed). Komponen hampir sama memecahkan simetri tanpa memaksa pemisahan. Komponen yang tepat sama akan kekal sama di bawah gradient yang simetri (dibuktikan dalam R1).

**Latihan.** 6000 update, batch 128 window, Adam .01, clip 5, CPU. Had 1800 s dan 2 GiB setiap run. Tiada tuning.

### 9.3 Peringkat dan gate (dijalankan mengikut urutan; satu kegagalan menghentikan peringkat seterusnya)

**R1, Lean (tiada latihan).** Fail `theory/SenseMixtureB.lean`. Bagi campuran terhingga dengan berat positif:
- **(B-L4a)** Pertukaran nama komponen bersama parameter mengekalkan loss marginal, dan posterior ikut bertukar label.
- **(B-L4b)** Jika semua komponen mempunyai taburan cue yang sama, posterior = prior dan loss = loss K=1.
- **(B-L4c)** Jika semua komponen sama, terbitan loss terhadap parameter setiap komponen adalah sama. Ini bermakna simetri tidak pecah dengan sendiri. Claim boleh dinyatakan atas fungsi terbeza yang setara jika versi penuhnya tidak praktikal, dan skopnya dilapor.

**Gate R1:** build exit 0, tiada `sorry`, axiom standard sahaja.

**R2, fixture enumerasi (unit test, tiada latihan).**
- **(a)** Komponen serupa → `r = ρ`, dan loss B2 = loss B1.
- **(b)** Dua cue bertentangan, setiap satu hanya mungkin di bawah satu komponen → posterior memilih komponen yang betul (≥ .99 pada fixture).
- **(c)** Tukar nama komponen → loss sama dan posterior bertukar (toleransi 1e-12).
- **(d)** Gradient: finite difference sama dengan autodiff (rtol 1e-6).
- **(e)** Normalisasi `Σ_c p(c|w,z) = 1`, dan loss = −log kebarangkalian tepat, disemak dengan pengiraan brute force.
- **(f)** Multiset TV tidak berubah di bawah permutasi occurrence (L3).

**Gate R2:** semua ujian lulus.

**R3, sintetik dengan jawapan diketahui.** Fail `scripts/build_sense_b_synthetic.py` dan `scripts/run_sense_b.py`.

*Generator* (seed 20261130):
- 300 perkataan cue dan 30 center.
- Setiap sense mempunyai set topik 30 cue (cabutan seragam berseed). Taburan cue: .8 seragam atas set topik, dan .2 atas latar Zipf(1) bagi semua 300 cue.
- Kumpulan: 10 center satu-sense, 10 dua-sense 50:50, dan 10 dua-sense 90:10.
- Setiap center ada 600 occurrence TRAIN dan 300 occurrence EVAL. k seragam dalam {2,3,4}, dan cue iid daripada sense occurrence tersebut. Setiap occurrence ialah dokumen sendiri.

*Rujukan oracle:* posterior dikira dengan parameter generator sebenar, kemudian diberi AUC yang sama.

*Gate R3* (dalam ≥ 2/3 seed):
- **(i)** Pada dua-sense 50:50, AUC_bal makro B2 − .5 ≥ .5·(AUC oracle − .5).
- **(ii)** Pada kumpulan dua-sense, CE held-out-cue EVAL B2 < B1w (purata atas target).
- **(iii)** B1 memberi AUC .5 tepat.

*Deskriptif:* 90:10 `bb`, penggunaan komponen, cosine `t_{w,1}·t_{w,2}`, kesan mematikan selector (`r = ρ`) terhadap CE, dan perpecahan palsu pada center satu-sense.

**R4, pseudoword V3b** (data pw3b `f65d6702…`, sama dengan A2; skor atas semua occurrence target PW-EVAL).

*Pasangan, null dan bootstrap:* sama seperti evaluator A2, dengan seed 20261131.

*Kawalan K=2 k-means:*
- RNG per-target bebas label (`SeedSequence([20261131, target_id])`).
- Dua varian: PPMI-SVD daripada seluruh PW-TRAIN, dan exposure-matched (subsampel 200k).

*Skop:* sama seperti V3b + V2b (50:50 penuh; 70:30 `bal` dan `bb`; 90:10 `bb`).

*Ramalan:*
- **`B_primary`:** had bawah 95% bagi B2 AUC_bal 50:50 − null > 0, **dan** B2 di atas null dalam ≥ 2/3 seed secara individu.
- **`B_vs_floor`:** B2 − B1 = B2 − .5, kerana B1 malar (sama dengan `B_primary`, dilapor untuk lengkap).
- **`B_pred`:** CE held-out-cue PW-EVAL bagi B1w − B2 > 0 (had bawah, bootstrap artikel).
- **Deskriptif dalam skop:** sel skop yang lain, B2 − K=2 (kedua-dua varian) dan B2 − Du-f (A2).

### 9.4 Peraturan keputusan (beku)

| Keadaan | Keputusan | Tindakan |
|---|---|---|
| R1 atau R2 gagal | `b_mechanism_defect` | Baiki kod atau claim, kemudian ulang R1/R2 sebelum sebarang latihan. Bukan keputusan saintifik |
| R3 gagal | `b_cannot_recover_known_senses` | Checkpoint critic. Jangan jalankan R4 |
| R3 lulus dan `B_primary` lulus | `b_separates_senses` | Rujukan klasik B memisahkan asal pseudoword. Seterusnya, **pindaan baharu** untuk pemetaan Ising/selector spin (R1–R3 semula), dan bandingkan dengan B2. SemCor (R5) hanya dengan keputusan pengguna yang berasingan |
| R3 lulus dan `B_primary` gagal | `b_fails_on_text` | Checkpoint critic. Calon C (hasil negatif) |
| Seed berselisih atau selang melintasi sempadan | `ambiguous` | Checkpoint critic |

`B_pred` dan B2 − K=2 tidak menentukan cabang. Ia dilapor sebagai bukti berasingan, tentang sama ada sense membantu ramalan dan sama ada B2 lebih baik daripada kawalan tanpa label.

### 9.5 Bajet, had dan larangan

- **Run:** R3 dan R4 masing-masing 3 arm × 3 seed = 9 run. Jumlah 18 latihan CPU, tiada run tambahan tanpa pindaan.
- **Had:**
  - K tetap = 2, tiada prior DP (berbeza dengan AdaGram);
  - skala 200k window;
  - PW-EVAL ialah data pembangunan;
  - majoriti 90:10 ialah kata fungsi;
  - B ialah rujukan klasik, bukan Ising.
- **Larangan:** SemCor, termasuk 70 fail outer-reserved, dan holdout kekal tertutup. Tiada tuning pada PW-EVAL. Tiada cloud atau hardware.

## Pindaan 10 (23 November 2026): pradaftar Ising B (IB), iaitu selector spin dengan code cue Ising6 (keputusan pengguna "Ya, pradaftar Ising B")

**Latar.** B klasik lulus R1–R4 dengan verdict `b_separates_senses` (`85338be6…`, [SENSE_B_RESULTS.md](SENSE_B_RESULTS.md)). B2 memberi .580 pada 50:50, berbanding Du-f .515, dan ia mengesan asal minoriti. Peraturan Pindaan 9 §9.4 menetapkan pindaan baharu untuk pemetaan Ising. Pindaan ini dibekukan sebelum sebarang kod IB ditulis. Keputusan Pindaan 1–9 tidak diubah.

### 10.1 Soalan dan tier

**Soalan.** Jika vector cue `e_c` B2 diganti dengan code Ising6 bagi setiap perkataan, dan komponen sense diganti dengan **selector spin** `h ∈ {−1, +1}` yang berinteraksi secara pairwise dengan spin leaf, adakah pemisahan asal pseudoword B2 dikekalkan?

**Tier:**

| Peringkat | Tier |
|---|---|
| R1–R4 | Rujukan klasik (enumerasi tepat 2 × 64 state bagi setiap cue) |
| R5 | **Simulator THRML** (block Gibbs, CPU) untuk semakan persetujuan dengan enumerasi tepat |

**Tiada hardware fizikal.** Sebarang run cip memerlukan kebenaran eksplisit yang berasingan.

### 10.2 Model IB (beku)

**Spin.** Spin {−1, +1}, dan β = 1 diserap.

**Parameter per perkataan cue c:**
- code Ising6 `q_c(u) = softmax_u(L_c(u))`, dengan `L_c` = `unary_logits(biases_c, internal_c)` (21 parameter, sama dengan Du);
- bias `b_c`.

**Parameter per center w:**
- medan leaf `a_w ∈ ℝ⁶`;
- coupling selector–leaf `κ_w ∈ ℝ⁶`;
- medan selector `π_w`, dengan `ρ_w(h) = σ(h·π_w)`, iaitu `ρ(+1) = σ(π)`.

**Tenaga satu cue j** (pairwise sepenuhnya; tanda: tenaga rendah = lebih serasi):
`E_j(h, u_j) = −Σ_i (a_{w,i} + h κ_{w,i}) u_{j,i} − L_{c_j}(u_j)`

**Emisi cue (klasik, ternormal atas V):**
- `score(c | w, h) = b_c + logsumexp_u [L̃_c(u) + (a_w + h κ_w)·u]`, dengan `L̃` = log q ternormal;
- `p(c | w, h) = softmax_c score`.

**Hubungan dengan B.** IB ialah campuran B dua komponen dengan `t_{w,±} = a_w ± κ_w`. Ciri cue ialah tenaga bebas code Ising6, bukan `e_c·t`.

**Posterior selector, objektif dan bacaan:**
- `r(h | w, X) ∝ ρ_w(h) Π_{c∈X} p(c | w, h)`.
- Objektif: leave-one-out held-out-cue CE, sama dengan B (Pindaan 9 §9.2).
- Bacaan: `r(h | semua cue)`, dengan similarity `1 − TV`.

**Graf THRML (R5).** Bagi window dengan k cue yang diklamp, taburan bersama `p(h, u_1..u_k | X) ∝ ρ(h) Z_w(h)^{−k} Π_j q_{c_j}(u_j) exp((a_w + h κ_w)·u_j)` ialah star Ising:
- satu spin selector `h`;
- k blok leaf 6 spin, dengan medan, coupling dalaman (daripada `L_c`) dan coupling `h–u_{j,i}` = κ_{w,i};
- medan tambahan pada `h` ialah `log ρ(h) − k log Z_w(h)`. `Z_w(h)` ialah partition atas V cue, dikira secara klasik.

Marginal `h` bagi graf ini sama dengan `r(h | X)` (claim Lean IB-L2).

**Arm (seed 17/29/43):**

| Arm | Penerangan | Parameter / perkataan (≈) | Peranan |
|---|---|---:|---|
| **IB2** | Model penuh | 21 + 1 + 6 + 6 + 1 = 35 | Ujian |
| **IB1** | κ = 0 tetap, π = 0 | 28 | Lantai: posterior malar, jadi AUC = .5 tepat |
| **B1m** | B klasik K = 1, d = 17 | 17 + 17 + 1 = 35 | Kawalan K = 1 parameter-matched |

**Rujukan utama:** B2 dan Du-f, iaitu checkpoint sedia ada R4/A2, **tanpa latihan semula**.

**Init dan latihan:**
- Init: code cue dan `b_c` menggunakan `initial('ising6', seed, V)` seperti Du. `a = .1·N(0, 1)`, `κ = .01·N(0, 1)` (memecahkan simetri, B-L4c), dan `π = 0`.
- Latihan: 6000 update, batch 128, Adam .01, clip 5, CPU. Had 1800 s dan 2 GiB setiap run.
- **Pengiraan (bukan sains):** jika ingatan > 2 GiB, `score` dikira secara berpotongan atas cue. Hasil matematiknya sama, dan disemak dengan ujian R2.

### 10.3 Peringkat dan gate (mengikut urutan; satu kegagalan menghentikan peringkat seterusnya)

**R1, Lean** (`theory/IsingSelectorB.lean`):
- **IB-L1:** `h ↦ −h` bersama `κ ↦ −κ` dan `π ↦ −π` mengekalkan ramalan (oleh itu loss), dan posterior ikut terbalik. Ini kes khas B-L4a.
- **IB-L2:** Untuk k blok leaf terhingga, `Σ_{u_1..u_k} Π_j f_j(h, u_j) = Π_j Σ_u f_j(h, u)`. Marginal `h` bagi star Ising (dengan medan `log ρ − k log Z`) adalah sama dengan posterior campuran `r(h | X)`.
- **IB-L3:** κ = 0 menyebabkan posterior = prior. Ini kes khas B-L4b.

**Gate R1:** exit 0, tiada `sorry`, axiom standard sahaja.

**R2, fixture** (unit test):
- **(a)** Enumerasi bersama `(h, u_1, u_2)` (2 × 64² state) memberi marginal `h` yang sama dengan `r(h | X)` (toleransi 1e-12).
- **(b)** Flip `h` (κ, π dinegatifkan) memberi loss sama dan posterior terbalik.
- **(c)** κ = 0 memberi `r = ρ`.
- **(d)** Finite difference sama dengan autodiff.
- **(e)** Loss dan score sama dengan pengiraan brute force gelung; `Σ_c p = 1`.
- **(f)** Tanda tenaga: `E` lebih rendah bagi `u` yang sejajar dengan `a + hκ`.

**Gate R2:** semua ujian lulus.

**R3, sintetik:** data `949e3308…`, generator dan pasangan yang sama dengan B R3.
- **Gate (dalam ≥ 2/3 seed):**
  - (i) IB2 AUC_bal 50:50 − .5 ≥ .5·(oracle − .5);
  - (ii) CE held-out-cue dua-sense IB2 < IB1;
  - (iii) IB1 = .5 tepat.
- **Deskriptif:** IB2 berbanding B2 R3, B1m, 90:10 `bb`, dan perpecahan palsu satu-sense.

**R4, pseudoword:** data pw3b `f65d6702…`, penilai yang sama dengan B R4 (pasangan, null dan bootstrap seed 20261131), serta kawalan K=2 bebas label (`k2_full`, `k2_exp`).

*Ramalan:*

| Ramalan | Takrif | Menentukan verdict? |
|---|---|---|
| `IB_primary` | Had bawah gabungan IB2 AUC_bal 50:50 − null > 0, **dan** ≥ 2/3 seed > q97.5 null masing-masing | Ya |
| `IB_vs_B2` | Had bawah 95% bagi IB2 − B2 (50:50 `bal`, berpasangan atas target) > −.03. Margin .03 ≈ ⅜ lift B2 di atas null | Tidak |
| `IB_vs_Duf` | Had bawah IB2 − Du-f (50:50 `bal`) > 0 | Tidak |
| `IB_pred` | Had bawah CE B1m − IB2 (semua window PW-EVAL, bootstrap artikel) > 0 | Tidak |

*Deskriptif:* sel skop yang lain dan IB2 − K=2.

**R5, persetujuan THRML** (simulator; hanya jika R4 `IB_primary` lulus):
- **Checkpoint:** IB2 seed 17.
- **Window:** 50 window PW-EVAL bagi target rawak 50:50, dipilih secara seragam (seed 20261132) daripada window yang k ≥ 2.
- **Sampler:** block Gibbs THRML (selector dan blok leaf, dengan pewarnaan graf). 64 chain, 1,000 sweep burn-in, kemudian 2,000 sampel bagi setiap chain.
- **Gate:** `|P̂(h = +1) − r_exact(+1)| ≤ 4·SE` (SE = sisihan piawai antara min chain / √64) dalam ≥ 95% window, **dan** R-hat ≤ 1.05 bagi `h` dalam ≥ 95% window.
- **Rekod:** `execution_tier = thrml_simulator` dan `device_class = cpu_gpu_simulator`.

### 10.4 Peraturan keputusan (beku)

| Keadaan | Keputusan | Tindakan |
|---|---|---|
| R1 atau R2 gagal | `ib_mechanism_defect` | Baiki, kemudian ulang. Bukan keputusan saintifik |
| R3 gagal | `ib_cannot_recover_known_senses` | Critic. Jangan jalankan R4 |
| R3 lulus, `IB_primary` lulus, R5 lulus | `ib_separates_senses_thrml_agrees` | Hasil simulator: posterior selector Ising memisahkan asal pseudoword dan THRML mereproduksinya. Seterusnya ialah keputusan pengguna: SemCor (R5 pelan), skala, atau hardware (perlukan kebenaran) |
| R3 lulus, `IB_primary` lulus, R5 gagal | `ib_separates_senses_sampler_issue` | Critic sampler (mixing, init), tanpa menukar model |
| R3 lulus, `IB_primary` gagal | `ib_fails_on_text` | Critic: code Ising6 sebagai bottleneck berbanding B2 |
| Seed berselisih (satu bahagian `IB_primary` sahaja lulus) | `ambiguous` | Critic |

### 10.5 Bajet, had dan larangan

- **Run:**
  - R3 dan R4: masing-masing 3 arm × 3 seed = 9 latihan, jumlah 18 latihan CPU;
  - R5: satu run sampler THRML pada CPU.
- **Had:**
  - softmax atas V cue kekal klasik (bukan Ising);
  - code Ising6 enumerasi tepat;
  - skala 200k;
  - PW-EVAL ialah data pembangunan;
  - majoriti 90:10 ialah kata fungsi.
- **Larangan:** SemCor, termasuk 70 fail outer-reserved, dan holdout kekal tertutup. Tiada tuning pada PW-EVAL. Tiada cloud, Extropic atau hardware.

## Pindaan 11 (28 November 2026): IB pengoptimuman sahaja, dua arm warm start (keputusan pengguna: dua arm dalam satu pradaftar)

**Latar.** Pindaan 10 R3 gagal 0/3 (`ib_cannot_recover_known_senses`, gate `c40657b8…`). Verdict itu **tidak diubah**. Critic Claude ([ISING_B_CRITIC.md](ISING_B_CRITIC.md)) dan audit Astra ([ASTRA_ISING_B_AUDIT.md](ASTRA_ISING_B_AUDIT.md)) bersetuju bahawa puncanya bukan bug, bukan `tanh` tepu dan bukan kapasiti, tetapi init/pengoptimuman (hipotesis **H_opt**). Pindaan ini dibekukan sebelum kod warm start ditulis atau dijalankan.

### 11.1 Yang kekal (sama dengan Pindaan 10)

- Keluarga model IB2 (Ising6, `tanh`, `word_energy/ising_selector_b.py` tidak diubah), objektif LOO held-out-cue CE.
- Data R3 `949e330871cf411db861e4129bcc2eb3`, pasangan (seed 20261130), seed 17/29/43.
- Setiap latihan: 6000 update, batch 128, Adam .01, clip 5, susunan batch `batches(n, seed, 6000)`, CPU, had 1800 s dan 2 GiB.
- Gate R3 (i)–(iii) dengan ambang yang sama. Rujukan IB1 untuk gate (ii) dan (iii) ialah checkpoint `ising-b-r3-IB1-seed{s}` Pindaan 10 (tiada latihan semula).

### 11.2 Arm

**Sumber warm start.** Checkpoint IB1 Pindaan 10 bagi seed yang sama (dilatih pada TRAIN sahaja). Semua parameternya diambil: `biases`, `internal`, `b` dan `a`. Kosnya (6000 update IB1, masa dari `results.json` run IB1) direkod berasingan dalam run setiap arm. Pada κ = 0 dan π = 0, IB2 dengan parameter ini memberi ramalan sama tepat dengan IB1 (dua komponen identik).

| Arm | Peranan | Init κ | π | Restart |
|---|---|---|---|---|
| **IB2ws** | **utama** (menentukan verdict) | `.01·N(0,1)`: draw yang sama dengan Pindaan 10 (`SeedSequence([seed, 10])`, selepas draw `a`) | 0 | 1 |
| **IB2wsk** | sekunder | `.5·N(0,1)`, draw `SeedSequence([seed, 11, r])` bagi restart r = 0..3 | 0 | **R = 4** |

**Pemilihan restart IB2wsk.** Bagi setiap seed, restart yang dipilih ialah yang mempunyai **min CE held-out-cue atas semua window TRAIN** (loss objektif penuh, satu laluan deterministik) paling rendah. EVAL tidak dibaca semasa pemilihan. Seri dipecah oleh r terkecil. Semua 4 checkpoint dan loss TRAIN mereka disimpan.

### 11.3 Gate dan aturan bacaan (beku)

Gate R3 Pindaan 10 dikenakan pada setiap arm secara berasingan (IB2 digantikan dengan arm itu): (i) AUC_bal 50:50 − .5 ≥ .5·(oracle − .5); (ii) CE dua-sense arm < IB1; (iii) IB1 = .5 tepat. Lulus jika (i) dan (ii) dalam ≥ 2/3 seed dan (iii).

| IB2ws | IB2wsk | Verdict | Bacaan | R4? |
|---|---|---|---|---|
| lulus | apa-apa | `ib_ws_recovers_senses` | H_opt disokong: init code cue ialah punca utama | Ya (keputusan pengguna), guna IB2ws |
| gagal | lulus | `ib_wsk_recovers_senses` | Warm start tidak cukup; κ besar dan/atau restart diperlukan ("resipi berbilang perubahan"; tidak dapat dipisahkan) | Ya (keputusan pengguna), guna IB2wsk |
| gagal | gagal | `ib_opt_not_sufficient` | H_opt dilemahkan | Tidak. Critic; seterusnya pindaan berasingan (IB8 / beberapa blok leaf) |

**Deskriptif:** TV antara dua komponen dan prior dominan (50:50), CE arm − B2 dan B1m − arm, perpecahan palsu satu-sense, 90:10 `bb`, κ norm, dan bagi IB2wsk loss TRAIN keempat-empat restart dengan AUC masing-masing (dilaporkan sahaja, bukan untuk pemilihan).

### 11.4 Bajet dan larangan

- Latihan: 3 (IB2ws) + 12 (IB2wsk) = 15 latihan CPU, masing-masing ≈ 15–40 s.
- R4/R5 tidak dijalankan tanpa keputusan pengguna selepas R3.
- SemCor, termasuk 70 fail outer-reserved, dan holdout kekal tertutup. Tiada tuning pada EVAL. Tiada cloud, Extropic atau hardware.

## Pindaan 12 (28 November 2026): IB2-distill, code Ising6 daripada guru B2 bebas label (keputusan pengguna "Ya, pradaftar")

**Latar.** Pindaan 11 gagal (`ib_opt_not_sufficient`, gate `6dd1fe40…`). Critic ([ISING_B_P11_CRITIC.md](ISING_B_P11_CRITIC.md), run `2b850aa8…`) mendapati tiada bug, dan mencadangkan **H_code**: bottleneck IB ialah mempelajari code cue Ising6 yang bermaklumat sense. Titik IB2 dengan code yang baik memulihkan sense walaupun bermula simetri, tetapi code daripada init rawak atau IB1 tersangkut dalam lembah fit marginal. Verdict Pindaan 10 dan 11 tidak diubah. Pindaan ini dibekukan sebelum kod distill ditulis.

### 12.1 Yang kekal

Sama dengan Pindaan 11 §11.1: keluarga IB2 (Ising6, `tanh`, model tidak diubah), objektif LOO, data R3 `949e3308…`, pasangan seed 20261130, seed 17/29/43, resipi latihan 6000 update / batch 128 / Adam .01 / clip 5 / `batches(n, seed, 6000)`, had 1800 s dan 2 GiB, gate R3 (i)–(iii) dengan rujukan IB1 Pindaan 10.

### 12.2 Distill (init sahaja, tanpa label dan tanpa window data)

**Guru.** Checkpoint `sense-b-r3-B2-seed{s}` (Pindaan 9, K = 2, d = 21, dilatih pada TRAIN tanpa label sense) bagi seed yang sama. Hanya parameter B2 dibaca.

**Sasaran.** Bagi setiap center w dan komponen z ∈ {0, 1}: `p_B(c | w, z) = softmax_c(e_c · t_{w,z} + b_c)` dan berat `ρ_B(z | w) = softmax(pi_w)_z`.

**Fit.** Keluarga emisi IB6 (parametrisasi beku: `2.5 tanh` / `2 tanh`), dengan code `biases`, `internal`, bias `b` dikongsi dan medan bebas `t_{w,z} ∈ ℝ⁶`, meminimumkan
`(1/N_c) Σ_w Σ_z ρ_B(z|w) · KL(p_B(·|w,z) ‖ p_IB(·|t_{w,z}))`.
- Init: `biases`, `internal` ~ .1·N, `b` = 0, `t` ~ N(0, 1), daripada `jax.random.key(1000·s + r)`.
- Adam dengan cosine decay daripada .03 ke .05 × .03, 6000 langkah full batch (resipi `family_fit` critic).
- 3 restart r = 0, 1, 2; pilih objektif fit terendah. Pemilihan ini hanya membaca guru B2.

**Pemetaan ke IB2** (z = 0 ↔ h = +1): `a_w = (t_{w,0} + t_{w,1})/2`, `κ_w = (t_{w,0} − t_{w,1})/2`.

### 12.3 Arm

| Arm | Peranan | Code, `b`, `a` | κ | π |
|---|---|---|---|---|
| **IB2d** | distill penuh | daripada fit | daripada fit | `pi_B[w,0] − pi_B[w,1]` |
| **IB2d0** | **kawalan wajib** (menentukan H_code) | daripada fit | draw Pindaan 10 (`.01·N`, `SeedSequence([seed, 10])`) | 0 |

Kedua-dua arm kemudian dilatih dengan resipi beku (6000 update). IB2d0 memisahkan "code yang baik" daripada "selector disalin daripada B2".

### 12.4 Gate dan aturan bacaan (beku)

Gate R3 Pindaan 10 dikenakan pada setiap arm: (i) AUC_bal 50:50 − .5 ≥ .5·(oracle − .5); (ii) CE dua-sense arm < IB1; (iii) IB1 = .5 tepat. Lulus jika (i) dan (ii) dalam ≥ 2/3 seed dan (iii).

| IB2d0 | IB2d | Verdict | Bacaan | R4? |
|---|---|---|---|---|
| lulus | apa-apa | `ib_codes_recover_senses` | H_code disokong: dengan code yang baik, IB memulihkan sense sendiri. Guru klasik ialah sebahagian resipi latihan yang mesti dilaporkan | Keputusan pengguna |
| gagal | lulus | `ib_needs_teacher_selector` | Code sahaja tidak cukup; pemisahan bergantung pada selector yang disalin. H_code dilemahkan | Keputusan pengguna (dilabel "distill penuh") |
| gagal | gagal | `ib_distill_fails` | Keluarga emisi Ising6 dengan resipi ini tidak memadai walaupun dengan guru. Critic; cabang ke keluarga emisi lain | Tidak |

**Deskriptif (bukan gate):**
- objektif fit distill (KL berwajaran) bagi setiap seed dan restart;
- AUC 50:50 dan 90:10 **sebelum** latihan (titik init) dan selepas latihan;
- **gain co-occurrence EVAL** = CE marginal (selector-off) − CE LOO pada window dua-sense, kerana critic mendapati gate (ii) lulus terutamanya melalui CE marginal;
- TV antara komponen, prior dominan, CE arm − B2, B1m − arm, 90:10 `bb`, loss TRAIN penuh.

### 12.5 Bajet dan larangan

- 3 fit distill × 3 restart, kemudian 6 latihan CPU (2 arm × 3 seed).
- R4/R5 tidak dijalankan tanpa keputusan pengguna.
- SemCor, termasuk 70 fail outer-reserved, dan holdout kekal tertutup. Tiada tuning pada EVAL. Tiada cloud, Extropic atau hardware.

## Pindaan 13 (28 November 2026): lengkung kebergantungan guru untuk IB2-distill (keputusan pengguna "Ujian guru dulu")

**Latar.** Pindaan 12 lulus (`ib_codes_recover_senses`, gate `d9c277f6…`). Critic Opus ([ISING_B_P12_CRITIC.md](ISING_B_P12_CRITIC.md)) mendapati pecahan sense diwarisi daripada guru B2 melalui code, dan mengemukakan **H_copy**: IB2d0 sebahagian besarnya melatih semula selector B2 di atas mampatan Ising6 emisi B2, jadi prestasinya mengikut kualiti guru. Pindaan ini menguji H_copy sebelum sebarang R4. Ia dibekukan sebelum kod ditulis. Verdict Pindaan 10–12 tidak diubah.

### 13.1 Soalan

Jika guru B2 dilemahkan, adakah AUC IB2d0 jatuh bersama guru (H_copy), kekal di atas guru (latihan IB menambah nilai, H_add), atau jatuh di bawah guru?

### 13.2 Guru yang dilemahkan (tombol tunggal: bilangan update guru)

- Guru `B2_U`: model B Pindaan 9 (K = 2, d = 21), init `Bm.init_params(seed, N_c, V, 2, 21)`, Adam .01, clip 5, batch 128, susunan batch `batches(n, seed, U)` pada TRAIN R3 `949e3308…`.
- **U ∈ {100, 200, 400, 800, 1600}**, ditambah **U = 6000** yang menggunakan semula guru dan IB2d0 Pindaan 12 (tiada latihan semula).
- Kerana `batches(n, seed, U)` ialah awalan aliran 6000, `B2_U` sama dengan checkpoint awal run B2 Pindaan 9. **Preflight:** latih semula U = 6000 bagi seed 17 dan banding dengan `sense-b-r3-B2-seed17`; beza parameter maksimum mesti ≤ 1e-8, jika tidak run dihentikan.
- Grid U dipilih sebelum melihat sebarang AUC guru awal.

### 13.3 Pelajar

Bagi setiap (seed, U): fit distill tepat seperti Pindaan 12 §12.2 kepada `B2_U` (3 restart, pilih objektif fit terendah), kemudian arm **IB2d0** (κ = draw `.01·N` Pindaan 10, π = 0) dengan resipi beku 6000 update. Seed 17/29/43. Jumlah 15 guru baharu + 15 pelajar baharu.

### 13.4 Ukuran

Pada EVAL R3 dengan pasangan Pindaan 10 (seed 20261130):
- `A_T` = AUC_bal 50:50 makro guru, `A_S` = AUC_bal 50:50 makro pelajar IB2d0, dan `Δ = A_S − A_T` bagi setiap (seed, U).
- **Titik guru lemah:** (seed, U) dengan `A_T < .75`.

### 13.5 Aturan keputusan (beku)

| Keadaan (atas titik guru lemah) | Verdict | Bacaan |
|---|---|---|
| Kurang daripada 3 titik guru lemah | `teacher_range_insufficient` | Tidak konklusif; grid tidak cukup lemah |
| min Δ ≥ +.03 **dan** Δ > 0 dalam ≥ 2/3 titik | `ib_adds_beyond_teacher` | H_add: latihan IB menambah pemisahan melebihi guru |
| min Δ ≤ −.03 | `ib_below_teacher` | IB kehilangan sebahagian isyarat guru |
| selain itu | `ib_tracks_teacher` | H_copy disokong: IB2d0 mengikut guru |

Margin .03 sama dengan margin `IB_vs_B2` Pindaan 10 dan setanding dengan beza antara seed B2 bebas (.81–.83).

**Deskriptif:** cerun OLS `A_S − .5` terhadap `A_T − .5` atas semua 18 titik; Δ bagi setiap titik; objektif fit distill; TV komponen guru; CE pelajar − CE guru; gain co-occurrence EVAL pelajar.

### 13.6 Bajet, had dan larangan

- 15 latihan guru (≤ 1600 update) + 15 fit distill + 15 latihan IB, CPU, masing-masing ≤ 1800 s dan 2 GiB.
- Hanya data sintetik R3; tiada R4/R5.
- SemCor, termasuk 70 fail outer-reserved, dan holdout kekal tertutup. Tiada tuning pada EVAL. Tiada cloud, Extropic atau hardware.

## Pindaan 14 (28 November 2026): ujian putaran θ pecahan guru untuk IB2-distill (keputusan pengguna "Ujian putaran θ")

**Latar.** Pindaan 13 memberi verdict beku `ib_adds_beyond_teacher`, tetapi critic Opus ([ISING_B_P13_CRITIC.md](ISING_B_P13_CRITIC.md), run `9e254034…`) mendapati ia artifak: guru early stopping berada pada tahap peluang dengan pecahan yang tidak berkaitan sense, dan data menyokong **H_copy+b** (`A_S ≈ .5 + α(A_T − .5) + b`, α ≈ .8–1, b ≈ +.04–.06). Pindaan ini menguji **H_add** (latihan IB menguatkan guru separa) dengan tombol yang meliputi julat guru separa. Ia dibekukan sebelum kod ditulis. Verdict Pindaan 10–13 tidak diubah.

### 14.1 Guru diputar (tanpa label)

- Asas: checkpoint guru penuh `sense-b-r3-B2-seed{s}` (Pindaan 9) bagi setiap seed 17/29/43. Hanya parameter B2 dibaca.
- Bagi setiap center w: `m_w = (t_w0 + t_w1)/2`, `Δ_w = (t_w0 − t_w1)/2`, `u_w = Δ_w/|Δ_w|`. `r_w` ialah vektor unit rawak ortogonal kepada `u_w` (21-d), daripada `np.random.default_rng(777 + s)` (draw normal, unjuran Gram–Schmidt, dinormalkan), sama dengan semakan kebolehlaksanaan critic.
- Guru diputar: `t_wz = m_w ± |Δ_w|(cos θ·u_w + sin θ·r_w)`. Parameter lain (`e`, `b`, `pi`) tidak berubah. Magnitud pecahan dan TV komponen hampir tidak berubah; hanya arahnya.
- **θ ∈ {45°, 55°, 65°, 75°}**, dipilih daripada kebolehlaksanaan critic pada guru sahaja (A_T ≈ .78 / .68 / .57 pada 45 / 60 / 75°), sebelum sebarang pelajar dilatih.

### 14.2 Pelajar dan baseline

- Bagi setiap (seed, θ): fit distill Pindaan 12 §12.2 kepada guru diputar (3 restart, pilih objektif fit terendah), kemudian **IB2d0** (κ = draw `.01·N` Pindaan 10, π = 0) dengan resipi beku 6000 update.
- Baseline "IB dari kosong": checkpoint `ising-b-r3-IB2-seed{s}` Pindaan 10 (tiada latihan semula).
- Jumlah: 12 fit distill + 12 latihan IB, CPU.

### 14.3 Ukuran

Pada EVAL R3 dengan pasangan Pindaan 10 (seed 20261130), AUC_bal 50:50 makro: `A_T` (guru diputar), `A_S` (pelajar), `A_0` (IB2 P10 seed yang sama). **Titik separa:** (seed, θ) dengan `A_T ∈ [.60, .80]`.

### 14.4 Aturan keputusan (beku)

| Keadaan (atas titik separa) | Verdict | Bacaan |
|---|---|---|
| Kurang daripada 3 titik separa | `teacher_range_insufficient` | Tidak konklusif |
| min(A_S − A_T) ≥ +.03 **dan** min(A_S − max(A_T, A_0)) ≥ +.03 | `ib_adds_beyond_teacher` | H_add: latihan IB menguatkan guru separa melebihi guru dan IB dari kosong |
| min(A_S − A_T) ≤ −.03 | `ib_below_teacher` | IB kehilangan isyarat guru |
| selain itu | `ib_tracks_teacher` | H_copy+b disokong |

**Deskriptif:** semua titik (termasuk di luar julat separa); cerun OLS `A_S − .5` terhadap `A_T − .5`; bilangan center yang diselesaikan (AUC center > .8) oleh guru dan pelajar, center tambahan pelajar dan pertindihan; objektif fit distill; TV komponen guru diputar; CE pelajar − guru; gain co-occurrence EVAL pelajar.

### 14.5 Bajet dan larangan

- 12 titik, masing-masing ≈ 2 minit, CPU, ≤ 1800 s dan 2 GiB setiap titik. Hanya data sintetik R3; tiada R4/R5.
- SemCor, termasuk 70 fail outer-reserved, dan holdout kekal tertutup. Tiada tuning pada EVAL. Tiada cloud, Extropic atau hardware.

## Pindaan 15 (28 November 2026): R4 pseudoword untuk IB2-distill sebagai ujian pemindahan guru (keputusan pengguna "Ya, pradaftar R4")

**Latar.** Pindaan 12 lulus R3 sintetik (`ib_codes_recover_senses`). Critic Opus P12–P14 dan ulasan Terra ([ISING_B_RESULTS.md](ISING_B_RESULTS.md), bahagian akhir) bersetuju bahawa dakwaan yang disokong ialah: **selector Ising dengan code Ising6 yang di-distill daripada guru klasik B2 bebas label boleh membaca pecahan sense guru**; IB tidak mempelajari code sendiri dengan resipi yang diuji, dan H_add tidak disokong. R4 ini menguji dakwaan itu pada teks pseudoword. Ia **hanya ujian pemindahan guru**, bukan ujian pembelajaran sense Ising-native. Dibekukan sebelum kod ditulis. Verdict Pindaan 9–14 tidak diubah.

### 15.1 Data, guru dan tier

- Data latihan: pw3b `f65d6702dc5e44618f3780a704514fc6` (200k window PW-TRAIN, 2000 center, 2000 cue). Penilaian: semua window PW-EVAL korpus V3b (run `de1e0710…`), seperti Pindaan 9 R4. PW-EVAL ialah data pembangunan.
- Guru: `sense-b-r4-B2-seed{s}` (Pindaan 9 R4, `b_separates_senses`), s = 17/29/43. Hanya parameter guru dibaca. Kos latihan guru diambil daripada run tersebut dan dilaporkan.
- Tier: rujukan klasik CPU (enumerasi tepat 2 × 64 state setiap cue). Tiada THRML, Torx atau hardware. Semua run ditag `trained_with_classical_teacher=true` (kecuali baseline dari kosong).

### 15.2 Arm (seed 17/29/43; semua latihan IB: resipi beku Pindaan 10, 6000 update, batch 128, Adam .01, clip 5, `batches(n, seed, 6000)` pada pw3b TRAIN)

| Arm | Peranan | Init sebelum latihan IB |
|---|---|---|
| **IB2d0** | **penentu** | Fit distill split (Pindaan 12 §12.2) kepada guru; `a = (t0 + t1)/2`; κ = draw `.01·N` Pindaan 10 (`init_params(seed, 2000, 2000, 'IB2')`); π = 0 |
| **M0** | kawalan wajib (tanpa pecahan) | Fit IB6 dengan **satu** medan `t_w` setiap center kepada marginal guru `Σ_z ρ_B(z|w) p_B(c|w,z)`; `a = t_w`; κ dan π seperti IB2d0 |
| **R0** | kawalan deskriptif (pecahan rawak) | Seperti IB2d0 tetapi guru diputar 90° (`rotate_teacher(B2, 90, seed)` Pindaan 14, r daripada `default_rng(777 + seed)`): pecahan sama magnitud, arah rawak ortogonal |
| **IB2s** | baseline IB dari kosong | Resipi Pindaan 10 tepat (`run_ising_b.py train IB2`), tanpa guru |

**Fit distill pada skala R4 (perbezaan pelaksanaan daripada P12, diisytiharkan):**
- Emisi dikira dengan exp-matmul berganjak-max (matematik sama dengan `ib_emission_logp`; ujian kesamaan ≤ 1e-10) kerana bentuk langsung memerlukan ≈ 4 GB.
- **1 restart** (key `1000·s`), bukan 3, kerana kos ≈ 0.19 s/langkah × 6000 langkah. Fit dijalankan **sekali setiap (guru, sasaran)**, tidak diulang antara arm.
- Objektif, init, Adam cosine .03 → .05 × .03 dan 6000 langkah tidak berubah.

### 15.3 Penilaian

Sama seperti Pindaan 9 R4 (`evaluate_sense_b_r4.py`), dengan susunan sasaran dan aliran RNG yang sama supaya pasangan dan null **sama tepat** dengan run B R4:
- Sasaran: pasangan rawak dan kawalan V3b, sokongan minimum `MIN_SUPPORT`.
- Bacaan: posterior selector IB `r(h | a, semua cue)`, similarity 1 − TV. Guru: posterior B2.
- Pasangan: satu draw setiap sasaran (seed 20261131), bal + aa/bb/ab, digunakan oleh semua skorer.
- Null: 200 permutasi label dalam sasaran (seed 20261131). Bootstrap: 1000 sampel semula sasaran dalam kumpulan (seed 20261131).
- Kumpulan utama: `random:50:50`, AUC_bal.

### 15.4 Ujian dan aturan keputusan (beku)

Bagi skorer X, **`primary(X)`** = (had bawah 95% gabungan min-seed AUC_bal 50:50 − null > 0) **dan** (≥ 2/3 seed dengan AUC_bal 50:50 makro > q97.5 null seed itu). `primary_any(X)` = sekurang-kurangnya satu bahagian benar.

- **(G) Guru sah:** `primary(B2)` benar. Jika tidak → `teacher_not_valid`, tiada kriteria pemindahan digunakan.
- **(T1) Pelajar di atas null:** `primary(IB2d0)`.
- **(T2) Pemindahan:** had bawah 95% bootstrap sasaran berpasangan bagi (IB2d0 − B2) AUC_bal 50:50 (min-seed) > −.03.
- **(T3) Kekhususan:** `primary(M0)` palsu.

| Keadaan | Verdict |
|---|---|
| (G) gagal | `teacher_not_valid` |
| (G), T1, T2, T3 | `ib_transfers_teacher_senses` |
| (G), T1, T2, bukan T3 | `transfer_not_specific` (M0 juga memisahkan; pecahan yang diwarisi tidak diperlukan) |
| (G), T1, bukan T2 | `ib_partial_transfer` (di atas null tetapi kehilangan > .03 berbanding guru) |
| (G), hanya satu bahagian T1 | `ambiguous` |
| (G), tiada bahagian T1 | `ib_transfer_fails` |

Selain `ib_transfers_teacher_senses`, critic Opus dipanggil.

**Deskriptif:** IB2s, R0 dan M0 berbanding null serta IB2d0 − IB2s, IB2d0 − M0, IB2d0 − R0 (berpasangan); nisbah `(A_S − .5)/(A_T − .5)`; sel 70:30 (bal, bb) dan 90:10 (bb); kiraan sasaran dengan AUC > .6 bagi guru dan pelajar serta pertindihan; CE held-out-cue IB2d0, M0, IB2s berbanding B2 dan B1w pada semua window PW-EVAL (bootstrap artikel); objektif fit; kos (masa latihan guru, fit, IB).

### 15.5 Bajet, had dan larangan

- 9 fit distill (≈ 20 min setiap fit split, ≈ 10 min fit M0) + 12 latihan IB (≈ 1 min setiap satu), CPU. Had setiap run 2 jam dan 2 GiB, termasuk fasa fit.
- R5 (THRML) tidak dijalankan tanpa keputusan pengguna dan pindaan berasingan.
- SemCor, termasuk 70 fail outer-reserved, dan holdout kekal tertutup. Tiada tuning pada PW-EVAL. Tiada cloud, Extropic atau hardware.

## Pindaan 16 (28 November 2026): ujian sintetik H_shared untuk IB dari kosong (keputusan pengguna "Ya, pradaftar H_shared")

> **Status: beku.** Dibekukan oleh commit ini sebelum sebarang kod atau run. Run memerlukan "Ya, jalankan" berasingan. Verdict Pindaan 9–15 tidak diubah.

**Latar.** Pada P15 R4, IB dari kosong (IB2s, resipi P10) setara guru B2 (.583 berbanding .580), sedangkan pada R3 sintetik ia gagal (.62–.66). Critic Opus P15 dan Terra mencadangkan **H_shared**: resipi IB P10 mempelajari code bermaklumat sense apabila profil cue setiap sense juga muncul pada center lain dalam korpus. Generator R3 memberi setiap (center, sense) topik unik yang tidak dikongsi. Ujian post hoc critic (seed 4242, 2 seed model) memberi IB2 .61–.62 apabila topik bebas dan .935–.968 apabila dikongsi. Ujian itu **tidak dipradaftar** dan tidak digunakan dalam keputusan ini. Terra menekankan penjelasan lain yang masih terbuka (saiz data, vocab, kesukaran, kriteria gate). Pindaan ini menguji H_shared secara prospektif dengan generator terkawal. Ia **hanya sintetik** dan tidak menyentuh PW-EVAL, SemCor atau holdout.

### 16.1 Generator (dipadankan; satu-satunya beza ialah perkongsian topik)

Asas: generator beku R3 (`scripts/build_sense_b_synthetic.py`, Pindaan 9 §9.3), dengan parameter yang sama: 300 cue, topik 30 cue, .8 seragam atas topik + .2 latar Zipf(1), k seragam {2,3,4}, 600 TRAIN dan 300 EVAL kejadian setiap center, setiap kejadian dokumen sendiri.

- Center 0–29: kumpulan R3 asal (0–9 satu sense; 10–19 dua sense 50:50; 20–29 dua sense 90:10), topik dicabut seperti R3.
- **Center 30–69 (tambahan, satu sense, kumpulan 3):** 40 center, masing-masing 600/300 kejadian.
  - **independent:** setiap center tambahan menerima topik baharu yang dicabut bebas (seperti R3).
  - **shared:** center tambahan `30 + j` menyalin tepat taburan cue sense `j mod 2` bagi center `10 + ⌊j/2⌋`. Setiap sense bagi setiap center 50:50 dikongsi oleh tepat dua center satu-sense. Kumpulan 90:10 **tidak** dikongsi dan menjadi kawalan dalaman (deskriptif).
- Kedua-dua keadaan mempunyai bilangan center, vocab, bilangan window, prevalens dan bajet latihan yang sama. Aliran RNG: generator yang sama digunakan untuk kumpulan 0–29 dalam kedua-dua keadaan (topik, prevalens dan window center 0–29 sama tepat), dan aliran berasingan (`SeedSequence([g, 16, 1])`) untuk topik dan window center tambahan. Ini diuji dengan fixture.
- **Seed generator:** g ∈ {20261201, 20261202, 20261203, 20261204, 20261205}. Seed ini baharu: bukan seed R3 20261130 dan bukan seed post hoc 4242.

### 16.2 Model dan latihan

- **IB2s (penentu):** resipi beku Pindaan 10 tepat (`IBm.init_params(seed, 70, 300, 'IB2')` dan `optimise` dalam `run_ising_b.py`, 6000 update, batch 128, Adam .01, clip 5), seed latihan 17/29/43. Tiada guru dan tiada warm start.
- **B2 (deskriptif):** resipi beku B2 (d = 21), seed yang sama. Ia menunjukkan sama ada keadaan juga mengubah kesukaran bagi model klasik.
- **Oracle:** posterior generator sebenar (seperti R3).
- Jumlah: 5 generator × 2 keadaan × 3 seed × 2 model = **60 latihan**.

### 16.3 Penilaian (per generator, per keadaan)

Seperti R3 (`r3()` dalam `run_ising_b.py`): bacaan posterior selector, similarity 1 − TV, pasangan `sample_pairs` dan `sample_typed` dengan `PAIR_SEED`, center satu-sense tidak dinilai. AUC_bal 50:50 per seed = min atas center 10–19.

**Gate R3 (i) bagi (g, keadaan):** min-seed AUC_bal 50:50 IB2s − .5 ≥ .5 · (oracle − .5) (sama dengan R3).

**Kontras utama:** `Δ_g` = min-seed AUC_bal 50:50 IB2s(shared) − IB2s(independent), berpasangan mengikut generator g. Unit analisis ialah **generator** (5 kelompok). Seed latihan dipuratakan dalam generator, dan tiada bootstrap merentas seed latihan sebagai unit bebas.

### 16.4 Aturan keputusan (beku; dinilai mengikut susunan)

| # | Keadaan | Verdict |
|---|---|---|
| 0 | Oracle AUC_bal 50:50 < .90 dalam mana-mana (g, keadaan) | `generator_invalid` (tiada kesimpulan) |
| 1 | Gate (i) lulus pada keadaan **independent** bagi ≥ 3/5 generator | `independent_also_passes`: kegagalan R3 tidak dihasilkan semula dengan 70 center; H_shared tidak diperlukan untuk menerangkan R4 |
| 2 | Gate (i) lulus pada **shared** bagi ≥ 4/5 generator, gagal pada **independent** bagi ≥ 4/5 generator, `Δ_g` > 0 bagi 5/5 generator, dan min `Δ_g` ≥ .10 | `h_shared_supported` |
| 3 | `Δ_g` > 0 bagi ≥ 4/5 generator dan min `Δ_g` ≥ .05, tetapi syarat 2 tidak penuh | `sharing_helps_partially` |
| 4 | Selainnya | `h_shared_not_supported` |

Selain `h_shared_supported`, critic Opus dipanggil (dengan Lean) dan placeholder Terra dibuat.

**Deskriptif:** `Δ_g` per generator dan per seed; 90:10 (bal, aa, bb) dalam kedua-dua keadaan, iaitu kawalan dalaman kerana 90:10 tidak dikongsi; B2 dan oracle per keadaan; B2 shared − independent; CE held-out-cue IB2s dan B2; perpecahan palsu pada center satu-sense (termasuk center tambahan); kos.

**Dakwaan yang dibenarkan jika `h_shared_supported`:** "Pada generator sintetik terkawal, perkongsian profil cue sense merentas center membolehkan resipi IB P10 dari kosong melepasi gate R3; tanpa perkongsian ia gagal." **Tidak dibenarkan:** bahawa perkongsian ialah *satu-satunya* sebab kejayaan R4, atau apa-apa tentang SemCor, THRML atau hardware.

### 16.5 Persekitaran, bajet dan larangan

- **Tier:** rujukan klasik (float64, enumerasi tepat 2 × 64 state per cue). Tiada THRML atau hardware.
- **Pelaksanaan:** dijangka > 30 min CPU tempatan (60 latihan × ≈ 1–1.5 min), jadi mengikut arahan pengguna run dicadangkan di **Modal (CPU, selari)**. Dalam MLflow: `device_class = remote_simulator`, imej dipin kepada versi JAX/numpy `.venv`. **Semakan kesetaraan sebelum ukuran:** satu latihan (g = 20261201, independent, IB2s, seed 17) dijalankan secara tempatan dan di Modal. Loss akhir dan AUC mesti sama dalam toleransi 1e-6; jika tidak, run Modal dihentikan dan semuanya dijalankan secara tempatan. Semua run dilog dalam MLflow SQLite tempatan. Modal hanya mengembalikan checkpoint dan sejarah, dan tiada data selain generator sintetik dihantar.
- **Had:** setiap latihan ≤ 15 min dan ≤ 2 GiB; jumlah kos Modal mengikut anggaran yang diluluskan pengguna semasa "Ya, jalankan".
- SemCor (termasuk 70 fail outer-reserved), holdout dan PW-EVAL tidak disentuh. Tiada tuning: hiperparameter dan generator tetap seperti di atas. Ujian post hoc critic (seed 4242) tidak digunakan.
- R5 (THRML) tidak dijalankan tanpa keputusan pengguna dan pindaan berasingan.

## Pindaan 17 (29 November 2026): ujian ketulenan anchor, iaitu anchor tulen berbanding anchor campuran (keputusan pengguna "Ya, pradaftar P17")

> **Status: beku.** Dibekukan oleh commit ini sebelum sebarang kod atau run. Run memerlukan "Ya, jalankan…" berasingan. Verdict Pindaan 9–16 tidak diubah.

**Latar.** P16 memberi `h_shared_supported` (IB2s dari kosong: .56 → .96). Diagnostik **post hoc** critic Opus menunjukkan perkara berikut:
- `shared50` (setiap sense 50:50 disalin pada dua center satu-sense tambahan) memberi .988.
- `relabel50` (window TRAIN yang sama tepat, tetapi diletakkan pada center 50:50 itu sendiri) memberi .620.

Critic mencadangkan mekanisme **anchor satu-sense**. Terra (`notes/TERRA_ISING_B_P16_REVIEW.md`) bersetuju bahawa penjelasan "lebih data sahaja" dilemahkan. Namun Terra menegaskan `relabel50` serentak mengubah tiga perkara: ketulenan, bilangan center aktif dan kekerapan setiap medan center menerima gradient. Dengan itu, P16 belum mengasingkan **ketulenan** anchor daripada **pengelompokan** window pada center tambahan. Terra juga mendapati daripada kod bahawa pw3b menggantikan token `b → a` sebelum window dibina, jadi P16 **tidak** menerangkan R4.

Pindaan ini menguji soalan berikut: *dengan center tambahan, bilangan window per center, multiset cue TRAIN, pendedahan setiap sense, init dan jadual batch yang sama, adakah anchor perlu tulen (satu sense) supaya IB dari kosong melepasi gate?* Ia **sintetik sahaja**.

### 17.1 Generator (satu-satunya beza ialah label center bagi window tambahan)

- **Center 0–29:** generator beku R3 (`build_sense_b_synthetic.generate(g)`), sama tepat dalam semua keadaan. Kumpulan 90:10 (20–29) **tidak** dikongsi, jadi ia kawalan dalaman sebenar (reka bentuk prosa `shared50`).
- **Window tambahan:** bagi setiap center 50:50 `w = 10 + i` (i = 0..9) dan setiap sense s ∈ {0, 1}, 1200 window TRAIN dicabut daripada `true_dist[w, s]` (k seragam {2, 3, 4}). Aliran RNG berasingan ialah `SeedSequence([g, 17, 1])`. Window ini dicabut **sekali** dan disusun dalam tertib yang sama dalam semua keadaan.
- **Center tambahan 30–69 (40 center, 4 bagi setiap i):** center `30 + 4i + r`, dengan r = 0..3. Setiap satu menerima tepat 600 window TRAIN. Keadaan hanya mengubah **siapa** menerima window mana. Tatasusunan `train_cues` dan `train_k` sama tepat byte-demi-byte dalam semua keadaan; hanya `train_center` bagi window tambahan yang berbeza.

  | Keadaan | Ketulenan p | r = 0, 1 | r = 2, 3 |
  |---|---|---|---|
  | `pure` | 1.0 | 600 window sense 0 | 600 window sense 1 |
  | `p75` (deskriptif) | .75 | 450 sense 0 + 150 sense 1 | 450 sense 1 + 150 sense 0 |
  | `mixed` | .5 | 300 sense 0 + 300 sense 1 | 300 sense 0 + 300 sense 1 |

  Peruntukan dibuat secara deterministik daripada tertib window: blok berturut-turut daripada senarai 1200 window bagi setiap sense, tanpa RNG tambahan.
- **Dipadankan dan diuji dengan fixture:**
  - 70 center aktif, dengan 600 window TRAIN setiap satu;
  - pendedahan setiap sense 50:50 = 300 + 1200 = 1500 dalam semua keadaan;
  - `train_cues` dan `train_k` sama tepat;
  - center 0–29 dan window EVAL mereka sama tepat dengan R3;
  - `batches(len, seed, 6000)` sama kerana `len` sama, jadi window di setiap kedudukan batch mempunyai cue yang sama dan hanya label center yang berbeza;
  - pasangan penilaian (`make_pairs`) sama tepat.
- **EVAL center tambahan:** 300 kejadian setiap center ikut taburan keadaannya (pure: satu sense; mixed: 50:50; p75: 75:25). Ia dicabut daripada aliran berasingan `SeedSequence([g, 17, 2])` **selepas** semua window TRAIN, supaya keadaan tidak boleh mengganggu aliran TRAIN. Center tambahan diberi kumpulan 3 (pure) atau 4 (p75/mixed) dan **tidak** masuk gate. Hanya center 10–19 masuk gate.
- **Seed generator:** g ∈ {20261211, …, 20261215}. Seed ini baharu: bukan seed P16 20261201–05, bukan R3 20261130, bukan post hoc 4242, dan bukan seed critic 99161–63.

### 17.2 Model dan latihan

- **IB2s (penentu):** resipi beku Pindaan 10 tepat melalui `train_core` (n_c = 70, `IBm.init_params(seed, 70, 300, 'IB2')`, 6000 update, batch 128, Adam .01, clip 5), seed latihan 17/29/43.
- **B2 (deskriptif):** resipi beku B2 (d = 21), seed yang sama.
- **Oracle:** posterior generator sebenar bagi center 0–29.
- Jumlah: 5 g × 3 keadaan × 3 seed × 2 model = **90 latihan**.

### 17.3 Penilaian

Sama dengan P16 §16.3: AUC_bal 50:50 per seed ialah min atas center 10–19. Gate R3 (i) bagi (g, keadaan) ialah min-seed IB2s − .5 ≥ .5 · (oracle − .5).

**Kontras utama:** `Δ_g` = min-seed AUC_bal 50:50 IB2s(`pure`) − IB2s(`mixed`), berpasangan mengikut generator. Unit analisis ialah **generator** (5). `p75` tidak masuk aturan keputusan.

### 17.4 Aturan keputusan (beku; dinilai mengikut susunan)

| # | Keadaan | Verdict |
|---|---|---|
| 0 | Oracle AUC_bal 50:50 < .90 dalam mana-mana (g, keadaan) | `generator_invalid` (tiada kesimpulan) |
| 1 | Gate (i) lulus pada `pure` bagi < 4/5 generator | `anchor_not_replicated`: kesan `shared50` post hoc tidak dihasilkan semula secara prospektif, jadi tiada kesimpulan tentang ketulenan |
| 2 | Gate (i) gagal pada `mixed` bagi ≥ 4/5 generator, `Δ_g` > 0 bagi 5/5 generator, dan min `Δ_g` ≥ .10 | `purity_needed`: ketulenan anchor (bukan sekadar pengelompokan window pada center tambahan) diperlukan pada tetapan ini |
| 3 | Gate (i) lulus pada `mixed` bagi ≥ 4/5 generator dan \|min `Δ_g`\| < .05 | `purity_not_needed`: pengelompokan window sense yang sama pada center tambahan sudah cukup; anchor tulen tidak diperlukan |
| 4 | `Δ_g` > 0 bagi ≥ 4/5 generator dan min `Δ_g` ≥ .05, tetapi syarat 2 tidak penuh | `purity_helps_partially` |
| 5 | Selainnya | `purity_ambiguous` |

Selain `purity_needed` dan `purity_not_needed`, critic Opus dipanggil (dengan Lean) dan placeholder Terra dibuat.

**Deskriptif (bukan untuk keputusan):**
- `p75` dan trend p = .5 → .75 → 1. Trend monoton ialah ramalan, bukan jaminan, dan tidak ditafsir sebagai ujian.
- `Δ_g` per seed.
- 90:10 (bal, aa, bb) per keadaan.
- B2 per keadaan dan B2 pure − mixed.
- CE held-out-cue pada EVAL center 0–29.
- Perpecahan palsu pada center 0–9 dan center tambahan `pure`.
- AUC_bal center tambahan `mixed` (adakah IB memisahkan klon 50:50 itu sendiri).
- |κ| min bagi center tambahan per keadaan.
- Kos.

**Dakwaan yang dibenarkan:**
- Jika `purity_needed`: "Pada generator sintetik terkawal, dengan center aktif, window per center, multiset cue dan pendedahan sense yang dipadankan, anchor satu-sense membolehkan IB P10 dari kosong melepasi gate R3, sedangkan anchor campuran 50:50 tidak."
- Jika `purity_not_needed`: "Pengelompokan window sense pada center tambahan sudah cukup; ketulenan tidak diperlukan pada tetapan ini."

**Tidak dibenarkan:** mekanisme dalaman (contohnya "center satu-sense diterangkan oleh `a` sahaja", atau geometri cue global sebagai mediator), apa-apa tentang R4/pw3b, SemCor, THRML atau hardware.

### 17.5 Persekitaran, bajet dan larangan

- **Tier:** rujukan klasik (float64, enumerasi tepat). Tiada THRML atau hardware.
- **Pelaksanaan:** dijangka > 30 min CPU tempatan (90 × ≈ 1–1.5 min), jadi run dibuat di **Modal (CPU, 2 teras, 2 GiB, selari)** dengan imej P16 yang dipin (jax/jaxlib 0.12.0.1, numpy 2.5.4, optax 0.2.9, scipy 1.18.1). Pengangkutan menggunakan Volume dan `spawn` detached, kemudian `collect` tempatan ke MLflow SQLite dengan `device_class = remote_simulator`.
- **Pembaikan pengangkutan (daripada ulasan Terra):**
  - Volume baharu khusus P17 (bukan `word-energy-p16-data`).
  - Nama fail output mengandungi hash input.
  - Worker menulis manifest JSON yang mengandungi SHA-256 checkpoint NPZ yang dikira **di dalam container**. Collector menolak fail tanpa manifest atau dengan hash yang tidak sepadan, dan mengesahkan semula SHA selepas muat turun.
- **Semakan kesetaraan sebelum ukuran:** satu latihan (g = 20261211, `mixed`, IB2s, seed 17) dijalankan secara tempatan dan di Modal melalui **laluan Volume** yang sama dengan run sebenar. Loss akhir dan AUC mesti sama dalam toleransi 1e-6; jika tidak, semua run dijalankan secara tempatan.
- **Had:** setiap latihan ≤ 15 min dan ≤ 2 GiB. Anggaran kos Modal ≈ 90 × 90 s × (2 teras + 2 GiB) ≈ **$0.25–0.50**. Jumlah sebenar mengikut kelulusan pengguna semasa "Ya, jalankan".
- SemCor (termasuk 70 fail outer-reserved), holdout, PW-TRAIN dan PW-EVAL tidak disentuh. Tiada tuning; generator dan hiperparameter tetap seperti di atas. Diagnostik post hoc critic P16 tidak digunakan dalam keputusan.
- R5 (THRML) dan sebarang semakan R4/pw3b memerlukan keputusan pengguna dan pindaan berasingan.

## Diagnostik D17a (29 November 2026): indeks anchor dalam pw3b PW-TRAIN (deskriptif; keputusan pengguna "Ukur anchor dalam pw3b")

> **Status: beku sebelum pw3b dibaca** (commit ini). Ia deskriptif sahaja: tiada latihan, tiada verdict, dan tiada perubahan pada verdict P9–P17. Ia bukan ujian hipotesis berdaftar.

**Ukuran.** Takrifan penuh ada dalam `scripts/measure_anchor_index.py`. Bagi sasaran w dengan origin o ∈ {0, 1}:
- **Profil origin.** N = min(min(n₀, n₁)//2, 300) (langkau jika N < 50). Window setiap origin dibahagi secara rawak kepada separuh profil (N) dan separuh salinan (N).
- **Skor calon.** s(c, o) = TV(P_c, P_{w,1−o}) − TV(P_c, P_{w,o}), dengan P ialah taburan token cue.
- **Siling.** Nilai s bagi salinan origin itu sendiri, iaitu anchor tulen sempurna.
- **Indeks.** I = max_c s / siling. I_null pula dikira dengan label origin dipermutasi dalam w.
- **Calon.** Center yang mempunyai ≥ N window, tidak termasuk sebarang sasaran atau kawalan. Profil setiap calon menggunakan N window rawak. Seed 1717.

**Kalibrasi sintetik [Ukur]** (center 50:50 10–19, run `9ce1c025ce6c4c278a5199bd23f817b4`):

| Data | Median I | Median I_null |
|---|---|---|
| P17 pure | 1.010 | .103 |
| P17 p75 | .577 | .074 |
| P17 mixed | .199 | .075 |
| P16 independent | .200 | .080 |

**Jalur bacaan (beku, deskriptif)** bagi median I kumpulan `random:*`:
- < .35 → "tiada anchor tulen, setara tahap mixed/independent";
- .35–.80 → "anchor separa";
- ≥ .80 → "seperti anchor tulen".

Lantai berbeza mengikut korpus, jadi I_null bagi setiap sasaran dilaporkan bersebelahan. Kawalan (pemecahan rawak) dijangka mempunyai siling ≈ 0, maka I-nya tidak stabil; siling dilaporkan.

**Data.** Subsampel R4 sebanyak 200k PW-TRAIN (seed 20261128) daripada run V3b `de1e0710…`. **Hanya kunci `train_*` dibaca dan disemak hash; `eval_*` tidak diakses.** Holdout dan SemCor tidak disentuh.

**Had.**
- Profil calon datang daripada korpus yang telah digabungkan, dan TV atas 2000 vocab lebih bising daripada sintetik (300 cue).
- I tinggi bermaksud wujud center lain yang profil cue-nya menyerupai satu origin sahaja. Ia **bukan** bukti bahawa IB menggunakannya.
- Hubungan dengan AUC R4 per sasaran (jika dilihat) hanya korelasi deskriptif daripada keputusan R4 yang telah dilog. PW-EVAL tidak dibaca semula.

## Pindaan 18 (29 November 2026): selector center tambahan dibekukan (κ = π = 0), pure berbanding mixed (keputusan pengguna "Ya, pradaftar P18")

> **Status: beku.** Dibekukan oleh commit ini sebelum sebarang kod atau run. Run memerlukan "Ya, jalankan…" berasingan. Verdict Pindaan 9–17 tidak diubah.

**Latar.** P17 memberi `purity_needed`: IB2s pure .990 berbanding mixed .575. p75 (.888) juga melepasi gate. Terra dan Astra (`notes/TERRA_ISING_B_P17_REVIEW.md` §2) menyatakan intervensi P17 turut mengubah dua perkara:
- **kontras marginal** antara center tambahan yang berlawanan, iaitu `(2p−1)(a−b)` (Lean, Terra);
- **selector yang dilatih** (`κ`, `π`) pada center tambahan, sedangkan IB2 memberi `a`, `κ`, `π` kepada setiap center.

Pindaan ini menguji soalan berikut: *adakah jurang pure − mixed memerlukan selector center tambahan yang dilatih?* Center tambahan dikekang menjadi satu komponen (setara IB1: κ = π = 0 tetap), manakala center asal 0–29 kekal IB2 penuh. Ia **sintetik sahaja**.

- **Ramalan "kontras marginal / code cue berkongsi":** jurang kekal apabila selector tambahan dibekukan. Pada pure, center satu-komponen ialah model yang betul. Pada mixed, ia hanya boleh mempelajari marginal campuran yang sama bagi kedua-dua center berlawanan.
- **Ramalan "selector tambahan / dinamik pengoptimuman":** jurang mengecil atau hilang.

### 18.1 Data

**Sama tepat dengan P17** (`generate17`, g ∈ {20261211, …, 20261215}, keadaan `pure`, `p75`, `mixed`). Tiada generator atau seed data baharu. Hash data mesti sama dengan run P17, dan ini diuji.

### 18.2 Model dan latihan

- **IB2s-fx (penentu):** resipi beku Pindaan 10 (`train_core`: 6000 update, batch 128, Adam .01, clip 5, `batches(n, seed, 6000)`), seed 17/29/43, n_c = 70, dengan dua perubahan sahaja:
  1. Pada init, baris `kappa[30:70]` diset 0 (`pi` sudah 0). Baris center 0–29 sama tepat dengan init P17.
  2. Gradient `kappa[30:70]` dan `pi[30:70]` didarab 0 sebelum clip global dan Adam. Dengan moment Adam sifar, parameter itu kekal tepat 0 (diuji: kekal 0 selepas latihan).

  Kesan sampingan yang diterima: norma gradient global untuk clip dikira tanpa komponen itu.
- **B2:** tidak dilatih semula (tiada selector). B2 P17 digunakan sebagai rujukan deskriptif.
- **Rujukan tidak dibekukan:** run IB2 P17 yang telah dilog (stage `pindaan17`). Ia tidak dilatih semula, dan hash checkpoint disemak semasa dimuat.
- Jumlah latihan baharu: 5 g × 3 keadaan × 3 seed = **45 IB2s-fx**.

### 18.3 Penilaian

Sama dengan P17 §17.3: AUC_bal 50:50 per seed ialah min atas center 10–19. Gate R3 (i) ialah min-seed − .5 ≥ .5 · (oracle − .5).

**Kontras utama:** `Δfx_g` = min-seed AUC_bal 50:50 IB2s-fx(`pure`) − IB2s-fx(`mixed`), berpasangan mengikut generator (5 unit).
**Kontras sekunder (deskriptif):** `Δfx_g − Δ17_g`, dengan `Δ17_g` daripada P17.

### 18.4 Aturan keputusan (beku; dinilai mengikut susunan)

| # | Keadaan | Verdict |
|---|---|---|
| 0 | Oracle AUC_bal 50:50 < .90 dalam mana-mana (g, keadaan) | `generator_invalid` |
| 1 | Gate (i) lulus pada `pure`-fx bagi < 4/5 generator | `frozen_breaks_pure`: membekukan selector tambahan merosakkan kesan anchor tulen sendiri, jadi dinamik pengoptimuman/selector tambahan terlibat; tiada kesimpulan tentang kontras |
| 2 | Gate (i) gagal pada `mixed`-fx bagi ≥ 4/5 generator, `Δfx_g` > 0 bagi 5/5 generator, dan min `Δfx_g` ≥ .10 | `gap_persists_frozen`: jurang pure − mixed tidak memerlukan selector center tambahan yang dilatih (selaras dengan kontras marginal / code cue berkongsi; mediator belum dibuktikan) |
| 3 | Gate (i) lulus pada `mixed`-fx bagi ≥ 4/5 generator dan \|min `Δfx_g`\| < .05 | `gap_vanishes_frozen`: jurang P17 bergantung pada selector center tambahan yang dilatih |
| 4 | `Δfx_g` > 0 bagi ≥ 4/5 generator dan min `Δfx_g` ≥ .05, tetapi syarat 2 tidak penuh | `gap_reduced_frozen` |
| 5 | Selainnya | `frozen_ambiguous` |

Selain `gap_persists_frozen` dan `gap_vanishes_frozen`, critic Opus dipanggil (dengan Lean) dan placeholder Terra dibuat.

**Deskriptif:**
- p75-fx;
- `Δfx_g − Δ17_g` per g;
- 90:10 (bal, aa, bb);
- CE EVAL center 0–29;
- |κ| min center 0–9 dan 10–19;
- perpecahan palsu center 0–9;
- semakan bahawa `kappa[30:70]` dan `pi[30:70]` tepat 0 selepas latihan;
- kos.

**Dakwaan yang dibenarkan:**
- Jika `gap_persists_frozen`: "Jurang pure − mixed P17 kekal apabila center tambahan dikekang kepada satu komponen; selector center tambahan yang dilatih tidak diperlukan untuk kesan itu dalam resipi ini."
- Jika `gap_vanishes_frozen`: "Jurang itu bergantung pada selector center tambahan yang dilatih."

**Tidak dibenarkan:** bahawa kontras marginal ialah mediator yang terbukti, apa-apa tentang R4/pw3b, SemCor, THRML atau hardware.

### 18.5 Persekitaran, bajet dan larangan

- **Tier:** rujukan klasik (float64, enumerasi tepat). Tiada THRML atau hardware.
- **Pelaksanaan: tempatan.** P17 mengukur ≈ 18 s per latihan IB2 secara tempatan, jadi 45 latihan ≈ 15 min (< 30 min). Mengikut arahan pengguna, run kekal di CPU tempatan (`device_class = cpu_gpu_simulator`) tanpa Modal dan tanpa kos. Jika jangkaan melebihi 30 min selepas 5 latihan pertama, run dihentikan dan dipindahkan ke Modal hanya dengan kelulusan berasingan.
- **Fixture sebelum run:**
  - fungsi optimiser bertopeng memberi trajectory sama tepat dengan `optimise_portable` apabila topeng kosong;
  - `kappa[30:70]` dan `pi[30:70]` kekal 0 selepas latihan pendek;
  - init baris 0–29 sama tepat dengan init P17;
  - jadual keputusan.
- **Had:** setiap latihan ≤ 15 min dan ≤ 2 GiB.
- SemCor (termasuk 70 fail outer-reserved), holdout, PW-TRAIN dan PW-EVAL tidak disentuh. Tiada tuning.
- R5 (THRML) dan diagnostik anchor PW-TRAIN memerlukan keputusan pengguna dan pindaan berasingan.

## Diagnostik D19 (29 November 2026): kontras anchor dalam PW-TRAIN, berpisah artikel dan dikalibrasi dengan suntikan (keputusan pengguna "Ya, pradaftar D19")

> **Status: beku.** Dibekukan oleh commit ini sebelum sebarang kod atau skor pw3b. Run memerlukan "Ya, jalankan…" berasingan. Ia diagnostik deskriptif dan tidak mengubah verdict P9–P18.

**Latar.** D17a tidak bermaklumat. Terra (`TERRA_ISING_B_P17_REVIEW.md` §4 dan §6) mencadangkan tiga perkara: pemisahan pilih/nilai mengikut artikel, permutasi berulang, dan kalibrasi yang dipadankan dengan N, vocab dan calon pw3b.

P18 menunjukkan bahawa jurang pure − mixed kekal tanpa selector center tambahan. Bacaan paling selaras ialah **kontras marginal** `(2p−1)(a−b)` center lain sepanjang arah perbezaan dua origin. D19 mengukur kuantiti itu secara terus dalam teks.

**Soalan:** dalam PW-TRAIN, adakah wujud center lain yang profil cue-nya condong kepada satu origin pseudoword sepanjang arah kontras origin, dan sejauh mana berbanding anchor tulen, p75 dan campuran yang disuntik ke dalam korpus yang sama?

### 19.1 Data

- **Kolam penuh PW-TRAIN V3b** (run `de1e0710…`): 549,911 window daripada 270 artikel. Hanya kunci `train_*` dibaca, dengan hash disemak. **`eval_*` tidak diakses.**
- **Sasaran:**
  - 45 pseudoword random (15 bagi setiap strata 50:50, 70:30 dan 90:10). Origin minoriti mempunyai ≥ 200 window dalam kolam penuh.
  - 9 kawalan (pemecahan rawak satu perkataan, tanpa sense sebenar) sebagai **negatif semula jadi**.
- Holdout, SemCor dan PW-EVAL tidak disentuh.

### 19.2 Ukuran (skor kontras r)

**Pemisahan.** Bagi setiap ulangan s = 1..20 (seed `SeedSequence([19, s])`), 270 artikel dibahagi secara rawak kepada separuh A dan B (135/135). Kedua-dua arah (A→B dan B→A) digunakan.

**Bagi sasaran w dengan origin o ∈ {0, 1}:** P ialah taburan token cue (tanpa licin).
- Pada separuh pilih (A):
  - `d = P^A_{w,0} − P^A_{w,1}`;
  - `m^A = (P^A_{w,0} + P^A_{w,1})/2`.
- **Skor calon c:** `r(c) = ⟨P_c − m, d⟩ / ⟨(P_{w,0} − P_{w,1})/2, d⟩`. Pengangka dan penyebut dikira pada separuh yang sama.
- **Tafsiran r** [Lean (identiti linear, akan disemak)]:
  - salinan origin 0 → r = 1;
  - salinan origin 1 → r = −1;
  - campuran berprevalens p bagi origin 0 → r = 2p − 1;
  - perkataan yang tidak berkaitan → r ≈ 0.

**Pilih dan nilai.**
- **Pilih (A):** calon c (bukan sasaran/kawalan, dengan ≥ 50 window dalam setiap separuh) dengan r^A maksimum (anchor origin 0) dan r^A minimum (anchor origin 1).
- **Nilai (B):** r^B bagi calon terpilih, menggunakan arah `d` daripada A dan `m^B`/penyebut daripada B.
- **Skor sasaran:** `R_w = ½[r^B(c₀) − r^B(c₁)]`, dipuratakan atas 20 ulangan × 2 arah.

**Skor mentah untuk ujian pengesanan:** `G_w = ½[g^B(c₀) − g^B(c₁)]`, dengan `g(c) = ⟨P_c − m, d̂⟩` dan d̂ = d/‖d‖. Skor ini **tanpa penyebut**, supaya null tidak meletup apabila kontras origin hampir sifar (masalah D17a).

**Null.** Label origin w dipermutasi (bilangan dikekalkan) sebanyak 100 kali. Bagi setiap permutasi, G dikira semula dengan prosedur pilih/nilai yang sama. Dilaporkan: persentil G_w dalam null, dan sasaran dikira **dikesan** jika G_w > persentil ke-95 null. R_w yang dinormalkan hanya digunakan untuk skala (§19.4) dan tidak dikira bagi null.

### 19.3 Kalibrasi dengan suntikan (pada korpus, vocab, N dan calon yang sama)

- Bagi setiap sasaran random w, dalam setiap separuh, 100 window w dikeluarkan daripada profil w dan dijadikan **center suntikan** dengan campuran yang ditetapkan. Tiga set suntikan dibuat secara berasingan:

  | Suntikan | Campuran |
  |---|---|
  | `inj-pure` | 100 window origin 0 |
  | `inj-p75` | 75 window origin 0 + 25 window origin 1 |
  | `inj-mixed` | 50 + 50 |

  Arahnya simetri bagi origin 1, dan hasilnya dipuratakan.
- Center suntikan ditambah ke kolam calon. Dua perkara dilaporkan:
  1. r^B center suntikan **secara terus**, iaitu keberkesanan skala;
  2. **kadar dipulihkan**, iaitu center suntikan terpilih sebagai c₀/c₁ pada A.
- Profil w ketika suntikan menggunakan baki window sahaja. Saiz suntikan tetap 100 bagi setiap separuh.
- **Semakan sintetik:** P17 g = 20261211 (center 10–19, calon center 0–9 dan 20–69) mesti memberi median R: pure ≈ 1, p75 ≈ .5, mixed ≈ 0.

### 19.4 Bacaan (beku, deskriptif; tiada verdict hipotesis)

Bagi setiap strata random, median R_w dibandingkan dengan median r^B suntikan pada strata yang sama:
- R < titik tengah (inj-mixed, inj-p75) → **"tiada atau lemah"**;
- titik tengah (inj-mixed, inj-p75) ≤ R < titik tengah (inj-p75, inj-pure) → **"separa, setara p75"**;
- R ≥ titik tengah (inj-p75, inj-pure) → **"seperti anchor tulen"**.

**Laporan wajib:**
- liputan (sasaran yang layak);
- kadar dikesan (R > persentil ke-95 null) bagi setiap strata;
- kadar dikesan pada **kawalan**, yang dijangka ≈ 5%. Jika kawalan > 20%, ukuran dianggap **tidak sah** dan bacaan dihentikan.

**Kaitan dengan R4 (deskriptif sahaja):** Spearman antara R_w dan AUC_bal IB2s dari kosong per sasaran **daripada keputusan R4 yang telah dilog** (PW-EVAL tidak dibaca semula). Ramalan selaras P17/P18 ialah ρ > 0. Ia hanya korelasi (n ≤ 45), bukan ujian berdaftar.

**Dakwaan yang dibenarkan:** "Dalam PW-TRAIN, center lain mempunyai kontras sepanjang arah origin pada tahap X berbanding anchor yang disuntik." **Tidak dibenarkan:** bahawa IB menggunakan center tersebut, atau bahawa kontras ini menerangkan R4, SemCor, THRML atau hardware.

### 19.5 Persekitaran dan larangan

- **Tier:** rujukan klasik, statistik korpus sahaja. Tiada latihan model. CPU tempatan, dijangka < 15 min. Tanpa Modal dan tanpa kos.
- **Fixture sebelum run:**
  - identiti r (salinan → ±1, campuran p → 2p − 1) pada data buatan;
  - pemisahan artikel tidak bertindih;
  - `eval_*` tidak diakses;
  - suntikan mengeluarkan window daripada profil w.
- Tiada tuning: seed, 20 ulangan, 100 permutasi, saiz suntikan 100 dan ambang ≥ 50 window semuanya tetap.
- SemCor, holdout dan PW-EVAL tidak disentuh.

## Diagnostik D19b (29 November 2026): kalibrasi alat ukur anchor dalam PW-TRAIN, pemisahan artikel tiga hala (keputusan pengguna "D19b: baiki alat pengukur anchor")

> **Status: beku.** Dibekukan oleh commit ini (keputusan pengguna "Ya, pradaftar kedua-dua") sebelum sebarang kod atau run. Run memerlukan "Ya, jalankan…" berasingan. Ia **kajian kalibrasi ukuran**, dan tidak mengubah verdict P9–P18 atau bacaan beku D19.

**Latar.** Critic Opus (`notes/D19_CRITIC.md`) dan Terra (`notes/TERRA_D19_REVIEW.md`) mendapati jalur "seperti anchor tulen" D19 ialah artifak reka bentuk. Punca-puncanya:
- arah `d` dikongsi antara pemilihan dan penilaian;
- penyebut tidak stabil;
- suntikan tidak melalui pemilihan pasangan yang sama.

Terra juga menegaskan null D19 mengandaikan label origin boleh ditukar antara window, walaupun window berkelompok mengikut artikel.

**Soalan:** adakah alat ukur kontras anchor yang dibaiki memberi skala yang betul pada anchor yang diketahui (suntikan) dan kadar positif palsu yang rendah pada kawalan? Hanya jika ya: apakah bacaan bagi 45 pseudoword random?

**Status eksploratori.** R3 post hoc dan korelasinya dengan IB2s − B2 sudah dilihat pada 45 sasaran yang sama. Sebarang kaitan dengan R4 dalam D19b ialah **eksploratori**. Ia hanya boleh disahkan kemudian pada sasaran atau korpus bebas.

### D19b.1 Data

Sama dengan D19 §19.1:
- kolam penuh PW-TRAIN V3b, kunci `train_*` sahaja dengan hash disemak (`eval_*` tidak diakses);
- 45 sasaran random (15 bagi setiap strata);
- 9 kawalan.

Ditambah **kawalan berkelompok artikel** (§D19b.4). SemCor, holdout dan PW-EVAL tidak disentuh.

### D19b.2 Ukuran tiga hala

**Pemisahan.** Bagi setiap ulangan s = 1..20 (seed baharu `SeedSequence([191, s])`), 270 artikel dibahagi secara rawak kepada tiga pertiga (90/90/90). Ketiga-tiga putaran kitaran peranan (S, D, E) digunakan, jadi ada 60 arah bagi setiap sasaran:
- **S (pilih):** calon `c₀ = argmax r^S` dan `c₁ = argmin r^S`, dengan `d_S = S₀ − S₁` dan profil S.
- **D (arah):** `d_D = D₀ − D₁`.
- **E (nilai):** `r^E(c) = ⟨P_c^E − m^E, d_D⟩ / ⟨(E₀ − E₁)/2, d_D⟩` dan `g^E(c) = ⟨P_c^E − m^E, d̂_D⟩`.

Hingar pemilihan, arah dan penilaian datang daripada artikel yang tidak bertindih.

**Kelayakan.**
- **Calon:** bukan sasaran atau kawalan, dengan ≥ 40 window dalam **setiap** pertiga.
- **Arah:** sah jika `cos(d_D, d_E) ≥ .20` dan penyebut E > 0. Arah yang gagal dikecualikan dan bilangannya dilaporkan.
- **Sasaran:** layak jika ≥ 30/60 arah sah.

**Skor sasaran** (median atas arah sah):
- `R3_w = median ½[r^E(c₀) − r^E(c₁)]`;
- `G3_w = median ½[g^E(c₀) − g^E(c₁)]`.

### D19b.3 Kalibrasi suntikan melalui prosedur penuh

**Suntikan.** Bagi setiap sasaran random dan setiap tahap k ∈ {pure, p75, mixed}, 40 window dikeluarkan daripada profil sasaran dalam setiap pertiga. Window itu dijadikan dua center bercermin:
- pure: (40, 0) dan (0, 40);
- p75: (30, 10) dan (10, 30);
- mixed: dua center bebas (20, 20).

Kedua-dua center ditambah ke kolam calon dalam ketiga-tiga pertiga. Baki window mesti ≥ 20 bagi setiap origin dalam setiap pertiga. Jika tidak, arah itu dilangkau dan liputan dilaporkan. Seed suntikan ialah `SeedSequence([191, 1, w])`.

**Laporan bagi setiap strata dan tahap:**
1. **Skala:** median `r^E` center suntikan, dinilai dengan `d_D`. Jika penilai tak bias: pure ≈ 1, p75 ≈ .5, mixed ≈ 0.
2. **Kebergantungan pemilihan:** median `r^E` suntikan apabila ia **terpilih** sebagai c₀/c₁ pada S, berbanding apabila tidak terpilih.
3. **Kadar pulih:** pecahan arah dengan suntikan terpilih.
4. **R3 pasangan** dengan suntikan dalam kolam (statistik yang sama seperti sasaran sebenar).

**Semakan sintetik:** P17 g = 20261211, dengan center 10–19 sebagai sasaran dan center 0–9 serta 20–69 sebagai calon.

### D19b.4 Null dan kawalan

- **Null dalam artikel (penentu pengesanan).**
  - Label origin dipermutasi **dalam setiap artikel**, dengan bilangan origin per artikel dikekalkan. 100 permutasi, seed `SeedSequence([191, 0, w])`.
  - Seluruh prosedur pilih/arah/nilai diulang. Sasaran **dikesan** jika G3_w > persentil ke-95 null.
  - **Bilangan efektif:** pecahan window sasaran dalam artikel yang mengandungi kedua-dua origin. Jika < 20%, null bagi sasaran itu **tidak bermaklumat** dan sasaran itu tidak dikira dalam kadar pengesanan.
  - **Andaian:** dalam artikel yang sama, window kedua-dua origin boleh ditukar ganti di bawah null "origin tidak menambah kontras selepas artikel". Pertindihan window dalam artikel dilaporkan sebagai had.
- **Null window (deskriptif):** null D19 (permutasi merentas semua window) diulang dengan G3 untuk perbandingan.
- **Kawalan:**
  - 9 kawalan D19;
  - **9 kawalan berkelompok artikel:** bagi perkataan kawalan yang sama, setiap artikel diberi satu label pseudo-origin rawak, dengan kebarangkalian sama dengan prevalens strata kawalan itu. Ia menguji sama ada pengelompokan topik artikel sahaja menghasilkan pengesanan.

### D19b.5 Gate kesahan ukuran (beku; dinilai mengikut susunan)

| # | Keadaan | Bacaan |
|---|---|---|
| V0 | Semakan sintetik: median R3 pure di luar [.7, 1.3] atau mixed di luar [−.3, .3] | `alat_tidak_sah_sintetik`: berhenti |
| V1 | Kadar dikesan > 2/9 pada kawalan biasa atau pada kawalan berkelompok artikel (null dalam artikel) | `alat_tidak_sah_kawalan`: berhenti; tiada bacaan sasaran |
| V2 | Dalam ≥ 2/3 strata, median skala suntikan di luar julat: pure [.7, 1.3], p75 [.25, .75] atau mixed [−.25, .25] | `alat_tidak_terkalibrasi`: berhenti |
| V3 | Dalam ≥ 2/3 strata, \|r^E pure terpilih − tidak terpilih\| > .25 | `alat_masih_bias_pemilihan`: berhenti |
| V4 | < 10/15 sasaran layak dalam ≥ 2/3 strata | `liputan_rendah`: bacaan hanya bagi strata yang layak |
| V5 | Selainnya | `alat_sah`: teruskan ke §D19b.6 |

Jika keputusan bukan `alat_sah`, critic Opus dipanggil (dengan Lean) dan placeholder Terra dibuat.

### D19b.6 Bacaan (hanya jika `alat_sah`; deskriptif)

- **Skala.** Median R3_w random setiap strata dibaca pada skala suntikan §D19b.3(1) strata yang sama, menggunakan jalur titik tengah seperti D19 §19.4: "tiada atau lemah", "separa, setara p75" atau "seperti anchor tulen". Statistik pasangan suntikan §D19b.3(4) dilaporkan bersebelahan.
- **Pengesanan:** kadar dikesan setiap strata (null dalam artikel), bersama bilangan sasaran tidak bermaklumat.
- **R4 (eksploratori):**
  - Spearman R3_w lawan `AUC_IB2s − AUC_B2` per sasaran, daripada run R4 `480712b031e54215bdc4f35ef5ac3bce` yang sudah dilog.
  - Dilabel "dilihat post hoc pada sasaran yang sama". Ia bukan ujian.

**Dakwaan yang dibenarkan:** "Dengan alat yang lulus gate kesahan, center lain dalam PW-TRAIN mempunyai kontras origin pada tahap X berbanding anchor yang disuntik."

**Tidak dibenarkan:**
- bahawa IB menggunakan center itu;
- bahawa kontras ini menerangkan R4;
- apa-apa tentang SemCor, THRML atau hardware.

### D19b.7 Persekitaran dan larangan

- **Tier dan pelaksanaan:** rujukan klasik, statistik korpus sahaja, tanpa latihan model. CPU tempatan, tanpa Modal dan tanpa kos. Selepas 3 sasaran, masa diunjurkan. Jika unjuran > 30 min, run dihentikan dan dibawa kepada pengguna.
- **Fixture sebelum run:**
  - tiga pertiga tidak bertindih dan meliputi semua artikel;
  - identiti r tiga hala (salinan → ±1, campuran → 2p − 1 dengan sebarang d_D);
  - permutasi dalam artikel mengekalkan bilangan origin per artikel;
  - suntikan dikeluarkan daripada profil sasaran dalam ketiga-tiga pertiga;
  - `eval_*` tidak diakses;
  - jadual gate.
- **Tiada tuning:** 40/20 window, cos .20, 30/60 arah, 100 permutasi, 20 ulangan dan julat gate semuanya tetap.

## Pindaan 19 (29 November 2026): tanggungjawab soft berbanding hard dalam IB2, data P17 (keputusan pengguna "Eksperimen soft vs hard")

> **Status: beku.** Dibekukan oleh commit ini (keputusan pengguna "Ya, pradaftar kedua-dua") sebelum sebarang kod atau run. Run memerlukan "Ya, jalankan…" berasingan. Verdict P9–P18 tidak diubah.

**Latar.** Terra (`notes/TERRA_D19_REVIEW.md`, bahagian alternatif skip-gram/MSSG) mencadangkan ujian cara kredit dibahagi antara dua komponen selector IB2. Objective asal (leave-one-out held-out-cue CE) sudah menggunakan konteks. Soalannya: adakah **hard assignment** gaya MSSG, iaitu satu komponen mengambil semua tanggungjawab, membantu pemisahan sense apabila anchor bercampur (P17 `mixed`, IB2s .575)? Ujian ini **sintetik sahaja**.

### P19.1 Data

Sama tepat dengan P17 (`generate17`, g ∈ {20261211, …, 20261215}), bagi keadaan **`pure` dan `mixed`** sahaja. Hash data mesti sama dengan P17 (diuji).

### P19.2 Model, objective dan latihan

Semua berikut sama dengan P17:
- parameter dan init `init_params(seed, 70, 300, 'IB2')`;
- fungsi skor;
- resipi beku Pindaan 10: 6000 update, batch 128, Adam .01, clip 5, `batches(n, seed, 6000)`, seed 17/29/43.

**Hanya loss berubah.** Bagi window dengan center w dan cue c₁..c_k, setiap kedudukan j disorok:
- `q_j(h) = softmax_h[log ρ_w(h) + Σ_{i≠j} log p(c_i|w,h)]`, dikira dengan parameter semasa dan **`stop_gradient`**.
- **Surrogate:** `L_j = −Σ_h q̃_j(h) [log ρ_w(h) + log p(c_j|w,h)]`. Normalisasi (purata atas j, kemudian atas window) sama dengan `loss` asal.
- **IB2-soft:** `q̃ = q`.
- **IB2-hard:** `q̃ = one-hot(argmax_h q_j)`. Jika seri tepat, h = +1 (z = 0).

**Rujukan (tidak dilatih semula):**
- IB2 P17 (objective leave-one-out asal), dimuat daripada run `pindaan17` dengan hash checkpoint disemak.
- IB1 tidak dilatih, kerana dengan satu komponen AUC sense ialah .5 secara takrif.

**Jumlah latihan baharu:** 2 arm × 5 g × 2 keadaan × 3 seed = **60**. Checkpoint akhir digunakan, sama dengan P17.

### P19.3 Penilaian

Sama dengan P17 §17.3:
- AUC_bal 50:50 per seed ialah min atas center 10–19, menggunakan `posterior` penuh pada EVAL sintetik. Label sense digunakan untuk penilaian sahaja.
- Gate R3 (i): min-seed − .5 ≥ .5 · (oracle − .5).

**Kontras utama** (berpasangan mengikut generator; unit = 5 generator):
- `Δhs_g(mixed)` = hard(`mixed`) − soft(`mixed`);
- `Δhs_g(pure)` = hard(`pure`) − soft(`pure`).

**Kontras sekunder (deskriptif):** soft − LOO P17 bagi kedua-dua keadaan, iaitu kesan surrogate itu sendiri.

### P19.4 Aturan keputusan (beku; dinilai mengikut susunan)

| # | Keadaan | Verdict |
|---|---|---|
| 0 | Oracle AUC_bal 50:50 < .90 dalam mana-mana (g, keadaan) | `generator_invalid` |
| 1 | Gate (i) lulus pada soft-`pure` bagi < 4/5 generator | `soft_surrogate_breaks`: surrogate sendiri merosakkan kesan pure; tiada kesimpulan hard lawan soft |
| 2 | Gate (i) lulus pada hard-`pure` bagi < 4/5 generator | `hard_breaks_pure` (penggunaan komponen dilaporkan) |
| 3 | Gate (i) lulus pada hard-`mixed` bagi ≥ 4/5, `Δhs_g(mixed)` > 0 bagi ≥ 4/5, min `Δhs(mixed)` ≥ .10, dan min `Δhs(pure)` ≥ −.02 | `hard_rescues_mixed` |
| 4 | `Δhs_g(mixed)` > 0 bagi ≥ 4/5, min `Δhs(mixed)` ≥ .05, dan min `Δhs(pure)` ≥ −.02 | `hard_helps_mixed` |
| 5 | \|min `Δhs(mixed)`\| < .03 dan \|min `Δhs(pure)`\| < .03 | `no_hard_effect` |
| 6 | `Δhs_g(mixed)` < 0 bagi ≥ 4/5 dan min `Δhs(mixed)` ≤ −.05 | `hard_hurts_mixed` |
| 7 | Selainnya | `hard_soft_ambiguous` |

Selain `hard_rescues_mixed`, `hard_helps_mixed` dan `no_hard_effect`, critic Opus dipanggil (dengan Lean) dan placeholder Terra dibuat.

**Deskriptif:**
- soft − LOO P17;
- 90:10 (bal, aa, bb);
- held-out-cue CE asal pada EVAL center 0–29 bagi semua arm;
- **penggunaan komponen:** pecahan window EVAL center 10–19 yang argmax posteriornya jatuh pada komponen minoriti (pengesan component collapse);
- |κ| min center 0–9 dan 10–19;
- perpecahan palsu center 0–9;
- masa.

**Dakwaan yang dibenarkan:**
- Jika `hard_rescues_mixed` atau `hard_helps_mixed`: "Pada data P17, hard assignment meningkatkan pemisahan sense IB2 dengan anchor bercampur berbanding surrogate soft yang setara."
- Jika `no_hard_effect`: "Cara tanggungjawab dibahagi tidak mengubah keputusan dalam tetapan ini."

**Tidak dibenarkan:** mekanisme dalaman yang terbukti, atau apa-apa tentang R4/pw3b, teks sebenar, SemCor, THRML atau hardware.

### P19.5 Persekitaran, bajet dan larangan

- **Tier:** rujukan klasik (float64, enumerasi tepat). Tiada THRML atau hardware.
- **Pelaksanaan tempatan.** P18 mengukur ≈ 18.6 s per latihan, jadi 60 latihan ≈ 19 min (< 30 min) di CPU tempatan (`device_class = cpu_gpu_simulator`), tanpa Modal dan tanpa kos. Jika unjuran > 30 min selepas 5 latihan pertama, run dihentikan dan dibawa kepada pengguna.
- **Fixture sebelum run:**
  - nilai surrogate soft sama dengan gelung Python bebas pada fixture kecil;
  - hard memberi one-hot yang betul, termasuk pemecah seri;
  - gradient tidak mengalir melalui q;
  - init dan jadual batch sama dengan P17;
  - jadual keputusan.
- **Had:** setiap latihan ≤ 15 min dan ≤ 2 GiB.
- SemCor (termasuk 70 fail outer-reserved), holdout, PW-TRAIN dan PW-EVAL tidak disentuh. Tiada tuning.

### D19b.8 Erratum sebelum run (29 November 2026; dicatat selepas "Ya, jalankan kedua-dua", sebelum sebarang skor)

[Inferens] Kawalan berkelompok artikel memberi satu label bagi setiap artikel. Oleh itu pecahan window dalam artikel dua-origin ialah 0, dan null dalam artikel **tidak bermaklumat secara reka bentuk** bagi kawalan ini. Dalam V1, kawalan berkelompok hanya dikira jika bermaklumat. Jika tiada yang bermaklumat, sub-semakan itu dilaporkan "tidak boleh dinilai", dan V1 dinilai pada 9 kawalan biasa sahaja. Kadar pengesanan kawalan berkelompok di bawah null window dilaporkan secara deskriptif, sebagai semakan sama ada null gaya D19 tertipu oleh topik artikel. Ambang, seed dan aturan lain tidak berubah.

## Pindaan 20 (29 November 2026): kawalan prior oracle π = 0, iaitu adakah prior π yang lari menyebabkan kegagalan mixed? (keputusan pengguna "Ya, draf P20")

> **Status: beku.** Dibekukan oleh commit ini (keputusan pengguna "Ya, pradaftar P20") sebelum sebarang kod atau run. Run memerlukan "Ya, jalankan…" berasingan. Verdict P9–P19 tidak diubah.

**Latar.** Critic Opus untuk P19 (`notes/P19_CRITIC.md`, run post hoc `ddbf5ae9…`) mendapati kegagalan hard didorong oleh **prior π yang lari** (component collapse melalui ρ). LOO asal P17 juga condong pada mixed: |σ(π) − .5| = .37 pada center 10–19, walaupun nilai sebenar ialah 0. Diagnostik post hoc menyokong hal ini:
- dengan π dibekukan pada 0, LOO pada mixed naik ke ≈ .9;
- data: TRAIN sahaja, satu generator, 1–2 seed.

**Soalan:** pada EVAL dan resipi beku, adakah membekukan π = 0 memulihkan pemisahan sense IB2 pada `mixed`?

Ia **kawalan prior oracle, bukan kaedah**, kerana π = 0 ialah prevalens sebenar bagi center 50:50. Ia sintetik sahaja.

- **Ramalan "prior lari":** LOO-π0 melepasi gate pada mixed. Jurang pure − mixed P17 kebanyakannya hilang.
- **Ramalan "ketidakbolehkenalpastian anchor bercampur":** LOO-π0 kekal ≈ .58 pada mixed.

### P20.1 Data

Sama tepat dengan P17 (`generate17`, g ∈ {20261211, …, 20261215}), keadaan **`pure` dan `mixed`** sahaja. Hash data mesti sama dengan P17, dan ini diuji.

### P20.2 Model dan latihan

Semua bahagian lain sama dengan P17: `init_params(seed, 70, 300, 'IB2')`, fungsi skor, resipi beku Pindaan 10 (6000 update, batch 128, Adam .01, clip 5, `batches(n, seed, 6000)`) dan seed 17/29/43. Perubahannya:
- **π dibekukan pada 0 bagi semua 70 center.** Init π sudah 0. Gradient `pi` didarab 0 sebelum clip global dan Adam (`optimise_masked`, P18). `kappa`, `a`, kod cue dan `b` dilatih seperti biasa.
- **Arm:**
  - **LOO-π0 (penentu):** objective leave-one-out asal.
  - **hard-π0 (sekunder):** surrogate hard P19 (`make_functions('hard')`) dengan π beku. Sebutan log ρ dalam surrogate menjadi pemalar.
- **Rujukan (tidak dilatih semula):** LOO P17 dan soft/hard P19, dimuat dengan hash checkpoint disemak.
- **Jumlah latihan baharu:** 2 arm × 5 g × 2 keadaan × 3 seed = **60**. Checkpoint akhir digunakan.

### P20.3 Penilaian

Penilaian sama dengan P17 §17.3: AUC_bal 50:50 per seed ialah min atas center 10–19 pada EVAL sintetik. Gate R3 (i) ialah min-seed − .5 ≥ .5 · (oracle − .5).

**Kontras utama:** `Δπ_g` = LOO-π0(`mixed`) − LOO P17(`mixed`), berpasangan mengikut generator (5 unit).

**Kontras sekunder (bacaan beku, deskriptif):** `Δhπ_g` = hard-π0 − LOO-π0, bagi `mixed` dan `pure`.
- Jika `Δhπ_g(mixed)` > 0 bagi ≥ 4/5 generator dan min ≥ .05, tanpa min `Δhπ(pure)` < −.02, bacaannya ialah **"kredit hard membantu di bawah prior terkawal"**.
- Jika min `Δhπ(mixed)` ≤ −.05, bacaannya ialah **"kredit hard merugikan di bawah prior terkawal"**.
- Selainnya **"tiada kesan kredit hard yang jelas"**.

Bacaan ini tidak menentukan verdict.

### P20.4 Aturan keputusan (beku; dinilai mengikut susunan)

| # | Keadaan | Verdict |
|---|---|---|
| 0 | Oracle AUC_bal 50:50 < .90 dalam mana-mana (g, keadaan) | `generator_invalid` |
| 1 | Gate (i) lulus pada LOO-π0 `pure` bagi < 4/5 generator | `pi0_breaks_pure` |
| 2 | Gate (i) lulus pada LOO-π0 `mixed` bagi ≥ 4/5 generator, `Δπ_g` > 0 bagi ≥ 4/5, dan min `Δπ` ≥ .10 | `prior_runaway_supported` |
| 3 | `Δπ_g` > 0 bagi ≥ 4/5 dan min `Δπ` ≥ .05, tetapi syarat 2 tidak penuh | `prior_partial` |
| 4 | \|min `Δπ`\| < .03 | `prior_not_cause` |
| 5 | Selainnya | `prior_ambiguous` |

Selain `prior_runaway_supported` dan `prior_not_cause`, critic Opus dipanggil (dengan Lean) dan placeholder Terra dibuat.

**Deskriptif wajib:**
- **Kos prior oracle yang salah:** 90:10 bal/aa/bb center 20–29, LOO-π0 lawan LOO P17. Prevalens sebenar bagi center ini ialah .9, bukan .5.
- Jurang pure − mixed LOO-π0 berbanding P17 (+.414).
- Penggunaan komponen minoriti center 10–19.
- |κ| min center 0–9 dan 10–19.
- Perpecahan palsu center 0–9.
- CE asal center 0–29.
- Semakan bahawa `pi` kekal tepat 0 selepas latihan.
- Masa.

**Dakwaan yang dibenarkan:**
- Jika `prior_runaway_supported`: "Pada data P17, membekukan prior selector pada prevalens sebenar memulihkan pemisahan sense IB2 bagi anchor bercampur. Kegagalan mixed P17 selaras dengan prior π yang lari." Wajib ditambah: "π = 0 ialah maklumat oracle; kaedah tanpa oracle belum diuji."
- Jika `prior_not_cause`: "Prior yang lari bukan punca utama kegagalan mixed dalam resipi ini."

**Tidak dibenarkan:**
- π = 0 sebagai kaedah;
- apa-apa tentang R4/pw3b, teks sebenar, SemCor, THRML atau hardware.

### P20.5 Persekitaran, bajet dan larangan

- **Tier:** rujukan klasik (float64, enumerasi tepat). Tiada THRML atau hardware.
- **Pelaksanaan:** tempatan. P19 mengukur ≈ 18.5 s per latihan, jadi 60 latihan ≈ 19 min (< 30 min), di CPU tempatan (`device_class = cpu_gpu_simulator`), tanpa Modal dan tanpa kos. Jika unjuran > 30 min selepas 5 latihan pertama, run dihentikan dan dibawa kepada pengguna.
- **Fixture sebelum run:**
  - `pi` kekal tepat 0 dan parameter lain bergerak selepas latihan pendek, bagi kedua-dua arm;
  - topeng kosong memberi trajectory sama tepat dengan `optimise_portable` (sudah diuji dalam P18);
  - init sama dengan P17;
  - jadual keputusan dan bacaan sekunder.
- **Had:** setiap latihan ≤ 15 min dan ≤ 2 GiB.
- SemCor (termasuk 70 fail outer-reserved), holdout, PW-TRAIN dan PW-EVAL tidak disentuh. Tiada tuning.
- **Langkah seterusnya yang berasingan:** kaedah tanpa oracle (regularisasi prior atau prior berhad yang dipelajari) dan sebarang pemindahan ke R4/pw3b memerlukan pindaan dan keputusan pengguna sendiri.

## Pindaan 21 (29 November 2026): kaedah prior tanpa oracle (prior warm-up) pada generator baharu (keputusan pengguna "Ya, draf P21")

> **Status: beku.** Dibekukan oleh commit ini (keputusan pengguna "Ya, pradaftar P21") sebelum sebarang kod atau run. Run memerlukan "Ya, jalankan…" berasingan. Verdict P9–P20 tidak diubah.

**Latar.** P20 (`prior_runaway_supported`) menunjukkan membekukan π = 0 pada semua center memulihkan mixed (.575 → .856). Namun π = 0 ialah maklumat oracle, dan ia merosakkan center 90:10 (bal −.13 hingga −.15) serta menambah perpecahan palsu. Terra (`notes/TERRA_P20_REVIEW.md` §5) mencadangkan kaedah tanpa oracle: prior masih dipelajari tetapi dikekang dengan satu aturan yang dipilih sebelum EVAL, diuji pada generator baharu, dengan kawalan P20 dilatih semula.

**Kaedah yang dipilih (satu, sebelum EVAL): prior warm-up.**
- π dibekukan pada nilai init 0 bagi **3000 update pertama** (separuh bajet), kemudian dilepaskan untuk 3000 update baki.
- Rasional [Inferens, daripada P19 critic]: prior lari sebelum emisi (κ) membawa maklumat sense. Jika pemisahan emisi terbentuk dahulu, prior boleh mempelajari prevalens sebenar (90:10) tanpa lari pada center 50:50.
- Ia **bukan oracle**, kerana π = 0 hanyalah init simetri yang sama dengan resipi asal. Tiada maklumat prevalens digunakan.

**Soalan:** pada generator baharu, adakah prior warm-up mendapatkan semula sebahagian besar manfaat P20 pada mixed **tanpa** kos 90:10 dan satu-sense yang dibawa oleh π = 0?

Ia sintetik sahaja.

### P21.1 Data

- `generate17` (struktur P17 tepat), dengan **seed generator baharu** g ∈ {20261221, …, 20261225}. Seed ini tidak pernah digunakan dalam P9–P20, post hoc atau critic.
- Keadaan **`pure` dan `mixed`**.
- **Sasaran penilaian:**
  - center 10–19 (50:50, penentu);
  - center 20–29 (90:10, kos);
  - center 0–9 (satu-sense, perpecahan palsu).
- Oracle diperiksa seperti biasa.

### P21.2 Arm dan latihan

Semua arm menggunakan objective leave-one-out asal, `init_params(seed, 70, 300, 'IB2')`, resipi beku Pindaan 10 (6000 update, batch 128, Adam .01, clip 5, `batches(n, seed, 6000)`), seed 17/29/43, dan `optimise_masked` (P18).

| Arm | Topeng gradient π | Peranan |
|---|---|---|
| **LOO** | tiada (π bebas) | rujukan, P17 dilatih semula |
| **LOO-π0** | 0 sepanjang 6000 update | kawalan oracle, P20 dilatih semula |
| **LOO-warm** | 0 bagi update 1–3000, kemudian 1 | **kaedah penentu** |

- Topeng diubah pada update 3001 tanpa menetapkan semula keadaan Adam. Moment π ialah 0 kerana gradient sebelum itu ialah 0.
- **Jumlah:** 3 arm × 5 g × 2 keadaan × 3 seed = **90 latihan**.
- **Rekod tambahan setiap latihan:** pecahan update dengan norma gradient (selepas topeng) > 5, iaitu kadar clipping. Rekod diambil bagi update 1–3000 dan 3001–6000 secara berasingan.

### P21.3 Penilaian

Penilaian sama dengan P17 §17.3: AUC_bal per seed ialah min atas center sasaran. Gate R3 (i) ialah min-seed − .5 ≥ .5 · (oracle − .5) pada center 10–19.

**Kontras** (berpasangan mengikut generator; 5 unit):
- **utama:** `Δw_g` = LOO-warm(`mixed`) − LOO(`mixed`), center 10–19;
- **kos 90:10:** `C_g` = LOO-warm − LOO, AUC_bal 90:10 center 20–29, purata `pure` dan `mixed`;
- **replikasi P20:** `Δπ_g` = LOO-π0(`mixed`) − LOO(`mixed`).

### P21.4 Aturan keputusan (beku; dinilai mengikut susunan)

| # | Keadaan | Verdict |
|---|---|---|
| 0 | Oracle AUC_bal 50:50 < .90 dalam mana-mana (g, keadaan) | `generator_invalid` |
| 1 | LOO-π0 `mixed` lulus gate < 4/5, **atau** LOO `mixed` lulus gate > 1/5 | `p20_not_replicated` (warm dilapor secara deskriptif sahaja) |
| 2 | LOO-warm `pure` lulus gate < 4/5 | `warm_breaks_pure` |
| 3 | LOO-warm `mixed` lulus gate ≥ 4/5, `Δw_g` > 0 bagi ≥ 4/5, min `Δw` ≥ .10, dan min `C` ≥ −.05 | `nonoracle_prior_works` |
| 4 | Seperti 3 tetapi min `C` < −.05 | `nonoracle_works_with_cost` |
| 5 | `Δw_g` > 0 bagi ≥ 4/5 dan min `Δw` ≥ .05 | `nonoracle_partial` |
| 6 | \|min `Δw`\| < .03 | `nonoracle_no_effect` |
| 7 | Selainnya | `nonoracle_ambiguous` |

Selain `nonoracle_prior_works` dan `nonoracle_no_effect`, critic Opus dipanggil (dengan Lean) dan placeholder Terra dibuat.

**Deskriptif wajib:**
- **pecahan manfaat oracle yang didapati semula:** min `Δw` / min `Δπ` pada mixed;
- 90:10 bal, aa dan **bb** bagi ketiga-tiga arm;
- perpecahan palsu center 0–9;
- penggunaan komponen minoriti center 10–19;
- **skew prior** |σ(π) − .5| center 10–19 dan prior majoriti center 20–29 berbanding .9;
- |κ| min center 0–9 dan 10–19;
- CE asal center 0–29;
- kadar clipping bagi setiap separuh latihan dan setiap arm;
- masa.

**Dakwaan yang dibenarkan:**
- Jika `nonoracle_prior_works`: "Pada generator sintetik baharu, menangguhkan pembelajaran prior selector (warm-up separuh bajet) memulihkan pemisahan sense IB2 bagi anchor bercampur tanpa kos 90:10 melebihi .05, tanpa maklumat prevalens."
- Jika `nonoracle_works_with_cost`: dakwaan yang sama, dengan kos 90:10 dinyatakan.

**Tidak dibenarkan:**
- bahawa warm-up ialah tetapan optimum (hanya satu nilai diuji);
- apa-apa tentang R4/pw3b, teks sebenar, SemCor, THRML atau hardware.

### P21.5 Persekitaran, bajet dan larangan

- **Tier:** rujukan klasik (float64, enumerasi tepat). Tiada THRML atau hardware.
- **Pelaksanaan:** tempatan. P20 mengukur ≈ 18.8 s per latihan, jadi 90 latihan ≈ 28 min. Jika unjuran > 30 min selepas 5 latihan pertama, run dihentikan dan dibawa kepada pengguna (Modal memerlukan kelulusan dan anggaran kos berasingan).
- **Fixture sebelum run:**
  - LOO-warm memberi trajectory sama tepat dengan LOO-π0 bagi update 1–3000, kemudian π mula bergerak;
  - LOO tanpa topeng sama tepat dengan `optimise_portable`;
  - kadar clipping dikira daripada norma yang betul;
  - generator baharu berbeza daripada P17 tetapi mempunyai struktur yang sama;
  - jadual keputusan.
- **Had:** setiap latihan ≤ 15 min dan ≤ 2 GiB.
- SemCor (termasuk 70 fail outer-reserved), holdout, PW-TRAIN dan PW-EVAL tidak disentuh. Tiada tuning: panjang warm-up 3000 ditetapkan di sini dan tidak diubah selepas melihat EVAL.
- **Langkah berasingan:** pemindahan ke R4/pw3b memerlukan pindaan dan keputusan pengguna sendiri.

## Pindaan 22 (29 November 2026): R4-warm, iaitu prior warm-up pada pseudoword pw3b (keputusan pengguna "Ya, draf R4-warm")

> **Status: beku.** Dibekukan oleh commit ini (keputusan pengguna "Ya, pradaftar P22") sebelum sebarang kod atau run. Run memerlukan "Ya, jalankan…" berasingan. Verdict P9–P21 tidak diubah.

**Latar.** P21 (`nonoracle_prior_works`) menunjukkan prior warm-up (π dibekukan untuk 3000 update pertama) memulihkan mixed sintetik (.567 → .841), dengan kos 90:10 −.025.

Diagnostik post hoc R4 (run `39c3a27c…`, pembetulan Terra P20) mendapati prior IB2s R4 **tidak lari secara purata seed**. Namun 1–2 sasaran per seed mempunyai lebihan > .20. Pada 90:10 pula, prior kurang condong berbanding nilai sebenar.

**Soalan:** pada teks pseudoword (pw3b → PW-EVAL), adakah warm-up mengubah pemisahan sense IB2 dari kosong berbanding resipi asal?

- **Ramalan "prior tidak lari dalam teks"** (diagnostik R4): kesan ≈ 0.
- **Ramalan "lari setempat merosakkan beberapa sasaran"**: keuntungan kecil yang positif.

Ia **ujian pemindahan kaedah ke teks**. Pada R4, IB2s sudah setara guru (.583), jadi ruang untuk naik terhad.

### P22.1 Data dan penilaian

- **Latihan:** pw3b `f65d6702dc5e44618f3780a704514fc6` (200k window PW-TRAIN, 2000 center, 2000 cue), sama seperti R4.
- **Penilaian:** semua window PW-EVAL korpus V3b, menggunakan penilai R4 Pindaan 15 tepat:
  - sasaran, `MIN_SUPPORT`, satu draw pasangan setiap sasaran (seed 20261131), bal + aa/bb/ab;
  - null 200 permutasi;
  - bootstrap 1000 sampel semula sasaran dalam kumpulan.
- **Aliran RNG dan susunan sasaran sama tepat**, jadi pasangan dan null sama dengan R4.
- PW-EVAL ialah data pembangunan, dibaca sekali dengan aturan beku ini. Tiada tuning.
- **Semakan identiti (wajib):** macro AUC dan purata null bagi B2 dan IB2s mesti sama dengan run R4 `480712b031e54215bdc4f35ef5ac3bce` (≤ 1e-12) dalam setiap kumpulan.

### P22.2 Arm

| Arm | Latihan | Status |
|---|---|---|
| **IB2s-warm** (penentu) | resipi Pindaan 10 tepat pada pw3b (`init_params(seed, 2000, 2000, 'IB2')`, 6000 update, batch 128, Adam .01, clip 5, `batches(n, seed, 6000)`), dengan gradient π didarab 0 bagi update 1–3000 (`word_energy/prior_schedule.optimise_sched`, `loo_warm`) | baharu, seed 17/29/43 |
| IB2s (rujukan) | checkpoint R4 `ising-b-r4-IB2-seed{s}`, hash disemak | tidak dilatih semula |
| B2 (rujukan) | guru R4 `sense-b-r4-B2-seed{s}` | tidak dilatih semula |

**Jumlah latihan baharu:** 3.

### P22.3 Aturan keputusan (beku; dinilai mengikut susunan)

Notasi: `primary(X)` mengikut takrif R4. `Dw` ialah bootstrap sasaran berpasangan bagi (IB2s-warm − IB2s) AUC_bal 50:50 min-seed, dengan CI95 `[L, U]` dan purata `m`, dalam kumpulan `random:50:50` (n = 15).

| # | Keadaan | Verdict |
|---|---|---|
| 0 | Semakan identiti gagal | `evaluator_mismatch` (berhenti) |
| 1 | `primary(IB2s-warm)` palsu | `warm_breaks_r4` |
| 2 | L > 0 dan m ≥ .02 | `warm_helps_r4` |
| 3 | U < 0 | `warm_hurts_r4` |
| 4 | L > −.03 dan U < .03 | `warm_equivalent_r4` |
| 5 | Selainnya | `warm_r4_inconclusive` |

Selain `warm_helps_r4` dan `warm_equivalent_r4`, critic Opus dipanggil (dengan Lean) dan placeholder Terra dibuat.

**Deskriptif wajib:**
- `Dw` dalam `random:70:30` dan `random:90:10` (bal, aa, bb), sebagai kos pada prevalens tak seimbang;
- `primary` dan macro AUC IB2s-warm bagi kumpulan **kawalan** (dijangka tidak di atas null);
- warm − B2 pada 50:50;
- kiraan sasaran dengan AUC > .6;
- skew prior per sasaran (prior majoriti lawan `r_train`, mengikut seed dan purata seed), seperti `diag_r4_prior_skew.py`;
- CE held-out-cue IB2s-warm lawan IB2s pada semua window PW-EVAL (bootstrap artikel);
- kadar clipping setiap separuh latihan;
- masa.

**Dakwaan yang dibenarkan:**
- Jika `warm_helps_r4`: "Pada R4 pseudoword, warm-up prior meningkatkan pemisahan sense IB2 dari kosong berbanding resipi asal."
- Jika `warm_equivalent_r4`: "Warm-up tidak mengubah prestasi R4 dalam ±.03; manfaat sintetik P21 tidak berpindah sebagai keuntungan pada tugas ini."

**Tidak dibenarkan:** apa-apa tentang SemCor, holdout, teks sebenar di luar pw3b, THRML atau hardware.

### P22.4 Persekitaran, bajet dan larangan

- **Tier:** rujukan klasik (float64, enumerasi tepat). Tiada THRML atau hardware.
- **Pelaksanaan:** tempatan. Latihan IB2 R4 ≈ 84–87 s setiap satu, jadi 3 latihan ≈ 5 min. Penilaian dengan 3 skorer × 3 seed dijangka < 20 min. Jika unjuran keseluruhan > 30 min, run dihentikan dan dibawa kepada pengguna.
- **Fixture sebelum run:**
  - laluan latihan menggunakan `optimise_sched` dengan `frozen_until = 3000`, dan sama tepat dengan `optimise_portable` apabila `frozen_until = 0` pada fixture kecil;
  - penilai menghasilkan pasangan yang sama dengan R4 (diuji melalui semakan identiti semasa run);
  - jadual keputusan.
- **Had:** setiap latihan ≤ 15 min dan ≤ 2 GiB.
- SemCor (termasuk 70 fail outer-reserved) dan holdout tidak disentuh. PW-EVAL dibaca sekali untuk penilaian beku. Tiada tuning: panjang warm-up 3000 diambil daripada P21 tanpa perubahan.

### P22.5 Erratum pelaksanaan sebelum run (29 November 2026; mengikut `notes/TERRA_P21_P22_REVIEW.md` §3 dan §6; dibekukan sebelum sebarang run P22)

[Inferens] Ambang, arm, data, penilai dan aturan keputusan P22.1–P22.4 **tidak berubah**. Erratum ini hanya membetulkan pelaksanaan supaya sepadan dengan spec dan larangan.

1. **Loader TRAIN sahaja.**
   - Latihan hanya membaca kunci `train_center` dan `train_cues` daripada arkib pw3b, dan hanya hash kunci itu disemak terhadap `config.json`.
   - Stage disemak daripada tag dan metadata run.
   - Kunci `gate_*`, iaitu subsampel PW-EVAL, **tidak** dinyahmampat.
   - Pembacaan arkib berlebihan dalam `r4()` dibuang.
2. **Loader penilaian.** Penilaian hanya membaca kunci `eval_*` V3b yang diperlukan (`eval_target`, `eval_origin`, `eval_doc`, `eval_center`, `eval_cues`), dengan hash disemak. Ini ialah pembacaan PW-EVAL yang dibenarkan oleh P22.1.
3. **Had masa.**
   - Setiap latihan ≤ 900 s, iaitu 15 min mengikut §P22.4.
   - Ada guard keseluruhan 30 min, termasuk latihan dan penilaian. Selepas latihan baharu pertama, jika unjuran latihan melebihi 15 min, run berhenti.
   - Semasa null, selepas 20 permutasi, unjuran jumlah masa disemak. Jika melebihi 30 min, run berhenti tanpa verdict dan dibawa kepada pengguna.
4. **Rujukan R4 dipin.** Checkpoint B2 dan IB2s dimuat melalui ID run yang direkod dalam `checkpoints` run R4 `480712b0…`. SHA-256 setiap checkpoint dan tag `data_run` disemak. Ia tidak dimuat mengikut "run terkini dengan nama itu".
5. **Semakan identiti fail-closed.**
   - Set kumpulan mesti sama tepat dengan R4.
   - Semua nilai mesti finite.
   - Bagi B2 dan IB2s, bagi bal, aa dan bb, nilai berikut mesti sama dengan R4 dalam ≤ 1e-12: `macro_auc`, `null_mean`, `minus_null_ci95`, serta `macro_auc` dan `null_q975` per seed.
   - Jika gagal, run keputusan dilog dengan `evaluator_mismatch` dan butirannya, dan **berhenti serta-merta** tanpa CE atau skew.
   - Toleransi tidak diubah selepas melihat hasil; kegagalan disiasat.
   - Indeks pasangan R4 tidak dilog, jadi identiti pasangan dibuktikan secara tidak langsung melalui statistik di atas, termasuk per seed dan aa/bb.
6. **Kawalan dilapor secara eksplisit.** `primary` dan macro AUC bagi IB2s-warm dan IB2s dalam setiap kumpulan kawalan.
7. **Tafsiran `warm_equivalent_r4`.** Verdict ini bermaksud "serasi dengan kesetaraan praktikal dalam ±.03 bagi estimand ini (min tiga seed, 15 sasaran, bootstrap sasaran)". Keuntungan kecil yang positif masih mungkin. Frasa "manfaat sintetik tidak berpindah" dalam dakwaan yang dibenarkan §P22.3 **diganti** dengan tafsiran ini.

## Diagnostik D23 (29 November 2026): audit deskriptif R4 daripada artifak yang dilog (keputusan pengguna "Ya, draf audit R4")

> **Status: beku.** Dibekukan oleh commit ini (keputusan pengguna "Ya, pradaftar D23") sebelum sebarang kod atau analisis. Run memerlukan "Ya, jalankan…" berasingan. **Keseluruhannya eksploratori**: hasil R4 sudah dilihat. Tiada verdict hipotesis dan tiada perubahan pada verdict P9–P22.

**Latar.** Terra (`TERRA_SYNTHESIS_REVIEW.md` §4) mencadangkan audit ini sebelum sebarang eksperimen scaling. Pada R4 random:50:50:
- IB2s .583, B2 (guru) .580, IB2d0 .569, M0 dan R0 juga di atas null (`transfer_not_specific`);
- IB2s − B2 = +.003 [−.014, +.020].

Tujuannya membezakan dua bacaan:
- **(a)** isyarat tugas yang **dikongsi** oleh semua skorer (ditentukan oleh sasaran dan data), dengan sumbangan khusus Ising yang belum terasing;
- **(b)** perbezaan khusus model yang tersembunyi di sebalik purata.

Audit ini **tidak** dapat mengenal pasti punca secara kausal, contohnya had data atau penilai.

### D23.1 Sumber (artifak dilog sahaja)

- `results.json` run R4 `480712b031e54215bdc4f35ef5ac3bce` (`per_target`):
  - AUC bal/aa/bb per seed bagi B2, IB2d0, M0, R0 dan IB2s;
  - `support`, `stratum`, `kind`.
- `results.json` run P22 `32015e24142f4d56adb0390d7b992f07` (`per_target`), untuk AUC IB2s-warm.
- `fixture.json` V3b (`de1e0710…`), untuk `r_train` setiap pasangan.

**Tidak dibuka:** split mentah (PW-TRAIN, PW-EVAL, GATE), SemCor dan holdout. Tiada latihan, tiada penilaian semula dan tiada cloud.

### D23.2 Soalan (beku sebelum analisis)

Skorer S = {B2, IB2s, IB2d0, M0, R0, IB2s-warm}. Unit ialah sasaran random yang `included`. AUC_bal per sasaran ialah purata tiga seed, kecuali dinyatakan.

- **Q1. Isyarat dikongsi.** Spearman berpasangan antara skorer bagi AUC_bal per sasaran:
  - dalam random:50:50 (n = 15);
  - dalam semua random (n = 44).

  Lapor matriks dan median korelasi di luar pepenjuru.
- **Q2. Pecahan varians.** Penguraian dua hala (sasaran × skorer, setiap sel ialah purata seed) pada random:50:50 bagi AUC_bal: jumlah kuasa dua sasaran, skorer dan baki. Ditambah varians antara seed dalam sel (purata), sebagai skala hingar seed.
- **Q3. Beza berpasangan per sasaran.**
  - Pasangan: IB2s − B2, IB2d0 − B2, M0 − B2, IB2s − M0 dan IB2s-warm − IB2s.
  - Taburan: median dan julat.
  - Bilangan sasaran dengan |beza| > .03.
  - Ujian tanda: bilangan positif berbanding negatif. p dua hala tepat dilapor secara deskriptif dan tidak dibetulkan untuk ujian berbilang.
- **Q4. Kepekatan isyarat.** Bagi setiap skorer pada random:50:50: pecahan jumlah (AUC − .5)⁺ yang datang daripada 5 sasaran teratas, dan bilangan sasaran dengan AUC > .6. Ditambah pertindihan set 5 teratas antara skorer (Jaccard).
- **Q5. Kovariat.** Spearman AUC_bal (setiap skorer, semua random) lawan:
  - log min(support);
  - |r_train − .5|.
- **Q6. Simetri sense.** aa − bb per sasaran bagi setiap skorer pada random:50:50: median, dan bilangan sasaran dengan aa − bb > .05.

### D23.3 Bacaan deskriptif (ambang ditetapkan sebelum analisis)

| Bacaan | Syarat |
|---|---|
| **"Isyarat sebahagian besarnya dikongsi"** | Median Spearman Q1 (50:50) ≥ .70 **dan** jumlah kuasa dua skorer < 10% daripada jumlah kuasa dua sasaran (Q2) |
| **"Perbezaan khusus model wujud"** | ≥ 5/15 sasaran dengan \|IB2s − B2\| > .03 **dan** ujian tanda Q3 bagi IB2s − B2 dengan p < .10 |
| **"Bercampur atau tidak tentu"** | Selainnya |

Kedua-dua bacaan pertama boleh benar serentak, dan dilaporkan begitu.

**Dakwaan yang dibenarkan:** "Dalam R4 yang sudah dilog, AUC per sasaran merentas skorer [sangat / lemah] berkorelasi, dan perbezaan model [kecil / ketara] berbanding variasi antara sasaran." Semuanya dilabel eksploratori.

**Tidak dibenarkan:**
- punca kausal, contohnya "had data" atau "penilai terhad";
- apa-apa tentang teks sebenar, SemCor, THRML atau hardware.

### D23.4 Persekitaran dan larangan

- **Tier:** analisis statistik ke atas metrik yang dilog. CPU tempatan, dijangka < 1 min. Run ini jelas pendek, jadi Modal tidak diperlukan.
- **Fixture sebelum run:**
  - penguraian Q2 pada jadual buatan dengan komponen diketahui;
  - ujian tanda tepat;
  - pengiraan kepekatan Q4;
  - semakan bahawa skrip hanya membaca `results.json` dan `fixture.json`, tiada `.npz`.
- **Output:** satu run MLflow `d23-r4-audit` (tag `posthoc=true`, `exploratory=true`) dan bahagian baharu dalam `ISING_B_RESULTS.md`.
- **Tiada tuning dan tiada pemilihan sasaran** selepas melihat hasil. Semua sasaran random yang `included` digunakan.

## Pindaan 23 — R5 (29 November 2026): fixture kesetaraan IB2 classical-exact ↔ THRML (keputusan pengguna "Ya, draf R5")

> **Status: beku.** Dibekukan oleh commit ini (keputusan pengguna "Ya, pradaftar R5") sebelum sebarang kod atau run. Run memerlukan "Ya, jalankan…" berasingan. Verdict P9–P22 dan D23 tidak diubah.

**Latar.**
- Matlamat utama pengguna ialah jalan ke cip thermodynamic/probabilistic.
- Terra (`TERRA_D23_REVIEW.md` §4–§5) mencadangkan satu fixture kecil classical-exact ↔ THRML sebelum kerja lain.
- Benchmark pseudoword baharu (cadangan Astra) **ditangguhkan, bukan dibatalkan**. Ia masih diperlukan selepas ini sebagai bukti kelebihan semantik.

**Soalan.** Bagi IB2 dengan parameter beku, adakah simulator block-Gibbs THRML memberi posterior selector dan kebarangkalian held-out-cue yang sama dengan enumerasi tepat klasik, dalam ketidakpastian Monte Carlo? Dan bahagian mana yang **tidak** boleh berada dalam graf Ising?

R5 menguji kesetiaan mekanikal pada fixture sahaja. Ia tidak menguji sense bahasa, kelebihan model, kelayakan Z1 atau hardware.

### R5.1 Model IB2 dan pemetaan (diisytiharkan sebelum kod)

**Konvensyen.** Semua spin dalam {−1, +1}, dan THRML menyimpannya sebagai `bool` dengan `True` = +1. β = 1. Tenaga THRML ialah `E(s) = −β(Σ bᵢsᵢ + Σ Jᵢⱼsᵢsⱼ)`; tenaga lebih rendah bermaksud lebih serasi.

**IB2 klasik** (`word_energy/ising_selector_b.py`). Satu window terdiri daripada center w dan cue c₁..c_k. Selector h ∈ {−1, +1}, dengan komponen z = 0 bersamaan h = +1. Setiap cue j mempunyai blok daun u_j ∈ {−1, +1}⁶. Unsur-unsurnya:
- prior: `ρ_w(h) = σ(h π_w)`;
- kod cue: `L_c(u) = 2.5 tanh(biases_c)·u + 2 tanh(internal_c)·P(u)`, dengan P ialah 15 pasangan i < j mengikut susunan `itertools.combinations`, dan `q_c = softmax_u L_c` atas 64 keadaan;
- skor: `score(c|w,h) = b_c + log Σ_u q_c(u) exp((a_w + h κ_w)·u)`;
- emisi: `p(c|w,h) = softmax_c score`, iaitu dinormalkan atas **semua V cue**. Normalizer ini ialah `Z_w(h) = Σ_c' exp(score(c'|w,h))`.

**Taburan bersama bagi window dengan cue tetap** (terbitan; diuji secara numerik di R5.4):

```
log P̃(h, u_1..u_k) = (π_w/2)·h
                    + Σ_j [ (a_w + h κ_w)·u_j + 2.5 tanh(biases_{c_j})·u_j + 2 tanh(internal_{c_j})·P(u_j) ]
                    − k · log Z_w(h)  +  const
```

Pemalar merangkumi `b_{c_j}`, `log Σ_u exp L_{c_j}(u)` dan `log 2cosh(π/2)`; ia tidak bergantung pada (h, u).

**Pemetaan ke IsingEBM THRML:**

| Bahagian | Dalam graf Ising THRML? | Nilai |
|---|---|---|
| Nod h (1 spin) | Ya | bias `π_w/2 + Δ_w` (lihat baris normalizer) |
| Nod daun u_{j,d} (6 per cue, satu blok bagi **setiap kejadian** cue; cue berulang mendapat salinan bebas) | Ya | bias `a_{w,d} + 2.5 tanh(biases_{c_j,d})` |
| Tepi h – u_{j,d} | Ya | J = `κ_{w,d}` |
| Tepi dalam daun u_{j,d} – u_{j,d'} (15 setiap cue) | Ya | J = `2 tanh(internal_{c_j,(d,d')})` |
| **Normalizer emisi `Z_w(h)`** | **Tidak (komponen klasik eksplisit)** | Diproses seperti di bawah |
| Normalizer kod cue `log Σ_u exp L_c(u)`, `b_c`, normalizer prior | Tidak perlu: pemalar, terbatal dalam posterior | — |

**Normalizer emisi** (risiko utama Terra):
- Sebutan `−k log Z_w(h)` bergantung pada h. Oleh sebab h ialah **satu spin binari**, sebarang fungsi f(h) sama dengan `α·h + const`, dengan `α = (f(+1) − f(−1))/2`. Jadi sebutan itu **boleh diwakili tepat sebagai bias tambahan pada h**: `Δ_w = −(k/2)[log Z_w(+1) − log Z_w(−1)]`. Ini dibuktikan dalam Lean (R5.5).
- Nilai `log Z_w(±1)` sendiri memerlukan jumlah atas semua V cue, setiap satu dengan 64 keadaan daun. Ia **dikira secara klasik** dan dimasukkan sebagai bias. Ia bukan dihasilkan oleh graf.
- Kenyataan jujur bagi R5:
  - posterior adalah **bentuk Ising tepat**, dengan satu bias h yang dikira secara klasik;
  - pengiraan normalizer pada perkakasan **belum dipetakan**;
  - Δ_w bergantung pada k, iaitu bilangan cue dalam window.

**Topologi dan block schedule:**
- Graf bintang: h disambung kepada semua 6k nod daun, dan setiap daun ialah K6.
- Pewarnaan sah: blok 0 = {h}; blok d+1 = {u_{j,d} : semua j} untuk d = 0..5. Ini memberi **7 blok**, kerana tiada dua nod dalam satu blok yang berjiran.
- Jadual Gibbs dibina oleh `IsingSamplingProgram` mengikut susunan blok ini.

### R5.2 Fixture (beku)

1. **Mainan T:**
   - V = 12 cue, n_c = 3 center;
   - parameter daripada `IBm.init_params(2026, 3, 12, 'IB2')`, kemudian `kappa ← 1.5·N(0,1)` dan `pi ← (0.8, −0.5, 0)` daripada `SeedSequence([23, 1])`. Tujuannya supaya posterior tidak hampir .5;
   - 6 window: 3 dengan k = 2 dan 3 dengan k = 3;
   - cue dicabut daripada `SeedSequence([23, 2])` dan **termasuk satu cue berulang** dalam satu window k = 3.
2. **Realistik S:**
   - checkpoint P21 `loo_warm` g = 20261221, `mixed`, seed 17 (V = 300, hash disemak);
   - center 10 (50:50);
   - 4 window EVAL **sintetik** pertama bagi center itu, dengan k ∈ {2, 3, 4} seperti yang ada;
   - data sintetik sahaja, tiada PW atau SemCor.

### R5.3 Observable, oracle dan sampler

**Oracle:**
- (i) formula analitik IB2 (`posterior`, `cue_logp`; daun dimarginalkan secara tepat);
- (ii) **enumerasi brute-force** semua 2^(1+6k) keadaan graf Ising yang dipetakan, dengan bias Δ_w, bagi k ≤ 3 (≤ 524,288 keadaan).

**O1 — posterior selector:** `r(h = +1 | w, semua cue)`.
- THRML: pecahan sampel h = +1.

**O2 — kebarangkalian held-out-cue:** `p(c_j | w, cue lain) = Σ_h r(h | cue lain)·p(c_j | w, h)`, bagi setiap j.
- THRML: r(h | cue lain) dianggar daripada graf tanpa daun j (Δ_w dengan k − 1).
- `p(c_j | w, h)` dikira secara klasik.

  O2 ialah **hibrid**: posterior daripada simulator, emisi yang dinormalkan daripada komponen klasik. Ia dilabel begitu.

**Sampler THRML 0.1.4:**
- `IsingEBM`, `IsingSamplingProgram` (tiada blok diklamp) dan `sample_states`;
- init `hinton_init`;
- C = 32 chain bebas bagi setiap window/observable, dengan kunci daripada `jax.random.key(23)` yang dipecah;
- `SamplingSchedule(n_warmup = 1000, n_samples = 2000, steps_per_sample = 2)`.

**Ketidakpastian:**
- min bagi setiap chain; SE = sd(min chain)/√C;
- R-hat bagi h (split-chain, dua separuh);
- ESS berbilang chain;
- semua mengikut `ebm-training` verification ladder rung 4.

**Kawalan negatif (deskriptif):** run yang sama **tanpa** Δ_w, iaitu normalizer diabaikan. Lapor |r_exact − r_tanpaΔ| (tepat) dan perbezaan sampler. Tujuannya menunjukkan sama ada normalizer penting pada fixture ini.

### R5.4 Aturan keputusan (beku; dinilai mengikut susunan)

| # | Keadaan | Verdict |
|---|---|---|
| 0 | **M0 identiti pemetaan:** dalam mana-mana window k ≤ 3, r(h) daripada enumerasi brute-force graf Ising (dengan Δ_w) berbeza daripada formula IB2 > 1e-10; **atau** `model.energy` THRML berbeza daripada tenaga rujukan kita > 1e-9 pada 100 keadaan rawak bagi setiap window | `mapping_not_exact` (berhenti; tiada sampling) |
| 1 | Mana-mana window/observable mempunyai R-hat > 1.05 atau ESS < 400 | `sampler_not_converged` (tiada dakwaan kesetaraan) |
| 2 | Semua window: \|r̂ − r_exact\|/SE ≤ 4 bagi O1 **dan** \|p̂ − p_exact\|/SE ≤ 4 bagi O2 (SE O2 disebarkan daripada SE r̂) | `thrml_matches_exact` |
| 3 | Selainnya | `thrml_mismatch` (critic Opus dengan Lean dipanggil, placeholder Terra) |

Selain `thrml_matches_exact`, critic Opus dipanggil.

**Dakwaan yang dibenarkan** (jika `thrml_matches_exact`): "Pada fixture IB2 kecil (mainan dan satu slice realistik sintetik), posterior selector yang disampel oleh simulator THRML sepadan dengan enumerasi tepat dalam ketidakpastian Monte Carlo. Normalizer emisi bergantung-h dimasukkan sebagai bias h yang dikira secara klasik; pengiraannya pada perkakasan belum dipetakan."

**Tidak dibenarkan:**
- pelaksanaan cip atau Z1;
- kelebihan semantik;
- pemetaan normalizer ke perkakasan;
- kesetaraan pada saiz penuh (V = 2000, semua window).

### R5.5 Lean

Teorem: bagi f : ℤ → ℝ dan h ∈ {−1, 1}, `f h = ((f 1 − f (−1))/2)·h + (f 1 + f (−1))/2`. Inilah asas memasukkan normalizer sebagai bias h. Fail `theory/R5Mapping.lean`; `lake env lean` dengan exit 0 dan `#print axioms` standard. Lean membuktikan identiti ini sahaja; ia tidak membuktikan sampler atau kod JAX.

### R5.6 Persekitaran, bajet dan larangan

- `execution_tier = thrml_simulator`, `device_class = cpu_gpu_simulator`, `backend = thrml 0.1.4`. Oracle klasik dilog dalam run yang sama dengan label `classical`.
- CPU tempatan sahaja: 10 window × (1 + k) program × 32 chain, dijangka beberapa minit. **Tiada Modal, Extropic, cloud berbayar atau hardware.**
- **Fixture kod sebelum run** (rung 1–3 ladder):
  - tenaga rujukan lawan formula IB2 pada k = 1 (enumerasi 128 keadaan);
  - pewarnaan sah, iaitu tiada jiran dalam blok;
  - satu chain kecil THRML pada graf 3 spin lawan enumerasi;
  - Δ_w lawan pengiraan log Z langsung;
  - jadual keputusan;
  - semakan bahawa skrip tidak membaca PW, SemCor, holdout, GATE atau PW-EVAL.
- Larangan sedia ada kekal. Spec dibekukan dahulu, dan kod di-commit sebelum run.

## Pindaan 24 — R5b (29 November 2026): parallel tempering THRML pada enam toy R5 (keputusan pengguna "baca ni dan draf dan run")

> **Status: beku.** Dibekukan oleh commit ini sebelum sebarang kod atau run. Pengguna mengarahkan "draf dan run" dalam mesej yang sama, dan arahan itu dianggap sebagai kelulusan pradaftar dan run. Verdict R5 (`sampler_not_converged`) dan P9–P23 tidak diubah.

**Latar.**
- Critic R5 (`R5_CRITIC.md`) dan Terra (`TERRA_R5_REVIEW.md`) bersetuju bahawa toy R5 gagal kerana halangan pencampuran block Gibbs pada κ kuat, bukan artifak kod.
- Terra mengehadkan dua dakwaan critic:
  - "ESS tepat .05–36" ialah ramalan asimptotik. Batas finite-sample yang berasaskan stationary ialah ≤ 32–131.
  - "κ sahaja" ialah calon dominan, bukan hukum.
- Terra juga menemui **kecacatan diagnostik**: `chain_stats` memberi R-hat 1, ESS C·n dan SE 0 apabila semua chain terkunci. Ini boleh menyebabkan lulus palsu.

**Soalan.** Dengan Hamiltonian replica exchange (tangga κ) dan swap Metropolis tenaga penuh, adakah sampel slot sejuk (s = 1) THRML sepadan dengan posterior tepat bagi enam toy R5, dengan diagnostik fail-closed? Ia ujian simulator/hibrid sahaja.

### R5b.1 Replika dan Hamiltonian

- **Tangga:** s ∈ {1, .7, .5, .35, .25}. Replika s menggunakan parameter IB2 toy R5 dengan `kappa ← s·kappa`, dan semua parameter lain sama.
- Bagi setiap replika, `log Z_s(±1)` dan `Δ_s = −(k/2)[log Z_s(+1) − log Z_s(−1)]` **dikira semula** daripada model berskala.
- Graf, pewarnaan dan pemetaan sama dengan R5.1, dengan κ dan Δ replika itu. Replika s = 1 mesti sama tepat dengan graf R5. Replika s < 1 ialah taburan bantu.
- **Swap:** antara slot bersebelahan (i, i+1), state penuh x (slot i) dan y (slot i+1) ditukar dengan kebarangkalian `min(1, exp[E_i(x) + E_{i+1}(y) − E_i(y) − E_{i+1}(x)])`. Di sini E_i ialah tenaga penuh Hamiltonian i, termasuk bias h dengan Δ_i, semua bias daun, κ_i dan gandingan dalam daun, dikira dalam float64 di host.
- Jadual swap selang-seli **genap/ganjil (DEO)**: segmen genap cuba (0,1) dan (2,3); segmen ganjil cuba (1,2) dan (3,4).

### R5b.2 Jadual, keadaan dan bacaan

- **Segmen:** setiap replika menjalankan 2 sapuan block Gibbs THRML, iaitu `SamplingSchedule(n_warmup = 2, n_samples = 1, steps_per_sample = 1)`. State penuh semua 7 blok dibaca, kemudian satu fasa swap.
- **Keadaan penuh dikekalkan merentas segmen.** `hinton_init` dipanggil **sekali** pada permulaan bagi setiap replika.
- **Bajet:** 500 segmen warm-up dan 2000 segmen direkod, iaitu 5000 sapuan bagi setiap replika dan **25,000 sapuan replika bagi setiap chain**. C = 32 ensemble PT bebas.
- **Bacaan:** h dalam **slot s = 1 sahaja**, selepas fasa swap setiap segmen.
- **Baseline bajet sama:** satu replika s = 1, block Gibbs R5 dengan `SamplingSchedule(n_warmup = 5000, n_samples = 10000, steps_per_sample = 2)`, iaitu 25,000 sapuan, C = 32.
- **PRNG:** kunci THRML daripada `jax.random.key(24)` yang dipecah; swap daripada `numpy SeedSequence([24, window, obs])`.

### R5b.3 Observable dan diagnostik fail-closed

- **O1:** r(h = +1 | semua cue). **O2:** held-out-cue hibrid, seperti R5, dengan PT pada graf tanpa daun j.
- **Statistik:** min per chain, SE antara chain, split-R-hat dan ESS batch-means bagi indikator h slot sejuk. **Ditambah:**
  - **Degenerasi:** jika varians gabungan h slot sejuk ialah 0, iaitu semua chain malar sepanjang rekod, perbandingan itu ditanda **`inconclusive_degenerate`**. Ia tidak lulus, dan z tidak dikira.
  - **Observable O2 malar:** jika |p(c_j|+1) − p(c_j|−1)| < 1e-12, O2 itu malar secara matematik. Ia ditanda `constant_observable` dan dikecualikan daripada z, tetapi gate penumpuan h kekal digunakan.
  - Bilangan pertukaran h yang diperhatikan dalam slot sejuk, bagi setiap chain.
  - Kadar terima swap bagi setiap pasangan replika.
  - **Round trip:** bilangan kali identiti replika bergerak dari slot 0 ke slot 4 dan kembali ke slot 0, bagi setiap chain.
  - ESS bagi setiap 1000 sapuan replika, masa dinding dan kos.
- **Baseline bajet sama:** statistik yang sama bagi O1 sahaja, deskriptif.

### R5b.4 Aturan keputusan (beku; dinilai mengikut susunan)

| # | Keadaan | Verdict |
|---|---|---|
| 0 | Replika s = 1 tidak sama tepat dengan graf R5 (bias/J beza > 0), **atau** bagi mana-mana s, enumerasi brute-force graf berskala berbeza daripada formula IB2 berskala > 1e-10 (k ≤ 3) | `pt_mapping_error` (berhenti) |
| 1 | Mana-mana perbandingan O1/O2 `inconclusive_degenerate`, **atau** R-hat > 1.05, **atau** ESS < 400 | `pt_not_converged` |
| 2 | Semua perbandingan O1 dan O2 bukan-malar dengan \|z\| ≤ 4 | `pt_matches_exact` |
| 3 | Selainnya | `pt_mismatch` |

Selain `pt_matches_exact`, critic Opus dipanggil (dengan Lean) dan placeholder Terra dibuat.

**Dakwaan yang dibenarkan** (jika `pt_matches_exact`): "Pada enam toy R5, Hamiltonian replica exchange (tangga κ, swap tenaga penuh) dalam simulator THRML memberi sampel slot sejuk yang sepadan dengan posterior tepat, dengan kos kerja X kali satu replika." Kos mesti dinyatakan.

**Tidak dibenarkan:**
- tempering pada cip;
- kelajuan atau tenaga hardware;
- scaling ke graf besar;
- pemetaan normalizer ke perkakasan.

### R5b.5 Persekitaran, bajet dan larangan

- `execution_tier = thrml_simulator`. Kerja dijalankan di **Modal CPU** (`device_class = remote_simulator`), satu kontena bagi setiap (window, observable, arm): 27 job, iaitu 6 O1-PT, 6 O1-baseline dan 15 O2-PT.
- Sebelum run: semakan kesetaraan satu job, tempatan lawan Modal, dengan toleransi 1e-12 pada min slot sejuk. Anggaran kos < $0.15.
- Input hanyalah parameter toy yang dijana secara deterministik dalam kontena. **Tiada data sebenar.**
- **Fixture sebelum run:**
  - s = 1 sama dengan graf R5;
  - brute-force graf berskala sama dengan formula berskala (k = 1, 2);
  - formula penerimaan swap lawan pengiraan tangan;
  - swap mengekalkan taburan produk pada sistem 2 replika × 2 spin (enumerasi tepat kernel);
  - pengesan degenerasi dan observable malar;
  - pengiraan round trip;
  - jadual keputusan.
- **[Lean]** Identiti flux swap Terra (`a·min(1, b/a) = b·min(1, a/b)`) direkod dalam `theory/R5bSwap.lean`.
- Larangan sedia ada kekal. Tiada Extropic, cloud berbayar selain Modal CPU yang diluluskan, atau hardware.

## Pindaan 25 — R5c (29 November 2026): PT THRML pada checkpoint sintetik P21 yang dilatih, dengan profil kos (keputusan pengguna "draf and run apa kau pilih")

> **Status: beku.** Dibekukan oleh commit ini sebelum sebarang kod atau run. Pengguna mengarahkan "draf and run" dalam mesej yang sama, dan arahan itu dianggap sebagai kelulusan pradaftar dan run Modal. Verdict R5, R5b dan P9–P24 tidak diubah.

**Latar.** R5b (`pt_matches_exact`) hanya meliputi enam toy V = 12. Terra (`TERRA_R5B_REVIEW.md` §5) mencadangkan R5c, yang menguji perkara berikut pada parameter yang **dilatih**:
- subset checkpoint sintetik P21 dan window yang dibekukan;
- perbandingan dengan exact;
- baseline yang setara dari segi kerja dan dari segi masa;
- profil kos hujung ke hujung, iaitu normalizer, swap dan THRML;
- diagnostik mentah;
- assertion grid dan finite;
- titik mula tersebar.

**Soalan.** Pada checkpoint IB2 yang dilatih (V = 300, k hingga 4), adakah PT tangga κ dalam THRML memberi posterior selector slot sejuk yang sepadan dengan exact merentas center dan window yang dipilih **tanpa melihat hasil**? Apakah kos CPU setiap komponen? Ia simulator/hibrid sahaja.

### R5c.1 Grid beku (dipilih mengikut peraturan, bukan hasil)

- **Checkpoint:** P21 arm `loo_warm`, seed 17, g ∈ {20261221, …, 20261225} × keadaan {`pure`, `mixed`}. Jumlahnya 10 checkpoint, dimuat dengan hash checkpoint dan hash data disemak.
- **Center:** 0 (satu-sense), 10 (50:50) dan 20 (90:10).
- **Window:** bagi setiap (checkpoint, center), window EVAL **sintetik** pertama dengan k = 2 dan window pertama dengan k = 4, mengikut susunan indeks.
- **Jumlah:** 10 × 3 × 2 = **60 window**.
- Σ|κ_w| dan posterior exact dilapor bagi setiap window untuk tujuan stratifikasi deskriptif. Ia tidak digunakan untuk memilih window.

### R5c.2 Arm (satu kontena Modal bagi setiap window × arm)

| Arm | Kaedah | Bajet |
|---|---|---|
| **PT** (penentu) | sama tepat dengan R5b: tangga s ∈ {1, .7, .5, .35, .25}, Δ_s dikira semula, swap tenaga penuh DEO, segmen 2 sapuan, 500 + 2000 segmen | 25,000 sapuan replika bagi setiap ensemble |
| **Base-W** (kerja sama) | satu replika s = 1, `SamplingSchedule(5002, 10000, 2)` | 25,000 sapuan |
| **Base-T** (masa lebih) | satu replika, `SamplingSchedule(25002, 50000, 2)` | 125,000 sapuan, ≈ 5× kerja, untuk menyamai nisbah masa dinding R5b |

- C = 32 ensemble.
- **Titik mula tersebar:** ensemble 0–15 bermula dengan h = +1 dan ensemble 16–31 dengan h = −1 dalam **semua** replika. Daun dimulakan dengan `hinton_init`.
- Hanya observable **O1**: r(h = +1 | semua cue). O2 tidak dijalankan, kerana ia bukan validasi bebas (Terra).

### R5c.3 Diagnostik, fail-closed dan profil

- **Bagi setiap job:**
  - min, SE, split-R-hat, ESS dan bendera degenerasi (R5b);
  - **min setiap chain (32 nilai) dan flip setiap chain disimpan secara mentah**;
  - kadar terima swap dan round trip (PT).
- **Profil masa (s), dikira dalam kontena:**
  - normalizer klasik, iaitu `classical` dan `ladder` bagi semua replika;
  - kompil, iaitu panggilan pertama THRML;
  - panggilan THRML selepas kompil;
  - swap dan pengiraan tenaga di host;
  - jumlah;
  - ESS/s.
- **Fail-closed:**
  - grid job mesti lengkap dan unik: 60 × 3 = 180;
  - semua statistik mesti finite;
  - bilangan z yang dikira mesti sama dengan bilangan job PT (60), dan SE > 0.

  Jika gagal, verdict ialah `invalid_run`.
- **Semakan kesetaraan sebelum run:** satu job PT, tempatan lawan Modal, beza min ≤ 1e-12.

### R5c.4 Aturan keputusan (beku; dinilai mengikut susunan)

| # | Keadaan | Verdict |
|---|---|---|
| 0 | Replika s = 1 tidak sama tepat dengan graf R5, **atau** enumerasi brute-force berbeza daripada formula > 1e-10 bagi mana-mana s pada window k = 2 | `pt_mapping_error` |
| 1 | Grid tidak lengkap atau tidak unik, ada nilai bukan finite, atau bilangan z ≠ 60 | `invalid_run` |
| 2 | Mana-mana job PT degenerate, R-hat > 1.05 atau ESS < 400 | `pt_not_converged_realistic` |
| 3 | Semua 60 PT dengan \|z\| ≤ 4 | `pt_transfers_realistic` |
| 4 | Selainnya | `pt_mismatch_realistic` |

Selain `pt_transfers_realistic`, critic Opus dipanggil (dengan Lean) dan placeholder Terra dibuat.

**Deskriptif wajib:**
- kadar penumpuan Base-W dan Base-T (R-hat ≤ 1.05 dan ESS ≥ 400);
- \|z\| Base-W dan Base-T apabila bertumpu;
- nisbah ESS per sapuan dan ESS/s, PT lawan Base-W dan Base-T;
- profil kos mengikut komponen;
- stratifikasi mengikut center, keadaan, k dan Σ|κ|;
- posterior ekstrem (r < .01 atau > .99) dilapor berasingan.

**Dakwaan yang dibenarkan** (jika `pt_transfers_realistic`): "Pada 60 window sintetik daripada 10 checkpoint IB2 P21 yang dilatih, PT THRML (simulator, swap di host, normalizer klasik) memberi posterior selector yang sepadan dengan exact; kos CPU mengikut komponen ialah …"

**Tidak dibenarkan:**
- cip, Z1, latency atau tenaga perkakasan;
- teks sebenar atau kelebihan semantik;
- V = 2000.

### R5c.5 Persekitaran dan larangan

- `execution_tier = thrml_simulator`, `device_class = remote_simulator` (Modal CPU).
- 180 kontena. Anggaran jumlah ≈ 180 × 45 s ≈ 2.3 jam CPU kontena, kos < $0.30.
- Parameter checkpoint (sintetik) dan cue window dihantar sebagai argumen job. Tiada data PW, SemCor, holdout atau GATE.
- **Fixture sebelum run:**
  - loader grid memilih window mengikut peraturan dan menyemak hash;
  - titik mula tersebar betul;
  - pengisytiharan fail-closed bagi grid, finite dan bilangan z, termasuk kes senarai kosong dan NaN yang ditemui Terra;
  - pengumpul profil;
  - jadual keputusan.
- Larangan sedia ada kekal.

## Pindaan 26 — R5d (30 November 2026): pembaikan ukuran dan kalibrasi bagi PT pada checkpoint P21 (keputusan pengguna "Ya, δ = log 2")

> **Status: beku.** Dibekukan oleh commit ini sebelum sebarang kod atau run (keputusan pengguna "Ya, δ = log 2" dan "run terus yaa", iaitu kelulusan pradaftar dan run). Verdict R5–R5c tidak diubah, termasuk sembilan kegagalan gate R5c yang asal.

**Latar.** Verdict R5c (`pt_not_converged_realistic`) datang daripada gate yang tidak dapat mengesahkan posterior ekstrem (`R5C_CRITIC.md`). Terra (`TERRA_R5C_REVIEW.md`) menambah:
- pepijat seed (60 window berkongsi satu seed);
- percanggahan susunan gate antara spec dan kod;
- titik mula tersebar yang tidak berkesan;
- keperluan kalibrasi liputan sebelum selang digunakan sebagai gate.

Pengguna menerima margin **δ = log 2**: odds yang tersasar hingga faktor dua masih dikira setara.

**Soalan.** Dengan pengukuran yang dibaiki dan dikalibrasi, adakah posterior selector slot sejuk PT sepadan dengan exact dalam margin log-odds ±log 2 pada window yang **boleh diukur** pada bajet ini? Window yang tidak boleh diukur dilapor tanpa disembunyikan.

Ini **replikasi pembangunan** pada grid R5c yang sudah dilihat, bukan validasi buta.

### R5d.1 Grid, arm dan bajet (sama dengan R5c)

- 60 window: 10 checkpoint P21 × center {0, 10, 20} × k {2, 4}.
- Arm PT (penentu), Base-W (25k sapuan) dan Base-T (125k sapuan).
- Tangga, swap dan segmen PT sama dengan R5b/R5c.
- C = 32 ensemble; PT menghasilkan 2000 bacaan slot sejuk bagi setiap ensemble.

### R5d.2 Pembaikan pelaksanaan

1. **Titik mula bersyarat.**
   - Ensemble 0–15: h = +1. Ensemble 16–31: h = −1.
   - Bagi **setiap** replika dan setiap blok daun j, u_j dicabut tepat daripada `P(u_j | h)` dengan enumerasi 64 keadaan K6, menggunakan medan replika itu (`a + 2.5 tanh(bias_c) + h κ_s`) dan gandingan dalam daun.
   - Kaedah ini sama bagi PT, Base-W dan Base-T.
   - **Fixture:**
     - taburan daun yang dicabut sepadan dengan `P(u | h)` tepat (ujian khi-kuasa-dua pada toy);
     - h dan daun disemak sebelum langkah bebas;
     - selepas satu sapuan, P(h = +1) bagi kedua-dua kumpulan berbeza mengikut conditional tepat, iaitu tidak lagi .867 lawan .852 seperti R5c.
2. **Seed unik.**
   - Kunci dibina daripada indeks grid yang stabil: `fold_in(key(26), grid_index·3 + arm)` bagi JAX dan `SeedSequence([26, grid_index, arm])` bagi swap.
   - Fixture menyemak bahawa 180 seed adalah unik.
3. **Susunan gate eksplisit** (R5d.5), dengan fixture bagi setiap cabang termasuk senarai kosong, NaN dan pendua.

### R5d.3 Kelas window (beku sebelum run, daripada exact)

- `N = 32 × 2000 = 64,000` bacaan slot sejuk PT. Window **boleh diukur** jika `N·min(r, 1 − r) ≥ 50`. Selainnya ia `unresolvable_at_budget`.
- Kelas yang sama digunakan bagi **semua** arm.
- Semakan post hoc Terra menganggarkan kira-kira 42 boleh diukur dan 18 tidak; nilai sebenar dikira semula dalam kod.
- `unresolvable_at_budget` bermaksud **belum dinilai**. Ia bukan lulus dan bukan bukti kegagalan.
- Ke-60 window dilapor dalam satu jadual: kelas; r exact; r̂ setiap arm; beza mutlak; bilangan bacaan minoriti dan ensemble yang menyumbang; flip; ekskursi minoriti lengkap; keputusan; kos.

### R5d.4 Selang dan keputusan setiap window

**Selang kebarangkalian:**
- Pasangan pra-daftar j = 0..15: `Y_j = (min_{j,+} + min_{j+16,−})/2`.
- Selang-t dua hala dengan 15 df pada min Y, dengan **α_w = .05 / n_boleh_diukur** (Bonferroni bagi PT).
- Arm baseline menggunakan α_w yang sama secara deskriptif.

**Selang ralat log-odds:** `[logit(L) − logit(r), logit(U) − logit(r)]`. Jika L ≤ 0, had bawah ialah −∞; jika U ≥ 1, had atas ialah +∞.

**Diagnostik minimum** (jika gagal: `inconclusive`):
- split-R-hat ≤ 1.05;
- ≥ 30 ekskursi minoriti lengkap (majoriti → minoriti → majoriti) dalam slot sejuk;
- ≥ 4 ensemble yang menyumbang bacaan minoriti.

**Keputusan:**

| Keadaan | Keputusan |
|---|---|
| Keseluruhan selang dalam [−log 2, +log 2] | `pass_equivalent` |
| Keseluruhan selang di luar margin pada satu sisi | `fail_outside` |
| Bertindih, endpoint tak terhingga atau diagnostik gagal | `inconclusive` |

### R5d.5 Kalibrasi dahulu (Tahap K), kemudian penilaian (Tahap E)

**Tahap K1 — proses rujukan dua-state** (tempatan, numpy):
- Rantai Markov dua-state yang stationary pada r, dengan purata panjang ekskursi minoriti L.
- r ∈ {.5, .1, .01, .002} × L ∈ {1, 10, 50} bacaan.
- 32 rantai × 2000 bacaan, dengan 16 bermula dalam setiap state.
- 1000 eksperimen replikat bagi setiap sel; α_w = .05/42.
- **Lulus jika dalam setiap sel:**
  - kadar `fail_outside` ≤ .01, dengan kebenaran ralat 0;
  - liputan r oleh selang ≥ .99 dalam kes yang tidak `inconclusive`.
- Kadar `inconclusive` dilaporkan.
- **Kuasa, deskriptif:** pada rantai yang stationary pada odds × 4 berbanding r yang didakwa, kadar `fail_outside` dilaporkan.

**Tahap K2 — Ising kecil yang diketahui exact** (Modal):
- Enam toy R5b dengan prosedur PT R5d (titik mula dan seed dibaiki), 10 replikat setiap satu, jadi 60 job.
- **Lulus jika** `fail_outside` ≤ 1/60. Kadar `pass_equivalent` dilaporkan.

**Gate kalibrasi:** jika K1 atau K2 gagal, verdict ialah **`measurement_not_calibrated`**. Tahap E **tidak dijalankan**, dan pengguna dimaklumkan.

**Tahap E — penilaian** (Modal, 180 job) mengikut R5d.1–R5d.4.

### R5d.6 Aturan keputusan (beku; dinilai mengikut susunan)

| # | Keadaan | Verdict |
|---|---|---|
| 0 | Pemetaan gagal (s = 1 lawan R5; brute-force lawan formula pada k = 2); **atau** grid tidak lengkap atau tidak unik; **atau** seed tidak unik; **atau** nilai yang diperlukan bukan finite | `invalid_run` |
| 1 | Kalibrasi K1 atau K2 gagal | `measurement_not_calibrated` |
| 2 | Mana-mana window PT yang boleh diukur memberi `fail_outside` | `pt_bias_detected` |
| 3 | Semua window PT yang boleh diukur memberi `pass_equivalent` | `pt_equivalent_realistic` |
| 4 | ≥ 80% window PT yang boleh diukur memberi `pass_equivalent`, dan bakinya `inconclusive` | `pt_mostly_equivalent` |
| 5 | Selainnya | `pt_inconclusive_realistic` |

Selain `pt_equivalent_realistic` dan `pt_mostly_equivalent`, critic Opus dipanggil (dengan Lean) dan placeholder Terra dibuat.

**Dakwaan yang dibenarkan** (jika verdict 3 atau 4): "Pada window yang boleh diukur pada bajet ini (n/60), posterior selector PT THRML sepadan dengan exact dalam odds faktor dua (selang Bonferroni yang dikalibrasi); n' window tidak dapat dinilai pada bajet ini."

**Tidak dibenarkan:**
- dakwaan tentang ekor ekstrem (window `unresolvable`);
- cip atau hardware;
- teks sebenar;
- PT adaptif (kajian berasingan).

### R5d.7 Persekitaran

- `execution_tier = thrml_simulator`. K1 di CPU tempatan (`classical`). K2 dan E di Modal CPU (`remote_simulator`): 60 + 180 kontena, anggaran kos < $0.40.
- Semakan kesetaraan tempatan lawan Modal sebelum K2/E.
- Data sintetik sahaja. Larangan sedia ada kekal.
- Batas Hoeffding (ε ≈ .48) dilaporkan sebagai rujukan sahaja. Ia terlalu lebar untuk log-odds.

## Pindaan 27 — R5e (30 November 2026): replikasi massa minoriti PT pada satu window keras (keputusan pengguna "Ya, draf dan run")

> **Status: beku.** Dibekukan oleh commit ini sebelum sebarang kod atau run. Pengguna mengarahkan "draf dan run", dan arahan itu dianggap sebagai kelulusan pradaftar dan run. Verdict R5–R5d tidak diubah.

**Latar.** Dalam R5d, window keras **W\* = 20261224:pure:c10:k2** (grid index 38, center 10, cue [100, 194], checkpoint P21 `loo_warm` g = 20261224, keadaan pure, seed 17) memberi:
- exact r = .025664;
- PT r̂ = .017656;
- selang log-odds [−.77, −.10], iaitu inconclusive.

Terra (`TERRA_R5D_REVIEW.md` §5) mencadangkan replikasi untuk menentukan sama ada kurang-anggaran massa minoriti itu berulang.

**Soalan:** merentas run PT bebas pada W\*, adakah ralat log-odds bertanda bagi posterior selector slot sejuk konsisten dengan sifar, dengan bias di dalam margin log 2, atau dengan bias di luar margin?

Ia kajian simulator pada satu window yang sudah dilihat. Tiada generalisasi.

### R5e.1 Run

- **PT-normal (penentu):** M = 20 run PT bebas. Setiap run mengikut prosedur R5d tepat: tangga {1, .7, .5, .35, .25}, Δ_s dikira semula, swap tenaga penuh DEO, titik mula bersyarat tepat, 32 ensemble, 500 + 2000 segmen.
- **PT-long (deskriptif):** M = 10 run dengan 500 + **8000** segmen. Tujuannya melihat sama ada ralat mengecil dengan bajet (bias burn-in atau pencampuran) atau kekal (bias sistematik).
- **Seed:** `fold_in(key(27), arm·100 + m)` dan `SeedSequence([27, arm, m])`. Semuanya unik dan diuji.
- **Exact:** formula IB2. Disemak semula dengan brute-force graf k = 2 (≤ 1e-10).

### R5e.2 Estimand dan selang

- Bagi setiap run m: `r̂_m` ialah min slot sejuk atas 32 ensemble, dan `e_m = logit(r̂_m) − logit(r)`.
- Run adalah **bebas**, kerana seed dan titik mula berbeza. Selang-t 95% (df = M − 1) dikira pada min e.
- Diagnostik setiap run: split-R-hat ≤ 1.05 dan ≥ 30 ekskursi minoriti lengkap.

### R5e.3 Kalibrasi dahulu (tempatan, proses dua-state)

**Persediaan:**
- Rantai dua-state dengan r_true = odds⁻¹(ρ·odds(r)). Nilai yang didakwa ialah r = .025664.
- Purata panjang ekskursi minoriti L ∈ {3, 6, 12}. R5d memerhatikan ≈ 6.3 pada W\*.
- 32 rantai × 2000 bacaan, warm-up 500, mula 16/16.
- M = 20 run bagi setiap eksperimen, 500 eksperimen bagi setiap sel.
- ρ ∈ {1, .7, .5, .35}.

**Lulus jika bagi setiap L:**
- ρ = 1 (tiada bias): kadar keputusan "bias" (`within_margin` atau `outside`) ≤ .07, dan kadar `outside` ≤ .01;
- ρ = .5 (tepat pada margin): kadar keputusan `no_bias_detected` (setara) ≤ .07.

Kuasa pada ρ = .7 dan ρ = .35 dilaporkan.

Jika kalibrasi gagal, verdict ialah `measurement_not_calibrated` dan run Modal **tidak** dijalankan.

### R5e.4 Aturan keputusan (beku; PT-normal; dinilai mengikut susunan)

| # | Keadaan | Verdict |
|---|---|---|
| 0 | Job tidak lengkap atau ada pendua, seed tidak unik, nilai bukan finite, atau brute-force lawan formula > 1e-10 | `invalid_run` |
| 1 | Kalibrasi gagal | `measurement_not_calibrated` |
| 2 | > 20% run gagal diagnostik | `inconclusive_mixing` |
| 3 | Selang min e sepenuhnya < −log 2 atau > +log 2 | `minority_bias_outside_margin` |
| 4 | Selang mengecualikan 0 tetapi berada sepenuhnya dalam [−log 2, +log 2] | `minority_bias_within_margin` |
| 5 | Selang mengandungi 0 dan berada dalam [−log 2, +log 2] | `no_minority_bias_detected` |
| 6 | Selainnya | `minority_inconclusive` |

Critic Opus (dengan Lean) dipanggil bagi verdict 3 dan 6, dan bagi `inconclusive_mixing`. Placeholder Terra dibuat.

**Deskriptif:**
- PT-long: min e dan selangnya, serta beza PT-long − PT-normal;
- taburan r̂_m;
- ekskursi, flip dan kadar terima setiap pasangan replika;
- masa dan kos.

**Dakwaan yang dibenarkan:** "Pada W\* (satu window keras sintetik), PT THRML [tidak / ada] menunjukkan bias massa minoriti yang berulang; anggaran ralat log-odds ialah X [selang]." Bagi verdict 3 dan 4, tambah: "PT-long memberi Y."

**Tidak dibenarkan:**
- generalisasi ke window atau checkpoint lain;
- cip;
- punca bias tanpa kajian berasingan.

Bridge/MBAR ialah kajian berasingan selepas ini.

### R5e.5 Persekitaran

- Kalibrasi di CPU tempatan (`classical`).
- PT di Modal CPU (`thrml_simulator`, `remote_simulator`): 30 kontena, ditambah satu semakan kesetaraan tempatan lawan Modal. Anggaran kos < $0.15.
- Parameter checkpoint sintetik dihantar sebagai argumen. Larangan sedia ada kekal.
- **Fixture sebelum run:**
  - titik mula bersyarat bagi W\* sepadan dengan P(u | h) (khi-kuasa-dua);
  - exact W\* lawan brute-force;
  - keunikan seed;
  - jadual keputusan, termasuk kes kosong dan NaN;
  - penjana dua-state stationary pada r_true.

## Pindaan 28 — R5f (30 November 2026): replikasi massa minoriti pada W\*, dengan kalibrasi berkuasa lebih besar (keputusan pengguna "Ya, draf dan run R5f")

> **Status: beku.** Dibekukan oleh commit ini sebelum sebarang kod baharu atau run. Pengguna mengarahkan "draf dan run", dan arahan itu dianggap sebagai kelulusan pradaftar dan run. Verdict R5e (`measurement_not_calibrated`) tidak diubah.

**Latar.** R5e gagal kalibrasi dengan tipis: kadar "bias" palsu .072 pada L = 6, berbanding had .07, ketika nominal .05 dan ralat MC ≈ .01. Ada dua kelemahan reka bentuk:
- had terlalu dekat dengan nominal berbanding ralat MC;
- selang-t pada **logit setiap run** mungkin anti-konservatif kerana kecondongan logit pada r kecil.

Data PT bagi W\* **belum pernah dijalankan**, jadi perubahan estimator di sini tidak dipengaruhi oleh hasil PT.

### R5f.1 Perubahan berbanding R5e (yang lain sama tepat)

1. **Estimator selang.** Selang-t 95% (df = M − 1) dikira pada **min r̂_m** dalam skala kebarangkalian. Endpoint kemudian dipetakan ke ralat log-odds `[logit(L) − logit(r), logit(U) − logit(r)]`, iaitu transformasi monoton (Lean Terra R5d). L ≤ 0 atau U ≥ 1 memberi nilai tak terhingga, iaitu `inconclusive`.
2. **Kalibrasi:** **2000** eksperimen setiap sel, dengan L ∈ {3, 6, 12} dan ρ ∈ {1, .7, .5, .35}, seperti R5e.
   - **Had ditetapkan sekarang daripada ralat MC:** α_nom + 3·√(α_nom(1 − α_nom)/2000) = .05 + 3 × .00487 = **.0646**.
   - **Lulus jika bagi setiap L:**
     - ρ = 1: kadar keputusan "bias" ≤ .0646, dan `outside` ≤ .01;
     - ρ = .5: kadar setara palsu ≤ .0646.
3. **Seed PT baharu:** `fold_in(key(28), arm·100 + m)` dan `SeedSequence([28, arm, m])`.

W\*, M = 20 run PT-normal dan M = 10 run PT-long, prosedur PT R5d, diagnostik, jadual keputusan §R5e.4 (dengan selang baharu), dakwaan dan larangan semuanya **sama dengan R5e**. Kalibrasi dijalankan dahulu. Jika gagal, verdict ialah `measurement_not_calibrated` dan run Modal tidak dijalankan.

### R5f.2 Persekitaran

- Kalibrasi di CPU tempatan.
- 30 run PT di Modal CPU, ditambah satu semakan kesetaraan tempatan lawan Modal. Anggaran kos < $0.15.
- **Fixture:** selang baharu (pemetaan endpoint, kes tak terhingga) dan keunikan seed.

## Pindaan 29 — R5g (30 November 2026): audit replikasi antara-run bagi kaedah per-window R5d (keputusan pengguna "Draf audit antara-run")

> **Status: beku.** Dibekukan oleh commit ini sebelum sebarang kod atau run (keputusan pengguna "Ya, pradaftar dan run"). Verdict R5–R5f tidak diubah.

**Latar.** Terra (`TERRA_R5F_REVIEW.md` §2 dan §5) menyatakan bahawa R5f tidak membuktikan sama ada selang dalam-run R5d (16 pasangan ensemble dalam satu run, Bonferroni α_w = .05/42) boleh dipercayai di luar W\*. Terra mencadangkan audit replikasi antara-run pada subset kecil window yang dipilih secara tetap: mudah, keras dan hampir margin. Setiap run perlu menyimpan 32 `chain_means` dan selang per-run. Liputan, keputusan dan ketidakpastian binomial dilaporkan.

**Soalan.** Merentas run PT bebas, berapa kerap selang kebarangkalian per-run R5d `[L, U]` meliputi r exact? Adakah keputusan per-window R5d stabil antara run?

### R5g.1 Subset (peraturan tetap, ciri pra-run sahaja; keputusan R5d tidak digunakan)

Kolam ialah 42 window R5d yang boleh diukur, iaitu N·min(r, 1 − r) ≥ 50. Pemilihan dibuat mengikut susunan berikut, dengan pendua dibuang:

1. **Hampir sempadan ukuran:** 3 window dengan N·min(r, 1 − r) terkecil. Hasilnya grid 2 (20261221:pure:c10:k2, Np 63), 22 (20261222:mixed:c20:k2, Np 64) dan 4 (20261221:pure:c20:k2, Np 87).
2. **Keras:** 3 window dengan Σ|κ_w| terbesar yang belum dipilih. Hasilnya grid 38 (W\*, 9.00), 10 (20261221:mixed:c20:k2, 6.81) dan 28 (20261223:pure:c20:k2, 5.48).
3. **Mudah:** 3 window pertama mengikut indeks grid dengan Σ|κ_w| di bawah median kolam (2.84). Hasilnya grid 0, 1 dan 12.

Jumlahnya **9 window**. Senarai ini dikira daripada exact r dan κ sahaja, dan dibekukan di sini.

### R5g.2 Run

- Bagi setiap window, **R = 10 run PT bebas** dengan prosedur R5d tepat: tangga, Δ_s, swap DEO, titik mula bersyarat, 32 ensemble dan 500 + 2000 segmen.
- **Seed baharu:** `fold_in(key(29), grid_index·100 + run)` dan `SeedSequence([29, grid_index, run])`, semuanya unik.
- **Setiap run menyimpan:** 32 `chain_means`, R-hat, ekskursi, ensemble yang menyumbang, dan keputusan R5d per-window, iaitu selang [L, U] dan keputusan log-odds dengan α_w = .05/42.
- Jumlah: 9 × 10 = **90 job Modal CPU**. Anggaran kos < $0.15. Semakan kesetaraan tempatan lawan Modal membandingkan 32 `chain_means`, bukan min sahaja.

### R5g.3 Ukuran

- **Liputan per-run:** sama ada [L, U] meliputi r exact, bagi setiap (window, run). Lapor:
  - liputan terkumpul, dengan selang Clopper–Pearson 95%;
  - liputan setiap window (x/10);
  - liputan setiap kategori.
- **Kestabilan keputusan:** taburan `pass_equivalent`, `inconclusive` dan `fail_outside` bagi setiap window merentas 10 run.
- **Antara-run (estimator R5f):** selang-t pada min r̂ (df = 9) dipetakan ke log-odds, dan dikelaskan sebagai `no_minority_bias_detected`, `within_margin`, `outside_margin` atau `inconclusive`. Ini deskriptif.
- Rujukan nominal: liputan per-run yang diharapkan ialah 1 − α_w ≈ .9988, jika selang sah.

### R5g.4 Aturan keputusan (beku; dinilai mengikut susunan)

| # | Keadaan | Verdict |
|---|---|---|
| 0 | Grid tidak lengkap atau ada pendua, seed tidak unik, nilai yang diperlukan bukan finite (NaN; R-hat = ∞ dibenarkan sebagai kegagalan diagnostik dan dikira sebagai `inconclusive`), atau semakan pemetaan gagal | `invalid_run` |
| 1 | Liputan terkumpul < .90, **atau** mana-mana window ≤ 5/10 | `r5d_intervals_anticonservative` |
| 2 | Liputan terkumpul ≥ .95 **dan** setiap window ≥ 8/10 | `r5d_intervals_reliable_on_subset` |
| 3 | Selainnya | `r5d_intervals_partially_reliable` |

**Bacaan sekunder (tidak menentukan verdict):** mana-mana window dengan estimator antara-run `outside_margin` dilaporkan sebagai **"bias PT antara-run dikesan"**.

Selain `r5d_intervals_reliable_on_subset`, critic Opus dipanggil (dengan Lean) dan placeholder Terra dibuat.

**Dakwaan yang dibenarkan:** "Pada 9 window yang dipilih secara tetap (mudah, keras, hampir sempadan ukuran), selang per-run R5d meliputi exact pada x/90 run [selang Clopper–Pearson]."

**Tidak dibenarkan:**
- generalisasi ke 42 window atau ke luar grid;
- semakan semula verdict R5d;
- dakwaan tentang cip.

### R5g.5 Persekitaran dan fixture

- `thrml_simulator`, `remote_simulator` (Modal CPU). Data sintetik sahaja. Larangan sedia ada kekal.
- **Fixture:**
  - pemilih subset menghasilkan tepat 9 window di atas daripada ciri pra-run;
  - liputan dan Clopper–Pearson diuji pada kes yang diketahui;
  - jadual keputusan, termasuk kes kosong, NaN, pendua dan R-hat ∞;
  - keunikan seed;
  - `chain_means` disimpan dan dibandingkan dalam semakan kesetaraan.

## Pindaan 30 — S1 (30 November 2026): benchmark semantik pseudoword berpasangan V4 dengan kesukaran terkawal (keputusan pengguna "Ya, draf benchmark")

> **Status: beku.** Dibekukan oleh commit ini sebelum sebarang kod atau run (keputusan pengguna "Ya, pradaftar dan run"). Verdict P9–P29 dan D23 tidak diubah.

**Latar.**
- **D23** mendapati AUC R4 sebahagian besarnya dikongsi merentas skorer (median Spearman .80; varians skorer 2% daripada varians sasaran). Lima pseudoword yang sama membawa 69–77% isyarat. IB2s − B2 = +.003 [−.014, +.020] pada 15 sasaran.
- **Terra** (`TERRA_D23_REVIEW.md`, `TERRA_SYNTHESIS_HARDWARE_REVIEW.md` §5) dan **Astra** mencadangkan benchmark baharu dengan ciri berikut:
  - sasaran bebas;
  - kesukaran, support dan prevalens dikawal;
  - input, bajet, seed dan penilai dipadankan bagi IB, B2 dan kawalan;
  - estimand berpasangan, ketidakpastian dan kuasa ditetapkan sebelum melihat data.

**Soalan.** Pada pasangan pseudoword baharu dengan kesukaran terkawal, adakah selector Ising IB2 (dari kosong) memisahkan sense lebih baik, sama baik, atau lebih buruk berbanding campuran klasik B2, bila input, bajet dan penilai sama?

Ia ujian **kelebihan model pada benchmark ini**. Ia bukan bukti mekanisme, generalisasi bahasa atau cip.

### S1.1 Data dan sasaran baharu

- **Sumber.** Sama dengan V3b: 540 artikel FIT, dengan split PW-TRAIN/PW-EVAL 270/270 yang sama (`sha256('pseudoword-split-v3b:' + title)`).
  - Holdout dan SemCor tidak dibaca.
  - **Had:** artikel PW-EVAL sudah digunakan dengan sasaran lain dalam R4/P22. Sasaran baharu tidak pernah dinilai, tetapi artikelnya tidak segar.
  - Sumber artikel yang benar-benar baharu, seperti fail WikiText lain, memerlukan semakan status holdout dan keputusan pengguna. Ia **di luar** S1.
- **Calon.** Id 30..1999 dengan bilangan center PW-TRAIN ≥ 200. **Semua perkataan V3 dan V3b dikecualikan**: pasangan, kawalan dan majoriti 90:10.
- **Strata utama: 50:50 sahaja.** Prevalens PW-TRAIN bagi ahli yang lebih kerap ialah 40–60%. Ini memaksimumkan kuasa bagi kontras berpasangan. Strata 70:30 dan 90:10 tidak masuk S1.
- **Kesukaran (ciri pra-model, PW-TRAIN sahaja, sebelum penggabungan):**
  - `d(a, b) = 1 − cos(PPMI context vector a, PPMI context vector b)`, menggunakan vektor yang sama seperti V3b (`ppmi_vectors`);
  - d tinggi bermaksud topik berbeza, iaitu "mudah". d rendah bermaksud "sukar".
- **Pemilihan** (seed 20261130):
  - semua pasangan 50:50 yang sah dibentuk tanpa guna semula perkataan;
  - pasangan itu dibahagi kepada tertil d (mudah, sederhana, sukar);
  - **12 pasangan dicabut bagi setiap tertil**, jadi 36 sasaran.
  - Jika satu tertil mempunyai < 12, semua diambil, dan kuasa sebenar dilapor.
- **Kawalan:** 6 perkataan tunggal dengan label rawak P(0) = .5. Tiada sense sebenar, jadi ia negatif.
- **Kelayakan penilaian:** ≥ 10 kejadian PW-EVAL bagi setiap origin (`MIN_SUPPORT` V3b).
- **Semakan sebelum latihan:**
  - V1: oracle AUC = 1 dan blind = .5;
  - kawalan V2.
- **Tetingkap latihan:** b digabung ke a; 200,000 window PW-TRAIN (seed 20261128, peraturan pw3b).
- **Penilaian:** semua kejadian PW-EVAL sasaran.

### S1.2 Model (input, bajet dan seed dipadankan)

| Model | Peranan | Resipi |
|---|---|---|
| **IB2s** | selector Ising dari kosong | resipi Pindaan 10 (R4 `run_ising_b.py train IB2`) |
| **B2** | campuran klasik (rujukan utama) | resipi Pindaan 9 R4 |
| **B1w** | satu komponen (kawalan, AUC dijangka .5) | resipi R4 |
| **mssg** | PPMI-SVD + k-means (rujukan bukan-energy, deskriptif) | V3b |

- Seed 17/29/43. Data, jadual batch dan bilangan update sama bagi IB2s dan B2.
- Kos latihan dilapor.
- Pelaksanaan di Modal CPU: satu kontena bagi setiap model × seed, dengan semakan kesetaraan tempatan lawan Modal.

### S1.3 Penilaian dan estimand

- **Penilai:** sama dengan R4, iaitu posterior selector, 1 − TV, pasangan bal/aa/bb, 200 permutasi null dan 1000 bootstrap sasaran.
- **Estimand utama:** min atas sasaran 50:50 bagi `Δ = AUC_bal(IB2s) − AUC_bal(B2)`, dengan min tiga seed bagi setiap sasaran.
  - CI95 bootstrap sasaran berpasangan.
  - Margin kesetaraan **±.02** AUC, ditetapkan di sini sebelum data.
- **Kuasa (anggaran pra-data daripada R4):**
  - sisihan piawai IB2s − B2 per sasaran pada R4 ialah .036;
  - dengan n = 36, SE ≈ .006 dan separuh lebar CI ≈ .012;
  - ini cukup untuk membezakan |Δ| ≥ .02 daripada 0, dengan andaian SD serupa.
  - Jika SD sebenar > .06, keputusan dijangka `inconclusive`.

### S1.4 Aturan keputusan (beku; dinilai mengikut susunan)

| # | Keadaan | Verdict |
|---|---|---|
| 0 | V1 atau V2 gagal, < 24 sasaran layak, atau grid/hash/finite gagal | `benchmark_invalid` |
| 1 | B2 **atau** IB2s gagal `primary` (di atas null, definisi R4) | `models_not_above_null` (perbandingan tidak bermakna) |
| 2 | LB95(Δ) > 0 dan min Δ ≥ .02 | `ib_advantage` |
| 3 | UB95(Δ) < 0 dan min Δ ≤ −.02 | `b2_advantage` |
| 4 | Keseluruhan CI dalam [−.02, +.02] | `ib_b2_equivalent` |
| 5 | Selainnya | `ib_b2_inconclusive` |

**Bacaan sekunder (deskriptif, beku):**
- Δ bagi setiap tertil kesukaran. Hipotesis "Ising membantu pada pasangan sukar" disokong secara deskriptif jika Δ_sukar > Δ_mudah dan LB95(Δ_sukar) > 0.
- Persetujuan skorer ala D23 (median Spearman).
- mssg − B2.
- B1w (dijangka .5).
- Kawalan.

Selain `ib_advantage` dan `ib_b2_equivalent`, critic Opus dipanggil (dengan Lean) dan placeholder Terra dibuat.

**Dakwaan yang dibenarkan:** "Pada 36 pasangan pseudoword 50:50 baharu dengan kesukaran terkawal (V4), IB2 dari kosong [mengatasi / setara dengan / kalah kepada] B2 dalam AUC_bal sebanyak Δ [CI]."

**Tidak dibenarkan:**
- generalisasi ke teks sebenar atau SemCor;
- mekanisme;
- cip atau THRML.

S1 ialah tier klasik. Ia dijalankan sebagai rujukan untuk laluan hardware, tetapi tidak mendakwa apa-apa tentang hardware.

### S1.5 Persekitaran, larangan dan leakage

- **Tier:** `classical`, `cpu_gpu_simulator` (tempatan, untuk pembinaan fixture) dan `remote_simulator` (Modal, untuk latihan dan penilaian).
- **Anggaran kos:**
  - latihan 4 model × 3 seed, kira-kira 1–2 min setiap satu;
  - penilaian kira-kira 20 min;
  - kos Modal < $0.30.
- **Larangan leakage:**
  - pemilihan sasaran, kesukaran, prevalens dan kelayakan menggunakan **kiraan PW-TRAIN sahaja**;
  - PW-EVAL dibaca sekali untuk penilaian beku;
  - tiada tuning model atau ambang selepas melihat AUC;
  - SemCor dan holdout tidak disentuh.
- **Fixture sebelum run:**
  - pemilih sasaran mematuhi pengecualian V3 dan V3b, prevalens 40–60%, tertil d dan keunikan perkataan;
  - pembinaan d menggunakan PW-TRAIN sahaja;
  - jadual keputusan, termasuk kes kosong dan NaN;
  - semakan identiti penilai, iaitu penilai baharu menghasilkan semula angka R4 B2/IB2s pada fixture V3b, ≤ 1e-12.

## Pindaan 31 — S1b (30 November 2026): arm B2-d6, ujian kapasiti untuk S1 (keputusan pengguna "uji dedua lah")

> **Status: beku.** Dibekukan oleh commit ini sebelum kod atau run. Pengguna mengarahkan "uji dedua lah", dan arahan itu dianggap sebagai kelulusan pradaftar dan run. **Eksploratori:** sasaran S1 dan hasilnya sudah dilihat. Verdict S1 tidak diubah.

**Latar.** Critic S1 (`S1_CRITIC.md`) mencadangkan H_cap: IB2 lemah pada pasangan mudah kerana kapasiti kontras center (κ 6-dimensi) lebih kecil daripada B2 (t₁ − t₀ 21-dimensi).

**Arm baharu.** B2-d6 ialah campuran klasik K = 2, d = 6 (`sense_mixture_b.init_params(seed, 2000, 2000, 2, 6)`).
- Resipi sama dengan S1: `optimise_portable`, 6000 update, batch 128, Adam .01, clip 5, seed 17/29/43, 200k window pw4 yang sama.
- Latihan di Modal (3 job).

**Penilaian.** `evaluate_targets` S1 dijalankan semula dengan skorer {IB2, B2, B2d6}. Checkpoint IB2 dan B2 S1 dimuat dengan hash disemak. Aliran pasangan, null dan bootstrap sama dengan S1, dan angka IB2/B2 mesti sama dengan S1 (≤ 1e-12).

**Kontras utama:** `E = AUC(B2d6) − AUC(IB2)` pada tertil **mudah** (n = 12), dengan CI bootstrap sasaran.

**Bacaan beku:**

| Keadaan | Bacaan |
|---|---|
| \|min E\| ≤ .02 | `h_cap_supported` |
| min E ≥ .03 dan LB95(E) > 0 | `h_cap_rejected` |
| Selainnya | `h_cap_inconclusive` |

**Deskriptif:**
- B2d6 − IB2 dan B2 − B2d6 bagi setiap tertil dan secara keseluruhan;
- kiraan parameter;
- CE held-out.

Tiada critic wajib, kerana kajian ini eksploratori. Larangan sedia ada kekal.

## Pindaan 32 — Z1G (30 November 2026): fixture gadget auxiliary IB2 pada topologi Z1, k ≤ 2 (keputusan pengguna "uji dedua lah")

> **Status: beku.** Dibekukan oleh commit ini sebelum kod atau run. Pengguna mengarahkan "uji dedua lah", dan arahan itu dianggap sebagai kelulusan pradaftar dan run. Verdict R5–R5g dan S1 tidak diubah.

**Latar.** `Z1_CLAIMS_CHECK.md` mengesahkan dua perkara:
- graf R5 (K7) tidak boleh dipasang terus pada Z1;
- gadget auxiliary mengekalkan taburan logik dengan tepat, dan penempatan kombinatorik wujud bagi k = 1 dan k = 2.

Terra (`TERRA_S1_REVIEW.md` §6) mencadangkan fixture gadget kecil untuk menguji perwakilan dan pensampelan dalam simulator yang mematuhi graf sasaran.

**Window (6, beku):**
- toy R5 dengan k = 2: window 0, 1, 2 (`R.toy()`);
- grid R5c dengan k = 2: indeks 0 (mudah), 12 (mudah) dan 38 (W\*, keras).

**Graf gadget.**
- Bagi setiap window, setiap tepi daun–daun J digantikan dengan spin bantu t, menggunakan gandingan a = ½ arcosh(e^{2|J|}) ke x dan sign(J)·a ke y. Tepi h–daun, bias daun dan bias h (dengan Δ_w klasik) tidak berubah.
- Hasilnya 43 spin dan 72 tepi.
- **Dua warna:** {h, semua t} dan {semua daun}.

### Z1G.1 Ujian

1. **Penempatan (sijil).** Koordinat dicari dengan prosedur deterministik `Z1_CLAIMS_CHECK.md` §3: h pada (0, 0), jiran disusun secara leksikografi, dan padanan augmentasi. Semakan:
   - setiap tepi logik gadget ialah offset Z1 yang sah;
   - semua tapak berbeza;
   - dua warna sepadan dengan pariti tapak.

   Senarai tepi fizikal tambahan antara tapak yang dipakai dilaporkan; tepi ini mesti J = 0.
2. **Exact.** Spin bantu dimarginalkan secara analitik, dan semua 2^13 keadaan logik dienumerasi. Dibandingkan dengan oracle IB2 asal:
   - TV taburan bersama logik;
   - P(h = +1);
   - O2 bagi setiap cue.

   Had: ≤ 1e-10.
3. **Pensampelan THRML.** Graf gadget disampel dengan **block Gibbs 2-warna**, iaitu jadual native Z1. Graf asal disampel dengan 7 blok (R5) sebagai baseline. Kedua-duanya:
   - C = 32 rantai, 1000 warm-up, 2000 × 2 sapuan (sama dengan R5), `hinton_init`;
   - P(h = +1), R-hat, ESS dan bendera degenerasi.

   Kedua-dua graf dibandingkan dengan exact.
4. **Julat.** Max |a| dan max |bias|, dilaporkan.

### Z1G.2 Aturan keputusan (beku; dinilai mengikut susunan)

| # | Keadaan | Verdict |
|---|---|---|
| 0 | Sijil penempatan gagal bagi mana-mana window | `gadget_not_placeable` |
| 1 | Exact > 1e-10 bagi mana-mana window | `gadget_not_exact` |
| 2 | Mana-mana window gadget bertumpu (R-hat ≤ 1.05, ESS ≥ 400, tidak degenerate) tetapi \|z\| > 4 | `gadget_sampling_mismatch` |
| 3 | Semua 6 window gadget bertumpu dan \|z\| ≤ 4 | `gadget_exact_and_mixes` |
| 4 | Selainnya | `gadget_exact_mixing_limited` |

Bagi verdict 4, bilangan window yang bertumpu dilaporkan. Window toy κ kuat dijangka tidak bercampur, sama seperti R5; PT pada gadget ialah langkah berasingan.

Critic Opus (dengan Lean) dipanggil bagi verdict 0, 1 dan 2.

**Dakwaan yang dibenarkan:** "Gadget IB2 k ≤ 2 boleh ditempatkan secara kombinatorik pada offset Z1 yang diterbitkan, mengekalkan taburan logik dengan tepat, dan [bercampur / tidak bercampur] di bawah block Gibbs 2-warna dalam simulator THRML."

**Tidak dibenarkan:**
- kebolehlaksanaan pada cip;
- julat atau ketepatan J sebenar;
- kebolehprograman setiap tepi;
- kelajuan atau tenaga.

**Persekitaran:**
- `thrml_simulator`;
- penempatan dan exact di CPU tempatan;
- sampling di Modal CPU (12 job), ditambah semakan kesetaraan tempatan lawan Modal; kos < $0.05;
- data sintetik sahaja.

## Pindaan 33 — Z1G-PT (30 November 2026): parallel tempering atas graf gadget Z1 (keputusan pengguna "Draf PT atas gadget"; "Ya, pradaftar dan run")

> **Status: beku.** Dibekukan oleh commit ini sebelum kod atau run. Pengguna meluluskan "Ya, pradaftar dan run". Verdict R5–R5g, S1, S1b dan Z1G tidak diubah.

**Latar.** Z1G (Pindaan 32) memberi `gadget_exact_mixing_limited`. Gadget 2-warna tepat dan bercampur pada grid0 dan grid12, tetapi gagal pada toy0–2 dan W\* (grid38), sama seperti graf asal 7-blok. Pada graf asal, PT (R5b/R5d) membaiki pencampuran. Soalan Z1G-PT: adakah PT yang sama berfungsi atas graf gadget 2-warna, dan bolehkah ia dibuat **tanpa menulis keadaan penuh**? `Z1_CLAIMS_CHECK.md` hanya menemui readout, coupling flashing dan clamping pada Z1, bukan full-state write.

**Ladder.** Sama dengan R5b: κ_s ∈ {1, .7, .5, .35, .25}, dengan Δ_s dikira semula bagi setiap replika (`run_r5b_pt.ladder`). Bagi setiap rung, gadget dibina daripada mapping rung itu.

**Fakta struktur** (diperiksa sebagai fixture, dan dibuktikan dalam Lean):
- Gandingan bantu a hanya bergantung pada J daun–daun (`internal`), yang tidak bergantung pada κ. Jadi a dan semua tepi bantu sama pada setiap rung.
- Akibatnya, dalam nisbah swap E_i(x) + E_j(y) − E_i(y) − E_j(x), sebutan bantu terbatal. Keputusan swap hanya memerlukan readout h dan daun (1 + 6k spin), bukan spin bantu.

**Dua arm PT atas gadget:**

| Arm | Swap | Keperluan perkakasan (inferens) |
|---|---|---|
| `pt_state` | keadaan replika ditukar (seperti R5b) | full-state write |
| `pt_label` | **label suhu** ditukar: replika fizikal kekal, set gandingan (κ_s, Δ_s) diprogram semula | readout + coupling flashing sahaja |

Bagi kedua-dua arm:
- Swap DEO pada host, dengan tenaga penuh (atau tenaga logik, yang terbukti sama).
- Readout daripada replika yang memegang κ = 1.
- Jadual R5b: C = 32 ensemble, `WARM_SEG` 500, `N_SEG` 2000, 2 sapuan setiap segmen, Gibbs 2-warna dalam setiap replika.
- **Baseline:** `pt_orig`, iaitu PT R5b atas graf asal 7-blok dengan jadual yang sama.

### Z1P.1 Fixture (tempatan)

1. **Invarian bantu:** set (a, sign·a) sama merentas 5 rung bagi 6 window, ≤ 1e-12.
2. **Swap logik = swap penuh:** bagi 1000 pasangan keadaan rawak, |ΔE_full − ΔE_logical| ≤ 1e-12.
3. **Kesetaraan pelaksanaan state/label:** kunci RNG Gibbs disambung kepada *indeks suhu* (bukan slot fizikal), dan uniform swap dikongsi. Maka `pt_state` dan `pt_label` mesti memberi trajektori cold yang **sama secara bit** pada toy0 dengan jadual pendek.
4. **Lean** `theory/Z1GptSwap.lean`: jika E_s(x) = L_s(x) + A(x), dengan A tidak bergantung pada s, maka nisbah swap hanya bergantung pada L.

### Z1P.2 Run

- 6 window Z1G: toy0–2 dan grid 0/12/38.
- 3 arm × 6 window = 18 job Modal CPU, ditambah semakan kesetaraan tempatan lawan Modal (1 job).
- Statistik pada cold readout P(h = +1): `stats_fc` R5b (R-hat, ESS, degenerate), dan z terhadap oracle exact.
- Dilaporkan juga: kadar terima swap bagi setiap pasangan rung, round trips (`RoundTrips`), dan bilangan pengaturcaraan semula gandingan bagi `pt_label`.

### Z1P.3 Aturan keputusan (beku; dinilai mengikut susunan)

| # | Keadaan | Verdict |
|---|---|---|
| 0 | Fixture 1–4 gagal | `gadget_pt_not_valid` |
| 1 | Mana-mana window `pt_state` atau `pt_label` bertumpu (R-hat ≤ 1.05, ESS ≥ 400, tidak degenerate) tetapi \|z\| > 4 | `gadget_pt_mismatch` |
| 2 | Semua 6 window bertumpu dengan \|z\| ≤ 4 bagi **kedua-dua** arm gadget | `gadget_pt_mixes` |
| 3 | Selainnya | `gadget_pt_partial` (lapor bilangan bertumpu bagi setiap arm, berbanding `pt_orig`) |

Critic Opus (dengan Lean) dipanggil bagi verdict 0, 1 dan 3. Terra menyemak.

**Dakwaan yang dibenarkan:** "Dalam simulator THRML, PT dengan swap label suhu atas gadget Z1 2-warna [bercampur / tidak] pada window IB2 k = 2, dan memerlukan hanya readout spin logik dan pengaturcaraan semula gandingan, tanpa penulisan keadaan."

**Tidak dibenarkan:**
- kos masa atau tenaga flashing pada cip;
- dakwaan bahawa Z1 menyokong swap berulang secara praktikal;
- kelajuan;
- sebarang ukuran cip.

**Persekitaran:**
- `thrml_simulator`;
- fixture di CPU tempatan; run di Modal CPU (19 job), anggaran kos < $0.15;
- data sintetik dan checkpoint R5c sahaja;
- tiada SemCor, holdout, Extropic atau perkakasan.

## Pindaan 34 — Z1G-W (30 November 2026): tampalan fail-closed dan replikasi W* berpasangan untuk gadget PT (keputusan pengguna: "gabung cadangan tera dan opus... lpastu pradaftar dan run")

> **Status: beku.** Dibekukan oleh commit ini sebelum kod atau run. Pindaan ini menggabungkan cadangan Terra (`TERRA_Z1GPT_REVIEW.md` §6) dan critic Opus (`Z1GPT_CRITIC.md` §4). Verdict P33 `gadget_pt_partial` tidak diubah.

### Z1W.1 Tampalan kod (sebelum run)

1. **`run_z1gpt.run_job`:** jika SE = 0 atau tidak finite, z = NaN (bukan 0), dan baris itu tidak boleh dikira bertumpu.
2. **`run_z1gpt.decide_rule`:**
   - baris (window, arm) mesti unik dan lengkap;
   - semua z dan statistik mesti finite.

   Jika tidak, hasilnya ialah `gadget_pt_not_valid`. Rule yang ditampal dijalankan semula ke atas 18 baris P33 sebagai semakan regresi, dan mesti memberi `gadget_pt_partial`.
3. **`pt_gadget` mod label:** assertion pada setiap langkah bahawa setiap baris `temp_of` ialah permutasi lengkap.
4. **Status Lean** disemak secara automatik: exit code `lake env lean` bagi `Z1GptSwap.lean` dan `Z1GptCritic.lean`.

### Z1W.2 Reka bentuk run

- **Window:** W\* sahaja (`grid38:20261224:pure:c10:k2`).
- **Arm:** `pt_state` gadget dan `pt_orig`. `pt_label` digugurkan kerana ia identiti bitwise, bukan replikat.
- **Seed:** 3 seed bebas setiap arm, s ∈ {1, 2, 3}. Kunci JAX `fold_in(key(34), s)` dilipat dengan indeks arm; RNG swap `SeedSequence([34, s, arm])`. Seed P33 tidak diguna semula.
- **Jadual:** ladder R5b {1, .7, .5, .35, .25} dengan Δ_s, C = 32, `WARM_SEG` 500, **`N_SEG` 8000**, 2 sapuan setiap segmen. Cutoff R-hat ≤ 1.05 dan ESS ≥ 400 tidak diubah.
- **Simpan** bagi setiap job:
  - trace cold h penuh (32 × 8000, dipek) dengan SHA-256;
  - `chain_means`, flip h setiap rantai;
  - kadar terima swap dan round trip.

  Semua disimpan sebagai artifak MLflow dan dalam `.z1gw_traces.npz`.
- **Statistik:**
  - `stats_fc` R5b;
  - z terhadap oracle exact;
  - τ = C·N/ESS (dalam segmen).
  - **Rantai outlier:** z_c = (m_c − p)/√(p(1−p)·τ/N), dengan p = oracle dan τ daripada (arm, seed) itu. Outlier jika |z_c| > 4.
- **Kesetaraan Modal:** satu job pendek (`N_SEG` 200) dijalankan tempatan dan di Modal; `chain_means` mesti sama tepat.

### Z1W.3 Aturan keputusan (beku; dinilai mengikut susunan)

| # | Keadaan | Verdict |
|---|---|---|
| 0 | Tampalan, regresi P33, Lean, kesetaraan Modal atau semakan fail-closed (6 baris unik, finite, SE > 0) gagal | `wrep_invalid` |
| 1 | Mana-mana seed `pt_orig` tidak bertumpu, atau \|z\| > 4 | `wrep_control_failed` |
| 2 | Mana-mana seed gadget bertumpu (R-hat ≤ 1.05, ESS ≥ 400, tidak degenerate) tetapi \|z\| > 4 | `wrep_bias` |
| 3 | Semua 3 seed gadget bertumpu dengan \|z\| ≤ 4, dan median τ_gadget/τ_orig ∈ [2, 8] | `wrep_h_slow` |
| 4 | Semua 3 seed gadget bertumpu dengan \|z\| ≤ 4, dan median nisbah < 2 | `wrep_gadget_comparable` |
| 5 | Mana-mana seed gadget tidak bertumpu **dan** mempunyai ≥ 1 rantai outlier | `wrep_h_trap` |
| 6 | Selainnya | `wrep_inconclusive` |

Critic Opus (dengan Lean) dipanggil bagi verdict 0, 1, 2, 5 dan 6.

**Dakwaan yang dibenarkan:** "Pada W\*, dalam simulator THRML, gadget PT [bertumpu dengan τ sekian kali graf asal / mempunyai rantai terperangkap / ...]."

**Tidak dibenarkan:**
- kos flashing;
- kebolehlaksanaan pada cip;
- generalisasi kepada window lain.

**Persekitaran:**
- `thrml_simulator`;
- tampalan dan fixture di CPU tempatan; run di Modal CPU (6 job dan 1 job kesetaraan), anggaran kos < $0.05;
- data sintetik dan checkpoint R5c sahaja;
- tiada SemCor, holdout, Extropic atau perkakasan.

## Pindaan 35 — G1 (30 November 2026): fixture exact tempatan untuk loss dan gradien IB2 serta posterior gadget (keputusan pengguna "Ya, draf dan run G1")

> **Status: beku.** Dibekukan oleh commit ini sebelum kod atau run. Gate G1 ini mengikut `TERRA_TRAINING_APPROACH_REVIEW.md` §4 dan §8. Ia hanya tempatan, menggunakan data sintetik, dan tidak memilih dataset atau bajet.

**Matematik yang diuji.** Bagi window (w, S) dan cue yang ditahan j, takrifkan:
- f_S(h) = log ρ_w(h) + Σ_{i∈S} log p_θ(c_i | w, h)
- A_S = log Σ_h exp f_S(h)
- loss ℓ_j = A_{S\j} − A_S (sama dengan `per_position_loss`)
- ∇ℓ_j = E_{r_{S\j}}[∇f_{S\j}] − E_{r_S}[∇f_S], dengan r_S = softmax_h f_S

∇f merangkumi normaliser emisi log Z_w(h), yang dikira di host. Hanya r_S dan r_{S\j} perlu disampel, dan kedua-duanya ialah marginal h bagi graf gadget, dengan k = |S| dan k = |S| − 1.

**Fixture beku:**
- **Parameter:**
  - toy R5 (`R.toy()`);
  - 2 gangguan rawak toy, dengan SeedSequence([35, s]), s ∈ {1, 2}: semua parameter + 0.3·N(0,1), dan κ × 2;
  - checkpoint R5c grid 0 dan 38 (W\*).
- **Window:** setiap set parameter digabungkan dengan setiap window k = 2 berikut:
  - toy window 0, 1, 2;
  - grid: (center, cues) window grid itu sendiri.
- **Loss:** `IBm.make_functions()['loss']` bagi satu window, iaitu purata ℓ_j atas j.

### G1.1 Semakan (float64)

1. **Formula dua posterior:** autodiff ∇loss lawan formula dua posterior (r exact daripada softmax f).
   - Had: max |beza| ≤ 1e-10 · max(1, ‖∇‖∞).
2. **Finite difference:** 5 arah rawak d (SeedSequence([35, 99])), beza tengah dengan langkah 1e-5, lawan ∇·d.
   - Had: ≤ 1e-7 · max(1, |∇·d|).
3. **Posterior gadget:** P(h = +1) daripada graf gadget (spin bantu dimarginalkan, 2^{1+6k} keadaan dienumerasi; `run_z1g.p_h`), lawan r_S bagi S penuh (k = 2) dan setiap S\j (k = 1).
   - Had: ≤ 1e-10.
4. **Gradien dengan posterior gadget:** formula dua posterior dengan r_S dan r_{S\j} diambil daripada gadget, lawan autodiff.
   - Had: ≤ 1e-10 · max(1, ‖∇‖∞).
5. **J = 0 dan ±ε:** pada toy window 0, J daun–daun pertama bagi cue pertama ditetapkan kepada J ∈ {0, ±1e-8, ±1e-3}, melalui internal = atanh(J/2).
   - Semakan 3 diulang, dengan had 1e-10.
   - Derivatif loss terhadap internal itu juga diuji (FD lawan autodiff, langkah 1e-6, had 1e-7).
   - a(J) dan |da/dJ| dilaporkan; da/dJ singular pada J = 0. Latihan berlaku dalam parameter logik, jadi singulariti ini tidak masuk gradien.
6. **Oracle IID:** h diambil tepat daripada r (Bernoulli, M = 20,000 cabutan bagi setiap posterior), dan anggaran Monte Carlo bagi ∇loss·d dibuat atas 5 arah. Tujuannya menunjukkan bahawa penganggar linear dalam posterior adalah tidak bias apabila sampel exact.
   - Had: semua |z| ≤ 4, dengan z = (anggaran − exact)/MCSE.

**Lean** `theory/G1Grad.lean`: bagi f, g yang boleh dibezakan, derivatif log(e^f + e^g) ialah (e^f f′ + e^g g′)/(e^f + e^g). Inilah identiti dua posterior bagi satu A.

### G1.2 Aturan keputusan (beku)

| Keadaan | Verdict |
|---|---|
| Semua semakan 1–6 lulus dan Lean exit 0 | `g1_pass` |
| Selainnya (semakan yang gagal disenaraikan) | `g1_fail` |

Critic Opus (dengan Lean) dipanggil bagi `g1_fail`.

**Dakwaan yang dibenarkan:** "Pada fixture sintetik k ≤ 2, gradien loss IB2 sama dengan formula dua posterior, dan posterior yang diperlukan ialah tepat marginal h graf gadget. Penganggar dengan sampel exact tidak bias."

**Tidak dibenarkan:**
- dakwaan tentang gradien PT terhingga (itu G3);
- latihan;
- dataset;
- extro-sim;
- cip.

**Persekitaran:** classical reference, CPU tempatan sahaja, MLflow `g1-fixture`. Tiada SemCor, holdout, Modal, extro-sim atau perkakasan.

## Pindaan 36 — G2 (30 November 2026): parity lokal lawan Modal dan pilot mixing atas data sintetik (keputusan pengguna "Draf G2 dan G3"; "Pradaftar dan run")

> **Status: beku.** Dibekukan oleh commit ini sebelum kod atau run, selepas kelulusan pengguna ("Pradaftar dan run").
> Rujukan:
> - `TERRA_TRAINING_APPROACH_REVIEW.md` §4 (G2).
> - `TRAINING_DECISIONS_2026-11-30.md`: extro-sim belum dibenarkan, jadi G2 ditakrif semula sebagai parity **lokal lawan Modal**. Siling bajet ialah USD 5.
>
> Tier: THRML simulator pada CPU tempatan dan pada Modal (`remote_simulator`). Bukan extro-sim, bukan cip.

**Data.**
- 11 window fixture G1 (sintetik).
- Minibatch G3 (Pindaan 37): 16 window k = 2 daripada `generate17(20261221, 'mixed')`, membaca kunci `train_*` sahaja.
  - Kunci `eval_*` hanya dijana dalam memori oleh generator dan masuk ke `data_hash` untuk mengesahkan identiti checkpoint (amalan sedia ada sejak S1/R5). Nilainya tidak digunakan.
- θ0 = checkpoint P21 (`loo_warm`, g 20261221, `mixed`, seed 17). Dimuat dengan `run_ising_b_warm.load` beserta semakan hash checkpoint.
- Tiada teks, SemCor atau holdout.

### G2.1 Semakan

1. **Persekitaran**
   - Versi pakej Modal = pin = versi tempatan: jax/jaxlib 0.12.0.1, numpy 2.5.4, optax 0.2.9, thrml 0.1.4, equinox 0.13.8, jaxtyping 0.3.11, scipy 1.18.1.
   - sha256 setiap fail sumber yang dihantar (`word_energy/` dan skrip `scripts/run_*` yang digunakan) sama antara lokal dan remote.
   - Versi Python dan platform direkod.
2. **Parity deterministik host (float64)**
   - Bagi 27 window (11 G1 + 16 minibatch), kira di lokal dan di Modal:
     - log Z_w(h);
     - `R.mapping` (b, J);
     - gadget (b_g, J_g);
     - p_h exact bagi S (k = 2) dan setiap S\j (k = 1);
     - loss;
     - ∇loss autodiff.
   - Had: max |lokal − remote| ≤ 1e-12 · max(1, |x|).
3. **Gadget k = 1 (lokal)**
   - Sijil penempatan `Z.certificate(Z.place(1), 1)` lulus.
   - TV exact (enumerasi, `Z.exact_compare`) antara gadget dan graf logik ≤ 1e-12, pada 16 posterior k = 1 dalam minibatch.
   - G1 sudah menyemak p_h untuk k = 1. Semakan ini menambah sijil penempatan dan TV untuk graf yang benar-benar disampel.
4. **Parity sampler bitwise**
   - Tetapan: 3 window minibatch pertama, `pt_state`, n = 200, warm = 5, kunci SeedSequence([36, i]).
   - sha256 jejak h sejuk mesti sama antara lokal dan Modal.
5. **Pilot mixing (Modal)**
   - 16 window × 3 posterior (S, S\1, S\2) = 48 job.
   - Gadget `pt_state`, seed 0 (tidak digunakan dalam G3), warm 500, N_SEG 4000, C = 32, tangga κ {1, .7, .5, .35, .25}.
   - Setiap posterior mesti:
     - `converged`: R-hat ≤ 1.05, ESS ≥ 400, tidak degenerate;
     - |z| ≤ 4 lawan p_h exact.
   - Fail-closed (Pindaan 34): jika baris tak lengkap, ada pendua, NaN atau SE = 0, semakan ini gagal.
   - Dilaporkan: τ, ESS dan max |z|.

### G2.2 Aturan keputusan (beku)

| Keadaan | Verdict |
|---|---|
| Semakan 1–5 lulus | `g2_pass` |
| Selainnya (semakan yang gagal disenaraikan) | `g2_fail` |

Jika verdict ialah `g2_fail`, G3 tidak dijalankan dan critic Opus (dengan Lean) dipanggil.

**Dakwaan dibenarkan:** "Kod host dan sampler gadget memberi hasil yang sama di lokal dan di Modal. Pada θ0 dan minibatch sintetik ini, gadget PT N_SEG 4000 mencapai mixing yang ditetapkan."

**Tidak dibenarkan:** dakwaan tentang extro-sim, cip atau latihan.

**Kos anggaran**
- Lebih kurang 50 job × ≤ 45 s × 1 core, 2 GiB, iaitu ≈ 2,300 core-s.
- ≈ USD 0.04 pada kadar asas, ≈ USD 0.12 pada kadar 3×.
- MLflow: run `g2-parity`.

## Pindaan 37 — G3 (30 November 2026): gradien dan pembelajaran (exact, oracle IID, gadget PT) pada minibatch yang sama

> **Status: beku** (commit yang sama dengan Pindaan 36). G3 hanya dijalankan jika G2 = `g2_pass`.
> Rujukan: `TERRA_TRAINING_APPROACH_REVIEW.md` §4 (G3; Astra, disemak Terra).
>
> Tier: classical reference (exact, oracle IID) dan THRML simulator di Modal (gadget). Bukan extro-sim, bukan cip.

**Reka bentuk hibrid**
- Host mengira emisi, log Z_w(h), ∇f dan Adam.
- Sampler hanya menganggar r_S(h = +1) dan r_{S\j}(h = +1).
- Gradien minibatch:
  ĝ = (1/B) Σ_windows (1/k) Σ_j [ Σ_h r̂_{S\j}(h) ∇f_{S\j}(h) − Σ_h r̂_S(h) ∇f_S(h) ], dengan B = 16 dan k = 2.
- Oleh sebab h binari, ĝ − g = (1/B) Σ (±koef)(r̂ − r)(∇f(+1) − ∇f(−1)). Ralat gradien adalah linear dalam ralat posterior, jadi MCSE gradien boleh dipropagasi terus daripada SE setiap posterior.

**Minibatch beku**
- 16 window dengan `train_k` = 2, dicabut tanpa ganti daripada 13,964 window k = 2 dalam `train_*` bagi `generate17(20261221, 'mixed')`.
- Cabutan guna `np.random.default_rng(SeedSequence([37, 1]))`.
- Minibatch yang sama digunakan untuk semua lengan dan semua langkah.

**Lengan**
- **exact:** r = softmax f.
- **iid:** M = 1000 cabutan Bernoulli bagi setiap posterior; seed 1, 2, 3.
- **gadget:** `pt_state`, warm 500, N_SEG 4000, C = 32; kunci fold_in(fold_in(key(37), seed), indeks posterior); seed 1, 2, 3.

**Optimiser:** Adam (optax 0.2.9), lr 1e-2, T = 5 langkah, bermula dari θ0 (checkpoint P21, sama seperti G2).

### G3.1 Audit gradien pada checkpoint trajektori exact

Trajektori exact θ_0, …, θ_5 dikira dahulu. Pada setiap θ_t (6 checkpoint), lengan gadget seed 1 dan lengan iid seed 1 masing-masing menganggar ĝ.

1. **Posterior:** setiap posterior gadget mesti `converged` dan |z| ≤ 4 lawan exact.
2. **Ketakbiasan gradien:**
   - z_d = (ĝ − g)·d / MCSE_d.
   - MCSE_d dipropagasi daripada SE posterior: berasaskan ESS bagi gadget, binomial bagi iid.
   - d ∈ {g/‖g‖} ∪ {5 arah unit rawak, SeedSequence([37, 99])}.
   - Semua |z_d| mesti ≤ 4.
3. **Arah:**
   - Jika ‖g‖ ≥ 1e-3 (lantai norma), cos(ĝ_gadget, g) mesti ≥ 0.9.
   - Ralat relatif ‖ĝ − g‖ / max(‖g‖, 1e-3) dilaporkan bagi gadget dan iid.
   - Di bawah lantai norma, hanya z_d yang dinilai.

### G3.2 Pembelajaran (trajektori berpasangan)

- Setiap lengan menjalankan trajektorinya sendiri sebanyak 5 langkah dari θ0: exact sekali, iid × 3 seed, gadget × 3 seed.
- Loss minibatch exact L(θ) dinilai pada setiap θ.
- Bagi gadget, setiap langkah memerlukan 48 posterior baharu pada θ trajektori gadget itu sendiri. Semakan G3.1 no. 1 diulang pada setiap posterior tersebut.
- ΔL = L(θ_5) − L(θ_0).
- Lulus jika, bagi setiap seed gadget:
  - L(θ_5^gad) < L(θ_0); dan
  - |ΔL_gad − ΔL_exact| ≤ 0.1·|ΔL_exact| + 3·sd(ΔL_iid), dengan sd diambil atas 3 seed iid.
- Jika ΔL_exact ≥ 0, verdict ialah `g3_invalid`: tetapan lr dan T tidak menguji pembelajaran. lr tidak ditala semula dalam pindaan ini.

**Lean** `theory/G3Linear.lean`
- Pernyataan: bagi r, r̂ dengan r_0 + r_1 = 1 = r̂_0 + r̂_1, Σ_z r̂_z v_z − Σ_z r_z v_z = (r̂_0 − r_0)(v_0 − v_1).
- Ini asas propagasi MCSE di atas. Ia tidak membuktikan mixing atau ketakbiasan PT.

**Integriti:** setiap baris mesti unik dan lengkap mengikut (checkpoint/langkah, lengan, seed, posterior). Nilai z, SE, R-hat dan ESS mesti terhingga, dan SE > 0. Jika tidak, verdict ialah `g3_invalid`.

### G3.3 Aturan keputusan (beku; diperiksa mengikut urutan)

| Keadaan | Verdict |
|---|---|
| G2 ≠ `g2_pass`, Lean gagal, integriti gagal, atau ΔL_exact ≥ 0 | `g3_invalid` |
| Ada posterior gadget yang tidak `converged` | `g3_mixing_fail` |
| Semua converged, tetapi ada \|z\| > 4 (posterior atau z_d) | `g3_bias` |
| Semakan G3.2 gagal | `g3_learning_fail` |
| G3.2 lulus, tetapi cos < 0.9 pada mana-mana checkpoint di atas lantai norma | `g3_noisy` |
| Semua lulus | `g3_pass` |

- Selain `g3_pass`, critic Opus (dengan Lean) dipanggil.
- Jika sampel gagal, fallback ialah latihan exact klasik yang dilabel jujur sebagai classical. Fallback ini memerlukan kelulusan berasingan.

**Dakwaan dibenarkan (`g3_pass`):** "Pada checkpoint P21 dan satu minibatch sintetik k = 2, gradien IB2 yang dianggar dengan gadget PT di Modal adalah tidak bias dalam had MCSE, dan 5 langkah Adam menurunkan loss exact setara dengan gradien exact."

**Tidak dibenarkan:** latihan penuh, generalisasi, k > 2, WikiText-2, extro-sim, cip, kelajuan.

**Kos anggaran**
- Audit: 6 × 48 = 288 job.
- Trajektori gadget: 3 × 5 × 48 = 720 job.
- Jumlah ≈ 1,008 job × ≤ 45 s ≈ 45,000 core-s (1 core, 2 GiB).
- ≈ USD 0.79 pada kadar asas, ≈ USD 2.40 pada kadar 3×.

**Pengawal kos**
- Jumlah core-s dikira semasa run.
- Run dihentikan jika anggaran kumulatif G2 + G3 pada kadar 3× melepasi USD 4.00, supaya baki siling USD 5 dijaga.
- Lengan exact dan iid dijalankan secara lokal.
- MLflow: run `g3-gradient`, dengan tag `execution_tier` bagi setiap lengan.

## Pindaan 38 — P38 (30 November 2026): pilot latihan hibrid IB2 atas WikiText-2 FIT (pw2), keputusan pengguna "Draf pilot WikiText-2"; "Pradaftar dan run"

Asas: keputusan pengguna dalam `TRAINING_DECISIONS_2026-11-30.md`, iaitu WikiText-2 FIT (train sahaja), HF private, dan Modal ≤ USD 5. G2 `g2_pass` (`fc5ce38`) dan G3 `g3_pass` (`5bb8566`).

### 1. Soalan

[Inferens] Ada dua soalan, dan kedua-duanya tidak menyentuh semantik.

- **(A)** Bila posterior IB2 dianggar dengan gadget PT dalam THRML simulator, adakah gradien dan latihan pendek mengikut latihan exact pada **data sebenar**, iaitu window WikiText-2 FIT dengan vocabulary 2,000 dan checkpoint yang dilatih, bukan data sintetik P21?
- **(B)** Pada split dan evaluator pembangunan yang sama, di mana kedudukan IB2-exact berbanding B2, B2-d6 dan B1w (cue-blind)? Jawapan (B) adalah deskriptif.

Pilot ini **tidak** menilai nilai semantik. PW-EVAL, holdout, GATE dan EVAL tidak disentuh. Data FIT pernah dibaca dalam kerja terdahulu, jadi ia data pembangunan, bukan penilaian bebas.

### 2. Data

1. Sumber data ialah artifact `dataset/v4_windows.npz` daripada run MLflow `s1-v4-fixture`. Pemuat baharu **hanya membaca kunci `pw4_center` dan `pw4_cues`**, kemudian menyemak hash setiap satu dengan `fixture.json`.
   - Kunci `eval_*` tidak dimuatkan langsung. Pemuat S1, `_load_fixture`, memuatkan `eval_*` juga, jadi ia **tidak** digunakan.
2. [Ukur] Taburan cue dalam pw4 (200,000 window): 6,248 window ada 2 cue, 14,138 ada 3 cue, dan 179,614 ada 4 cue.
   - Gadget hanya disahkan untuk k ≤ 2 (G2/G3), jadi P38 membina set **pw2**: `center` dengan dua slot cue pertama, `cues[:, :2]`.
   - Semua window mempunyai sekurang-kurangnya 2 cue, jadi tiada window dibuang.
   - Konsekuensinya, objektif P38 **berbeza** daripada S1 (4 cue). Semua lengan dilatih semula atas pw2.
3. Pecahan menggunakan `SeedSequence([38, 0])`, dengan permutasi indeks window:
   - **FIT-train**: 190,000 window;
   - **FIT-dev**: 10,000 window.

   Window daripada artikel yang sama boleh jatuh ke kedua-dua bahagian, kerana npz tidak menyimpan id artikel. Oleh itu FIT-dev **bukan** penilaian bebas, dan ini dilabel dengan jelas.

### 3. Lengan

| Lengan | Tier | Latihan |
|---|---|---|
| IB2-exact, B2, B2-d6, B1w | classical (Modal CPU) | Gelung S1 yang dibekukan, `optimise_portable`: Adam .01, clip 5, 6,000 update, batch 128, atas FIT-train. Seed 17, 29, 43. |
| IB2-start | classical | Sama seperti IB2-exact tetapi `updates=500`. Ia menjadi titik mula θ_s bagi setiap seed. |
| IB2-hibrid | thrml_simulator (Modal CPU) | Mula dari θ_s dengan Adam baharu (lr 1e-2, tanpa clip, seperti G3). Ada T = 16 langkah, setiap langkah satu minibatch B = 16 window FIT-train, dipilih dengan `SeedSequence([38, seed, t])`. Posterior r(h = +1) diperoleh daripada gadget `pt_state`. |
| IB2-exact-twin | classical (lokal) | Sama seperti hibrid, dengan minibatch dan keadaan Adam yang sama, tetapi menggunakan posterior exact. |
| IB2-iid | classical (lokal) | Sama seperti hibrid, tetapi posterior daripada oracle IID dengan M = 1,000, seperti G3. Ia memberi skala hingar rujukan. |

[Inferens] Kenapa hibrid hanya 16 langkah:
- Latihan penuh memerlukan 6,000 × 128 × 3 ≈ 2.3 juta posterior. Pada kira-kira 12–18 s setiap posterior, itu beribu kali melebihi bajet.
- Kenapa mula di update 500: pada titik itu loss masih bergerak dengan jelas (sejarah S1: 7.6 → 6.9 sepanjang 6,000 update). Jadi ΔL dalam 16 langkah boleh diukur. Bermula dari checkpoint yang sudah converge akan memberi ΔL yang hampir sifar dan ujian yang lemah.

### 4. Sampler

- Gadget `pt_state` dengan κ-ladder {1, .7, .5, .35, .25} dan C = 32, sama seperti G2/G3.
- **Panjang chain dikurangkan kepada warm 200 dan N_SEG 1,000**, berbanding 500 dan 4,000 dalam G3.
  - [Ukur] Asas: dalam G3, τ mempunyai median 1.3 dan maksimum 14.6 atas 1,008 posterior. Pada N_SEG 1,000 jangkaan ESS ≥ 32 × 1,000 / 15 ≈ 2,100, iaitu jauh di atas `ESS_MIN` 400.
  - [Inferens] Tetapi G3 menggunakan P21 sintetik. Window sebenar mungkin lebih sukar. Sebab itu ada gate mixing di langkah pertama (§6), dan peraturan `converged` (R-hat ≤ 1.05, ESS ≥ 400) tidak dilonggarkan.
- Kunci: `key(38)` di-fold dengan `(seed, t, pi)`, dan `rng` ialah `SeedSequence([38, seed, t, pi])`. Untuk window i dalam minibatch, pi = 3i + j, dengan j = 0 untuk S, 1 untuk S\1, dan 2 untuk S\2.

### 5. Fixture lokal (sebelum Modal; semuanya mesti lulus)

1. **F1, data:** hash `pw4_*` sama; hash pw2 dan pecahan direkod; pemuat tidak membuka sebarang kunci `eval_*`. Ada ujian yang gagal jika kunci `eval_*` dibaca.
2. **F2, identiti gradien pada model sebenar:** pada θ_s seed 17, untuk 8 window FIT-train, gradien dua-posterior yang dihimpun daripada posterior exact sama dengan autodiff `loss`, dengan beza relatif ≤ 1e-10.
   - Ini juga menyemak bahawa `host_quantities` dan `R.mapping` berfungsi untuk vocabulary 2,000.
3. **F3, sijil gadget k = 2:** pada θ_s dan 2 window, taburan logical gadget yang di-enumerate (2^13) sama dengan model logical: TV ≤ 1e-12.
4. **F4, parity bitwise:** satu posterior (n = 200, warm = 5) memberi `trace_sha256` yang sama di lokal dan di Modal.
5. **F5:** ujian jadual keputusan dan learning gate (fail-closed), menggunakan corak yang sama seperti `test_g23.py`.

### 6. Ukuran dan keputusan

**Gate mixing (langkah t = 0, semua seed):**
- 3 × 48 = 144 posterior diproses dahulu.
- Jika mana-mana posterior tidak `converged`, run berhenti dengan verdict `p38_mixing_fail`. Dalam kes itu, hanya kos 144 posterior yang dibelanjakan.

**Audit gradien (setiap langkah, sepanjang trajektori hibrid sendiri):**
- Gradien exact pada θ_t hibrid dikira di lokal tanpa posterior tambahan.
- Ukuran: z_d = (ĝ − g)·d / MCSE_d untuk 5 arah tetap (`SeedSequence([38, 99])`), serta kos(ĝ, g) apabila ‖g‖ ≥ 1e-3.

**Ambang z dengan koreksi berganda** [Inferens]. Bilangan ujian lebih besar daripada G3, jadi ambang 4 akan menghasilkan kira-kira 14% kegagalan palsu walaupun sampler betul. Ambang ditetapkan pada α keseluruhan 0.01, dua hujung, dengan Bonferroni:

| Ujian | Bilangan | Ambang |
|---|---|---|
| \|z\| posterior | 2,304 | ≤ 4.6 |
| \|z_d\| | 3 seed × 16 langkah × 5 arah = 240 | ≤ 4.1 |

**Ujian pembelajaran:** loss FIT-dev dikira secara exact oleh host. Loss ini ialah held-out cue CE dengan formula yang sama untuk semua lengan.
- Syarat sah: ΔL_ex = L_dev(θ_T, twin) − L_dev(θ_s) < 0.
- Lulus: bagi setiap seed, |ΔL_hib − ΔL_ex| ≤ 0.1 |ΔL_ex| + 3 sd(ΔL_iid).

**Urutan verdict:**
1. `p38_invalid`: fixture, integriti, pengawal kos, atau ΔL_ex ≥ 0.
2. `p38_mixing_fail`.
3. `p38_bias`: \|z\| atau \|z_d\| melepasi ambang, atau ada nilai bukan finite.
4. `p38_learning_fail`.
5. `p38_noisy`: kos < 0.9 pada ‖g‖ ≥ 1e-3.
6. `p38_pass`.

**Bahagian (B), deskriptif:**
- Untuk setiap lengan, dilaporkan L_dev (min ± sd atas 3 seed), bilangan parameter, dan core-s.
- Tiada margin dan tiada verdict.
- Tiada pemilihan seed: semua seed dilaporkan.

**Critic:** dipanggil jika verdict bukan `p38_pass` atau jika keputusan bercanggah dengan G3. Ia menggunakan Opus dengan Lean, dan placeholder `TERRA_P38_REVIEW.md`.

**Lean** [Inferens]: tuntutan linear sudah dibuktikan secara umum (n sebarang) dalam `G3Linear.lean`, dan ia digunakan semula dengan semakan exit 0. Tiada tuntutan matematik baharu yang perlu diformalkan. Ambang Bonferroni ialah aritmetik statistik, bukan teorem.

### 7. Kos (anggaran, bukan sebut harga)

[Ukur] Dalam G3, satu posterior (warm 500 + 4,000 segmen) mengambil median 35.5 s di Modal. Di lokal, compile mengambil kira-kira 17 s setiap window (jit bina semula untuk setiap window).

[Inferens] Anggaran P38 menggunakan 18 s setiap posterior pada 1,200 segmen. Angka ini konservatif kerana sudah memasukkan overhead compile. Masa sebenar diukur pada batch pertama dan unjuran dikemas kini.

| Bahagian | Core-s | USD asas | USD 3× |
|---|---|---|---|
| Classical: 12 latihan penuh dan 3 IB2-start | ≈ 1,100 | 0.02 | 0.06 |
| Hibrid: 3 × 16 × 48 = 2,304 posterior × 18 s | ≈ 41,500 | 0.73 | 2.18 |
| Fixture F4 dan overhead | ≈ 300 | 0.01 | 0.02 |
| **Jumlah P38** | ≈ 43,000 | **≈ 0.75** | **≈ 2.26** |

- Kumulatif bersama G2 dan G3 (2.00 pada 3×) dijangka ≈ 4.26 pada 3×.
- **Pengawal kos:** sebelum setiap batch, jika unjuran kumulatif G2 + G3 + P38 pada 3× melepasi **USD 4.75**, run berhenti dengan verdict `p38_invalid`. Siling USD 5 tidak boleh dilepasi.
- Arm exact-twin, iid dan semua penilaian FIT-dev dijalankan di lokal tanpa kos.

### 8. Rekod dan had

- MLflow: run `p38-classical` dan `p38-hybrid`, dengan tag `execution_tier` untuk setiap lengan (`classical`, `thrml_simulator`), `device_class` `remote_simulator`, dan `semcor_read` `false`. Juga dicatat pw2 hash, θ_s sha, kod dan Lean.
- Checkpoint disimpan di lokal sahaja. **Muat naik HF private tidak termasuk** dalam run ini dan memerlukan langkah berasingan.
- Perkara yang tidak dibuktikan oleh pilot ini:
  - latihan hibrid penuh;
  - k > 2;
  - semantik atau prestasi PW-EVAL;
  - extro-sim;
  - cip fizikal;
  - window yang sukar dicampur (W*).
- Konteks pw2 (2 cue) juga berbeza daripada S1 (4 cue), jadi nombor P38 tidak boleh dibandingkan terus dengan S1.

### 9. Keputusan pengguna

Pengguna meluluskan draf seperti ditulis ("Pradaftar dan run", 30 November 2026): pw2 = dua slot cue pertama; warm 200, N_SEG 1,000; T = 16, B = 16, seed 17/29/43. Status: **beku**.

[Inferens] Pelaksanaan: jika ΔL_ex ≥ 0 bagi mana-mana seed selepas kembar exact dikira di lokal, verdict `p38_invalid` dan lengan hibrid tidak dihantar ke Modal (menjimatkan kos; tidak mengubah peraturan).

## Pindaan 39 — Erratum P38 dan P38b (30 November 2026): audit optimizer 2×2 lokal (cadangan Terra)

### A. Erratum P38 (tidak mengubah verdict)

[Ukur] Terra menemui dua ketidakpadanan antara spec beku `f151dc8` dan kod. Kedua-duanya **tidak aktif**, kerana audit hibrid dan learning gate tidak dijalankan (run berhenti di syarat sah). Verdict `p38_invalid` kekal.

**E1. Bilangan arah audit.**
- Spec §6 menyebut 5 arah tetap. Tetapi `run_p38.audit` turut menguji arah g/‖g‖, jadi sebenarnya ada 6 arah apabila ‖g‖ > 0.
- Maka jumlah ujian z_d ialah 3 × 16 × 6 = **288**, bukan 240.
- Ambang Bonferroni yang betul untuk α keseluruhan 0.01 dua hujung ialah **4.14**, bukan 4.1. Ambang 4.1 adalah sedikit lebih ketat, jadi ralat ini memihak kepada kegagalan, bukan kelulusan.

**E2. Definisi hingar IID dalam learning gate.**
- Spec §6 menyebut `sd(ΔL_iid)`. `run_p38.learning_ok` pula menggunakan sd merentas seed bagi beza berpasangan (ΔL_iid − ΔL_ex). Tafsiran ini aku pilih sebelum keputusan, dan ia direkod dalam docstring.
- [Ukur] Pada data P38, sd harfiah ialah .00481, manakala sd berpasangan ≈ .00020. Toleransinya berbeza kira-kira 24 kali ganda.
- Peraturan untuk protokol seterusnya: setiap pengganti mesti menyatakan **satu** definisi secara eksplisit dalam spec, beserta kalibrasinya, sebelum sebarang keputusan dilihat.

### B. Pindaan 39 — P38b: audit optimizer 2×2 (lokal, Modal USD 0)

#### B1. Soalan

[Inferens] Kenaikan ΔL_dev dalam kembar exact P38 berpunca daripada **reset keadaan Adam**, daripada **saiz minibatch kecil**, atau kedua-duanya? Dan adakah gelung latihan asal sendiri boleh menurunkan L_dev dengan konsisten dalam 16 update?

Audit ini **tidak** menguji hibrid atau gadget PT. Ia juga bukan pemilihan hyperparameter untuk dakwaan confirmatory.

#### B2. Pendedahan

[Ukur] Critic Opus sudah menjalankan keempat-empat sel secara eksploratori, atas minibatch P38 yang sama dan satu aliran sahaja.

| Sel | ΔL_dev (seed 17 / 29 / 43) |
|---|---|
| Baharu, B = 16 | +.011 / +.021 / +.019 |
| Baharu, B = 128 | +.005 / +.004 / +.007 |
| Dipulihkan, B = 16 | +.008 / +.012 / +.010 |
| Dipulihkan, B = 128 | −.001 / −.001 / +.001 |

Ramalan di bawah diambil daripada angka ini. Audit beku ini menggunakan **aliran minibatch baharu** yang belum pernah dilihat.

#### B3. Reka bentuk

1. **Titik mula.** θ_s ialah tiga checkpoint `IB2_{17,29,43}_start`, dengan sha256 sama seperti manifest `.p38_classical.json`. Data ialah pw2 daripada pemuat `run_p38` (hanya `pw4_*`).
2. **Keadaan Adam yang dipulihkan.** Gelung beku (`optimise_portable`: clip 5 kemudian Adam .01, `batches(n, seed, 500)`) dibina semula selama 500 update daripada init yang sama.
   - **Syarat sah R1:** parameter yang dibina semula sama dengan θ_s yang disimpan, dengan maks |beza| ≤ 1e-8. Jika tidak, verdict `p38b_invalid`.
3. **Pemulihan P38.**
   - **Syarat sah R0:** kembar exact P38 dijalankan semula (Adam baharu, tanpa clip, minibatch `[38, seed, t]`). Hasilnya mesti sama dengan `dL_exact` dalam `.p38_results.json`, dengan beza ≤ 1e-9.
4. **Empat lengan.**
   - Faktor: keadaan {baharu, dipulihkan} × B {16, 128}.
   - Semua lengan menggunakan `clip_by_global_norm(5)` kemudian Adam lr .01 (dasar gelung beku) dan berjalan 16 update.
5. **Aliran minibatch.**
   - Ada 4 aliran bagi setiap seed, r = 0..3. Setiap aliran memberi 16 batch B = 128 daripada FIT-train, menggunakan `SeedSequence([39, seed, r, t])` tanpa ganti dalam setiap batch.
   - Batch B = 16 ialah **16 baris pertama** batch B = 128 yang sama, supaya kedua-dua saiz berpasangan.
6. **Ukuran untuk setiap (seed, aliran, lengan):**
   - ΔL_dev = L_dev(θ_16) − L_dev(θ_s), atas 10,000 window FIT-dev menggunakan host exact;
   - jumlah perubahan loss on-batch;
   - ‖update‖ pada setiap langkah;
   - pecahan koordinat cue yang bergerak ≥ .5 lr pada t = 0.

#### B4. Analisis beku

Untuk setiap seed, ambil purata atas 4 aliran.

| Kesan | Takrif |
|---|---|
| Reset | ½[(baharu − dipulihkan) di B = 16 + (baharu − dipulihkan) di B = 128] |
| Batch | ½[(B16 − B128) bagi Adam baharu + (B16 − B128) bagi Adam dipulihkan] |
| Interaksi | (baharu − dipulihkan) di B = 16 − (baharu − dipulihkan) di B = 128 |

- SE bagi setiap kesan dalam setiap seed dikira daripada sisihan antara aliran, sd/√4, menggunakan kontras berpasangan dalam aliran yang sama.
- Sesuatu kesan direkod **"disokong"** jika ia positif dalam 3/3 seed dan purata seed > 2 × SE dalam setiap seed. Selain itu ia direkod "tidak disokong".
- Interaksi dilaporkan secara deskriptif sahaja.
- **Pemerhatian kuasa:** untuk setiap lengan, dilaporkan berapa daripada 12 pasangan (seed, aliran) yang memberi ΔL_dev < 0.

**Ramalan beku** (daripada B2):
- Kesan reset > 0, disokong.
- Kesan batch > 0, disokong.
- Lengan dipulihkan + B128 memberi tanda bercampur, dengan |ΔL_dev| < 2e-3 pada majoriti pasangan.

**Verdict:**
- `p38b_invalid`: R0 atau R1 gagal, ada nilai bukan finite, atau baris tidak lengkap.
- `p38b_explained`: kedua-dua kesan disokong.
- `p38b_partial`: satu kesan sahaja disokong.
- `p38b_unexplained`: tiada kesan disokong. Critic akan dipanggil dalam kes ini.

#### B5. Rekod dan had

- **Pelaksanaan:** dijalankan di lokal sahaja, tanpa Modal, extro-sim atau perkakasan.
- **Saiz kerja:** 48 trajektori × 16 update, ditambah R0 dan R1. Anggaran masa kurang daripada 10 minit CPU.
- **MLflow:** run `p38b-optimizer-audit`, dengan `execution_tier` classical dan `device_class` cpu_gpu_simulator. Tag `semcor_read` dan `pw_eval_read` diset false.
- **Had:**
  - FIT-dev berkongsi artikel dengan train dan tidak bebas.
  - Keputusan ini menerangkan kegagalan P38 sahaja. Ia tidak membuktikan generalisasi dan tidak menguji hibrid.
  - Pilihan optimizer untuk sebarang Pindaan seterusnya mesti dipradaftar berasingan. Pilihan itu tidak boleh dibenarkan semata-mata kerana ΔL_dev audit ini sebagai bukti confirmatory.

### C. Langkah selepas P38b (tidak termasuk dalam pindaan ini)

[Inferens] Jika verdict `p38b_explained`:
- Ujian hibrid atas data sebenar perlu observable yang tidak bergantung pada penurunan L_dev dalam 16 langkah. Contohnya ujian kesetiaan trajektori daripada critic Opus: jarak hibrid ke exact berbanding replikat IID.
- Ujian itu mesti menggunakan definisi E1 dan E2 yang sudah dibetulkan.
- Itu ialah Pindaan 40. Ia mempunyai kos Modal tersendiri (~USD 1.5–2.2 pada kadar 3×) dan memerlukan kelulusan berasingan.

Keputusan pengguna: "Draf erratum + audit"; "Pradaftar dan run" (30 November 2026). Status: **beku**. Lengan "dipulihkan" bermula dari θ_s yang disimpan dengan keadaan Adam daripada pembinaan semula (R1 memastikan beza parameter ≤ 1e-8).

## Pindaan 40 — P40 (30 November 2026): kesetiaan trajektori hibrid IB2 atas WikiText-2 FIT pw2 (keputusan pengguna "Draf Pindaan 40"; "T=12, lebih margin")

Asas:
- P38 `p38_invalid` (`6fac097`): hibrid tidak diuji.
- P38b `p38b_explained` (`f23158e`): ΔL_dev 16 langkah dikuasai oleh reset Adam dan B kecil, jadi ia tidak sesuai sebagai observable.
- Erratum E1 dan E2 (Pindaan 39).
- Cadangan critic Opus: repair the measurement melalui ujian kesetiaan trajektori.

### 1. Soalan

[Inferens] Bila posterior r(h = +1) datang daripada gadget PT (THRML simulator) dan bukan pengiraan exact, adakah latihan IB2 atas window WikiText-2 FIT sebenar **kekal dekat dengan trajektori exact** sepanjang 12 update? "Dekat" bermaksud tidak lebih jauh daripada yang dijangka dengan hingar posterior IID yang tidak bias.

Pilot ini tidak menilai semantik. Ia tidak menguji ΔL_dev sebagai gate, extro-sim, cip, atau k > 2.

### 2. Apa yang dikekalkan daripada P38

Perkara berikut sama seperti dalam P38:
- data pw2 (pemuat `pw4_*` sahaja);
- split 190k / 10k;
- checkpoint θ_s `IB2_{17,29,43}_start` dengan sha256 manifest P38;
- sampler gadget `pt_state` (κ-ladder, C = 32, warm 200, N_SEG 1,000);
- peraturan `converged`;
- fixture F1–F4 dan Lean `G3Linear`.

### 3. Perubahan daripada P38

1. **Optimizer realistik.** Gelung beku digunakan: `clip_by_global_norm(5)` kemudian Adam .01, dengan **keadaan Adam dipulihkan** daripada pembinaan semula 500 update. Syarat sah R1 ialah beza parameter ≤ 1e-8, seperti dalam P38b.
2. **Minibatch.** B = 16 window, diambil daripada `SeedSequence([40, seed, t])`, untuk t = 0..11.
   - [Inferens] B = 128 akan menjadikan kos 8× ganda, iaitu melebihi bajet.
   - B = 16 masih sah untuk soalan kesetiaan, kerana exact, IID dan hibrid berkongsi minibatch dan keadaan Adam yang sama. Yang dibandingkan hanyalah sumber posterior.
3. **Lengan.**

   | Lengan | Tier | Bilangan |
   |---|---|---|
   | exact | classical, lokal | 1 trajektori setiap seed |
   | IID | classical, lokal | **K = 10** replikat setiap seed, dengan M = 1,000 dan `SeedSequence([40, 9, seed, k, t])` |
   | hibrid | thrml_simulator, Modal | 1 trajektori setiap seed |

   Kunci gadget: `key(40)` di-fold dengan `(seed, t, pi)`, dan `rng` ialah `SeedSequence([40, seed, t, pi])`.

### 4. Ukuran dan keputusan

Definisi E2 dinyatakan secara eksplisit di bawah, sebelum sebarang keputusan dilihat.

**Gate mixing (t = 0):** 3 × 48 = 144 posterior diproses dahulu. Jika mana-mana posterior tidak `converged`, run berhenti dengan verdict `p40_mixing_fail`.

**Ujian posterior:** |z| ≤ **4.53** untuk setiap satu daripada 1,728 posterior (Bonferroni, α keseluruhan 0.01, dua hujung).

**Audit gradien (E1 dibetulkan):**
- Diukur di sepanjang trajektori hibrid. Ada 6 arah: g/‖g‖ dan 5 arah tetap daripada `SeedSequence([40, 99])`.
- Jumlah ujian 3 × 12 × 6 = 216, jadi syaratnya |z_d| ≤ **4.07**.
- Juga direkod: kos(ĝ, g) apabila ‖g‖ ≥ 1e-3.

**Ujian kesetiaan trajektori (menggantikan learning gate):** untuk setiap seed:
- d_hib = ‖θ_T^hib − θ_T^ex‖₂ atas semua parameter;
- d_k = ‖θ_T^iid,k − θ_T^ex‖₂ untuk k = 1..10.

Lulus jika **d_hib ≤ 3 × median(d_k)** bagi setiap seed.

[Inferens] Kenapa ujian ini bermakna:
- Ia adalah definisi E2 yang eksplisit: skala hingar diukur terus daripada 10 replikat IID dengan θ_s yang sama, bukan daripada sd merentas seed.
- Ralat posterior gadget dijangka lebih kecil daripada IID M = 1,000, kerana ESS ≈ 2,000 atau lebih pada N_SEG 1,000. Jadi hibrid yang tidak bias sepatutnya lulus dengan selesa.
- Bias sistematik pula akan terkumpul sepanjang 12 langkah.
- Had: kuasa ujian ini untuk bias kecil terhad. Ujian z posterior (se ≈ 0.001) ialah pengesan bias yang utama.

**Deskriptif sahaja, tiada gate:**
- ΔL_dev bagi setiap lengan;
- perubahan loss on-batch bagi setiap langkah (hibrid lawan exact);
- d_hib / median(d_k);
- τ, ESS dan R-hat.

**Urutan verdict:**
1. `p40_invalid`: fixture F1–F4, R1, Lean, integriti, atau pengawal kos gagal.
2. `p40_mixing_fail`.
3. `p40_bias`: |z| > 4.53, |z_d| > 4.07, atau ada nilai bukan finite.
4. `p40_fidelity_fail`.
5. `p40_noisy`: kos < .9 pada ‖g‖ ≥ 1e-3.
6. `p40_pass`.

**Critic:** dipanggil jika verdict bukan `p40_pass`, menggunakan Opus dengan Lean dan placeholder Terra.

**Lean:** `G3Linear` digunakan semula. [Inferens] Satu lemma tambahan boleh dibuat, iaitu sifat Lipschitz langkah Adam yang dipulihkan terhadap gradien untuk keadaan tetap, tetapi ia tidak diperlukan oleh gate. Jika tiada tuntutan baharu diformalkan, sebabnya akan direkod.

### 5. Kos (anggaran)

[Ukur] P38 tidak menjalankan posterior penuh. Satu-satunya data masa kita ialah G3: ~35.5 s setiap posterior pada 4,500 segmen.

[Inferens] Anggaran: ~18 s setiap posterior pada 1,200 segmen, termasuk overhead.

| Bahagian | Core-s | USD asas | USD 3× |
|---|---|---|---|
| Hibrid: 3 × 12 × 48 = 1,728 posterior | ≈ 31,100 | 0.55 | 1.64 |
| F4 dan overhead | ≈ 300 | 0.01 | 0.02 |
| Exact, IID (30 trajektori), R1 dan dev | lokal | 0 | 0 |
| **Jumlah P40** | | **≈ 0.56** | **≈ 1.66** |

- Kumulatif dijangka ≈ 2.07 + 1.66 = **3.73** pada kadar 3×.
- **Pengawal kos:** sebelum setiap langkah, unjuran dikemas kini menggunakan persentil ke-90 masa job yang diukur. Run berhenti dengan verdict `p40_invalid` jika unjuran kumulatif melepasi **USD 4.75**.
- [Inferens] Unjuran masih di bawah 4.75 walaupun masa sebenar mencecah ~27 s setiap posterior.
- Gate mixing pada t = 0 sahaja berharga ≈ USD 0.14 pada kadar 3×.

### 6. Rekod dan had

- MLflow: run `p40-fidelity`, dengan tag `execution_tier` untuk setiap lengan dan `device_class` `remote_simulator`. Tag `semcor_read` dan `pw_eval_read` diset false.
- Hanya satu trajektori hibrid dijalankan setiap seed, kerana kos. Kebolehubahan hibrid antara run tidak diukur.
- Tidak dibuktikan:
  - latihan hibrid penuh;
  - kesetiaan selepas 12 langkah;
  - window W* yang sukar;
  - k > 2;
  - semantik;
  - extro-sim;
  - cip.
- Laptop mesti kekal hidup sepanjang run (lebih kurang 45–70 minit), kerana ia bertindak sebagai pengawal.

### 7. Keputusan pengguna

Pengguna memilih **T = 12, lebih margin** (30 November 2026); K = 10 dikekalkan. Status: **beku** (spec sahaja). Menjalankan run di Modal memerlukan kelulusan berasingan, kerana pengguna menghentikan Modal sementara.

## Pindaan 41 — P41 (30 November 2026): kawalan init stationary pada window sukar P40 (lokal, Modal USD 0; cadangan critic Opus dan Terra)

Asas: P40 `p40_mixing_fail` (`28bcb96`). Critic Opus (`P40_CRITIC.md`) dan Terra (`TERRA_P40_REVIEW.md`) bersetuju mencadangkan kawalan yang sama.

### 1. Soalan

[Inferens] Bias gadget PT pada window sukar P40 berpunca daripada mana?

- **H_transient:** transient permulaan. Chain bermula jauh daripada taburan stationary, dan basin daun yang terbalik (basin B) tidak sempat diseimbangkan dalam warm 200 + 1,000 segmen.
- **H_kernel_se:** masalah pada kernel atau penganggar SE itu sendiri. Ini merangkumi pepijat kernel atau swap, atau SE daripada 32 chain yang terkurang anggar apabila chain terperangkap.

**Logik ujian:**
- [Lean, akan dibuktikan] Kernel K yang mengekalkan π memenuhi K^n π = π bagi setiap n. Jadi jika setiap rung dimulakan tepat daripada taburan stationary (exact), dan kernel Gibbs serta swap PT betul, taburan cold chain ialah π pada setiap langkah. Anggaran r tidak bias pada sebarang panjang run.
- Oleh itu:
  - Jika bias hilang dengan init stationary, H_transient disokong.
  - Jika bias kekal, masalahnya pada kernel atau SE (H_kernel_se).

### 2. Sasaran

θ dibina semula secara deterministik daripada trajektori hibrid seed 17 P40. Caranya: mean posterior yang dilog (`.p40_results.json`, t < 5 dan t < 6) dimasukkan ke `run_p40.restored_state` dan langkah-langkahnya.

| Sasaran | θ | w | S | Oracle | z P40 |
|---|---|---|---|---|---|
| T1 | t5 | 150 | (53, 1716) | .409 | 9.44 |
| T2 | t5 | 150 | (1716) | .026 | 4.59 |
| T3 | t6 | 444 | (56, 1285) | .184 | 4.90 |
| C0, kawalan mudah | t5 | posterior P40 pertama di t5 seed 17 dengan τ < 2 dan \|z\| < 2, dipilih dengan peraturan ini sebelum run | | | |

### 3. Lengan dan sampler

Kedua-dua lengan menggunakan sampler gadget `pt_state` yang sama seperti P40: κ-ladder, C = 32, warm 200, N_SEG 1,000, peraturan swap yang sama.

| Lengan | Init |
|---|---|
| D (default) | `hinton_init` seperti P40 |
| E (exact stationary) | Untuk setiap rung κ_s dan setiap chain, keadaan logical diambil daripada taburan gadget-marginal exact rung itu (enumerate 2^13 untuk k = 2, atau 2^7 untuk k = 1, menggunakan `Z.logical_logweights(..., use_gadget=True)`). Kemudian setiap spin auxiliary diambil daripada taburan bersyarat exact, iaitu Bernoulli dengan medan a·x + b·y. |

**Kunci:**
- Pensampelan: 5 kunci untuk setiap sasaran, `key(41)` di-fold dengan `(sasaran, k)`, k = 0..4. Kunci ini dikongsi oleh kedua-dua lengan (pasangan).
- Init lengan E: `SeedSequence([41, sasaran, k, 1])`.
- Swap: `rng` ialah `SeedSequence([41, sasaran, k])`.

Jumlah: 4 sasaran × 2 lengan × 5 kunci = **40 run**, semuanya lokal.

### 4. Fixture (mesti lulus)

1. **F1:** θ yang dibina semula memberi oracle yang sama dengan medan `oracle` dalam `.p40_results.json` bagi semua 48 posterior di t5 dan t6, dengan beza ≤ 1e-12. Kunci data yang dibaca hanyalah `pw4_*`.
2. **F2:** sampler yang diubah suai, apabila init = `hinton_init`, menghasilkan `trace_sha256` yang sama dengan `g23_common.pt_post` bagi satu posterior (n = 200, warm = 5). Ini mengesahkan tiada perubahan pada kernel.
3. **F3, ketepatan init E:**
   - Marginal h bagi taburan enumerate pada rung 1 sama dengan oracle, dengan beza ≤ 1e-12.
   - Bagi 100,000 draw init pada T1 rung 1, min h berada dalam 4 SE binomial daripada oracle.
   - Pecahan basin B berada dalam 4 SE daripada jisim exact.
4. **F4, Lean:** `theory/P41Stationary.lean` membuktikan bahawa jika K π = π maka K^[n] π = π. Ia mesti exit 0, tanpa `sorry`, dan dengan aksiom standard.

### 5. Ukuran dan keputusan beku

Untuk setiap run, direkod: z berbanding oracle, R-hat, ESS, τ, dan pecahan sampel cold chain dalam basin B. Basin B ditakrif seperti critic: kluster 6 daun cue sukar mempunyai overlap < 0 dengan A* = argmax p(kluster | h = −1).

Untuk setiap (sasaran, lengan): z̄ ialah min z atas 5 kunci. Di bawah penganggar yang betul, z̄ ≈ N(0, 1/5), jadi **had 3σ ialah |z̄| ≤ 1.34**.

| Label | Syarat |
|---|---|
| E dikalibrasi pada sasaran | \|z̄_E\| ≤ 1.34 dan setiap \|z_E\| ≤ 4 |
| D bias pada sasaran | z̄_D > 1.34 (arah sama seperti P40) |

**Verdict:**
1. `p41_invalid`: mana-mana fixture F1–F4 gagal, atau ada nilai bukan finite.
2. `p41_transient`: E dikalibrasi pada T1, T2, T3 dan C0, **dan** D bias pada T1.
3. `p41_kernel_or_se`: E tidak dikalibrasi pada mana-mana sasaran T1–T3. [Inferens] Ini bermakna, walaupun bermula dari taburan stationary, anggaran atau SE masih salah. Critic akan dipanggil.
4. `p41_inconclusive`: kes lain. Contohnya, E dikalibrasi tetapi D tidak bias pada T1 (bias P40 tidak berulang), atau E gagal pada C0 sahaja.

**Deskriptif:** perbandingan pecahan basin B antara D dan E untuk setiap kunci, serta jisim exact basin B.

### 6. Kos dan rekod

- **Kos:** lokal sahaja, Modal USD 0. Dianggarkan ~30–60 s setiap run di lokal, jadi 40 run mengambil ~30–40 minit.
- **MLflow:** run `p41-stationary-init`, dengan tag `execution_tier` thrml_simulator dan `device_class` cpu_gpu_simulator (lokal). Tag `semcor_read` dan `pw_eval_read` diset false.
- **Had:**
  - Kawalan ini hanya untuk 3 window terpilih (post hoc). Ia bukan gate baharu.
  - Init stationary exact hanya mungkin kerana graf kecil (k ≤ 2). Ia **bukan** penyelesaian yang boleh dibawa ke cip atau ke k yang lebih besar.
  - Jika `p41_transient`, langkah seterusnya ialah reka bentuk sampler yang menangani basin daun. Pilihannya termasuk warm lebih panjang, ladder yang juga menskala gandingan daun, atau peraturan gate yang lebih ketat daripada R-hat/ESS. Langkah itu memerlukan pindaan baharu dan anggaran kos sendiri.


### 7. Keputusan pengguna

"Draf kawalan lokal"; "Pradaftar dan run" (30 November 2026). Status: **beku**.

## Pindaan 42 — P42 (30 November 2026): audit invarians satu segmen sampler gadget PT (lokal, Modal USD 0; cadangan Terra dan critic Opus P41)

Asas:
- P41 `p41_kernel_or_se` (`b9f0d12`).
- Critic Opus P41 (`4274f14`): kernel dan swap nampak betul, dan estimate tidak bias secara purata. Tetapi residual kunci 0 T1 dalam basin A (−3.57 se) belum diterangkan.
- Terra (`3711ef5`): mencadangkan audit invarians satu segmen.

### 1. Soalan

[Inferens] Adakah **satu langkah sebenar** sampler, iaitu satu segmen Gibbs THRML pada setiap rung diikuti swap PT pada setiap pariti, mengekalkan taburan stationary exact? Jawapan ini memisahkan dua kemungkinan:
- **pepijat pelaksanaan:** taburan hanyut selepas satu langkah;
- **masalah mixing atau kalibrasi z:** taburan kekal, jadi masalah P40/P41 datang daripada pergerakan antara basin.

Asas logik [Lean, akan dibuktikan]:
- Jika setiap kernel rung mengekalkan π_s dan swap mematuhi detailed balance, maka taburan product Π_s π_s kekal.
- Teras swap Metropolis ialah identiti a·min(1, b/a) = b·min(1, a/b) untuk a, b > 0. Pembuktian Lean meliputi identiti ini sahaja, bukan pelaksanaannya.

### 2. Sasaran

θ dan window sama seperti P41. θ dibina semula dari log P40 dengan `run_p41.reconstruct` (F1). Basin B ditakrif dengan `run_p41.basin_star` pada rung 1, dan takrif yang sama diguna pada semua rung.

| Sasaran | θ | w | S | Jisim B exact (rung 1) |
|---|---|---|---|---|
| T1 | t5 | 150 | (53, 1716) | .0315 |
| T2 | t5 | 150 | (1716) | .0021 |
| T3 | t6 | 444 | (56, 1285) | .0034 |

### 3. Reka bentuk

1. **Ensemble.** N = **50,000** keadaan product-rung yang bebas bagi setiap sasaran. Untuk setiap rung s:
   - keadaan logical diambil daripada taburan exact rung s (enumerate, gadget-marginal);
   - spin aux diambil daripada taburan bersyarat exact, dengan logik yang sama seperti `run_p41.stationary_init`;
   - init menggunakan `SeedSequence([42, sasaran, 0])`.

   [Inferens] Dengan N = 50,000, B dijangka diwakili oleh ~1,575 / 105 / 170 keadaan, dan SE pecahan B ialah ~7.8e-4 / 2.0e-4 / 2.6e-4. Saiz ini cukup untuk mengesan hanyutan sekecil ~0.1% jisim.
2. **Peringkat.** Setiap peringkat menggunakan **kod pelaksanaan sebenar**: fungsi `steps[s]` yang sama seperti dalam `pt_state` (THRML `sample_states`, `SamplingSchedule` dengan 2 sweep), di-vmap atas N keadaan, dan peraturan swap yang sama (`B.accept_prob` atas tenaga logical, menukar semua blok).

   | Peringkat | Operasi |
   |---|---|
   | S0 | init sahaja; ini juga menyemak init |
   | S1 | selepas satu segmen Gibbs pada semua rung (kunci `key(42)` di-fold dengan `(sasaran, 1)`) |
   | S2 | S1 diikuti swap pariti 0 (`rng` `SeedSequence([42, sasaran, 2])`) |
   | S3 | S1 diikuti swap pariti 1 (`rng` `SeedSequence([42, sasaran, 3])`) |

3. **Statistik.** Untuk setiap (sasaran, peringkat, rung), tiga statistik diukur:
   - P(h = +1);
   - P(B);
   - P(h = +1 dan A).

   Setiap statistik dibandingkan dengan nilai exact rung itu, z = (obs − exact) / √(p(1 − p)/N). Keadaan dalam ensemble adalah bebas, jadi SE binomial adalah sah.
4. **Ujian dalam-A** (untuk residual kunci 0).
   - Untuk T1 dan T2, N = 50,000 keadaan diambil daripada taburan exact **bersyarat pada A**, pada semua rung.
   - Selepas 1 segmen dan selepas 10 segmen, diukur P(h = +1 | A), dibandingkan dengan r_A exact.
   - [Inferens] Kebocoran ke B kecil, ~1.4e-5 setiap replika setiap segmen (critic P41), jadi kesannya diabaikan dalam toleransi ini.
   - Ini menguji terus sama ada kernel dalam A mengekalkan r_A = .390. Jika tidak, ia menerangkan baki −.009 pada kunci 0.

### 4. Fixture

1. **F1:** oracle θ yang dibina semula sama ≤ 1e-12 dengan medan `oracle` P40 (t5, t6). Hanya `pw4_*` dibaca.
2. **F2:** langkah Gibbs yang di-vmap atas ensemble, apabila dijalankan pada 32 keadaan dengan kunci yang sama, memberi keputusan bitwise sama dengan satu panggilan `steps[s]` dalam `pt_state`.
3. **F3:** nilai exact setiap rung (P(h), P(B), P(h ∩ A)) dikira melalui dua laluan enumerasi, `Z.logical_logweights` dengan dan tanpa gadget. Kedua-duanya mesti sama ≤ 1e-12.
4. **F4:** `theory/P42Swap.lean` membuktikan identiti swap Metropolis (a·min(1, b/a) = b·min(1, a/b), untuk a, b > 0). Exit 0, tanpa `sorry`, aksiom standard.

### 5. Keputusan beku

Jumlah ujian z ialah 3 sasaran × 4 peringkat × 5 rung × 3 statistik = 180, ditambah 4 ujian dalam-A, iaitu **184**. Dengan Bonferroni pada α keseluruhan 0.01 (dua hujung), ambang ialah **|z| ≤ 4.04**.

**Verdict:**
1. `p42_invalid`: F1–F4 gagal, atau ada nilai bukan finite.
2. `p42_init_fail`: ada ujian pada S0 yang gagal. Ini bermakna init ensemble tidak tepat.
3. `p42_drift`: ada ujian pada S1–S3, atau ujian dalam-A, yang gagal. Ini menunjukkan pepijat pelaksanaan kernel atau swap. Critic dipanggil, dan audit kod dilakukan.
4. `p42_invariant`: semua ujian lulus. [Inferens] Ini menyokong bahawa kernel dan swap mengekalkan π, dan bahawa kegagalan P40/P41 datang daripada mixing antara basin dan z yang condong. Ia tidak membuktikan bahawa tiada pepijat langsung.

Statistik deskriptif: kadar penerimaan swap setiap pasangan rung, dan bilangan keadaan yang bertukar basin selepas S1.

### 6. Kos dan had

- **Kos:** lokal sahaja, Modal USD 0. Jangkaan masa beberapa minit untuk enumerasi dan ensemble 50,000 × 5 rung × 4 peringkat.
- **MLflow:** run `p42-invariance`, dengan tag `execution_tier` thrml_simulator, `device_class` cpu_gpu_simulator, serta `semcor_read` dan `pw_eval_read` sama dengan false.
- **Had:**
  - Audit ini menguji satu langkah, pada tiga window, di dua titik θ sahaja.
  - Lulus dalam toleransi tidak membuktikan tiada pepijat, dan tidak membuktikan mixing jangka panjang.
  - Init exact hanya boleh dibuat kerana graf kecil (k ≤ 2).
- **Jika `p42_invariant`, langkah seterusnya** ialah reka bentuk sampler yang menangani basin daun. Pilihannya ialah ladder yang turut melembutkan gandingan daun, atau pergerakan cluster-flip exact, bersama gate penghunian basin. Langkah itu memerlukan pindaan baharu.


### 7. Keputusan pengguna

"Draf audit invarians"; "Pradaftar dan run" (30 November 2026). Status: **beku**. Nota pelaksanaan: "rung 1" dalam teks ini ialah rung sejuk κ = 1 (indeks 0 dalam `gadget_ladder`). Ujian dalam-A menggunakan langkah PT penuh (Gibbs semua rung diikuti swap pariti t mod 2) dan diukur pada rung sejuk.

## Pindaan 43 — P43 (30 November 2026): pergerakan cluster-flip exact untuk basin daun (lokal, Modal USD 0)

Asas:
- P40 `p40_mixing_fail`.
- P41 `p41_kernel_or_se`.
- P42 `p42_invariant` (`4abd81f`): kernel dan swap betul. Kegagalan datang daripada mixing antara basin daun yang dipisahkan halangan ~12–15 nats. Ladder yang hanya menskala κ tidak melembutkan halangan ini.
- Critic Opus P40/P41 dan Terra mencadangkan pergerakan cluster atau ladder yang melembutkan gandingan daun.

### 1. Pilihan reka bentuk

[Inferens] Basin B ialah keadaan apabila **keenam-enam daun bagi satu cue diterbalikkan** berbanding mod A* (critic P40, P41). Jadi pergerakan yang paling langsung ialah **cluster-flip** bagi setiap cue j: terbalikkan semua 6 spin daun cue j, bersama spin aux yang menghubungkan pasangan daun dalam cue itu.

Kenapa ia exact:
- Proposal ini ialah **involusi deterministik** (flip dua kali kembali ke keadaan asal), jadi ia simetri.
- Penerimaan Metropolis ialah min(1, π(x′)/π(x)), dan detailed balance dipenuhi oleh identiti `P42Swap.mh_swap`.
- Bagi setiap aux t pada tepi daun–daun (x, y), sebutan aux·(a·s_x + b·s_y) kekal apabila aux, s_x dan s_y semuanya diterbalikkan (bias aux = 0). Oleh itu Δlog π hanya datang daripada sebutan logical yang melibatkan daun cue j: bias daun dan gandingan h–daun κ. Gandingan dalaman antara daun tidak berubah apabila kesemua 6 daun diterbalikkan.

Kenapa dipilih berbanding ladder yang melembutkan gandingan daun:
- Ladder baharu memerlukan normaliser, Δ dan aux yang dikira semula pada setiap rung, serta parity baharu.
- Cluster-flip pula ringkas, exact, dan boleh diuji terus dengan audit invarians gaya P42.

Had untuk perkakasan: seperti swap PT, cluster-flip ialah langkah **host** (bukan Gibbs asli pada cip). Ini dinyatakan terus terang.

**Sampler baharu "PT+CF":** sama seperti `pt_state` (κ-ladder, C = 32, warm 200, N_SEG 1,000, `hinton_init`). Selepas setiap segmen Gibbs dan sebelum swap, satu cadangan cluster-flip dibuat bagi setiap cue j, pada setiap rung dan setiap chain. Rng cluster-flip ialah `SeedSequence([43, sasaran, kunci, 7])`.

### 2. Ujian

#### A. Invarians langkah cluster-flip (gaya P42)

- Sasaran T1, T2 dan T3 (θ P40 yang dibina semula, sama seperti P41/P42).
- N = 50,000 keadaan product-rung exact. Satu langkah CF diguna pada setiap cue.
- Diukur P(h), P(B) dan P(h ∩ A) pada 5 rung, sebelum dan selepas langkah, berbanding nilai exact.
- Jumlah ujian: 3 sasaran × 2 peringkat (sebelum, selepas) × 5 rung × 3 statistik = 90. Dengan Bonferroni pada α = 0.01, **|z| ≤ 3.86**.
- Deskriptif: kadar penerimaan CF, dan pecahan keadaan yang bertukar basin.

#### B. Kalibrasi sampler penuh (gaya P41, lebih banyak kunci)

- Sasaran T1, T2, T3 dan C0, iaitu sama seperti P41, termasuk peraturan pemilihan C0.
- Ada dua lengan, menggunakan K = 20 kunci yang dikongsi (`key(43)` di-fold dengan `(sasaran, k)`):
  - **OLD**: `pt_state` P41 dengan init `hinton_init`;
  - **CF**: PT+CF dengan init `hinton_init`.
- Jumlah: 4 × 2 × 20 = 160 run lokal.

**CF dikira dikalibrasi pada sasaran** jika ketiga-tiga syarat dipenuhi:
1. |z̄| ≤ 3/√20 = **0.67**;
2. setiap |z| ≤ **3.84** (Bonferroni atas 4 × 20 = 80 run CF);
3. semua run CF ditanda `converged`.

Deskriptif: pecahan basin B lengan CF berbanding jisim exact, bilangan lintasan basin, R-hat, ESS dan τ, serta masa setiap run (untuk anggaran kos Modal).

### 3. Fixture

1. **F1:** oracle θ yang dibina semula sama ≤ 1e-12. Hanya `pw4_*` dibaca.
2. **F2:** PT+CF dengan cluster-flip dimatikan memberi trace bitwise sama dengan `run_p41.pt_state`.
3. **F3:** bagi 1,000 keadaan rawak, Δlog π cluster-flip yang dikira daripada sebutan logical cue j sama ≤ 1e-12 dengan beza tenaga gadget penuh (semua spin termasuk aux).
4. **F4:** `theory/P43ClusterFlip.lean` membuktikan dua perkara. Pertama, Metropolis dengan proposal involusi memenuhi detailed balance, menggunakan semula `mh_swap`. Kedua, untuk sebarang a, b, x, y, t ∈ {±1}, t·(a·x + b·y) = (−t)·(a·(−x) + b·(−y)). Exit 0, tanpa `sorry`, aksiom standard.

### 4. Verdict beku

1. `p43_invalid`: F1–F4 gagal, ada nilai bukan finite, atau baris tidak lengkap.
2. `p43_not_invariant`: ujian A gagal (|z| > 3.86). Ini bermakna ada pepijat pada langkah CF. Critic dipanggil.
3. `p43_calibrated`: ujian A lulus **dan** CF dikalibrasi pada keempat-empat sasaran.
4. `p43_still_biased`: ujian A lulus tetapi CF tidak dikalibrasi pada mana-mana sasaran. Critic dipanggil.

Lengan OLD ialah rujukan deskriptif sahaja. Ia dijangka mengulangi bias P41: z̄ positif pada T1–T3.

### 5. Kos, rekod, had

- **Kos:** lokal sahaja, Modal USD 0. Bahagian A mengambil beberapa minit, dan bahagian B kira-kira 160 run × ~8–10 s ≈ 25 minit.
- **MLflow:** run `p43-cluster-flip`, dengan tag `execution_tier` thrml_simulator, `device_class` cpu_gpu_simulator, serta `semcor_read` dan `pw_eval_read` sama dengan false.
- **Had:**
  - Ujian ini hanya meliputi tiga window sukar terpilih dan satu window mudah.
  - Cluster-flip mengandaikan basin terbentuk oleh flip penuh kluster satu cue. Basin dengan bentuk lain tidak ditangani.
  - Ia ialah langkah host, bukan Gibbs asli pada cip.
- **Jika `p43_calibrated`:** langkah seterusnya ialah mengulang ujian hibrid P40 dengan PT+CF di Modal.
  - [Inferens] Kos P40 dahulu ialah USD 1.41 pada 3×, manakala baki sebelum pengawal 4.75 hanya ~USD 1.27. Jadi ulangan penuh T = 12 tidak muat.
  - Pilihannya ialah T = 8 (≈ USD 0.94 pada 3×), atau pengguna menaikkan siling. Keputusan ini dibuat kemudian.


### 6. Keputusan pengguna

"Draf sampler baharu"; "Pradaftar dan run" (30 November 2026). Status: **beku**.

## Pindaan 44 — P44 (1 Disember 2026): kesetiaan trajektori hibrid IB2 dengan PT+CF, T = 8 (Modal; keputusan pengguna "Draf T=8 dalam bajet"; "Pradaftar dan run")

Asas:
- P40 `p40_mixing_fail` (`28bcb96`).
- P41–P43: kernel betul, tetapi PT tidak menyeberang antara basin (`b9f0d12`, `4abd81f`).
- P43 `p43_calibrated` (`b4ac976`): PT+CF dikalibrasi pada ketiga-tiga window sukar.

### 1. Soalan

[Inferens] Jika posterior datang daripada gadget **PT+CF** (THRML simulator ditambah langkah cluster-flip di host), adakah latihan IB2 atas window WikiText-2 FIT sebenar kekal dekat dengan trajektori exact? Ini diuji pada trajektori sebenar, bukan window terpilih post hoc.

### 2. Dikekalkan daripada P40 (satu pemboleh ubah sahaja berubah)

Semua elemen P40 berikut dikekalkan:
- data pw2 (`pw4_*` sahaja), split 190k / 10k;
- θ_s `IB2_{17,29,43}_start` dengan sha256 manifest P38;
- Adam dipulihkan daripada 500 update, syarat R1 ≤ 1e-8;
- B = 16, minibatch `SeedSequence([40, seed, t])`;
- κ-ladder, C = 32, warm 200, N_SEG 1,000, dengan init `hinton_init`;
- peraturan `converged` (R-hat ≤ 1.05, ESS ≥ 400);
- K = 10 replikat IID, M = 1,000, `SeedSequence([40, 9, seed, k, t])`;
- 6 arah audit daripada `SeedSequence([40, 99])`.

**Satu-satunya perubahan sampler:** `pt_state` diganti dengan `run_p43.pt_cf`, iaitu satu cadangan CF bagi setiap cue, rung dan rantai selepas setiap segmen Gibbs.

### 3. Perubahan lain

1. **T = 8** (t = 0..7), atas sebab bajet. Minibatch P40 dikekalkan dengan sengaja supaya window sukar seed 17 (t5 w150, t6 w444) termasuk dalam ujian.
2. **Kunci gadget:** `key(44)` di-fold dengan `(seed, t, pi)`; `rng` ialah `SeedSequence([44, seed, t, pi])`; RNG CF ialah `SeedSequence([44, seed, t, pi, 7])`.
3. **Lengan exact dan IID** dikira semula secara lokal untuk T = 8.

### 4. Ukuran dan keputusan (Bonferroni, α keseluruhan 0.01, dua hujung)

- **Gate mixing t = 0:** 144 posterior. Jika mana-mana tidak converge, verdict `p44_mixing_fail` dan run berhenti.
- **Ujian z posterior:** |z| ≤ **4.45** bagi setiap 3 × 8 × 48 = 1,152 posterior.
- **Audit gradien:** 3 × 8 × 6 = 144 ujian, |z_d| ≤ **3.98**. kos(ĝ, g) direkod apabila ‖g‖ ≥ 1e-3.
- **Kesetiaan:** d_hib ≤ 3 × median(d_k) bagi setiap seed, pada θ_8.
- **Deskriptif sahaja:** z baris window sukar P40, kadar penerimaan CF, τ/ESS/R-hat, ΔL_dev, d_hib / median(d_k).

**Urutan verdict:**
1. `p44_invalid`: F1–F4, R1, Lean, integriti, atau pengawal kos gagal.
2. `p44_mixing_fail`.
3. `p44_bias`.
4. `p44_fidelity_fail`.
5. `p44_noisy` (kos < .9).
6. `p44_pass`.

Critic Opus dengan Lean, beserta placeholder Terra, dipanggil jika verdict bukan `p44_pass`.

**Fixture:** F1 (`pw4_*` sahaja), F2 dan F3 (fixture P38), R1, F4 (trace bitwise lokal = Modal untuk satu window dengan PT+CF). **Lean:** `G3Linear` dan `P43ClusterFlip` diguna semula (exit 0, tanpa `sorry`); tiada tuntutan baharu.

### 5. Kos

[Ukur] P40 menggunakan 26,791 core-s untuk 1,728 posterior, iaitu ~15.5 s setiap satu.

[Inferens] Hibrid 1,152 posterior × 15.5 s × 1.05–1.18 (tambahan masa CF) ≈ USD 0.97–1.09 pada kadar 3×; dengan F4 dan overhead ≈ **0.99–1.11**. Kumulatif ≈ 3.48 + 1.11 = **4.59**.

**Pengawal kos:** sama seperti P40. Sebelum setiap langkah, unjuran dikira dengan p90 masa job. Run berhenti dengan `p44_invalid` jika unjuran kumulatif melebihi **USD 4.75**; langkah yang sudah siap direkod secara deskriptif.

### 6. Rekod dan had

- MLflow run `p44-fidelity`, `device_class` `remote_simulator`, `semcor_read=false`, `pw_eval_read=false`. Tag: CF ialah langkah host, bukan Gibbs asli; pada Z1 ia memerlukan host dalam gelung.
- Had: satu trajektori hibrid setiap seed; 8 langkah; basin selain flip satu kluster cue tidak ditangani. Tidak menguji semantik, extro-sim, cip, atau k > 2.
- Laptop mesti kekal hidup (~15–20 minit).

### 7. Keputusan pengguna

"Draf T=8 dalam bajet"; "Pradaftar dan run" (1 Disember 2026), termasuk kelulusan Modal ~USD 1.1. Status: **beku**.

## Pindaan 45 — P45 (1 Disember 2026): erratum P40–P44 dan pengetatan fail-closed (lokal, USD 0; tindakan semakan Terra/Astra `notes/TERRA_P42_P44_REVIEW.md`; keputusan pengguna "Draf erratum + ujian"; "Pradaftar dan run")

Erratum ini **tidak mengubah verdict sejarah**. Ia membetulkan pernyataan spec dan mengetatkan fungsi `decide` untuk run masa depan.

- **E3 (α, P40 dan P44).** "α keseluruhan 0.01" dibetulkan: setiap keluarga (posterior, gradien) diberi α 0.01, jadi jaminan union bound gabungan ialah **≤ 0.02**, dengan andaian z normal dan terkalibrasi. Ambang 4.53/4.07 (P40) dan 4.45/3.98 (P44) kekal.
- **E4 (`run_p43.decide`).** Urutan semakan menjadi: (1) fixture serta tepat 90 ujian invarians yang unik dan finite; (2) invarians, |z| ≤ 3.86, jika gagal `p43_not_invariant`; (3) barulah tepat 160 baris B dengan kunci `(target, k, arm)` unik dan z finite. Sebelum ini kegagalan A memberi `p43_invalid` kerana B dilangkau.
- **E5 (`run_p40.decide`, `run_p44.decide`).** `audits_ok(audits, T)` diwajibkan: tepat 3 × T audit dengan kunci `(seed, t)` unik, setiap satu 6 `z_d` finite, `g_norm` dan `cos` finite. Jika gagal, verdict `*_invalid`.
- **E6 (`run_p42.decide`).** Tepat 184 ujian dengan kunci `(target, stage, rung, stat)` unik diwajibkan; jika tidak, `p42_invalid`.
- **E7 (P44 §2).** "Satu pemboleh ubah sahaja berubah" dibetulkan: PT → PT+CF ialah satu-satunya perubahan sampler, tetapi T (12 → 8) dan kunci gadget (key(40) → key(44)) turut berubah. P44 bukan perbandingan berpasangan dengan P40 pada θ yang sama.
- **E8 (P43 "crossings").** Angka ini mengira perubahan label basin slot sejuk, termasuk akibat swap; ia bukan lintasan satu replika. Deskriptif sahaja.

**Ujian regresi:**
- P43: 90 ujian dengan satu z 4.0 dan B kosong → `p43_not_invariant`; 89 ujian → `p43_invalid`; baris B berganda → `p43_invalid`.
- P40/P44: audit kosong, berganda, 5 `z_d`, `g_norm` atau `cos` NaN → `*_invalid`.
- P42: 183 ujian → `p42_invalid`.
- **Sejarah:** `decide` baharu dijalankan semula atas `.p40/.p42/.p43/.p44_results.json` mesti memberi `p40_mixing_fail`, `p42_invariant`, `p43_calibrated`, `p44_pass`. Jika ada yang berubah, berhenti dan laporkan tanpa membaiki.

Tiada run baharu, tiada MLflow run, kos USD 0. Status: **beku**.

## Pindaan 46 — P46 (1 Disember 2026): panjang minimum PT+CF (warm, N_SEG) yang masih dikalibrasi (lokal, Modal USD 0; keputusan pengguna "Draf N_SEG lokal"; "Pradaftar dan run")

Asas: P44 `p44_pass` dengan τ ≤ 2.8 dan ESS minimum 11,572, sedangkan `converged` cuma perlukan ESS ≥ 400. Masa job Modal hampir berkadar dengan warm + N_SEG.

### 1. Soalan

Apakah (warm, N_SEG) terkecil yang masih memberi posterior PT+CF dikalibrasi dan `converged`, sama ada dari `hinton_init` yang buruk (window sukar) atau pada posterior latihan sebenar?

### 2. Lengan

Semua PT+CF (`run_p43.pt_cf`, CF hidup), C = 32, κ-ladder sama, init `hinton_init`:

| Lengan | warm | N_SEG | Segmen |
|---|---|---|---|
| R (rujukan) | 200 | 1,000 | 1,200 |
| M1 | 100 | 300 | 400 |
| M2 | 50 | 200 | 250 |
| M3 | 50 | 100 | 150 |

Kunci: `key(46)` di-fold dengan `(lengan_idx, sasaran, k)` untuk set H dan `(lengan_idx, 1000 + j)` untuk set S; `rng` `SeedSequence` dengan laluan yang sama; RNG CF menambah 7 di hujung laluan.

### 3. Sasaran (hanya `pw4_*`)

1. **Set H:** T1, T2, T3, C0 daripada P43 (`run_p41.reconstruct`, `run_p41.targets`), θ P40 seed 17 dibina semula. 20 kunci setiap sasaran setiap lengan.
2. **Set S:** 48 baris dipilih tanpa ganti dengan `SeedSequence([46])` daripada 1,146 baris P44 bukan-sukar (disusun mengikut `(seed, t, post)`), ditambah 6 baris window sukar P44 = **54 posterior**. θ_t hibrid P44 dibina semula secara deterministik daripada min yang dilog (seperti P41). Satu kunci setiap posterior setiap lengan.

### 4. Peraturan beku

Satu lengan **lulus** jika kedua-dua:
- **H:** bagi setiap sasaran, |z̄| ≤ 3/√20 = **0.67**, setiap |z| ≤ **3.84** (Bonferroni atas 80), dan 20/20 `converged`.
- **S:** semua 54 `converged`, setiap |z| ≤ **3.74** (`norm.isf(.005/54)`; draf menyebut ≈ 3.89 sebagai anggaran, nilai tepat dibekukan di sini), dan |z̄| ≤ 3/√54 = **0.41**.

**Verdict:**
1. `p46_invalid`: fixture gagal, baris tidak lengkap atau berganda (H: 4 × 4 × 20 = 320 kunci unik `(lengan, sasaran, k)`; S: 4 × 54 = 216 kunci unik `(lengan, j)`), nilai bukan finite, atau lengan R gagal.
2. `p46_reduce_<lengan>`: lengan termurah yang lulus dengan syarat semua lengan lebih mahal juga lulus (berjalan R → M1 → M2 → M3 dan berhenti pada kegagalan pertama).
3. `p46_keep_default`: hanya R lulus.

### 5. Fixture

- **F1:** θ P40 (t5, t6) dan θ P44 (setiap seed, t = 0..7) yang dibina semula memberi oracle sama dengan yang dilog, ≤ 1e-12; hanya `pw4_center`, `pw4_cues` dibaca.
- **F2:** fungsi pensampelan P46, dengan kunci P43 `(43, 1, 0)` dan warm 200 + N_SEG 1,000, menghasilkan semula baris CF P43 sasaran 1, k 0 (`mean` sama tepat).
- **F3:** jadual `decide` P46 diuji fail-closed dalam `tests/test_p46.py`.
- **Lean:** tiada tuntutan baharu yang boleh diformalkan; kesahihan CF dan komposisi sudah dibuktikan (`P43ClusterFlip`, audit Terra). P46 ialah soalan empirikal tentang mixing dan masa.

**Deskriptif:** masa setiap run, ESS, τ, R-hat, kadar penerimaan CF, pecahan basin B berbanding exact pada set H.

### 6. Kos, rekod, had

- Lokal sahaja, Modal USD 0, ~50 minit. MLflow run `p46-nseg`, `execution_tier` thrml_simulator, `device_class` cpu_gpu_simulator, `semcor_read=false`, `pw_eval_read=false`.
- Had: ini bukan pengesahan latihan; setting yang dipilih mesti dipradaftar semula dalam run hibrid berasingan. Pemilihan lengan termurah merentas 4 lengan ialah pemilihan berbilang. θ daripada dua trajektori sahaja.

Status: **beku**.

## Pindaan 47 — P47 (1 Disember 2026): guna semula kompilasi JIT dalam PT+CF (lokal, Modal USD 0; keputusan pengguna "Draf guna semula JIT"; "Pradaftar dan run")

Asas: P46 `p46_reduce_M3`, tetapi 150 segmen cuma 1.76× lebih pantas daripada 1,200. [Ukur] Profil cProfile satu panggilan `pt_cf` (sebelum spec ini, tanpa ubah kod): ~3.7 s kompilasi XLA berulang setiap posterior (12 kompilasi; panggilan pertama sesuatu proses ~7.2 s), kerana `pt_cf` membina `SpinNode`, `IsingEBM` dan closure `jax.jit` baharu setiap panggilan; overhead host ~8 ms setiap segmen; struktur tepi gadget sama merentas rung dan merentas window dengan k yang sama.

### 1. Soalan

Bolehkah PT+CF dipercepatkan dengan mengkompil sekali bagi setiap struktur graf, sambil menghasilkan trace yang **bitwise sama** dengan `run_p43.pt_cf`?

### 2. Perubahan dibenarkan (fungsi baharu `scripts/fast_pt.py: pt_cf_cached`, antara muka sama)

1. Cache mengikut struktur (k, senarai tepi gadget, blok): `SpinNode`, `Block` dan fungsi langkah `jax.jit(vmap(...))` dibina sekali; `bg`, `Jg` diberi sebagai input traced.
2. `hinton_init` memakai nod dan blok yang sama dari cache supaya `eqx.filter_jit` tidak mengkompil semula.
3. Pengurangan penukaran host↔device yang tidak mengubah urutan kunci RNG atau operasi.

Perubahan yang mengubah urutan kunci (gabungan rung, split kunci dalam jit) dikecualikan.

### 3. Ujian

- **Kesetaraan (gate utama, mesti 100%):** 4 sasaran H dan 54 posterior S P46 (θ dibina semula seperti P46), pada setting M3 (50/100) dan R (200/1000), kunci P46 (`(46, lengan_idx, sasaran, 0)` untuk H, `(46, lengan_idx, 1000 + j)` untuk S). `x`, `L`, kadar swap dan kadar penerimaan CF daripada `pt_cf_cached` mesti bitwise sama dengan `pt_cf`. Jumlah **116 perbandingan**.
- **Kelajuan:** purata saat setiap posterior bagi 54 posterior S pada M3, dalam satu proses, selepas satu panggilan pemanasan bagi setiap k untuk kedua-dua sampler; susunan bergilir (lama dahulu bagi j genap, baharu dahulu bagi j ganjil). Speedup = purata lama / purata baharu. **Gate: ≥ 2×.** Masa pemanasan dilaporkan berasingan; masa R deskriptif.

### 4. Verdict

1. `p47_invalid`: perbandingan tidak lengkap atau berganda (116 kunci unik `(setting, set, id)`), ralat, atau masa bukan finite.
2. `p47_not_bitwise`: sekurang-kurangnya satu perbandingan berbeza; sampler lama dikekalkan dan kes berbeza dilaporkan.
3. `p47_no_gain`: bitwise sama tetapi speedup < 2.
4. `p47_faster`: bitwise sama dan speedup ≥ 2.

Ujian unit: jadual `decide` fail-closed; cache k = 1 dan k = 2 berasingan. Lean: tiada tuntutan baharu (kesetaraan implementasi diperiksa bitwise).

### 5. Kos, rekod, had

- Lokal, Modal USD 0, ~20–30 minit. MLflow run `p47-jit-reuse`, `cpu_gpu_simulator`, `semcor_read=false`, `pw_eval_read=false`.
- Had: bitwise di laptop tidak menjamin bitwise di Modal (F4 run Modal seterusnya akan memeriksa); masa diukur di laptop sahaja; kesan di Modal bergantung pada penggunaan semula kontena, tidak diuji di sini.

Status: **beku**.

## Pindaan 48 — P48 (1 Disember 2026): latihan hibrid IB2 T = 100 dengan PT+CF M3 + cache (Modal; keputusan pengguna "Draf latihan panjang"; "Pradaftar dan run", termasuk kelulusan Modal ≤ USD 1.6)

Asas: P44 `p44_pass` (T = 8); P46 `p46_reduce_M3` (setting mesti dipradaftar semula dalam run hibrid; ini run itu); P47 `p47_faster`; kritik Terra (gate titik akhir lemah, horizon pendek).

### 1. Soalan

Adakah latihan hibrid IB2 dengan PT+CF kekal dekat dengan trajektori exact sepanjang **100 update**, dengan sampler M3 (warm 50, N_SEG 100) dan `fast_pt.pt_cf_cached`?

### 2. Dikekalkan daripada P44

Data pw2 (`pw4_*` sahaja), split 190k / 10k; θ_s `IB2_{17,29,43}_start` (sha256 manifest P38); Adam dipulihkan (R1 ≤ 1e-8); B = 16, minibatch `SeedSequence([40, seed, t])` (t = 0..7 sama dengan P44); κ-ladder, C = 32, `hinton_init`, peraturan `converged`; K = 10 replikat IID (M = 1,000, `SeedSequence([40, 9, seed, k, t])`); 6 arah audit (`SeedSequence([40, 99])`).

### 3. Perubahan

1. **T = 100.**
2. **Sampler:** `fast_pt.pt_cf_cached`, warm 50, N_SEG 100.
3. **Kunci:** `key(48)` di-fold dengan `(seed, t, pi)`; `rng` `SeedSequence([48, seed, t, pi])`; RNG CF `SeedSequence([48, seed, t, pi, 7])`.
4. **Job Modal:** 4 window (12 posterior) setiap job, 12 job setiap langkah.

### 4. Ukuran dan keputusan (union bound gabungan α ≤ 0.02, E3)

- **Gate mixing t = 0:** 144 posterior; jika mana-mana tidak converge, `p48_mixing_fail` dan berhenti.
- **Ujian z posterior:** |z| ≤ **4.96** bagi setiap 3 × 100 × 48 = 14,400 posterior.
- **Audit gradien:** |z_d| ≤ **4.54** bagi 3 × 100 × 6 = 1,800 ujian; kos(ĝ, g) ≥ .9 apabila ‖g‖ ≥ 1e-3; `audits_ok` (E5) dengan T = 100.
- **Kesetiaan pada 4 checkpoint:** d_hib(t) ≤ 3 × median d_iid(t) bagi setiap seed dan setiap t ∈ {25, 50, 75, 100} (θ selepas t update).
- **Deskriptif:** ΔL_dev pada checkpoint (exact / hibrid / purata IID), τ, ESS, R-hat, kadar CF, masa setiap posterior di Modal.

**Urutan verdict:** `p48_invalid` (F1–F4, R1, Lean, integriti, `audits_ok`, pengawal kos) → `p48_mixing_fail` → `p48_bias` → `p48_fidelity_fail` (mana-mana checkpoint) → `p48_noisy` → `p48_pass`. Critic Opus dengan Lean dan placeholder Terra jika bukan `p48_pass`.

**Fixture:** F1 (`pw4_*` sahaja); F2, F3 (fixture P38); R1; **F4** trace `pt_cf_cached` lokal = Modal bitwise pada satu window (3 posterior). Lean: `G3Linear`, `P43ClusterFlip` diguna semula (exit 0, tanpa `sorry`).

### 5. Kos

[Inferens] 14,400 posterior × ~1–2 s di Modal + permulaan kontena ≈ 16,000–30,000 core-s ≈ **USD 0.9–1.6 pada 3×**; kumulatif ≤ ~6.0. **Pengawal kos:** sebelum setiap langkah, unjuran dengan p90 masa job; berhenti dengan `p48_invalid` jika kumulatif melebihi **USD 9.50**. Masa dikira daripada masa dalam fungsi (konvensyen P40), yang tidak termasuk permulaan interpreter kontena; ini direkod sebagai had. Exact dan 30 trajektori IID dijalankan lokal (USD 0).

### 6. Rekod dan had

- MLflow run `p48-long-hybrid`, `remote_simulator`, tier hibrid `thrml_simulator+host_cluster_flip`, `semcor_read=false`, `pw_eval_read=false`. θ_100 hibrid disimpan lokal di `.p48_train/`, tidak dimuat naik.
- Had: satu trajektori hibrid setiap seed; B = 16; tiada semantik; CF langkah host (laluan Z1 belum diuji); margin M3 nipis (jika `p48_bias`, critic mesti membezakan ralat kalibrasi M3 daripada bias); laptop mesti hidup ~1–1.5 jam.

Status: **beku**.

### Pindaan 48a (1 Disember 2026): retry dan resume pemandu P48 (pelaksanaan sahaja; keputusan pengguna "Tambah retry/resume")

[Ukur] Cubaan 1 dihentikan kerana pengguna perlu balik (peringkat lokal, tiada job Modal). Cubaan 2 lulus F1–F4 (F4 `pt_cf_cached` lokal = Modal bitwise 3/3) dan langkah 0 (144/144 converged, max |z| 2.84, max |z_d| 1.75), kemudian gagal kerana sambungan rangkaian ke Modal terputus ("SSL connection is closed"). Log: `.p48_log_attempt1_stopped_user_left.txt`, `.p48_log_attempt2_network_ssl_closed.txt`.

Perubahan pemandu `modal_p48.py` sahaja; **tiada perubahan saintifik** (data, kunci, sampler, ambang, gate, verdict kekal seperti Pindaan 48):
1. **Retry:** jika panggilan Modal bagi sesuatu langkah gagal kerana ralat sambungan, seluruh langkah dihantar semula dengan kunci yang sama (hasil deterministik), sehingga 6 cubaan dengan jeda 60 s. Gagal selepas itu → run berhenti tanpa verdict (boleh disambung).
2. **Resume:** keputusan bahagian lokal (exact, IID, fixture, θ_s, keadaan Adam) dan keadaan selepas setiap langkah (θ, keadaan Adam, baris, audit, checkpoint, saat jauh) disimpan secara atomik dalam `.p48_state/`, berkunci pada spec. Run yang disambung bermula dari langkah seterusnya. Pengoptimum dibina semula sebagai `clip_by_global_norm(5)` + Adam .01, sama seperti `restored_state`.
3. **Perakaunan kos:** cubaan 2 yang hilang dicaj secara konservatif USD 0.10 (3×) ke dalam kumulatif; setiap langkah yang diulang kerana retry dicaj unjuran `n_job × p90` saat sebagai kos hilang. Pengawal 9.50 kekal.

Status: **beku**.

### Pindaan 48b (1 Disember 2026): kelulusan kos P48 dinaikkan kepada USD 2.5 (keputusan pengguna "Sambung, lulus 2.5")

[Ukur] Cubaan 3 dihentikan oleh agen pada langkah 7/100 (7 langkah lulus: 1,008/1,008 converged, max |z| ≤ 2.84, max |z_d| ≤ 2.26; 3 retry sambungan) kerana unjuran kos P48 (~USD 1.9–2.5 pada 3×) melebihi kelulusan ≤ 1.6: masa sebenar ~2.2 s setiap posterior di Modal, bukan ~1 s. Pengguna meluluskan sehingga **USD 2.5** untuk P48. Pemandu kini berhenti dengan `p48_invalid` (boleh disambung) jika unjuran kumulatif melebihi **4.426 + 2.5 = 6.93**, selain pengawal 9.50. Run disambung dari langkah 7 melalui `.p48_state/` tanpa perubahan saintifik.

## Pindaan 49 — P49 (1 Disember 2026): probe extro-sim L4 — sambungan trajektori P48 (deskriptif; keputusan pengguna "kita try extro sim L4 for 0.7 dollar cap...try for 0.2 dolar dulu,,,tengok berapa step siap")

**Kebenaran:** pengguna kini membenarkan extro-sim (Extropic cloud **simulator**, bukan cip fizikal) dengan siling **USD 0.7**; cubaan pertama dihadkan **USD 0.2**. [Ukur] Kadar L4 daripada job lepas: 4 vCPU × 0.000013755 + L4 0.0002331 + 16 GB × 0.000002331 ≈ **USD 0.000325 sesaat** (~1.17/jam); baki akaun USD 1.59.

**Status P48:** dihentikan oleh agen pada langkah 27/100; verdict beku mesti `p48_invalid` (seed 43, t 13: oracle 0.00021, 0 hit daripada 3,200 sampel → se = 0, z = NaN). Keputusan separa dan critic direkod berasingan.

**Soalan (deskriptif sahaja):** berapa langkah latihan hibrid P48 siap di extro-sim L4 dalam ≤ USD 0.2, dan adakah posterior di sana kekal terkalibrasi?

**Reka bentuk:**
- Satu job extro-sim (`tier l4`) menyambung trajektori P48 dari keadaan langkah 27 yang disimpan (`.p48_state/step.pkl`: θ, keadaan Adam) dengan minibatch, kunci (`key(48)`), sampler (`fast_pt.pt_cf_cached`, M3) dan audit yang sama seperti P48.
- Sandbox tiada `optax`: Adam (clip global norm 5 + Adam .01) ditulis tangan dan diperiksa sama dengan optax secara lokal (≤ 1e-12) sebelum dihantar; stub `optax.apply_updates` disuntik dalam sandbox.
- Kod projek dihantar melalui cloudpickle by value. Versi jax/thrml sandbox mungkin berbeza; tiada tuntutan bitwise.
- **Kawalan kos:** job berhenti sendiri sebelum memulakan langkah baharu jika masa berlalu + masa langkah terakhir melebihi **500 s**; `timeout_s` keras **560 s** (≤ USD 0.19). Langkah separa dibuang.

**Rekod deskriptif:** langkah siap, saat setiap langkah dan setiap posterior, `charged_total`, peranti dan versi jax/thrml sandbox, bilangan converged, max |z|, max |z_d|, kos(ĝ, g). Perbandingan kos: Modal P48 ≈ USD 0.017 setiap langkah (3×). Tiada verdict lulus/gagal; tiada tuntutan cip.

**Rekod:** MLflow run `p49-extrosim-probe`, `execution_tier` thrml_simulator, `device_class` remote_simulator, backend `extro-sim l4`, `semcor_read=false`, `pw_eval_read=false`. Sebarang run extro-sim seterusnya (sehingga baki USD 0.5) memerlukan pradaftar dan kelulusan berasingan.

Status: **beku**.

### Pindaan 49a (1 Disember 2026): semakan lokal P49 dan penjagaan masa dalam langkah (pelaksanaan sahaja)

[Ukur] Semakan lokal: Adam tulisan tangan = optax ≤ 1.0e-17 (selepas float64 dihidupkan sebelum keadaan Adam dinyahpickle; semakan pertama 1.9e-9 kerana keadaan dimuat dalam float32); satu langkah penuh (langkah 27) melalui fungsi job dengan stub optax: 144/144 converged, max |z| 2.60, max |z_d| 3.10, **435.8 s** di laptop (~3 s setiap posterior termasuk pembinaan ladder dan posterior exact, bukan 0.8 s sampler sahaja seperti P47). [Inferens] Dalam bajet 500 s, L4 dijangka menyiapkan ~1 langkah. Untuk tidak terlanggar timeout keras (hasil hilang), job kini juga berhenti di tengah langkah apabila masa berlalu > 500 s dan memulangkan baris langkah separa (tanpa kemas kini) sebagai data kelajuan deskriptif.

### Pindaan 48c (1 Disember 2026): sambungan P48 secara lokal (keputusan pengguna "dalam masa sama,,train local sekarang")

P48 disambung dari langkah 27 (`.p48_state/step.pkl`) hingga langkah 100 **secara lokal** (laptop, 10 proses selari, Modal USD 0), dengan kunci, minibatch, sampler (`fast_pt.pt_cf_cached`, M3), audit, Adam optax dan finalisasi yang sama seperti `modal_p48.py`. Langkah 0–26 berjalan di Modal (`remote_simulator`); langkah 27–99 di laptop (`cpu_gpu_simulator`). Verdict beku tetap dikira oleh `run_p48.decide` dan dijangka `p48_invalid` (posterior seed 43, t 13, se = 0); semua ukuran lain direkod secara deskriptif, termasuk kesetiaan pada t = 25, 50, 75, 100. Job extro-sim P49 berjalan berasingan dan tidak mengubah keadaan P48.

## Pindaan 50 — G4-0 (2 Disember 2026): kalibrasi lokal sebelum latihan hibrid G4 (peraturan z\* yang dibaiki, margin kesetiaan; USD 0; keputusan pengguna "Draf Pindaan G4"; "Pradaftar G4-0")

Asas: P48 `p48_invalid` ialah kegagalan pengukuran (critic Opus `notes/P48_CRITIC.md`: penganggar SE sd-antara-rantai memberi z ≈ t₃₁ dan se = 0 pada kebarangkalian ekstrem; penganggar gagal `rows_ok` atau gate 4.96 dalam 400/400 simulasi sampler exact); dan port GPU `gpu_port/` (Opus pusingan 10: 9.50/10, `gpu_equivalent` pada skop fixture; A4 bitwise 260/260 di Tesla T4). G4 ialah "latihan dan penilaian beku" (`TERRA_TRAINING_APPROACH_REVIEW.md` §4).

**Skop pindaan ini:** hanya peringkat **G4-0** (lokal, Modal USD 0, GPU USD 0). **G4-1** (latihan hibrid di GPU/Modal) **tidak dibenarkan** oleh pindaan ini; ia memerlukan Pindaan 51 yang menetapkan T, pilihan sampler dan kos, dan kelulusan pengguna.

### 1. Peraturan skor z\* (menggantikan z sd-antara-rantai untuk gate G4)

Untuk satu posterior dengan bacaan sejuk x (C = 32 rantai × n sampel; N = C·n), oracle exact r, dan `stats_fc(x)` (min m, ESS, R-hat):
- τ̂ = N / ESS, dengan lantai 1; n_eff = N / τ̂; λ = n_eff · min(r, 1 − r).
- Jika λ ≥ 20: z\* = (m − r) / √(r(1 − r) / n_eff); p = 2(1 − Φ(|z\*|)).
- Jika λ < 20: ujian binomial exact dua hujung (`scipy.stats.binomtest`) dengan n = round(n_eff), k = round(m · n_eff), kebarangkalian r, kaedah `minlike`.
- Syarat se > 0 **dibuang**. Rantai degenerat (semua bacaan sama) dinilai oleh ujian ini sahaja; diagnostik campuran ialah `mix_ok` = degenerat, atau (R-hat ≤ 1.05 dan ESS ≥ 400).
- **Penolakan:** p < **α\* = 1.0e-7** (union bound: FWER ≤ m · α\*; m ≤ 72,000 → ≤ 0.0072 jika kadar sebenar = α\*).

### 2. Pengesahan null (wajib sebelum peraturan dipakai)

- Model: 10^8 ujian simulasi; setiap satu 32 rantai × 100 bacaan Markov dua keadaan pegun dengan marginal r dan autokorelasi lag-1 ρ ∈ {0, .3, .6, .8} (τ = (1+ρ)/(1−ρ) ∈ {1, 1.9, 4, 9}); anggaran melalui `stats_fc` yang sama dan peraturan §1.
- r: separuh daripada oracle 14,400 posterior P48 (`.p48_rows.json.gz`, dibaca sahaja), separuh daripada set tekanan {1e-4, 3e-4, 1e-3, .003, .01, .1, .5, .9, .99, .999, .9997}; ρ seragam.
- **Lulus** jika bilangan penolakan pada α\* = 1.0e-7 ≤ **20** daripada 10^8 (jangkaan 10; had atas FWER ≤ 72,000 · 2e-7 = 0.0144, iaitu "≈ 0.015"). Dilaporkan juga pada α ∈ {1e-2, 1e-3, 1e-4, 1e-5, 1e-6}.
- **Kuasa (deskriptif):** untuk r ∈ {.01, .1, .5, .9, .99}, anjakan mutlak {.005, .01, .02, .05} dan ρ ∈ {0, .6}: 20,000 ujian setiap sel; kadar penolakan pada α\*.

### 3. Margin kesetiaan daripada trajektori exact dan IID

Setiap seed ∈ {17, 29, 43}: mula daripada θ_s `IB2_{seed}_start`, Adam dipulihkan (U0 = 500), B = 16, minibatch `SeedSequence([40, seed, t])`, **T = 300**, checkpoint t ∈ {100, 200, 300}.
- Lengan exact dan K = 10 replikat IID (`iid_post`, M = 1,000, `SeedSequence([40, 9, seed, k, t])`, seperti P40/P48), classical.
- d_iid(t) = ‖θ_t^iid,k − θ_t^exact‖₂; **δ_s(t) = 3 × median_k d_iid(t)**.
- L_dev(t) = `host.loss` atas FIT-dev (10,000 window; "held-out cue CE (model loss)" seperti P38); **ε_s(t) = 3 × median_k |L_dev(θ_t^iid,k) − L_dev(θ_t^exact)|**.
- Nilai δ dan ε dilaporkan dan **dikomit sebelum G4-1**; G4-1 menggunakannya tanpa ubah.

### 4. Fixture dan ujian

F1: hanya `pw4_center` dan `pw4_cues` dibaca; pw2 hash sama P38; θ_s sha256 sama manifest P38; R1 (beza Adam dipulihkan ≤ 1e-8). F2: ujian unit z\* (degenerat, k = 0, k = n, λ sempadan 20, NaN/Inf ditolak, p monoton). F3: jadual `decide_g4_0` fail-closed (null E, kuasa, kelengkapan margin, finite). Lean: tiada tuntutan baharu yang boleh diformalkan selain union bound (m · α\*); direkod.

### 5. Verdict

1. `g4_0_invalid`: fixture gagal, nilai bukan finite, margin tidak lengkap (3 seed × 3 checkpoint × 2 jenis), atau bilangan simulasi tidak tepat 10^8.
2. `g4_0_rule_fail`: penolakan null pada α\* > 20.
3. `g4_0_pass`: selainnya.

### 6. Rekod, kos, had

- MLflow run `g4-0-calibration` (`execution_tier` classical, `device_class` cpu_gpu_simulator, `semcor_read=false`, `pw_eval_read=false`). Kos Modal dan GPU USD 0; laptop ~2–3 jam CPU (null 10^8 selari + trajektori).
- Had: null menggunakan rantai Markov dua keadaan, bukan keluaran sampler sebenar; kalibrasi ekor hanya sehingga α\* = 1e-7; kuasa deskriptif; ε berasal daripada replikasi IID dan bukan margin non-inferiority populasi; dev sahaja (FIT-dev bukan penilaian bebas); locked test, holdout, PW-EVAL dan SemCor tidak disentuh.

Status: **beku**.

## Pindaan 50a: pembaikan prospektif G4-0 (BEKU)

Status: **BEKU** (3 Disember 2026; arahan pengguna: "Komit dan bekukan"). Pembekuan ini bukan kelulusan untuk menjalankan mana-mana stage; `smoke`, setiap run Modal dan `mc` (GPU) memerlukan anggaran dan kelulusan sendiri. G4-0 belum dijalankan. Draf asal: `notes/PINDAAN_50A_DRAF_V12.md` (9.5/10, `notes/OPUS_PINDAAN_50A_V12_CRITIC.md`; skor menilai reka bentuk, bukan keputusan), dengan dua pembaikan perkataan (§7, §9) dan SHA kernel (§7). Sejarah v2–v11 ada dalam `notes/`. Kod `g4_dp_bound.py`, `decide_g4_0` baharu dan driver stage belum ditulis.

**Hubungan dengan Pindaan 50 (`6812c81`, kod `9fdb51d`):** apabila dibekukan, 50a menggantikan §1 (z\*, α\* = 1.0×10⁻⁷), §2 (null 10⁸), §3 (margin δ/ε) dan §5 (verdict) Pindaan 50 secara prospektif, sebelum sebarang run, dengan §1–§7 dokumen ini. §4 F1 Pindaan 50 (hash pw2/pw4, sha256 θ_s, R1 Adam ≤ 10⁻⁸) kekal dan disemak dalam `manifest`. F2 dan F3 digantikan oleh `dp`/`parity` (§3) dan `decide_g4_0` (§7). §6 dipinda seperti §11. Jika teks bercanggah, 50a terpakai.

### 0. Keputusan DP yang menjadi asas (Opus, Modal CPU, USD ≈ 0.01) [Ukur]

Kadar tolak peraturan A ialah fungsi K (jumlah bacaan 1) sahaja bagi kelas teruji; penapis out-of-domain hanya membuang penolakan ([Lean] `filter_only_removes`). Had selang DP (3,010 nilai r dalam [1e-4, .5], 14 nilai ρ [grid sijil terdahulu; grid beku stage `dp` ialah 9 nilai ρ ∈ {0, .05, …, .4} dalam §3], pembundaran ke atas; nisbah had selang/titik 1.01; setiap set tolak ialah dua ekor bersambung dan ambang tidak menurun dengan r): **pada u_eff = 1.157×10⁻⁷, ρ = .4, r ≥ 3×10⁻⁴: terburuk 7.06×10⁻⁸ (margin 1.64×); ρ = .42 gagal (1.41×10⁻⁷); r_lo minimum yang lulus pada ρ = .4 ialah 2.98×10⁻⁴.** Dengan r_lo = **10⁻³** (dipilih daripada DP sahaja) margin ialah 5.4× pada ρ = .4 dan ρ sehingga .44 lulus. Nilai v3 (ρ ≤ .44 selamat pada r ≥ 3×10⁻⁴) adalah salah dan **dibuang**; angka v3 dikira pada u = 2.31×10⁻⁷ dan grid kasar, tidak dirujuk.

### 1. Tuntutan L2 (bersyarat)

**Andaian A1.** Bagi setiap ujian (seed, t, attempt a, posterior i) dengan min(r_i, 1 − r_i) ≥ r_lo = 10⁻³, **bersyarat pada sejarah sebelum ujian itu (θ_t, keadaan Adam dan semua bacaan terdahulu)**, 32 rantai ialah rantai Markov dua keadaan pegun yang bebas dengan marginal r_i dan ρ ∈ [0, ρ_dom], ρ_dom = .4. Sijil DP mengira ρ ∈ {0, .05, …, .4}; U didapati meningkat dengan ρ pada grid halus (57 nilai ρ ∈ [.30, .44], 5 nilai r; kritik v5), tetapi ini tidak dibuktikan; U(ρ = .44, r ≥ r_lo) = 9.3×10⁻⁸ ≤ u_eff menjadi penampan. Kesetaraan dengan "τ ≤ 2.33" berlaku hanya untuk Markov dua keadaan.
**Tuntutan.** Di bawah A1, P(tolak palsu) ≤ U_DP ≤ u_eff bagi setiap ujian, dan FWER ≤ m·u_eff = 0.01 (union bound, [Lean] `union_bound`, tanpa kebebasan antara ujian). Di luar A1 **tiada jaminan**: L2 ialah diagnostik. "Teruji" ialah peristiwa rawak; A1 dikenakan ke atas **setiap** ujian dengan r dalam julat (bukan hanya yang kebetulan teruji), dan syarat r ditentukan oleh oracle pada θ_t, bukan oleh trace.
- Posterior dengan min(r, 1 − r) < r_lo dilabel **unresolved-by-design** sebelum bacaan dibuat; dikira dalam bajet langkah (§4) dan tidak diuji.
- **Margin dan fallback beku sebelum run, hanya daripada DP:** jika sup U_DP > u_eff pada ρ = .4 untuk r ≥ r_lo, ρ_dom turun .35, kemudian .3; jika .3 gagal: `g4_0_rule_fail`. Tiada data G4 digunakan untuk keputusan ini.

### 2. Peraturan A (tidak berubah)

τ_max = 4 tetap; n_A = 800; k = ⌊K/4 + 1/2⌋ = (K + 2)//4 ([Lean] `round_half_up_div4`); normal bila n_A·min(r, 1−r) ≥ 20, jika tidak `binomtest` dua hujung; α\* = 2.0×10⁻⁷; degenerat dua hujung p = min(1, 2·p_arah) ([Lean] `two_sided_degenerate_valid`) dengan label unresolved bila λ > 7 dan p_deg ≥ α\*; N = 3,200 (C = 32, n = 100) **tetap**. Rule A dan sijil DP hanya meliputi N = 3,200.

### 3. Sijil null (kriteria verdict)

- **Stage `dp`:** kod `scripts/g4_dp_bound.py` (belum ditulis; ditulis dan diuji **selepas** spec dibekukan; dikomit sebelum run), had selang untuk grid r ≥ 3,000 titik log dalam [r_lo, .5] (simetri r ↔ 1 − r), mesti termasuk r = .025, titik ±1 sekitar suis normal/binomial (λ_A = 20), r_deg = 1 − (α\*/2)^(1/32) dan ambang minoriti 5; ρ ∈ {0, .05, …, .4}; semak set tolak ialah dua ekor bersambung dan ambang tidak menurun; pembundaran ke atas direkod; sup mesti ≤ u_eff = 0.01/m.
- **Stage `parity`:** set tolak setiap K ∈ {0…3200} pada setiap r grid mesti sama antara DP dan `g4_vec_jax.rule_A_core`/`g4_vec.rule_A`; sebarang perbezaan = `g4_0_rule_fail`.
- Stage `mc` (Modal GPU, deskriptif, tidak menentukan verdict): 5×10⁸ ujian pada strata ρ ∈ {0, .2, .4} (r ≥ r_lo) sebagai semakan silang kernel↔DP (setiap kiraan ≤ had DP + 3σ Poisson), dan strata ρ ∈ {.55, .7, .85} sebagai pelabelan sempadan domain.

### 4. Pengulangan, m dan penjaga langkah

- **Langkah inconclusive** (unresolved-by-design + unresolved + OOD ≥ 3 daripada 48; atau sebarang degenerat λ > 7) diulang **sekali** (cap = 1): semua 48 posterior dibaca semula dengan N = 3,200 dan kunci `[501, 4, seed, t, posterior, attempt]`, attempt ∈ {0, 1} (attempt 0 ialah bacaan asal). θ dikemas kini dengan bacaan attempt yang conclusive. Kedua-dua attempt direkod dan dikira dalam m. Jika kiraan unresolved-by-design sahaja sudah ≥ 3 (deterministik dalam θ_t), tiada ulangan dibuat: terus `step_inconclusive_stop`. Jika attempt 1 masih inconclusive: henti, `g4_0_envelope_fail` (sebab `step_inconclusive_stop`).
- **Penolakan pada lengan hibrid:** jika mana-mana posterior teruji pada mana-mana attempt memberi p < α\*, ia direkod sebagai `hybrid_reject`. Ulangan tidak memadamnya, dan langkah dengan `hybrid_reject` tidak diulang. Run berhenti sebelum update langkah itu.
- **m = 48 × 3 seed × T_max (300) × (1 + cap) = 86,400; u_eff = 0.01/86,400 = 1.157×10⁻⁷.** Satu nama sahaja: u_eff.
- **Penjaga langkah bukan jaminan** dan tidak mengira posterior yang lulus τ̂ ≤ 4. Senario buruk dengan r_lo = 10⁻³ [Ukur DP; Lean `selection_rlo1e3_worst`, `v5_r026_count_stale`]: bahagian dalam domain terburuk 86,400 × 2.13×10⁻⁸ = 0.0018; baki 0.0082. Pada ρ = .55, ≈ 2,560 ujian pada r ≈ 10⁻³ (DP 3.2×10⁻⁶) atau ≈ 4,750 ujian pada r ≈ .026 (DP 1.7×10⁻⁶) cukup untuk melebihi 0.01. Rujukan fixture P48 (t < 100, bukan jaminan): jika setiap ujian pada taburan r P48 mempunyai ρ = .55, jumlah had ≈ 0.0053 (ρ = .5: 0.0007). Risiko ini dilaporkan sebagai tidak ditutup.
- Kos r_lo = 10⁻³ (fixture P48, 14,400 ujian, t < 100; kritik v5): 0.08% posterior dikecualikan (r_lo = 3×10⁻⁴: 0.03%); paling banyak 1 posterior bermasalah setiap langkah; penjaga tidak pernah tercetus; 0 degenerat λ > 7. Jangkaan degenerat λ > 7 sepanjang T = 300: 0.007 (ρ = 0) hingga 0.18 (ρ = .4).
- **L4a (amaran sahaja, tidak menukar verdict):** (i) kegigihan per posterior (indeks tetap): tandakan posterior dalam τ̂ ∈ (3, 4] atau OOD dalam ≥ 20% langkah, bersama r; (ii) Rujukan P48 (14,400 bacaan, t < 100): τ̂ median 1.016, q99 1.82, q99.9 2.23, maks 3.09, 1 bacaan > 3. Amaran jika ≥ 2 posterior dalam τ̂ ∈ (3, 4] pada satu langkah, atau mana-mana posterior gigih ≥ 20% langkah. Hash fail rujukan direkod dalam manifest. Nota: jalur τ̂ (3, 4] tidak membezakan ρ = .4 daripada ρ = .7.
- L4b (deskriptif): 2×10⁶ langkah simulasi, 46 posterior dalam domain + 2 tekanan; kadar tanpa syarat dan bersyarat dengan penyebut sebenar; tiada dakwaan CP.

### 5. L1 (envelope) dengan nilai beku

Seed {17, 29, 43}, T = 300, Adam dipulihkan, B = 16, minibatch `SeedSequence([40, seed, t])`; trajektori exact; **20 replikat IID envelope** (M = 1,000; ruang nama `[501, 2, seed, rep, t, posterior]`) dan **20 replikat IID kalibrasi berasingan, M = 1,000** (`[501, 3, seed, rep, t, posterior]`, bukan sebahagian envelope); lengan hibrid `[501, 4, seed, t, posterior, attempt]`.
- Statistik: D = max_{t ≥ 10} d(t)/d_ref(t); G = purata_t `rel_err(t)` (`Q.audit`, lantai ‖g‖ = 10⁻³, denominator dibekukan); Lm = max_{12 checkpoint} |L_dev(θ_t) − L_dev(θ_t^exact)|.
- d(t) = ‖θ_t − θ_t^exact‖₂; d_ref(t) = median d_k(t) atas 20 replikat envelope, sama untuk semua lengan. Lm dinilai pada 12 checkpoint t ∈ {25, 50, …, 300}. Gate D/G/Lm dinilai selepas t = 300. 'Sebelum optimizer update' hanya merujuk kepada keputusan langkah dalam §4 (termasuk penolakan hibrid).
- **Gate (setiap seed secara berasingan):** bagi seed s, hibrid lulus jika D_s dan G_s ≤ 1.25 × max merentas 20 replikat envelope seed s, dan Lm_s ≤ max(10⁻³, 1.25 × max Lm envelope seed s). Gate L1 lulus hanya jika ketiga-tiga seed lulus. **Semakan kalibrasi (menggantikan LOO):** setiap replikat kalibrasi dinilai dengan gate yang sama; bagi setiap seed paling banyak 1 daripada 20 boleh gagal (faktor 1.25 tidak diubah), jika tidak `calibration_fail` (di bawah verdict `g4_0_envelope_fail`); **Lm** (ambang dalam gate di atas): replikat kalibrasi tidak dinilai pada Lm. Lm **tidak** tertakluk kepada semakan kalibrasi atau LOO (statistik half-normal). Nilai 10⁻³ ialah lantai kejuruteraan (hingar IID ΔL purata ≈ 3×10⁻⁴ dalam P48), bukan had saintifik.
- [Kritik v5] Tanpa faktor 1.25, P(calibration_fail) = 1 − (59/78)³ ≈ 0.57 di bawah pertukaran bebas; dengan 1.25 dan model random walk yang dipadankan dengan P48, 0 kegagalan dalam simulasi. Semakan kalibrasi hanya menangkap ekor berat atau replikat tidak boleh tukar; ia bukan ujian kuasa.
- **Lengan bias:** 8 seragam (η ∈ {±.05, ±.1, ±.2, ±.4}) + 6 setempat (η_loc ∈ {±.5, ±1, ±2} pada min(r, 1−r) < .05) = 14 lengan, setiap satu pada M = 3,200 (menentukan η\*) dan M = 1,000 (laporan): 28 trajektori setiap seed. Ruang nama `[501, 5, seed, arm, M, t, posterior]`.
- "Dikesan" = gate hibrid (D, G atau Lm) dilanggar dalam T = 300. **η\*** (bagi setiap arah dan bentuk) = η terkecil supaya η itu **dan semua η yang lebih besar** dalam arah/bentuk yang sama dikesan pada 3/3 seed. Jika tiada: 'tidak dikesan dalam grid', dan tiada tuntutan pengesanan dibuat. Ini **bukan anggaran kuasa** (3 seed); tuntutan G4-1 dihadkan kepada arah dan bentuk yang diuji.
- Bekukan juga: keputusan langkah (§4: inconclusive, `hybrid_reject`) dibuat sebelum optimizer update pada langkah itu. Gate D/G/Lm hanya dinilai selepas t = 300.

### 6. L3 (kawalan), kuasa

- (a) artifak post-hoc `.p41/.p43_results.json` (hash direkod, N = 32,000): ≥ 18/20 OLD ditandakan pada T1 dan T2; 0/80 CF ditolak secara statistik.
- (b) kanari baharu N = 3,200 (checkpoint P41, target T1/T2/T3/C0, M3; 20 kunci `[501, 6, target, arm, key]`): tanpa CF ditandakan ≥ 18/20 pada T1 dan T2; dengan CF ditandakan ≤ 4/80. **Rekod dua angka berasingan**: ditandakan oleh penolakan statistik; ditandakan oleh OOD/unresolved/degenerat sahaja (yang kedua menunjukkan peraturan tidak meluluskan sampler rosak, bukan bahawa ia menolak).
- 80 sel kuasa (logit) seperti v3 §6, deskriptif; unresolved/OOD dikira tidak dikesan.

### 7. Fail-closed, stage dan verdict

- **Senarai stage (semua wajib, tertib):** `manifest` (hash spec/kod/env/data pw4, SHA kernel dan SHA driver, backend, harga, seed) → `dp` → `parity` → `smoke` (§9) → `traj` (setiap seed: exact + 20 envelope + 20 kalibrasi + 28 lengan bias = 69 trajektori klasik, dan 1 trajektori hibrid; jumlah 207 klasik + 3 hibrid) → `control` → `power` → `mc` → `final`. Setiap stage: input hash, ID unik (butir di bawah), tulis atomik, satu run sahaja, tiada retry; run gagal direkod; seed null/kanari/trajektori dibekukan dalam spec (tiada "seed shopping").
- `mc` wajib hanya jika kelulusan GPU berasingan direkod sebelum `manifest`. Jika tidak, `manifest` merekod `mc = not_approved`, stage itu tidak dijalankan, dan `decide_g4_0` tidak menganggapnya sebagai stage hilang (`mc` tidak menentukan verdict).
- ID unik `(stage, lane, seed, arm, M, rep, t, posterior, attempt)`, dengan lane ∈ {exact, env, cal, bias, hyb, canary, mc, l4b, power}. Medan yang tidak berkenaan = null. Ruang nama `[501, 1, …]` tidak digunakan.
- **Pengawal kos:** sebelum setiap (seed, t) hibrid, unjuran = kos had atas Modal CPU 50a terkumpul sejak `manifest` + p90 saat dibilkan setiap (seed, t) (termasuk attempt 1; sebelum ada data, guna masa smoke) × bilangan (seed, t) berbaki × 1.25 × `g23_common.RATE_UPPER` (5.262×10⁻⁵ USD/s) + USD 0.05 rizab `control`. Jika unjuran > USD 4.0, atau jika kumulatif had atas Modal CPU projek (nilai awal direkod dalam `manifest`) + unjuran > USD 9.50, run berhenti sebelum langkah itu dengan `paused_cost` (bukan verdict). Run hanya boleh disambung dengan kunci yang sama selepas pindaan yang menaikkan had (§9) dan kelulusan pengguna; jika tidak disambung: `g4_0_invalid`.
- `decide_g4_0` baharu dengan ujian negatif (NaN, ε < 0, kiraan bukan integer, stage hilang, duplikasi, chunk lama, ID tidak unik) dilaksanakan dan diuji **sebelum** run; kod beku `run_g4_0.py:128-133` tidak digunakan.
- `null_cell` dengan array r: pembetulan slicing (offset `done`, tiada `np.resize`, padding tidak dikira; ujian n_tests > chunk dan chunk akhir separa; 7/7 ujian kernel lulus pada CPU) dikomit dalam `5306abd` sebelum pembekuan. SHA-256: `scripts/g4_vec_jax.py` `0c79231ce07ec6a214b0d250344028e4741f10e76e6e60999baaa4b4716555e4`; `scripts/g4_vec.py` `6c30e71d38fbc59d6595dd6bc1193963e7db9a6890801ee793ffda865494e2c0`.
- Jika `dp` atau `parity` gagal, stage seterusnya tidak dijalankan; verdict `g4_0_rule_fail`. Jika `traj` berhenti (`step_inconclusive_stop`) atau gate gagal, `control`, `power` dan `mc` tetap dijalankan dan dilaporkan; verdict tidak berubah. `final` = `decide_g4_0` atas rekod semua stage dan log MLflow; tiada pengiraan baharu.
- Jika `smoke` gagal kesamaan: `g4_0_invalid`. Jika unjuran penuh (§7, selepas smoke) melebihi had: `paused_cost`, dan `traj` tidak dimulakan.
- **Gangguan infrastruktur bukan retry:** jika sambungan Modal putus atau bekas mati, run disambung daripada keadaan atomik terakhir dengan kunci RNG yang **sama** (seperti Pindaan 48a). Langkah yang sudah direkod mesti sama hash. Sebarang bacaan semula dengan kunci baharu dilarang. Saat yang hilang dikira dalam kos dan direkod.
- Ruang nama RNG: `mc` `[501, 7, stratum, chunk]`; L4b `[501, 8, chunk]`; kuasa `[501, 9, cell, rep]`.
- **Verdict (tertib):** `g4_0_invalid` → `g4_0_rule_fail` (DP sup > u_eff selepas fallback ρ_dom, atau parity gagal) → `g4_0_controls_fail` → `g4_0_envelope_fail` (termasuk `hybrid_reject`, `step_inconclusive_stop`, gate D/G/Lm, `calibration_fail`) → `g4_0_pass`. Degenerat dalam strata tekanan, L4a, L4b, `mc` dan kuasa: laporan sahaja, tidak menentukan verdict.

### 8. Daripada calon Terra v4b (diambil, bukan ditulis semula)

Ruang nama RNG berasingan setiap stage; ID unik; tulis atomik; prefix henti yang sah (bukan `invalid`); kegagalan kalibrasi dikira dalam penyebut; "flagged" kanari = ralat ≥ .02 atau degenerat atau minoriti < 5 atau τ̂ > 4 atau R-hat tak finit. Bukan diambil: L2 laporan sahaja (50a mengekalkan sijil DP bersyarat), jadual gradient `.05/.99` pada T = 8 (skop berbeza); dua calon boleh dibandingkan selepas kritik.

### 9. Kos

Sijil DP §0 sudah dijalankan (Modal CPU, ≈ USD 0.01). Trajektori klasik dan stage `dp`, `parity`, `power` dan L4b dijalankan secara lokal (USD 0, seperti P48). `control` dijalankan di Modal CPU dalam had §9. Hibrid PT+CF CPU (sampler rasmi, tanpa cache ladder): 43,200 bacaan × 2.0–2.45 CPU-s (P48: 7,797 s bersih; 9,517 s termasuk kehilangan retry) ≈ USD 1.5–1.9 nominal, 4.6–5.6 had atas, dan ≤ 11.1 jika setiap langkah diulang. Kos kanari kecil (≲ USD 0.02 had atas). **Masa dinding (dengan cache, 12 bekas):** ≈ 1–2 jam untuk 300 langkah [Inferens]; ≈ 11–16 jam lokal tanpa cache (Pindaan 48c).

**GPU (berasingan daripada had CPU):** `mc`: ≈ 5×10⁸ ujian pada T4 ≈ USD 0.05–0.10. Memerlukan kelulusan GPU sendiri.

**Pelaksana lengan hibrid (keputusan pengguna, 3 Disember 2026: "Modal CPU + cache"):** Modal CPU, sampler rasmi (`fast_pt.pt_cf_cached`, setting M3) tidak ditukar, ditambah cache ladder (`cached_classical`, `gpu_port/src/batch_harness.py`; ujian `gpu_port/tests/test_ladder_cache.py`). Anggaran [Inferens, kritik v6]: ≈ USD 1.0 nominal / ≈ 3.1 had atas, ≈ 3.8 dengan kehilangan retry. **Had G4-0 beku: USD 4.0 had atas (`RATE_UPPER`) untuk semua stage Modal CPU 50a, termasuk `smoke` dan `control`, dikira bermula dari `manifest`.** Pengawal juga berhenti jika kumulatif had atas Modal CPU projek melebihi USD 9.50 (§7). Selepas smoke, pengguna boleh menurunkan had ini, tetapi menaikkannya memerlukan pindaan. (Had 4.0 disahkan pengguna, 3 Disember 2026: "Ya, sahkan 4.0". Pengesahan had ini bukan kelulusan untuk menjalankan mana-mana stage.) Jika setiap langkah diulang, had ini tidak cukup dan pengawal memberi `paused_cost`.

**Pelaksanaan cache:** setiap job Modal memproses posterior daripada satu (seed, t, attempt) sahaja dalam satu blok `with cached_classical():`. Skop cache ialah satu job; memo dibuang selepas job (≈ 5 × 64 MB setiap θ). Bentuk bekas beku: `cpu=1.0, memory=2048` (sepadan dengan `g23_common.RATE`), 4 window (12 posterior) setiap job, `max_containers=12`, seperti P48. Susun atur satu posterior setiap bekas dilarang kerana ia membatalkan cache. `gpu_port/src/batch_harness.py` ditambah ke imej dan SHA-nya direkod dalam `manifest`. Angka 98 s → 6.1 s (`BENCHMARKS.md`) diukur pada 144 posterior dengan 3 θ dalam satu proses; dengan 12 job setiap langkah, ladder dengan cache dijangka ≈ 2× angka itu [Inferens]. Smoke yang menentukan.

**Stage `smoke` (selepas `parity`, sebelum `traj`; memerlukan pradaftar dan kelulusan sendiri; anggaran ≈ USD 0.02, had 0.10):** satu langkah hibrid (48 posterior, seed 17, t = 0) di Modal CPU dengan dan tanpa cache pada kunci yang sama. Kriteria: bagi 48/48 posterior, `trace_sha256`, oracle r, K, τ̂, p dan label Rule A mesti sama bitwise antara larian dengan cache dan tanpa cache. Smoke menggunakan susun atur beku (4 job × 12 posterior). Dalam setiap job, larian tanpa cache dijalankan dahulu, kemudian larian dengan cache. Masa dalam proses bagi setiap bahagian diukur dengan `time.perf_counter()` dan direkod. Masa unjuran = Σ atas 4 job seed 17 (saat fungsi yang dibilkan − saat dalam proses bagi bahagian tanpa cache). Unjuran kos penuh = masa itu × 300 × 3 × 1.25 × `RATE_UPPER`. Hasil Rule A smoke disegel: hanya hash dan masa dipaparkan sebelum `traj`. Hasil itu mengikat, iaitu baris `traj` (seed 17, t = 0, attempt 0) mesti sama hash; jika tidak: `g4_0_invalid`. Jika kesamaan dengan/tanpa cache gagal: `g4_0_invalid`. Unjuran ini kemudian disemak dengan formula penuh §7 sebelum (seed, t) pertama; jika melebihi had: `paused_cost`. SHA kod cache direkod dalam `manifest`. Kunci smoke ialah kunci attempt 0 langkah itu. Tiada extro-sim.

### 10. Had

Markov dua keadaan pegun ialah model stres, bukan PT+CF (autokorelasi tidak geometri, basin, `hinton_init` tidak pegun); A1 tidak boleh disemak daripada satu jejak (hanya L4a); selection effect pada ρ ≥ .5 dengan r kecil tidak ditutup; oracle bergantung pada θ_t; FIT-dev untuk kalibrasi; tiada locked test; L1/L2 memerlukan oracle (k ≤ 2) dan tidak dipindahkan kepada k > 2 atau Z1; pesaing terkecil: fixture mudah (τ ≈ 1) — sampler yang terlepas basin berjisim < ~1% mungkin lulus. Tiada tuntutan semantik atau cip.

### 11. Bukan skop 50a

G4-1, baseline, locked test, HF: Pindaan 51. **50a meminda Pindaan 50 §6 (lokal, USD 0)** untuk: lengan hibrid, `smoke` dan `control` (Modal CPU, had §9), serta `mc` (Modal GPU, kelulusan berasingan). Tag MLflow lengan hibrid: `execution_tier=thrml_simulator`, `device_class=remote_simulator`, `host_move=cluster-flip` (seperti P48). Lengan klasik kekal `classical` / `cpu_gpu_simulator`. Pilihan sampler G4-1 kekal dalam Pindaan 51.

## Pindaan 50b: kriteria stage `control` G4-0 (BEKU)

Status: **BEKU** (4 Disember 2026; arahan pengguna: "Komit dan bekukan"). Menjelaskan §6 (a), (b) dan butir "flagged" §8 Pindaan 50a; semua yang lain tidak berubah, dan jika teks bercanggah tentang stage `control`, 50b terpakai. Pembekuan ini bukan kelulusan untuk menjalankan mana-mana stage. G4-0 belum dijalankan; kod `control`, pindaan `decide_g4_0` dan tambahan `HASHED` belum ditulis. Asal: `notes/PINDAAN_50B_DRAF_V2.md` (v2 dinilai 8/10, `notes/OPUS_PINDAAN_50B_V2_CRITIC.md`; C1–C3 dimasukkan selepas skor itu dan tidak disemak semula oleh pengkritik; satu hantar semula selepas tamat masa ialah keputusan pengguna). Skor menilai reka bentuk, bukan keputusan.

### Mengapa

1. §6(a) meminta "0/80 CF ditolak secara statistik" pada N = 32,000, tetapi Rule A dan sijil DP hanya ditakrifkan untuk N = 3,200 (§2). [Ukur: teks spec]
2. §8 mentakrifkan "flagged" dengan ralat ≥ 0.02, tanpa penolakan statistik, tetapi §6(b) meminta kiraan penolakan statistik diasingkan. [Ukur: teks spec]

### 1. (a) Artifak post-hoc menjadi deskriptif

- Artifak: `.p41_results.json` (SHA-256 `5dd3b4729fc70cd7d5aaf89e32cbef35fdffc53c6d7c0837e65b46f0b1930a7f`, 40 baris) dan `.p43_results.json` (SHA-256 `299d461a17cb1a24c5c9fd0536340c6603a07166df8881db4579efb0c423b830`, 160 baris).
- Laporkan bagi setiap (fail, target, lengan): bilangan dengan |min − oracle| ≥ 0.02, degenerat, τ̂ > 4, R-hat tidak finit, minoriti < 5 (daripada min × 32,000).
- Tiada p-value dan tiada kesan pada verdict. Fail hilang atau hash berbeza: `g4_0_invalid`.
- Ini melonggarkan 50a secara teks: syarat artifak tidak lagi menentukan verdict. Artifak itu sudah dilihat sebelum spec ditulis dan syarat lama pasti dipenuhi, jadi ia tidak membawa bukti bebas.

### 2. (b) Kanari baharu menentukan verdict, dengan label Rule A

- θ daripada `run_p41.reconstruct` (F1: beza oracle ≤ 1×10⁻¹² pada t5/t6; hanya `pw4_center` dan `pw4_cues`). Sasaran daripada `run_p41.targets`. Oracle direkod: T1 0.409, T2 0.0263, T3 0.184, C0 0.691.
- Sampler `fast_pt.pt_cf_cached`, setting M3 (warm 50, 100 segmen, 32 rantai; N = 3,200).
- Kunci `[501, 6, target, arm, key]`: C0 = 0, T1 = 1, T2 = 2, T3 = 3; tanpa CF = 0, dengan CF = 1; key = 0…19. Kunci JAX: `key(501)` dilipat dengan (6, target, arm, key); `rng` = `SeedSequence` senarai sama; `cf_rng` = senarai + [7] (tanpa CF: `None`).
- **Ditandakan** = `read_posterior` tidak memberi "tested tanpa penolakan": p < α\* (2.0×10⁻⁷), unresolved, unresolved-by-design, OOD atau degenerat λ > 7.
- **Lulus** jika tanpa CF ditandakan ≥ 18/20 pada T1 **dan** ≥ 18/20 pada T2, **dan** dengan CF ditandakan ≤ 4/80. Tanpa CF pada T3 dan C0 dilaporkan sahaja.
- Rekod berasingan setiap sel: (i) penolakan statistik; (ii) ditandakan tanpa penolakan; (iii) bilangan |min − oracle| ≥ 0.02 (takrif §8, kini deskriptif untuk kanari).
- **Bacaan deskriptif berdaftar (T3 tanpa CF):** bilangan run "tested tanpa penolakan" dengan |min − oracle| ≥ 0.02, dilabel "bias disahkan oleh Rule A". Tidak mengubah verdict; wajib dalam had laporan akhir.

**Tafsiran yang dibenarkan.** Lulus bermaksud: pada T1 dan T2, label Rule A (`read_posterior`) tidak mengesahkan bacaan sampler tanpa CF, dan pada T1, T2, T3 dan C0 bacaan PT+CF M3 disahkan. Ia **tidak** bermaksud gate langkah G4 menghalang update. `step_decision` hanya menghalang update jika ada penolakan (p < α\*, berhenti terus), degenerat λ > 7 atau ≥ 3/48 posterior tidak teruji (diulang sekali, berhenti pada attempt 1; unresolved-by-design ≥ 3 berhenti terus). Satu atau dua posterior OOD atau unresolved dalam satu langkah tetap memberi `update`, dan min bacaannya digunakan dalam gradien. Perlindungan terhadap bias pada minoriti posterior ialah L1 (D/G/Lm), bukan kanari ini. Kanari juga tidak menunjukkan bahawa Rule A mengesan bias secara statistik, melainkan kiraan (i) sendiri menunjukkannya. Ramalan [Inferens] ialah (i) ≈ 0 pada T1 dan T2 kerana τ̂ > 4 hampir pasti.

#### Denominator, rekod dan fail-closed

- Denominator tetap: 8 sel (4 sasaran × 2 lengan) × 20 kunci = 160 baris. ID setiap baris: `make_id('control', 'canary', arm=arm, rep=key, posterior=target)`.
- Stage `control` menulis `status='ok'` hanya jika: 160 baris lengkap dengan ID unik; setiap `read_posterior` selesai tanpa exception; setiap p dan τ̂ yang digunakan finit; oracle remote berbeza daripada oracle F1 ≤ 10⁻¹⁰; hash artifak (a) sepadan.
- Jika mana-mana syarat gagal, ia menulis `status='invalid'`, dan `decide_g4_0` sedia ada memetakannya kepada `g4_0_invalid`. Exception, NaN atau baris hilang **tidak pernah** dikira sebagai "ditandakan".
- Nilai ID ialah integer kod: `arm` ∈ {0, 1} (0 = tanpa CF), `rep` ∈ {0..19}, `posterior` ∈ {0, 1, 2, 3} (C0, T1, T2, T3).
- Rekod mengandungi:
  - `n_rows`;
  - `rows`: satu entri bagi setiap ID, dengan `label`, `p`, `tau`, `K`, `mean`, `oracle`, `trace_sha256`, `rule_cls`;
  - `counts[target][arm] = {flag, reject, flag_no_reject, err02, tested_no_reject_err02}` (integer), dengan kunci JSON rentetan `'0'..'3'` dan `'0'`, `'1'`;
  - `f1 = {oracle_max_abs_diff, keys_read, ok}` daripada `run_p41.reconstruct`.
- `status='ok'` juga memerlukan:
  - `f1.ok` (beza ≤ 10⁻¹² pada t5/t6, dan `keys_read` = `['pw4_center', 'pw4_cues']`);
  - setiap label `unresolved` mempunyai `rule_cls == 2`, setiap `ood` mempunyai `rule_cls == 3`, dan setiap `tested` mempunyai p finit.

  Jika tidak: `status='invalid'`.
- Bacaan T3 berdaftar = `counts['3']['0']['tested_no_reject_err02']`.
- `decide_g4_0` dipinda sebelum `manifest`, dengan ujian negatif bagi setiap cabang. Keputusannya `g4_0_invalid` jika:
  - `control.status` bukan `'ok'` atau `'invalid'`;
  - set `control.ids` ≠ set 160 ID yang dijangka, atau `n_rows != 160`;
  - set kunci `counts` bukan tepat {'0','1','2','3'} × {'0','1'};
  - mana-mana kiraan bukan integer atau di luar [0, 20];
  - `flag ≠ reject + flag_no_reject`;
  - `passed` ≠ (`counts['1']['0'].flag` ≥ 18 dan `counts['2']['0'].flag` ≥ 18 dan Σ_t `counts[t]['1'].flag` ≤ 4).

  `passed is False` → `g4_0_controls_fail`.
- Jika kod `control` berada dalam fail baharu, fail itu ditambah ke `HASHED`.
- Jika kriteria gagal: `g4_0_controls_fail`. Nombor tidak diubah dan tiada run semula.

### 3. Pelaksanaan

- **Susun atur beku (Modal CPU):** 4 job, satu bagi setiap sasaran. Setiap job menjalankan 40 bacaan (2 lengan × 20 kunci) berturutan dalam satu proses, dalam satu blok `with cached_classical():`. `cpu=1.0, memory=2048, retries=0, timeout=230, max_containers=4`.
- **Kos:** had masa fungsi bagi satu penghantaran = 4 × 230 s × `RATE_UPPER` = USD 0.048, dalam rizab USD 0.05. Saat mula bekas di luar `timeout` tidak dihadkan oleh kod dan direkod berasingan (anggaran [Inferens] ≤ USD 0.006). Anggaran [Inferens]: USD 0.02–0.04 had atas.
- **Semakan kos sebelum setiap penghantaran (termasuk hantar semula):** S = `traj['cost_upper_usd']` + kos had atas `control` yang sudah dibilkan atau hilang. Jika S + 0.048 > 4.0, atau `manifest['project_prior_usd']` + S + 0.048 > 9.50: `paused_cost` (lihat C2).
- Jika semakan kos memberi `paused_cost`, **tiada** rekod `.g4_0a/control.json` ditulis (sama seperti lengan hibrid). Fail penanda `.g4_0a/control_paused.json` ditulis secara atomik, mengandungi S, saat yang sudah dibilkan dan sebab. `final` enggan memberi verdict selagi penanda wujud tanpa rekod `control`. `control` boleh disambung dengan kunci yang sama hanya selepas pindaan yang menaikkan had dan kelulusan pengguna. Jika tidak disambung: `g4_0_invalid` (50a §7).
- **Kegagalan job** (dikelaskan di klien menggunakan `starmap(..., return_exceptions=True)`, supaya saat job yang selesai tidak hilang):
  - `modal.exception.ConnectionError`, `ConnectionError` atau `OSError` terbina dalam Python, atau `modal.exception.InternalFailure`: gangguan infrastruktur (50a §7). Keempat-empat job dihantar semula dengan kunci yang sama, paling banyak 2 kali. Setiap job yang hasilnya tidak diterima dikira 230 s dalam kos.
  - Input yang dipreempt dan dijalankan semula secara automatik oleh Modal dengan argumen yang sama: dibenarkan (kunci sama). Saatnya dikira.
  - `modal.exception.FunctionTimeoutError`: job yang tamat masa itu sahaja dihantar semula **sekali**, dengan kunci yang sama, selepas semakan kos. Percubaan yang tamat masa dikira 230 s. Tamat masa kali kedua bagi job yang sama: `status='invalid'`. (Keputusan pengguna, 4 Disember 2026: "Satu hantar semula".) Tiada output job itu pernah diterima, jadi hantar semula tidak memilih keputusan.
  - Semua exception lain (termasuk exception kod yang dinaikkan semula di klien): `status='invalid'`, tiada hantar semula. Bagi stage `control`, peraturan dua butir ini menggantikan "bekas mati" dalam 50a §7.
  - Gangguan infrastruktur yang masih gagal selepas 2 hantar semula: `status='invalid'`. Had ini berasingan daripada satu hantar semula selepas tamat masa.
- Saat dibilkan setiap job (dalam fungsi), saat hilang dan bilangan hantar semula direkod.
- **Provenance:** sebelum `manifest`, tambah ke `HASHED` (`scripts/run_g4_0a.py`): `scripts/run_p41.py`, `.p40_results.json`, `.p41_results.json`, `.p43_results.json`, `.p46_results.json`. `manifest` gagal jika hash `.p41_results.json` atau `.p43_results.json` berbeza daripada §1. θ dibina semula secara lokal (F1) dan dihantar ke Modal seperti lengan hibrid.
- Hash semasa [Ukur]: `.p40` `82ea87ee1069bcc40874814c3a99f0dfca12a4b73a49f97c944b3f79567d08a4`; `.p46` `e037cdae8bac9bb8b40fe47c424bf7f674c53c34cf7e44d32c581b77ee534c96`; `run_p41.py` `e155c33d655b179cddd824e0797da66eb29ac8f89fb5c070026717b1c6c5166c`.
- Stage `control` memerlukan rekod `traj` (apa-apa `stop_reason`); jika hibrid dijeda kerana kos, `control` tidak dijalankan.
- Stage berjalan selepas `traj`, sekali sahaja, dan tetap dijalankan walaupun `traj` berhenti (§7). Pindaan ini tidak meluluskan run; `control` perlu kelulusan sendiri.
- Kod (`control`, `decide_g4_0`, `HASHED`) ditulis, diuji dan dikomit **sebelum** `manifest`.

### Had

- Ramalan sebelum run [Inferens, daripada artifak yang sudah dilihat]:
  1. Lengan dengan CF pada rejim ini **sudah diukur** dalam P46 set H lengan M3: θ, sasaran, setting dan N yang sama, kunci `(46, …)` berbeza, dan `pt_cf` = `pt_cf_cached` bitwise (P47). Label Rule A daripada min/ESS yang direkod: 80/80 diuji, 0 penolakan, τ̂ maks 1.95 [Ukur].
  2. Tanpa CF, τ̂ pada N = 32,000 ialah 93–203 (T1/T2, 25 run). Dengan andaian autokovarians tidak negatif dan tidak menaik, τ pada 100 segmen ≥ 9.3. Jadi OOD hampir pasti dan kiraan (i) dijangka ≈ 0. Pada T3, bias purata +.042 berada di bawah ambang penolakan .071, dan OOD tidak dijamin.

  Oleh itu kanari ini terutamanya ujian regresi pelaksanaan (imej Modal, `pt_cf_cached`, `read_posterior`) dan ujian penapis τ̂, bukan ujian kuasa. `g4_0_controls_fail` dijangka hanya jika pelaksanaan berbeza daripada P46/P47, atau jika sampler tanpa CF menghasilkan τ̂ ≤ 4. Kes kedua mesti dilaporkan sebagai penemuan tentang penapis OOD.
- Sasaran dipilih post-hoc kerana sukar; ia tidak mewakili posterior lain.
- Gate yang berbias tetapi kelihatan bercampur baik (contohnya mod tersekat yang dikongsi semua rantai) tidak diuji oleh kanari ini.

### Alternatif yang tidak dipilih

- Takrif §8 (ralat ≥ 0.02) untuk verdict: ia mengukur sama ada sampler rosak, bukan sama ada gate menangkapnya.
- Menuntut penolakan statistik ≥ 18/20: hampir pasti gagal kerana OOD.
- Had tambahan ≤ 2/20 setiap sasaran untuk lengan CF (N1 kritik) dan menjalankan `control` sebelum `traj` (N3): tidak diterapkan; keputusan pengguna.

### Nota pelaksanaan 50a.1 (4 Disember 2026; sebelum sebarang run; disahkan pengguna 4 Disember 2026)

Ditulis semasa pembaikan kod di bawah arahan pengguna "loop sampai siap; tak tahu buat apa tanya Opus", selepas semakan kod Opus pusingan 1 (`notes/OPUS_G4_0_CODE_REVIEW_1.md`). Tiada peraturan verdict dilonggarkan.

- **Premis simetri §3 salah.** k = (K+2)//4 tidak simetri bagi K ≡ 2 (mod 4). Stage `dp` mengira had selang pada grid [r_lo, .5] **dan** grid cermin [.5, 1 − r_lo], sup ialah maksimum kedua-duanya; `parity` dijalankan pada kedua-dua grid. Ini lebih ketat daripada §3.
- **L4b (deskriptif).** §4 tidak menyatakan ρ dan set tekanan; kod mengambil takrif draf v3 §4: setiap langkah 46 r daripada oracle P48 dalam domain + 2 daripada set tekanan Pindaan 50 §2, satu ρ ∈ {0, .2, .4, .55, .7, .85} setiap langkah; 2×10⁶ langkah, kunci `[501, 8, chunk]`; dijalankan dalam stage `power`. "Langkah lulus penjaga" = tidak teruji < 3 dan tiada degenerat λ > 7. L4a dikira dalam rekod `traj`.
- **Smoke:** hanya kesamaan menentukan status; kos melebihi USD 0.10 direkod (`timeout=450` mengehadkan had masa fungsi kepada ≈ USD 0.095).
- **Hantar semula hibrid:** job yang tidak kembali (termasuk tamat masa atau bekas mati) dilayan sebagai gangguan infrastruktur (50a §7): dicaj 1,800 s setiap job, dihantar semula dengan kunci yang sama, paling banyak 5 kali; sebelum setiap hantar semula, kos terkumpul + kes terburuk pusingan itu disemak terhadap USD 4.0 dan 9.50. Ralat kod menghentikan run. (Berbeza daripada `control`, yang mengikut pilihan pengguna: satu hantar semula selepas tamat masa.)
- **Ralat kod dalam hibrid:** run tidak disambung. Ia ditutup dengan `final --abandon-paused`, iaitu `g4_0_invalid`. Gangguan infrastruktur dan laptop mati masih boleh disambung.
- **Hash teks beku:** dari tajuk 50a hingga hujung bahagian 50b (termasuk nota ini); pindaan kemudian di bawah tajuk `## ` baharu tidak mengubah hash.
- **Provenance:** `manifest` juga menghash kod oracle/sampler yang dihantar, `word_energy/**`, fail rujukan dan teks beku 50a–50b.

## Pindaan 50c: pradaftar semula G4-0 (run 2) selepas probe masa (dibekukan 5 Disember 2026)

Dibekukan atas arahan pengguna ("Ya, bekukan") selepas dua kritik draf (`notes/OPUS_PINDAAN_50C_RERUN_CRITIC.md` 6/10; `notes/OPUS_PINDAAN_50C_V2_CRITIC.md` 8/10, blocker C1–C3 dimasukkan). Pembekuan ini bukan kelulusan untuk menjalankan mana-mana stage.

Jika teks 50a, 50b atau nota 50a.1 bercanggah dengan 50c tentang lengan hibrid, kos, gangguan atau `spec_sha`, 50c terpakai; selain §3.4(c), peraturan `control` 50b tidak berubah.

### 0. Probe masa buta (sudah dijalankan sebelum pembekuan)

- Skrip `scripts/modal_probe_g4_time.py` (SHA-256 `303a35e775cebb3d3a2cc1c4728a04cc28bd4f029d8c6dafcda7331f42c6c95d`): seed 17, θ permulaan, window t = 0, kunci `[501, 4, 17, 0, posterior, a]`, a = 2…7 (G4-0 hanya menggunakan a ∈ {0, 1}); fungsi jauh memulangkan `seconds` sahaja. Imej, `cpu=1.0`, `memory=2048`, susun atur 4 × 4 window dan sampler M3 dengan cache sama seperti `step_job`.
- Peraturan pilihan H, ditetapkan sebelum probe: m = median pusingan 2–6; m ≤ 65 s → H = 4.0; 65 < m ≤ 82 s → H = 4.3; selainnya atau ada kegagalan → tiada pembekuan.
- [Ukur] `.p50c_probe.json` (SHA-256 `dc26781ee2dc78c0f4d4f3edf77916e9a8853efa186a21e6c09a301648ef4e23`), MLflow `b697c62f945b490c8d9d2e1cea2da0bf`: pusingan 79.4, 44.7, 42.5, 42.8, 42.9, 42.7 s; **m = 42.8 s**; tiada kegagalan; kos had atas USD 0.0155. **H = 4.0.**
- Had probe: satu sesi, satu seed, satu t.

### 1. Run 1 (sudah ditutup)

[Ukur] `manifest` `93a1b2b4…` (commit `6525bea`), `dp`, `parity`, `smoke` (48/48), 207 trajektori klasik; hibrid satu (seed 17, t = 0), 82 s; `paused_cost` (unjuran 4.91; projek 9.98); kos had atas USD 0.0123. Hasil yang dilihat: satu `('update', 0)` bagi seed 17, t = 0; tiada p, τ̂, K, label, gate atau nilai klasik. Ditutup dengan `final --abandon-paused`: **`g4_0_invalid`**, MLflow `0810f72494194238a2bcc6291ead713b`; diarkib baca sahaja di `.g4_0a_run1/` (221 fail, `.g4_0a_run1_SHA256SUMS.txt`). Sandaran luar peranti belum dibuat.

`project_prior_usd` run 2 = **5.10** (5.07 + 0.0123 + 0.0155, dibundar ke atas), ditambah 0.095 bagi setiap cubaan smoke yang tidak menulis rekod; disemak pengguna dengan papan pemuka Modal sebelum `manifest`.

### 2. Apa yang tidak berubah

Rule A, sijil DP, gate D/G/Lm, lengan bias, kanari 50b, tertib verdict, sampler M3, T = 300, tiga seed, kunci RNG G4-0 yang sama. Semua stage dijalankan semula; tiada hasil run 1 diguna semula. Perbandingan hash smoke run 2 dengan run 1 (hash sahaja) dilaporkan, bukan gate.

### 3. Pengawal kos dan gangguan

S = `smoke_cost` + `RATE_UPPER` × (`billed_s` + `lost_s`). `STEP_TIMEOUT_S` = 300 s. W = 4 × 300 × `RATE_UPPER` = USD 0.0631. R = 0.15. P = `project_prior_usd`. Had: H = 4.0 (G4-0 run 2, dari `manifest`) dan 9.50 (projek).

1. **Had keras sebelum setiap penghantaran pusingan** (attempt 0, attempt 1, hantar semula, pusingan pertama selepas resume): jika S + W + R > H atau P + S + W + R > 9.50, tulis penanda jeda dan berhenti.
2. **Unjuran sebelum setiap (seed, t), hanya apabila `step_s` mempunyai ≥ 20 entri.** `step_s` mempunyai satu entri bagi setiap (seed, t) yang selesai: jumlah saat dalam fungsi bagi pusingan yang berjaya (attempt 0 + attempt 1), termasuk entri berganda dan sejuk selepas resume. Saat pusingan gagal masuk `lost_s`, bukan `step_s`. Unjuran = S + **purata aritmetik** `step_s` (`statistics.fmean`) × bilangan (seed, t) berbaki termasuk yang semasa × 1.10 × `RATE_UPPER` + R, terhadap H dan 9.50. Sebelum 20 entri hanya had keras berkuat kuasa; unjuran smoke 50a §9 tidak dipakai.
3. **Jeda (1 atau 2) adalah muktamad bagi hibrid:** `final --abandon-paused` → `g4_0_invalid`. Tiada kenaikan had di tengah run. Peraturan jeda `control` 50b kekal.
4. **Gangguan:**
   - (a) **Dinaikkan oleh iterator.** Sebarang `Exception` yang dinaikkan oleh `list(step_job.starmap(..., return_exceptions=True))` itu sendiri (bukan objek dalam senarai hasil) ialah gangguan infrastruktur. Tiada output pusingan itu digunakan; keempat-empat job dicaj 300 s; pusingan dihantar semula dengan kunci sama selepas semakan 1. Ralat klien deterministik dalam laluan ini berulang hingga had keras, kemudian `g4_0_invalid`.
   - (b) **Dalam senarai hasil.** `FunctionTimeoutError`, `InternalFailure`, `RemoteError`, `modal.exception.ConnectionError` dan `OSError` ialah gangguan infrastruktur. Job yang gagal dicaj 300 s; job yang berjaya dicaj saat sebenarnya; keempat-empat job dihantar semula dengan kunci sama selepas semakan 1. Objek lain (exception kod jauh, `ExecutionError`, `DeserializationError`) ialah ralat kod → `code_error` → `g4_0_invalid`.
   - (c) **`control` (50b).** Peraturan (a) juga terpakai: exception yang dinaikkan oleh iterator ialah gangguan infrastruktur 50b (keempat-empat dihantar semula, paling banyak 2 kali). Pengelasan senarai hasil `control` tidak berubah.
   - (d) Selepas 5 hantar semula berturut-turut: state disimpan, proses keluar, boleh disambung.
   - (e) `KeyboardInterrupt`, `CancelledError`, laptop mati: `inflight` dicaj semasa resume. Hash langkah yang dibaca semula mesti sama.
5. **Penanda jeda** `.g4_0a/hybrid_paused.json` (atomik): S, W, R, H, n entri, purata, p90, unjuran, peraturan pencetus, `(seed, t, attempt)` seterusnya. Tiada medan hasil. `hybrid` enggan berjalan jika ia wujud; `final` menganggapnya jeda.

### 4. Risiko

- Unjuran pada n = 20 berhenti jika purata > ≈ 74 s (73.7–74.6 s) [Lean `P50cV2Critic.mean_switch_r15`]; probe memberi 42.8 s [Ukur].
- Pada 42.8 s, had keras membenarkan run siap dengan sehingga 27 pusingan gagal; pada 64 s, 11 [Lean `P50cV2Critic.probe_tolerance`].
- Masa job `control` 50b (timeout 230 s) tidak diubah.

### 5. Perubahan kod (ditulis selepas pembekuan)

- `modal_g4_0a.py`: `STEP_TIMEOUT_S = 300`; had keras sebelum setiap penghantaran; pengelasan §3.4; penanda jeda.
- `g4_0_core.py`: `CONTROL_RESERVE = .15`; `COST_CAP = 4.0`; `cost_projection` (purata × 1.10, n ≥ 20).
- `run_g4_0a.py`: 50c ialah satu bahagian `## Pindaan 50c:` dan semua subseksyennya bertajuk `###`. `spec_sha` = SHA-256 teks dari `## Pindaan 50a:` hingga `\n## ` pertama selepas `## Pindaan 50c:` (atau hujung fail); ia gagal jika `## Pindaan 50c:` tiada atau teks itu tidak mengandungi `### 7. Had` (ujian negatif: subseksyen `## ` dalam 50c → gagal). `final` mengambil penanda jeda hibrid. Selepas `manifest`, teks 50a–50c tidak disunting; nota baharu hanya di bawah tajuk `## ` baharu selepas 50c.
- Ujian negatif: had keras sebelum attempt 0, attempt 1, hantar semula dan resume; jeda muktamad; `StreamTerminatedError`, `AttributeError('x')` dan `ValueError` yang dinaikkan oleh iterator → infra (hibrid dan `control`); `RemoteError` dan `FunctionTimeoutError` dipulangkan → infra (hibrid); `ValueError` atau `AttributeError` dipulangkan → `code_error`; pertukaran mod tepat pada entri ke-20; W = 0.0631.
- Skrip probe dikomit. Kod dikomit sebelum `manifest`. Satu semakan kod Opus yang menguji pengelasan §3.4 dan `spec_sha` sebelum `manifest`.

### 6. Tertib dan masa

kod + semakan → `manifest` → `dp` (≈ 15 min) → `parity` (≈ 36 min) → `smoke` → klasik (≈ 53 min) → hibrid (jangkaan ≈ USD 2.0 pada 42.8 s; ≈ 4–6 jam masa dinding [Inferens]) → `control` → `power` → `final`. Setiap stage perlu kelulusan pengguna. Laptop mesti berjaga, berkuasa AC dan pada rangkaian stabil semasa hibrid.

### 7. Had

Run 2 direka selepas melihat masa dan satu `update` daripada run 1; laporan mesti menyebut run 1 dan `g4_0_invalid`nya. Had lain: 50a §10.
