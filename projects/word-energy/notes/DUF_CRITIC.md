# Critic checkpoint: Pindaan 8 A2 (Du-f), isyarat sense lemah dan ramalan pradaftar yang gagal

22 November 2026. Critic ini dipanggil di bawah peraturan critic checkpoint dalam AGENT.md. Dalam [A2](DUF_RESULTS.md), `S_vs_Du`, `S_skew` 70:30 `bb` dan 90:10 `bb` gagal, manakala `S_primary` hanya lulus pada had bawah +.004.

- **Skop:** baca sahaja, ditambah skor semula checkpoint tersimpan. Tiada latihan Ising atau vector. SemCor, 70 fail SemCor simpanan dan holdout tidak dibaca. Skrip dan protokol beku tidak diubah. Verdict Pindaan 8 tidak ditulis semula. Tiada pilihan kaedah dibuat berdasarkan PW-EVAL atau GATE.
- **Run yang disemak:** A1 `62d3841b…`, A2 `8815aebe…`, keputusan `29a302b6…`, data pw3b `f65d6702…`, fixture V3b `de1e0710…`; checkpoint `pw3b-{Du,Duf}-seed{17,29,43}` (hash sha256 disemak semasa dimuat).
- **Run critic:** `duf-critic` (diagnostik, nota, Lean). **Run sensitiviti Astra §3:** `duf-a2-k2-rng-sensitivity` (rekod berasingan). Id dalam §7.
- **Persekitaran:** classical, `cpu_gpu_simulator`, enumerasi tepat 64 state. Tiada THRML, Torx atau hardware.
- **Label:** [Ukur] = diukur dalam run ini; [Lean] = kernel-checked; [Inferens] = tafsiran critic. Semua analisis selain reproduksi ialah **post hoc dan deskriptif**.

## 1. Apa yang dijalankan

| Fail (scratch, dilog sebagai artifact) | Tujuan |
|---|---|
| `common.py` | Pemuat bersama: hasil A2, fixture V3b, checkpoint mengikut run id A2 (hash disemak) |
| `sensitivity.py` / `sensitivity_results.json` / `.log` | (d) Audit sensitiviti Astra §3: gelung evaluator beku diulang dengan aliran RNG yang sama, ditambah scorer `control_ind` |
| `diagnostics.py` / `diagnostics_results.json` / `.log` | (a) kepekaan konteks posterior, (b) exposure latihan, (c) readout alternatif, (e) K=2 dengan exposure sepadan |
| `DufCritic.lean` / `lean_check.log` | Claim D1–D4 (§5) |

```
.venv/Scripts/python <scratch>/s6critic/sensitivity.py
.venv/Scripts/python <scratch>/s6critic/diagnostics.py
cd theory && lake env lean <scratch>/s6critic/DufCritic.lean        # exit 0
```

**[Ukur] Reproduksi.** `sensitivity.py` mengulang gelung `evaluate_pseudoword_models.py` dengan seed 20261129. Panggilan asal `kmeans2(…, rng)` dikekalkan supaya setiap pasangan, permutasi dan resample bootstrap kekal sama. Semua `macro_auc`, `null_mean`, selang minus-null dan selang beza dalam `results.json` A2 dihasilkan semula dengan **beza mutlak maksimum 0.0**. Semakan g = 0 juga lulus. Dalam `diagnostics.py`, subsampel 200k dibina semula daripada seed 20261128, dan hash `train_center`/`train_cues` sepadan dengan config pw3b.

## 2. Kritik eksperimen: adakah isyarat A2 yang lemah artifak ukuran?

### (d) Aliran RNG K=2 (Astra §3). Tidak menerangkan jurang.

[Ukur] `control_ind` ialah K=2 yang dipadankan semula dengan aliran setiap target `SeedSequence([20261129, 0x4B32, target_id])`. Aliran ini tidak menyentuh label PW-EVAL. Pasangan, null dan bootstrap sama dengan A2. Jadual primary 50:50 `bal` (15 target):

| Ukuran | Asal (A2 beku) | Aliran bebas label | Perubahan comparator |
|---|---|---|---|
| Du-f − null, had 95% | +.015, [+.004, +.025] | **sama** (Du-f tidak bergantung pada RNG K=2) | — |
| Du-f − Du | +.006 [−.004, +.017] | **sama** | — |
| AUC K=2 | .594 (minus-null [+.055, +.140]) | .600 (minus-null [+.057, +.150]) | +.006 [−.023, +.045] |
| **Du-f − K=2** | −.079 [−.124, −.041] | **−.086 [−.131, −.043]** | −.006 |

- [Ukur] 20 seed init tambahan yang bebas label memberi AUC makro K=2 antara **.582 dan .610** (purata .598).
- [Ukur] Cosine centroid asal lawan bebas mempunyai median .9998 dan minimum .931.
- [Ukur] Perubahan per target terbesar berlaku pada `all/th` (.520 → .762) dan `species/received` (.718 → .595). Ini kesan init k-means, dan kesannya bersih hampir sifar pada purata makro.
- [Ukur] Sel lain:

  | Sel | K=2 asal → bebas | Du-f − K=2 bebas |
  |---|---|---|
  | 70:30 `bal` | .569 → .571 | −.038 [−.082, −.003] |
  | 70:30 `bb` | .598 → .603 | −.089 |
  | 90:10 `bb` | .580 → .565 | −.056 [−.087, −.027] |

[Inferens] Kebergantungan RNG wujud, tetapi saiznya ±.01–.02 pada makro. Ia jauh lebih kecil daripada jurang Du-f − K=2 yang kira-kira .08. Tafsiran A2 tidak berubah.

### (b) Exposure latihan (Astra §4). Tidak menerangkan jurang.

- [Ukur] Subsampel 200k mengandungi **36.6%** window target PW-TRAIN. Median bagi setiap target 50:50 ialah 233 window, berbanding 620 dalam seluruh PW-TRAIN. Minoriti terkecil dalam subsampel ialah 74 window (median 110). Ising melihat 6,000 × 128 = 768k sampel, iaitu kira-kira 3.8 epoch atas subsampel.
- [Ukur] **K=2 dengan exposure sepadan** (post hoc): PPMI-SVD dan centroid dibina daripada 200k window subsampel **sahaja**, dengan aliran bebas label. Pada 50:50 `bal`, AUC ialah **.586 [.546, .637]**, dan **Du-f − K=2_sub = −.072 [−.117, −.033]**.
- [Inferens] Mengecilkan data K=2 kepada exposure Ising hanya menurunkan K=2 sebanyak ~.01. Kekurangan exposure bukan punca utama Du-f lemah.

### (a) Adakah posterior Du-f peka konteks pada target pseudoword?

[Ukur] Purata bagi 15 target 50:50, tiga seed. `TV→q_a` ialah median TV antara posterior dan center code q_a.

| Ukuran | Du (α .25) | Du-f (α 1) |
|---|---|---|
| λ akhir (seed 17/29/43) | 3.61 / 3.72 / 3.81 | **2.41 / 2.53 / 2.44** |
| g setiap dimensi (Du-f) | | ≈ .33–.48, hampir seragam |
| Median TV antara occurrence | .086 | **.047** |
| Median `TV→q_a` | .171 | **.036** |
| Entropi q_a / purata entropi posterior (nats) | 1.19 / 1.31 | **.549 / .553** |
| Purata kebarangkalian state teratas | .67 | **.86** |
| Spread target − spread perkataan tak bergabung (kekerapan EVAL sepadan) | +.011 [−.020, +.040] | **−.005 [−.051, +.036]** |
| TV purata posterior asal a lawan b (null permutasi) | .019 (.006) | **.017 (.003)** |

[Inferens] Posterior Du-f bagi token bergabung **hampir sama dengan center code**. Konteks mengalihkannya kira-kira .04 TV, dan entropinya hampir sama dengan entropi q_a. Variasi antara konteks pada token bergabung tidak lebih besar daripada perkataan tak bergabung yang kekerapannya sepadan. Ada pergeseran purata mengikut asal yang nyata, kira-kira 5 kali null permutasi, tetapi kecil secara mutlak.

[Inferens] Berbanding Du, posterior Du-f **kurang** peka konteks. λ lebih rendah dan q_a lebih tajam. Penyingkiran frequency hijack menaikkan gain konteks pada skor center (W .015 → .090, A1), tetapi tidak melebarkan posterior sense. Ini konsisten dengan D3 (§5): prior per center tidak boleh mengubah posterior secara langsung. α hanya bertindak melalui parameter yang dipelajari, dan dalam run ini kesannya ialah q_a yang lebih tajam serta λ yang lebih rendah.

### (c) Adakah readout 1 − TV atas 64 state tidak adil?

[Ukur] Readout post hoc dikira pada pasangan `bal` 50:50 yang sama. Readout yang dipadankan menggunakan window target subsampel PW-TRAIN tanpa label.

| Readout (purata 3 seed) | Du | Du-f |
|---|---|---|
| 1 − TV, 64 state (beku) | .509 | .515 [.503, .524] |
| Cosine purata spin (dipusatkan) | .512 | .527 [.517, .536] |
| PC1 posterior (padanan TRAIN), −\|Δz\| | .507 | .513 |
| K=2 atas purata spin (padanan TRAIN), 1 − TV | .508 | .522 |
| **Cosine medan konteks log `Σ_c log m_c`** (dipusatkan) | .522 | **.547 [.530, .564]** |
| Rujukan: cosine konteks PPMI | | .555 |
| Rujukan: K=2 bebas | | .600 |

- [Ukur] Beza berpasangan: Du-f medan − Du medan = +.025 [+.013, +.037]; Du-f medan − K=2 bebas = −.053 [−.087, −.025]; Du-f medan − cosine PPMI = −.008 [−.026, +.013]; Du-f purata spin − TV64 = +.012 [+.002, +.024].
- [Inferens] Pilihan readout memberi kesan kecil tetapi nyata. Readout yang paling dekat dengan konteks (medan mesej, tanpa center code) menghampiri cosine PPMI mentah, tetapi masih jauh di bawah K=2.
- [Inferens] Bacaan 64 state ditenggelami oleh center code. Maklumat konteks ada dalam mesej, tetapi hampir tidak sampai ke posterior sense. Readout dua hala (K=2 atas purata spin) tidak membantu, dan D4 menyatakan pengasaran tidak boleh menambah jarak TV.
- [Inferens] Readout medan bukan ukuran "sense posterior", dan ia dipilih selepas melihat data. Ia **tidak** boleh menggantikan endpoint beku. Ia hanya menunjukkan di mana maklumat itu hilang.

### Ringkasan kritik eksperimen

[Inferens] Tiada artifak pengukuran yang menerangkan isyarat lemah:
- RNG K=2: ±.01;
- exposure: ~.01;
- readout: +.01–.03 dengan pilihan post hoc;
- reproduksi tepat, g = 0 lulus, hash checkpoint dan subsampel disemak.

Sumber ralat yang tinggal ialah reka bentuk pembangunan yang sudah diketahui: PW-EVAL digunakan semula merentas V3/V3b/V2b (Astra §3), 15 target, dan majoriti 90:10 ialah kata fungsi. Semua ini mempengaruhi ketepatan, tetapi tidak dijangka mengubah tanda jurang ~.08 terhadap K=2.

## 3. Kritik hipotesis

**[Ukur] Fakta.** `F_pass` ialah benar. Cerun ≈ 0 dalam 3/3 seed, dan W(Du-f) − W(Du) = +.075 [.068, .081]. `S_primary` juga benar, dengan had bawah +.004 dan AUC .515. `S_vs_Du` gagal. `S_skew` 70:30 `bb` dan 90:10 `bb` gagal. Dengan K=2 bebas label, Du-f berada di bawah K=2 dalam **6/6** sel skop. Selang 95% tidak merangkumi 0 dalam 5 sel; kecualiannya 50:50 `bb` [−.083, +.018]. Kesimpulan ini kekal di bawah exposure sepadan (§2b).

**[Inferens] Bahagian "hijack ialah punca".**
- Disokong untuk **skor center**: slope `1 − α` dan W naik enam kali ganda.
- Tidak disokong untuk **posterior**: posterior Du-f lebih rapat kepada q_a daripada Du, dan tidak lebih baik dalam memisahkan asal (`S_vs_Du` gagal).
- Jadual bacaan §7.2 [RESEARCH_SUPPORT_PLAN](RESEARCH_SUPPORT_PLAN.md) memberi tafsiran "hijack penghalang utama" hanya jika W naik ≥ .20. W = .090 lebih dekat dengan baris kedua: "kekerapan diserap, tetapi star Ising6 + O1 tidak memanfaatkan konteks → B atau C". Jadual §7 itu belum dibekukan, jadi ia petunjuk, bukan gate.

**[Inferens] Bahagian "star posterior membawa isyarat sense".**
- Secara statistik, ada isyarat bukan sifar pada 50:50: had bawah +.004, dan pergeseran purata asal kira-kira 5 kali null.
- Secara saintifik, isyarat itu kira-kira 1/6 jarak K=2 daripada null (.015 berbanding .100).
- Ia tidak mengesan minoriti pada skew.
- Ia tidak berbeza daripada Du.
- Posterior Du-f hampir sama dengan center code.

**[Inferens] Padanan cabang.** Bukti paling sepadan dengan pernyataan sempit: **"hijack frekuensi disingkirkan, tetapi star posterior hampir tidak memisahkan asal → B"**. Label mekanikal `hijack_cause_and_sense_signal` betul mengikut peraturan beku (`S_pass = S_primary ∧ g0`), tetapi **mengelirukan** jika dibaca sebagai dakwaan saintifik. Peraturan beku tidak mempunyai margin kesan, jadi kesan +.004 sudah cukup untuk melepasinya.

Kedua-dua cabang yang mungkin membawa kepada B. Beza praktikalnya kecil:
- `sense_signal` → bandingkan B (R0–R3) pada fixture yang sama;
- `no_sense_signal` → pindah ke B tanpa lelaran Du lanjut.

Bukti menyokong tindakan gabungan: **ke B, tanpa lelaran Du lanjut, dengan fixture yang sama.**

**[Inferens] Ramalan yang gagal dan hipotesis pesaing terkecil.**
- Ramalan yang gagal: menyingkirkan frequency hijack akan **meningkatkan** pemisahan sense posterior (`S_vs_Du`).
- Hipotesis pesaing terkecil ialah **kesesakan center code**. Dengan `h = g/k` ≈ .1–.2 bagi setiap dimensi dan cue, medan mesej terlalu lemah untuk mengalihkan q_a yang tajam. Maklumat konteks ada dalam mesej (medan .547), tetapi posterior 6 spin bagi satu center tidak mempunyai darjah kebebasan untuk mewakili dua asal.
- Bukti yang boleh mengubah kesimpulan: model B dengan pemboleh ubah sense eksplisit (K = 2 berbanding K = 1) mencapai AUC hampir K=2 pada fixture yang sama, manakala star Du-f kekal hampir .5. Itu menyokong kesesakan seni bina. Jika B juga hampir .5, punca lebih mungkin objective O1 atau skala data.

## 4. Peta matematik ke kod

| Objek | Kod |
|---|---|
| Logit state `L_x(s) = lq_w(s) + Σ_c log m_c(s)` | `sense_gate_training.make_functions.context` dan `center_posterior`; evaluator `posterior` (`lq_ctr[center] + ising_fields`) |
| Posterior center `softmax(L_x)` | `center_posterior` (tiada argumen prior); evaluator `posterior` (tiada prior) |
| Skor center `prior_w + log Σ_s exp L_x(s)` | `center_scores` (`prior[None, :] + logsumexp(...)`), prior = `alpha*log(pool_count+1)` |

[Inferens] Prior hanya memasuki objective O1 melalui softmax atas center. Ia mengubah kecerunan, jadi mengubah parameter yang dipelajari, tetapi tidak memasuki peta posterior. Kesan α terhadap posterior hanya boleh diukur secara empirikal (§2a). Kesan itu tidak diliputi oleh Lean.

## 5. Lean

[Lean] Fail `DufCritic.lean`, namespace `WordEnergy.DufCritic`, `import WordEnergy.Boltzmann`. Persekitaran: Lean 4.36.0 (commit `611c117b`), Mathlib `fc4f59e5`, root projek HEAD `da3268e` (pokok kerja kotor: fail tidak berkaitan). Arahan: `cd theory && lake env lean <scratch>/s6critic/DufCritic.lean`, exit 0. Dua amaran linter `simp` dalam versi pertama telah dibuang.

| Id | Pernyataan (S jenis terhingga, `softmax L s = exp(L s)/Σ_t exp(L t)`) | Andaian |
|---|---|---|
| D1 `softmax_add_const` | `softmax (fun s => c + L s) = softmax L` | Tiada (kes S kosong ditangani) |
| D2 `center_score_shift` | `c + log Σ_s exp(L s) = log Σ_s exp(c + L s)` | `[Nonempty S]` |
| D3 `posterior_l1_invariant` | `Σ_s \|softmax(c₁+L₁) s − softmax(c₂+L₂) s\| = Σ_s \|softmax L₁ s − softmax L₂ s\|` | Tiada |
| D4 `coarse_grain_l1_le` | Untuk setiap `f : S → B`, `Σ_b \|Σ_{s: f s = b}(p s − q s)\| ≤ Σ_s \|p s − q s\|` | `B` terhingga, `DecidableEq B` |

**Semakan bukan-vakum.** D1 dikenakan pada Fin 2 dengan logit berbeza. D4 boleh menjadi ketat: dua jisim titik digabungkan, maka L1 kasar = 0 manakala L1 halus = 2. Kedua-dua contoh diperiksa sebagai `example`.

**`#print axioms`.** Keempat-empat teorem hanya bergantung pada `propext`, `Classical.choice` dan `Quot.sound`. Tiada `sorryAx` dan tiada axiom projek.

**Apa yang dibuktikan dan apa yang tidak.**
- D1–D3 membuktikan bahawa sebarang pemalar per center yang bebas konteks, termasuk prior `α log count`, **tidak boleh dengan sendirinya** mencipta atau menghapuskan variasi posterior antara konteks.
- D4 membuktikan bahawa readout dua hala melalui pengasaran tidak boleh menambah jarak TV. Ia **tidak** menyatakan apa-apa tentang AUC, kerana AUC berasaskan pangkat.
- Lean tidak meliputi: dinamik latihan, iaitu bagaimana α mengubah lq dan g; float64 dalam kod; atau sebarang dakwaan statistik tentang PW-EVAL.

## 6. Satu tindakan seterusnya: **semak semula penjelasan**

[Inferens] Rekodkan, dalam nota atau run MLflow baharu yang dipaut kepada keputusan `29a302b6…`, tafsiran rasmi Pindaan 8. Jangan ubah verdict beku atau protokol. Tafsiran:

> "F disahkan pada skor center. Isyarat sense posterior star Du-f bukan sifar tetapi kecil secara praktikal: Du-f − null +.015 [+.004, +.025], Du-f − Du +.006 [−.004, +.017], dan Du-f − K=2 −.086 [−.131, −.043], teguh terhadap RNG dan exposure. Posterior Du-f hampir sama dengan center code. Langkah seterusnya ialah B pada fixture yang sama, tanpa lelaran Du lanjut."

Pradaftar B sendiri (R0–R3) ialah keputusan berasingan pengguna. Apabila ia ditulis, comparator K=2 wajar menggunakan aliran RNG setiap target yang bebas label serta varian exposure sepadan, seperti yang diukur di sini.

## 7. Rekod

| Run | Id |
|---|---|
| `duf-critic` (nota ini, diagnostik, Lean) | `079b5c0bd1744fc6abe3e1793f66312c` |
| `duf-a2-k2-rng-sensitivity` (Astra §3, rekod berasingan) | `83f88ef8104b4f73854fecb27a21e5c3` |

Kedua-dua run berada dalam eksperimen `word-energy-sense-mechanism-gate` dan ditag dengan pautan A1/A2/keputusan/pw3b/V3b.

## Ringkasan bahasa mudah

- Prior penuh menyelesaikan masalah kekerapan. Model tidak lagi menggunakan konteks semata-mata untuk meneka perkataan biasa.
- Namun, apabila model diuji pada "perkataan palsu" yang dicantum daripada dua perkataan sebenar, ia hampir tidak dapat membezakan asal setiap kemunculan.
- Kaedah mudah (dua kelompok k-means atas vektor konteks) jauh lebih baik.
- Semakan kami menolak tiga alasan teknikal: rawak k-means, jumlah data latihan dan cara jawapan model dibaca. Tiada satu pun mengubah gambaran ini.
- Punca yang paling mungkin ialah seni bina. Setiap perkataan hanya mempunyai satu kod 6 spin yang kuat, dan konteks terlalu lemah untuk mengalihkannya.
- Maka label "ada isyarat sense" betul secara teknikal mengikut peraturan, tetapi terlalu kuat. Langkah wajar ialah beralih kepada model B, yang mempunyai pemboleh ubah sense yang jelas.
