# Critic Pindaan 19: soft berbanding hard responsibility surrogate (IB2, data P17)

Tarikh: 29 November 2026. Cawangan `sense-mechanism-gate`, HEAD `a5db84a`. Critic: Opus (agen fokus mengikut AGENT.md, "Critic checkpoint").

Bahan yang disemak:
- spec beku §P19 (`49c971a`), serta konteks P17/P18;
- keputusan `notes/ISING_B_RESULTS.md` §P19;
- `notes/TERRA_D19_REVIEW.md` (alternatif MSSG);
- kod `scripts/run_ising_b_softhard.py`, `word_energy/ising_selector_b.py`, `scripts/run_ising_b_frozen.py::optimise_masked`, `scripts/run_ising_b_purity.py::generate17`;
- fixture `tests/test_ising_b_softhard.py`;
- run keputusan MLflow `50a268dd50ce4660983a81031e697f70`, checkpoint `pindaan19` dan `pindaan17`.

Verdict beku **`hard_breaks_pure` tidak diubah**. Spec beku juga tidak diubah.

**Diagnostik POST HOC.** Semua diagnostik dalam nota ini ialah POST HOC dan bukan run berdaftar:
- dijalankan di CPU tempatan, tier klasik, kira-kira 6 min;
- menggunakan data **TRAIN** sintetik P17 sahaja; `train_sense` digunakan untuk diagnostik sahaja;
- EVAL, SemCor, holdout dan PW tidak dibuka.

Ia dilog ke MLflow, run `p19-critic-diagnostics` = `ddbf5ae9b72b4809a8bcf1b1439dfec3`, dengan tag `posthoc=true`. Artifak: skrip, JSON dan fail Lean.

## Ringkasan

1. [Ukur] Tiada bug pelaksanaan ditemui dalam surrogate. Yang disemak: stop_gradient, paksi one-hot, pemecah seri, normalisasi dan mask.
2. [Ukur] Arm hard mengelirukan dua perkara: **kredit hard** dan **kemas kini prior hard**. Gradient π bagi surrogate ialah `σ(π_w) − q̃(z=0)` dipuratakan. Dengan q̃ one-hot, ρ dipaksa ke arah pecahan argmax. Ini membentuk gelung rich-get-richer yang menyerap (absorbing).
3. [Ukur, POST HOC] Dalam checkpoint hard, prior center 10–19 lari jauh:
   - pure: |σ(π)−.5| = .33, |π| maks 7.5;
   - mixed: .499, iaitu ρ ≈ .999.

   Bagi 50:50, nilai benar ialah 0.
4. [Ukur, POST HOC; g = 20261211] Apabila π dibekukan pada 0:
   - hard pulih pada pure: penjajaran TRAIN .975, sama dengan soft .974;
   - hard naik pada mixed: .85 / .70 (seed 17/29), berbanding hard bebas .52.
5. [Ukur, POST HOC; g = 20261211] **LOO P17 sendiri** dengan π dibekukan mencapai .91 / .89 pada mixed, berbanding LOO bebas .57. Hard-π0 tidak melebihi LOO-π0.

   Ini **menukar soalan**. Kegagalan mixed mungkin didorong oleh runaway prior pada center sasaran, bukan oleh cara kredit dibahagi. Tetapi π = 0 ialah prevalens sebenar (oracle) bagi center 50:50 dan anchor mixed, jadi ini belum menjadi kaedah.
6. [Lean] Enam pernyataan kecil telah diperiksa. Contohnya, nilai surrogate soft ialah batas atas nilai LOO CE, dan konfigurasi hard yang terkunci tidak mempunyai titik pegun prior. Hanya aksiom standard digunakan.

## 1. Kritik eksperimen

### 1.1 Semakan pelaksanaan

- [Ukur] `responsibilities` mengira `q_j = softmax_z[(lr + Σ_i l_i) − l_j]` pada paksi z (`axis=1`, bentuk (B,Z,K)). Ini sama dengan `q_j(h) ∝ ρ(h) Π_{i≠j} p(c_i|h)`.
  - Bagi j yang bertopeng, `l = 0`, jadi q menjadi posterior penuh. Sebutan ini kemudian didarab dengan `mask`.
  - `stop_gradient` dikenakan sebelum one-hot.
  - `one_hot(argmax(q, axis=1), Z, axis=1)` menghasilkan (B,Z,K) yang betul.
  - Jika seri, `argmax` memberi indeks pertama, iaitu z = 0 (h = +1), seperti spec.
  - Normalisasi ialah `mean_b(Σ_j L_j / n_valid)`, sama dengan `loss` asal.
- [Ukur] Fixture menyemak empat perkara:
  - nilai berbanding gelung numpy bebas, ke 10 tempat perpuluhan;
  - pemecah seri;
  - gradient sama dengan versi q-pemalar (rtol 1e-10);
  - CE asal tidak terusik.
- [Ukur, POST HOC] Formula tangan `∂L/∂π_w = (1/B) Σ_{b: c_b = w} (1/n_b) Σ_j (σ(π_w) − q̃_bj(z=0))` sama dengan autodiff JAX pada satu batch TRAIN 256 window dengan κ dan π rawak. Beza maksimum:
  - soft: 2.3e-18;
  - hard: 3.0e-18.
- [Ukur] Penilaian menggunakan `posterior` dan `per_position_loss` IB2 yang tidak berubah. `usage_minority` diambil daripada argmax posterior penuh, jadi apabila ρ runtuh, nilainya hampir 0 secara mekanikal.
  - [Inferens] Usage .020 bagi soft-mixed bukan collapse gaya hard. Puncanya kombinasi κ kecil (.13) dan skew prior.

**Kesimpulan 1.1 [Inferens]:** tiada bukti bug. Keputusan ini mencerminkan arm seperti yang dispesifikasikan.

### 1.2 Init: argmax awal ditentukan hingar

Diukur pada init seed 17, 2048 window TRAIN center 10–19, g0 [Ukur, POST HOC]:
- **Soft:** q menyimpang hanya .0037 daripada .5.
- **Hard:** one-hot ialah O(1), dengan pecahan z = 0 sebanyak .536.
- **Norma gradient:**

  | Parameter | LOO | soft | hard |
  |---|---|---|---|
  | κ | 8.2e-4 | 1.07e-3 | 1.16e-2 (≈ 11× soft) |
  | π | 1.6e-4 | 3.1e-4 | 2.5e-2 (≈ 80× soft) |

- **Kosinus gradient κ:** soft–LOO .57, hard–LOO .40.

[Inferens] Langkah awal hard didominasi oleh tugasan yang ditentukan hingar. Ia mendorong π dengan kuat sebelum κ bermaklumat.

### 1.3 Prior log ρ dalam surrogate: runaway dan collapse

**Checkpoint beku** [Ukur, POST HOC; min 5 g × 3 seed]:

| Arm : keadaan | skew 10–19 | skew 30–69 | |π| maks 10–19 | |κ| 30–69 |
|---|---|---|---|---|
| LOO : pure | .038 | .463 | .36 | 2.51 |
| soft : pure | .023 | .345 | .20 | .61 |
| hard : pure | **.335** | .499 | **7.49** | 2.31 |
| LOO : mixed | **.368** | .377 | 4.97 | 1.79 |
| soft : mixed | .080 | .074 | 2.65 | .11 |
| hard : mixed | **.499** | **.499** | **7.50** | 1.94 |

Skew = |σ(π) − .5|. Nilai benar bagi center 10–19 ialah 0. Bagi anchor 30–69, nilai benar ialah .5 pada pure dan 0 pada mixed.

**Trajektori** [Ukur, POST HOC]: g = 20261211, seed 17 (kecuali yang ditanda), 6000 update dengan resipi beku. Penjajaran TRAIN = ketepatan argmax posterior berbanding `train_sense` (maksimum atas pilih atur label), dipuratakan atas center 10–19.

| Varian | pure: align / usage @6000 | mixed: align / usage @6000 | Nota |
|---|---|---|---|
| LOO (bebas) | .976 / .477 | .569 / .058 | mixed: skew 10–19 = .42 menjelang 1000 |
| soft | .974 / .480 | .522 / .008 | mixed: usage .0007 menjelang 1000 |
| hard | .659 / .146 | .521 / .0002 | runaway sudah berlaku menjelang 500 (skew .32 / .42) |
| **hard, π = 0** | .975 / .481 (seed 29: .977) | **.850** / .470 (seed 29: **.700**, masih naik) | |
| soft, π = 0 | .973 / .481 | .561 / .398 | mixed: κ → .001 (titik simetri) |
| **LOO, π = 0** | .977 / .479 | **.914** (seed 29: **.889**) / .466 | |

Bacaan [Inferens]:
- **Hard breaks pure kerana prior runaway.** Ia tidak berpunca daripada tugasan hard itu sendiri. Bukti: membekukan π sahaja memulihkan pure sepenuhnya. Ini selaras dengan aturan kemas kini π di bawah one-hot, yang mendorong ρ_w ke pecahan argmax.
- Pada pure, nilai skew .33 bermaksud satu komponen mengambil kira-kira 83% window. Ini sepadan dengan usage .146–.165.
- **Pada mixed, ketiga-tiga arm bebas-π runtuh melalui prior**, termasuk LOO P17. Ini **fakta baharu yang mempengaruhi tafsiran P17/P18**. P18 hanya membekukan κ dan π bagi anchor 30–69, tidak bagi center sasaran 10–19.
- **Kaveat [Inferens]:**
  - Nilai π = 0 bersamaan dengan **prevalens sebenar 50:50** bagi center 10–19 dan anchor mixed. Jadi kawalan ini menyuntik maklumat oracle.
  - Bagi center 90:10 (20–29), π = 0 adalah salah. Kosnya belum diukur.
  - Ini satu generator dan 1–2 seed. Penjajaran TRAIN bukan AUC_bal EVAL.
  - Kawalan ini tidak berdaftar dan tidak boleh menggantikan verdict.

### 1.4 Resipi pengoptimum

[Inferens] Adam .01 dengan clip 5 dikongsi oleh semua arm. Disebabkan normalisasi Adam, gradient π hard yang tetap bertanda (lihat Lean, `hard_all_zero_no_stationary`) menggerakkan π kira-kira .01 setiap update tanpa henti. Ini sepadan dengan |π| ≈ 7.5 selepas 6000 update dengan kehadiran yang jarang.

Resipi ini bukan bug, tetapi ia mempercepat runaway. Varian LR atau resipi lain tidak diuji.

### 1.5 Penilaian

[Ukur] Penilaian mengikut §P19.3:
- AUC_bal 50:50 center 10–19 pada EVAL;
- gate (i);
- unit = generator.

[Inferens] Dua perkara perlu dibaca bersama:
- Bagi hard-pure, 90:10 bal ialah .80. Ia tinggi kerana prior yang condong secara kebetulan membantu center 90:10.
- Bagi soft, 90:10 bal ialah .57. Ia rendah kerana π soft pada center 20–29 tidak condong secukupnya: π dikemas kini ke purata q, dan q dari cue lain adalah lemah.

Tiada masalah kebocoran ditemui. Jawapan kepada soalan eksperimen:
- **Hasil ini sah sebagai bacaan bagi arm yang dibekukan.**
- **Namun ia tidak mengasingkan "kredit hard".** Arm itu menggabungkan kredit hard dengan kemas kini prior hard.

## 2. Matematik dan Lean

**Fail:** `theory/P19Critic.lean`.

**Perintah:** `lake env lean P19Critic.lean` dari `theory/`. Toolchain `leanprover/lean4:v4.36.0` dan Mathlib dipin (`lake-manifest.json`).

**Import:**
- `Mathlib.Analysis.SpecialFunctions.Log.Basic`;
- Tactic FieldSimp, Ring dan Linarith.

Modul Positivity, Convex/SpecificFunctions dan Log/Deriv **tidak dibina** dalam persekitaran ini. Oleh itu Jensen dibuktikan secara elementari melalui `log x ≤ x − 1`.

**Keputusan [Lean]:** binaan berjaya tanpa ralat atau amaran dan tanpa `sorry`. `#print axioms` bagi keenam-enam teorem: `[propext, Classical.choice, Quot.sound]`.

| Teorem | Pernyataan (dua komponen; nyata tepat) |
|---|---|
| `loo_as_mixture` | `(a0 p0 + a1 p1)/(a0 + a1) = q0 p0 + q1 p1` dengan `q_h = a_h/(a0 + a1)`. Jadi LOO CE asal = `−log Σ_h q_j(h) p(c_j\|h)` |
| `jensen_two` | `q0 log p0 + q1 log p1 ≤ log(q0 p0 + q1 p1)`, bagi q ≥ 0, q0 + q1 = 1, p > 0 |
| `soft_surrogate_ge_loo` | Dengan q = q_j dan 0 < ρ ≤ 1: `−log Σ q p ≤ −Σ q(log ρ + log p)`. **Nilai** surrogate soft ialah batas atas LOO CE pada titik parameter yang sama |
| `sigmoid_lt_one` | σ(π) = 1/(1+e^{−π}) < 1 bagi semua π |
| `hard_all_zero_no_stationary` | Jika semua tanggungjawab hard sesuatu center berada pada z = 0 (min = 1), maka `σ(π) ≠ 1` dan `σ(π) − 1 < 0` bagi semua π. Tiada titik pegun bagi sebutan prior, dan tanda gradient tidak berubah |
| `hard_assignment_locked` | Jika `π > Σ_i \|Δ_i\|`, dengan Δ_i = nisbah log-likelihood cue lain, maka log-odds `π + Σ Δ_i > 0`. Argmax terkunci pada z = 0 bagi apa-apa konfigurasi cue |

Batas tafsiran:
- [Lean → Inferens] Dua teorem terakhir bersama membentuk konfigurasi menyerap bagi kemas kini prior hard. Bukti ini **tidak** menunjukkan bahawa latihan memasukinya. Itu diukur secara empirik dalam §1.3.
- [Inferens] `soft_surrogate_ge_loo` ialah kenyataan tentang **nilai**. Kemas kini stop-gradient ialah `∇_θ U(θ; q_old)`. Ia **bukan** gradient LOO, kerana gradient LOO juga mengalir melalui q_j, iaitu laluan yang melatih cue lain supaya meramal komponen yang menerangkan c_j.
  - Surrogate juga bukan batas EM yang ketat bagi mana-mana log-likelihood marginal. Batas Jensen bagi `log Σ_h ρ(h) p(c_j|h)` hanya ketat apabila q ialah posterior yang **termasuk** c_j, sedangkan q_j mengecualikannya.
  - Ini selaras dengan bacaan kosinus gradient κ pada init: soft–LOO hanya .57.
- [Inferens] Pada κ = 0 dan π = 0, q = ρ = ½ bagi setiap window. Gradient κ soft lalu menjadi sifar mengikut simetri h ↔ −h. Titik simetri ialah titik pegun. Ia tarikan bagi soft-π0 pada mixed (κ → .001).
  - Bagi hard, pemecah seri memecahkan simetri ini.
  - Kestabilan titik ini tidak diformalkan.
- **Tidak diformalkan:** terbitan derivatif `∂/∂π = σ(π) − m`, kerana modul derivatif tidak dibina. Formula ini hanya disemak secara numerik (§1.1, beza ≈ 3e-18). Dinamik Adam, AUC, data, R4, teks, THRML dan hardware juga tidak diformalkan.

## 3. Kritik hipotesis

**Ramalan yang gagal [Ukur].** Ramalan ialah bahawa hard assignment gaya MSSG akan meningkatkan pemisahan bagi mixed tanpa merosakkan pure. Keputusannya:
- pure jatuh −.286 (5/5 generator);
- mixed tidak berubah (−.007).

**Adakah ini menyangkal idea kredit berasaskan konteks? [Inferens] Tidak.** Ujian ini meninggalkan hipotesis itu sebahagian besarnya **belum diuji**:
- Dalam arm hard, collapse berlaku melalui π sebelum κ bermaklumat (§1.2–1.3). Jadi ujian ini mengukur dinamik prior, bukan kredit.
- Sebagai perbandingan, MSSG asal memilih sense melalui pusat kluster konteks dan tidak mempunyai prior per-sense yang dilatih bersama dengan cara ini.

**Bukti POST HOC [Ukur, POST HOC; satu g; TRAIN].** Dengan prior dikawal (π = 0):
- hard (.85 / .70) masih di bawah LOO (.91 / .89) pada mixed;
- soft-π0 mati di titik simetri (.56).

[Inferens] Ini lemah, tetapi menunjukkan bahawa jika ada kesan kredit hard, saiznya kecil berbanding kesan prior. Kelemahannya: satu generator, dua seed, TRAIN sahaja, dan π oracle.

**Hipotesis pesaing terkecil.** Kegagalan mixed (P17 IB2 .575, serta soft dan hard P19) didorong terutamanya oleh **runaway prior π pada center sasaran**, iaitu component collapse melalui ρ. Ia tidak semestinya berpunca daripada ketidakbolehkenalpastian (identifiability) anchor bercampur atau cara kredit dibahagi.

- **Bukti yang akan mengukuhkannya:** dalam ujian berdaftar, LOO-π0 melepasi gate (i) pada mixed EVAL bagi ≥ 4/5 generator. Ia perlu disertai kos π0 yang dilaporkan pada center 90:10.
- **Bukti yang akan menolaknya:** LOO-π0 kekal kira-kira .58 pada AUC_bal EVAL mixed. Ini bermakna peningkatan penjajaran TRAIN tidak berpindah, atau mencerminkan overfit.
- **Perhatian:** walaupun LOO-π0 berjaya, π = 0 mengandungi prevalens yang betul. Kaedah tanpa oracle, seperti regularisasi prior atau prior yang dipelajari dengan had, adalah langkah berasingan selepas itu.

**Dakwaan yang dibenarkan kekal mengikut §P19.4.** Tiada dakwaan dibuat tentang mekanisme yang terbukti, R4/pw3b, teks, SemCor, THRML atau hardware.

## 4. Satu tindakan seterusnya (bounded)

**Tambah satu kawalan yang dispesifikasikan (pradaftar P20, memerlukan keputusan pengguna):** kawalan prior dibekukan.

**Reka bentuk:**
- π dibekukan pada 0 bagi **semua** center melalui `grad_mask`. κ, a dan kod cue dilatih seperti biasa.
- Arm: **LOO-π0** dan **hard-π0**.
- Data: P17 `pure` dan `mixed`, 5 g × 3 seed. Resipi Pindaan 10 tidak diubah.
- Jumlah: 60 latihan, kira-kira 19 min di CPU tempatan, tanpa Modal.

**Kontras utama:**
- LOO-π0 − LOO P17, pada AUC_bal 50:50 EVAL mixed (gate (i));
- hard-π0 − LOO-π0.

**Deskriptif wajib:**
- 90:10 (kos prior oracle yang salah bagi center 20–29);
- usage dan skew.

**Label:** π = 0 dilabel jelas sebagai **kawalan prior oracle**, bukan kaedah.

**Larangan:** spec dan verdict P19 tidak diubah, dan tiada tuning pada EVAL.

Placeholder Terra: `notes/TERRA_P19_REVIEW.md`.
