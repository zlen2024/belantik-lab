# Critic checkpoint: Pindaan 11 R3 (Ising B warm start), `ib_opt_not_sufficient`

28 November 2026. Critic ini dipanggil di bawah peraturan critic checkpoint dalam AGENT.md dan Pindaan 11 §11.3. Dalam [Pindaan 11 R3](ISING_B_RESULTS.md), kedua-dua arm warm start (IB2ws, IB2wsk) gagal gate (i) 0/3 (AUC_bal 50:50 .52–.57, ambang .747) tetapi lulus gate (ii) 3/3. Loss TRAIN penuh lebih rendah (4.291–4.300) daripada IB2 Pindaan 10 (4.304–4.314).

- **Skop.** Baca checkpoint beku dan jalankan diagnostik post hoc kecil dalam scratch: satu fit siling (sama seperti critic sebelum ini) dan enam latihan resipi beku daripada titik diagnostik. SemCor (termasuk 70 fail outer-reserved), holdout dan window **EVAL R3 tidak dibaca** oleh diagnostik baharu. AUC diukur pada window segar daripada generator (seed 99991, sama dengan critic sebelum ini). Loss populasi diukur pada 3000 window segar setiap center (seed 77777).
- **Verdict.** Verdict Pindaan 11 **kekal `ib_opt_not_sufficient`**. Protokol beku dan keputusan sedia ada tidak diubah. R4 tidak dijalankan.
- **Run yang disemak.**
  - Gate P11 `6dd1fe40…` dan gate P10 `c40657b8…`.
  - Checkpoint `ising-b-r3-{IB1,IB2,B1m,IB2ws,IB2wsk}-seed{17,29,43}`.
  - Data `949e3308…` (hash disemak semasa dimuat).
- **Persekitaran.** Classical, `cpu_gpu_simulator`, enumerasi tepat 64 state. Tiada THRML, Torx atau hardware.
- **Label.** [Ukur] = diukur dalam run ini; [Lean] = kernel-checked; [Inferens] = tafsiran critic. **Semua diagnostik ialah post hoc.**

## 1. Apa yang dijalankan

| Fail | Tujuan |
|---|---|
| `p11_diagnostics.py` → `p11_results.json`, `p11_diagnostics.log` | (A) audit bug; (B) perbandingan objektif; (C) arah pemisahan; (D) Hessian κ pada titik warm start |
| `theory/IsingBP11Critic.lean`, `lean_check.log` | P1, P2 (§5) |

```
.venv/Scripts/python <scratch>/p11critic/p11_diagnostics.py        # 172 s, exit 0
cd theory && lake env lean IsingBP11Critic.lean                     # exit 0
```

Skrip mengimport `common.py` dan `family_fit.py` critic sebelum ini, yang dimuat turun daripada artifact run `25757e20…`. Ia juga mengimport `evaluate`, `component_stats`, `warm_params` dan `optimise` daripada `scripts/run_ising_b.py` tanpa mengubahnya.

**Titik yang dinilai** (objektif dan family yang sama; tiada label kecuali dalam pembinaan S):

- **S**: titik IB2 sejajar sense, sama seperti `landscape.py` critic sebelum ini. Fit IB6 kepada `true_dist` (restart 2, KL .146), kemudian `a = (t₀+t₁)/2`, `κ = (t₀−t₁)/2`, `π = logit prevalens sebenar`. Ini menggunakan maklumat istimewa.
- **S_ft**: S, kemudian resipi beku penuh pada TRAIN (6000 update, batch 128, Adam .01, clip 5, susunan batch seed). Fungsi `optimise()` asal digunakan.
- **S0_ft**: code dan `b` daripada S, tetapi `κ` = draw Pindaan 10 (.01·N) dan `π = 0`. Selepas itu, resipi beku yang sama. Titik ini **simetri seperti IB2ws**; bezanya hanya code cue datang daripada fit sense sebenar, bukan IB1.

## 2. Kritik eksperimen: bug, protokol, atau benar?

### (A) Audit bug. Tiada bug.

[Ukur] Semua seed:

| Semakan | Keputusan |
|---|---|
| Tag `warm_start_run` IB2ws/IB2wsk = run IB1 yang sama dibaca gate | ya (3/3, kedua-dua arm). Run id dalam gate P11 sama dengan run latihan |
| `warm_params` menyalin semua parameter IB1 tepat | ya (`array_equal`) |
| κ IB2ws = draw `init_params(seed, …, 'IB2')['kappa']` Pindaan 10 | ya (`array_equal`); sisihan piawai .0099–.0105 |
| κ IB2wsk: sisihan piawai empat draw | .48–.51 (dijangka .5) |
| Loss TRAIN init IB2ws − loss TRAIN IB1 (numpy bebas) | −9e-7, −5e-7, −4e-6 (κ = .01 hampir tiada kesan, seperti spec) |
| LOO CE numpy bebas lawan `evaluate()` | beza mutlak maksimum 4e-15 |
| `component_stats` TV lawan logsumexp langsung 64 state | beza maksimum 1.4e-14 |
| Pasangan dan AUC IB2 P10 dihasilkan semula dalam gate P11 | AUC sama tepat; CE beza 0.0 |
| Pemilihan restart IB2wsk | restart 0, 3, 0 = argmin loss TRAIN yang dilog. Julat loss akhir antara restart ≤ .003 |

[Inferens] Tiada bukti checkpoint salah, draw κ salah, draw pasangan salah atau `component_stats` salah. Kegagalan Pindaan 11 ialah **tingkah laku sebenar resipi warm start**, bukan bug.

### Isu protokol (bukan punca verdict, tetapi penting untuk bacaan)

[Ukur] **Loss TRAIN tidak sesuai untuk membandingkan basin.** Jurang loss populasi − TRAIN besar:

| Titik | Loss TRAIN | Loss populasi |
|---|---|---|
| IB1 | 4.327–4.336 | 4.448–4.457 |
| IB2 P10 | 4.304–4.314 | 4.461–4.479 |
| IB2ws | 4.292–4.300 | 4.442–4.451 |
| IB2wsk | 4.291–4.300 | 4.442–4.450 |
| B1m | 4.271–4.276 | 4.375–4.380 |

- IB2 P10 lebih buruk daripada IB1 pada populasi walaupun lebih baik pada TRAIN.
- Gain co-occurrence populasi IB2ws/IB2wsk, iaitu CE marginal − LOO CE, ialah **−.003 hingga +.001**. Pada TRAIN pula ia .006–.016.

[Inferens] Gate (ii) lulus (CE EVAL IB1 − arm +.009 hingga +.019) hampir sepenuhnya kerana CE **marginal** lebih baik (CE marginal populasi 4.440–4.452 lawan IB1 4.448–4.457). Gain itu tidak datang daripada selector meramal cue lain dalam window. Gate (ii) beku tidak membezakan dua sumber ini. Ini had reka bentuk gate, bukan ralat pelaksanaan.

## 3. Kritik hipotesis: menyelaraskan "loss TRAIN lebih rendah tetapi pemisahan lebih buruk"

### (B) Objektif TRAIN penuh pada titik sejajar sense. **Ia jauh lebih rendah**, jadi H_misfit global ditolak.

[Ukur] Julat atas seed; window segar untuk AUC.

| Titik | Loss TRAIN | Loss populasi | J tepat k=2 | Gain populasi 50:50 | KL marginal 50:50 | AUC_bal 50:50 | AUC_bal 90:10 | AUC_bb 90:10 |
|---|---|---|---|---|---|---|---|---|
| IB1 | 4.327–4.336 | 4.448–4.457 | 4.444–4.453 | 0 | .215–.257 | .50 | .50 | .50 |
| IB2 P10 | 4.304–4.314 | 4.461–4.479 | 4.456–4.478 | .037–.065 | .261–.322 | .61–.68 | .95 | .87–.92 |
| **IB2ws** | 4.292–4.300 | 4.442–4.451 | 4.438–4.446 | −.002 hingga .004 | .198–.229 | .52–.57 | .60–.74 | .49–.61 |
| **IB2wsk** | 4.291–4.300 | 4.442–4.450 | 4.437–4.446 | .002–.004 | .196–.229 | .52–.57 | .60–.72 | .50–.61 |
| B1m (d=17) | 4.271–4.276 | 4.375–4.380 | 4.372–4.376 | 0 | .108–.114 | .50 | .50 | .50 |
| S (istimewa, tanpa latihan) | 4.228 | 4.226 | 4.258 | .325 | .102 | .985 | .995 | .967 |
| **S_ft** | **4.193–4.202** | 4.294–4.305 | 4.323–4.334 | .296–.301 | .185–.193 | .98 | .99 | .94 |
| **S0_ft** (κ .01, π 0) | **4.248–4.255** | 4.345–4.354 | 4.373–4.379 | .271–.280 | .254–.266 | .94–.98 | .93–.96 | .87–.89 |

**[Inferens] Penyelarasan dengan critic sebelum ini.**

1. Pada objektif TRAIN penuh R3 sebenar (2–4 cue, kumpulan campuran, data terhingga), titik sejajar sense **lebih rendah** daripada titik P11, dengan margin .04–.10 nats:
   - S sendiri: 4.228.
   - Selepas resipi beku: S_ft 4.19–4.20.
   - Malah S0_ft, yang bermula simetri: 4.25.

   Dakwaan critic sebelum ini, "titik sejajar mempunyai objektif lebih rendah", **kekal benar** dan kini disahkan pada objektif R3 yang sebenar, bukan sahaja pada populasi k=2.
2. "Loss TRAIN lebih rendah tetapi pemisahan lebih buruk" hanya benar **secara setempat**: IB2ws lawan IB2 P10, dua titik dalam basin code yang buruk. Ia **tidak** bermaksud objektif lebih suka penampalan marginal secara global. Pengoptimum berhenti dalam minimum setempat yang jauh lebih tinggi.
3. Jadi **H_misfit dalam bentuk global ("pada objektif R3, komponen kedua lebih untung menampal misfit") ditolak**: [Ukur] S, S_ft dan S0_ft semuanya lebih rendah.

   Bentuk **setempat** H_misfit pula disokong. Daripada code IB1, komponen kedua digunakan untuk menampal marginal:
   - KL marginal 50:50 turun daripada .215–.257 (IB1) kepada .196–.229.
   - CE marginal TRAIN turun daripada 4.327–4.336 kepada 4.304–4.315.
   - Gain co-occurrence populasi ≈ 0.

### (C) Arah pemisahan IB2ws berkait dengan misfit, bukan sense

[Ukur] `d_c = log p(c|w,+) − log p(c|w,−)` dibandingkan dengan tiga sasaran: LLR sense sebenar, sisa misfit IB1 `log m_true(c) − log p_IB1(c|w)` dan log latar Zipf. Semua korelasi dipemberat dengan marginal sebenar; nilai ialah min atas center dan julat atas seed.

| Titik (50:50) | \|r(d, LLR sense)\| | \|r(d, misfit)\| | r(\|d\|, \|misfit\|) | \|r(d, Zipf)\| |
|---|---|---|---|---|
| IB2 P10 | .27–.39 | .15–.22 | .12–.14 | .12–.19 |
| IB2ws | .14–.24 | .18–.28 | **.28–.42** | .09–.11 |
| IB2wsk | .17–.22 | .18–.25 | **.31–.39** | .08–.10 |
| S0_ft | **.87–.90** | .07–.09 | ≈ 0 | .05 |
| S_ft | **.92** | .06–.10 | ≈ 0 | .04 |

[Inferens]
- Pada IB2ws/IB2wsk, magnitud pemisahan mengikut magnitud misfit IB1, iaitu cue yang paling salah dimodelkan. Korelasi dengan sense lebih lemah daripada IB2 P10.
- Latar Zipf (topik global atau kekerapan) **bukan** paksi utama (≤ .11).
- Bagi kumpulan 90:10, IB2 P10 menjejak sense (.73), tetapi IB2ws hilang penjejakan itu (.26–.39). Ini menerangkan kejatuhan AUC 90:10 daripada .95 kepada .60–.74.

### (D) Hessian κ pada titik warm start (IB1, κ = 0, π = 0), loss TRAIN per center

[Ukur]
- Gradient dalam κ **tepat 0** (norma maksimum 0.0) bagi semua seed dan center. Ini konsisten dengan P1 (§5).
- Kelengkungan negatif wujud dalam **50:50 10/10, 90:10 10/10, dan satu-sense 9–10/10** center. Eigen minimum ialah −.08 hingga −.14 (50:50) dan −.02 hingga −.04 (satu-sense).
- Arah kelengkungan paling negatif menghasilkan pemisahan cue yang berkorelasi .09–.17 dengan LLR sense dan .18–.22 dengan misfit IB1.

[Inferens] Titik warm start ialah saddle simetri. Ia tidak stabil walaupun pada center **satu sense**, di mana tiada sense untuk dipisahkan. Oleh itu, arah pelarian ditentukan oleh struktur sampel terhingga dan misfit, bukan sense. Code IB1, yang difit kepada marginal dengan satu medan per center, tidak menyediakan arah sejajar sense yang kuat dalam ruang κ 6 dimensi.

### Ringkasan dan hipotesis pesaing terkecil

[Inferens]
- **Ramalan yang gagal:** "warm start code IB1 + κ kecil/besar + restart memulihkan sense" (H_opt dalam bentuk init code dan κ).
- **Yang tidak disangkal:**
  - Family IB2 dan objektif LOO R3 **lebih suka** sense (B).
  - Selector Ising dengan init simetri κ kecil **boleh** menemui sense apabila code cue mengandungi struktur topik sense (S0_ft: AUC .94–.98, loss TRAIN 4.25).

**Hipotesis pesaing terkecil, H_code.** Bottleneck ialah **pembelajaran code cue Ising6 yang informatif sense**.

- Code IB1, dan code rawak dalam P10, berada dalam basin "marginal-fit". Topik kongsi 64 state (C1, critic sebelum ini) disusun untuk memodelkan marginal per center, bukan perbezaan antara sense.
- Selector atau κ sahaja tidak dapat keluar dari basin itu dengan Adam 6000 update.
- Bukti yang mengubah kesimpulan: jika code yang diperoleh **tanpa label** daripada TRAIN (contohnya distilasi daripada B2, yang lulus R3 secara klasik) memberi IB2 yang lulus gate R3, H_code disokong. Jika gagal, keluarga emisi lain diperlukan.

**Had.**
- S, S_ft dan S0_ft menggunakan code yang difit kepada `true_dist` (maklumat istimewa). Titik ini membuktikan kewujudan dan kestabilan, bukan cara mencapainya.
- Tiga seed, satu restart fit siling, dan 3000 window populasi setiap center.
- Gate (ii) beku tidak membezakan gain marginal daripada gain co-occurrence.

## 4. Peta matematik ke kod

| Objek | Kod |
|---|---|
| LOO CE `−log Σ_z ρ_z Π_i p(c_i|z) / Σ_z ρ_z Π_{i≠j} p(c_i|z)` | `per_position_loss` (`ising_selector_b.py`); disemak semula oleh `np_loo` numpy (4e-15) |
| CE marginal (selector off) `−log Σ_z ρ_z p(c_j|z)` | `selector_off_ce`; gain = CE marginal − LOO CE |
| `t_± = a ± κ`, prior `[π, 0]`, z = 0 ↔ h = +1 | `comp_t`, `log_prior` |
| Warm start | `warm_params` (`run_ising_b.py`), diaudit dalam (A) |

## 5. Lean

[Lean] Fail `theory/IsingBP11Critic.lean`, namespace `WordEnergy.IsingBP11Critic`, `import WordEnergy.Boltzmann`.

- **Persekitaran:** Lean 4.36.0, Mathlib projek. Root HEAD `2215d1c`; pokok kerja kotor dengan fail yang tidak berkaitan.
- **Arahan:** `cd theory && lake env lean IsingBP11Critic.lean`, **exit 0**, tanpa amaran. Versi pertama mempunyai ralat aplikasi argumen dalam `example`, dan selepas itu satu `norm_num` lebihan; kedua-duanya dibetulkan.
- **Definisi:** `pred ρ e x j = (Σ_z ρ z · Π_i e z (x i)) / (Σ_z ρ z · Π_{i ∈ univ.erase j} e z (x i))`. Jenis `Z`, `ι` ialah `Fintype`, dan `C` sebarang jenis.

| Id | Pernyataan | Andaian |
|---|---|---|
| P1 `pred_perm` | `pred (ρ ∘ σ) (e ∘ σ) x j = pred ρ e x j` bagi setiap `σ : Equiv.Perm Z` | tiada |
| P2 `pred_identical` | jika `∀ z, e z = q` dan `Σ ρ = 1`, maka `pred ρ e x j = q (x j)` | `Π_{i≠j} q (x i) ≠ 0` |

- **Semakan bukan-vakum:** dua `example` konkrit (Fin 2 komponen, Fin 2 posisi), satu untuk P2 dan satu untuk P1 dengan komponen berbeza.
- **`#print axioms`:** kedua-dua teorem hanya bergantung pada `propext`, `Classical.choice` dan `Quot.sound`. Tiada `sorryAx`.

**Apa yang dibuktikan dan apa yang tidak.**
- P1 bermaksud penukaran `κ → −κ`, `π → −π` (pertukaran komponen IB) tidak mengubah setiap ramalan LOO. Oleh itu, pada `π = 0`, objektif ialah fungsi genap dalam κ.
- Akibatnya (kalkulus biasa, **tidak** disemak Lean kerana `deriv` tidak digunakan), gradient pada κ = 0 ialah sifar. [Ukur] Ini dipadankan secara numerik dalam (D), dengan norma 0.0.
- P2 bermaksud bahawa pada titik warm start (komponen identik), gain co-occurrence ialah sifar tepat, jadi LOO CE = CE marginal.
- Lean **tidak** meliputi kelengkungan, dinamik Adam, basin code, ralat sampel atau AUC. Dapatan utama (H_code) ialah empirikal post hoc.

## 6. Satu tindakan seterusnya: **tambah kawalan tertentu (branch kecil), pradaftar baharu "IB2-distill"**

[Inferens] Pengguna perlu memutuskan sama ada membekukan Pindaan 12 sebelum kod, dengan butiran berikut:

- **Tidak berubah:** family IB2 (Ising6, `tanh`), objektif LOO, data R3, pasangan, gate R3 (i)–(iii), seed 17/29/43 dan resipi 6000 update.
- **Berubah (init code sahaja, tanpa label):**
  - Code cue Ising6, `b`, `a` dan `κ` diinit dengan memfit family IB6 (seperti `family_fit.py`) kepada emisi komponen `p_B2(c|w,z)` checkpoint `sense-b-r3-B2-seed{s}`. B2 dilatih pada TRAIN tanpa label sense; fit hanya membaca emisi B2.
  - `π` diambil daripada prior B2. Selepas itu, resipi beku.
- **Kawalan wajib dalam pindaan yang sama:**
  - IB2 daripada fit yang sama, tetapi `κ` = draw .01·N dan `π = 0` (analog S0_ft tanpa label). Kawalan ini memisahkan "code" daripada "selector disalin".
  - Laporkan gain co-occurrence populasi (CE marginal − LOO CE), bukan hanya CE.
- **Peraturan keputusan:**
  - Jika kawalan simetri lulus, H_code disokong. Masalah IB ialah pembelajaran code, dan guru klasik yang membina code ialah sebahagian resipi yang perlu dilaporkan.
  - Jika gagal walaupun dengan code B2, cabang ke keluarga emisi lain.

**Kos keserasian hardware bagi setiap cabang.**

| Cabang | Apa yang hilang |
|---|---|
| **IB2-distill (disyorkan)** | Model akhir kekal IB penuh (selector Ising + blok leaf Ising6), jadi tiada kehilangan pada inferens atau sampling. Yang hilang ialah dakwaan "boleh dilatih hujung-ke-hujung dalam keluarga Ising sahaja": latihan memerlukan guru klasik B2 (softmax d=21). |
| IB8 | Kos 8 spin leaf setiap cue, dan enumerasi 256 state. Keserasian kekal, tetapi bukti menunjukkan kapasiti bukan punca, jadi ia mungkin gagal atas sebab yang sama. |
| Multi-block leaves | Lebih banyak blok spin setiap cue dan graf lebih padat. Keserasian kekal, tetapi masalah basin code tidak ditangani. |
| Hybrid emisi klasik + selector THRML | Emisi cue menjadi softmax klasik (normalisasi atas V cue, di luar cip). Hanya selector h berada di hardware, jadi kebanyakan tenaga model tidak lagi berbentuk Ising. |

Critic **tidak** melaksanakan mana-mana cabang, tidak mengubah Pindaan 10/11 dan tidak menjalankan R4.

## 7. Rekod

| Run | Id |
|---|---|
| `ising-b-r3-p11-critic` (nota ini, diagnostik, Lean) | `2b850aa8d8354f4d8b2171ffe521bc24` (eksperimen `word-energy-sense-mechanism-gate`, tag `linked_gate_run = 6dd1fe40…`) |

## Ringkasan bahasa mudah

- Warm start daripada IB1 gagal kerana sebab sebenar, bukan bug kod.
- Model menurunkan loss latihan dengan cara yang salah: komponen kedua digunakan untuk membetulkan anggaran kekerapan cue, bukan untuk memisahkan dua makna.
- Penyelesaian yang memisahkan makna tetap jauh lebih baik dari segi loss latihan, jadi objektif itu sendiri tidak salah.
- Apabila model diberi "kod perkataan" yang baik, ia menemui dua makna itu sendiri walaupun bermula dari titik simetri.
- Masalah sebenar ialah mempelajari kod perkataan Ising6 yang baik.
- Langkah wajar seterusnya ialah menguji kod yang dipelajari daripada model klasik B2 (tanpa label), dengan gate yang sama.
