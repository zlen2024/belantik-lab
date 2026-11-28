# Critic Pindaan 12 R3 (IB2-distill): cuba memecahkan keputusan LULUS

- **Tarikh:** 28 November 2026. **Branch:** `sense-mechanism-gate` (HEAD `dab9c0a`, tree kotor: hanya fail baharu critic ini dan fail tidak dijejak sedia ada).
- **Diminta oleh:** pengguna, walaupun gate lulus. Peranan: critic skeptikal (AGENT.md "Critic checkpoint").
- **Dibaca:** protokol §12 (`c7a3e8f`), `scripts/run_ising_b_distill.py` (`de6e536`), `scripts/run_ising_b.py`, `word_energy/ising_selector_b.py`, `tests/test_ising_b_distill.py`, `notes/ISING_B_RESULTS.md` (bahagian Pindaan 12), `notes/ISING_B_P11_CRITIC.md`, gate `d9c277f6840c401981c79307428c26b1`, run latihan `ising-b-r3-{IB2d,IB2d0}-seed{17,29,43}` dan guru `sense-b-r3-B2-seed*`.
- **Persekitaran:** rujukan klasik CPU (enumerasi tepat 2 × 64 keadaan). Bukan THRML, bukan hardware.
- **Diagnostik post hoc** (scratch, run MLflow `ising-b-r3-p12-critic`): tidak membaca SemCor, holdout atau window EVAL beku. Ukuran baharu menggunakan **window generator segar** (seed 99991, 300/center, binaan sama seperti critic terdahulu). Arm kawalan post hoc dilatih dengan resipi beku pada TRAIN sahaja. **Verdict `ib_codes_recover_senses` tidak diubah.**

## 1. Kritik eksperimen: adakah LULUS satu artefak?

**Kesimpulan ringkas: tiada bug, tiada kebocoran, gate mengukur apa yang didakwa. Tetapi kawalan IB2d0 kurang "simetri" daripada yang dibayangkan oleh tafsiran: maklumat sense dibekalkan oleh guru melalui code.**

### 1a. Kebocoran label / EVAL — tiada
- [Ukur] Guru setiap seed ialah run Pindaan 9 yang sama dengan rujukan gate (`410934b8…`, `da799f49…`, `56af1d27…`). Tag `teacher_run` sepadan, hanya satu run B2 FINISHED bagi setiap seed, `data_run = 949e3308…`, `semcor_read = false`.
- [Ukur] Kod B2 (`run_sense_b.py::train`) hanya menggunakan `train_center/train_cues`. Distill (`teacher_targets`, `fit_distill`) hanya membaca parameter B2; tiada window atau label sense. `true_dist`, `true_prev`, `eval_sense` hanya digunakan dalam `r3()` untuk oracle dan pasangan AUC.
- [Ukur] Pemilihan restart distill menggunakan objektif fit guru sahaja (dipilih 0/2/0).

### 1b. Pemetaan z ↔ h dan tanda π — betul
- [Lean] `reparam` ialah kesetaraan linear `(t0, t1) ↔ (a, κ)`; `emission_preserved`: `F(a + κ) = F t0`, `F(a − κ) = F t1` bagi sebarang fungsi emisi. `prior_sign`: logit `[π0 − π1, 0]` memberi prior z = 0 yang sama dengan `softmax(π0, π1)_0`.
- [Ukur] Ujian `test_mapping_reproduces_fit_emissions` menyemak perkara yang sama secara numerik (atol 1e-10). [Ukur] Init IB2d menghasilkan AUC 50:50 .839–.843 pada window segar (B2 .835–.844), jadi tanda tidak terbalik.

### 1c. Identiti dengan Pindaan 10 — sama
- [Ukur] Run IB1, B1m dan B2 dalam gate P12 sama dengan gate P10 (`c40657b8…`), dan AUC per center sama tepat. Jadi draw pasangan dan oracle identik. IB1 = .5 tepat (gate iii).
- [Ukur] Code, `b` dan `a` IB2d0 sama tepat dengan IB2d; κ IB2d0 sama tepat dengan draw P10.

### 1d. Seed 43 dan kestabilan
- [Ukur] Pada window segar, AUC_bal 50:50 IB2d0 = .838 / .799 / .788 (EVAL beku: .837 / .799 / .782). Seed 43 kekal .04 di atas ambang .747. IB2d .840 / .844 / .839. Keputusan bukan kebetulan sampel EVAL.
- [Ukur] AUC init IB2d0 ialah .60, walaupun gain co-occurrence ≈ .0002. Ini kerana AUC berasaskan ranking TV dan sensitif pada κ .01 yang kecil. [Lean] `symmetric_posterior`: pada κ = 0, π = 0, posterior tepat 1/2. Jadi AUC init .60 bermakna draw κ .01 sudah "membaca" sedikit struktur sense yang ada dalam code dan `a`, iaitu parameter daripada guru.

### 1e. Gate (ii) dan gain co-occurrence
- [Ukur] Gain co-occurrence dua-sense pada window segar: IB2d0 .136 / .117 / .115, B2 .141–.146, IB2d0 init ≈ .0002. Gate (ii) kini disokong oleh penggunaan co-occurrence sebenar, bukan hanya CE marginal (berbeza dengan P10/P11). Ukuran ini sah.

### 1f. Adakah IB2d0 benar-benar "simetri"? (soalan utama)
IB2d0 simetri dari segi **tanda** (κ ↦ −κ pada π = 0, Lean P11 `pred_perm`), tetapi **tidak** dari segi maklumat: code `biases/internal/b` dan `a` difit supaya pergerakan medan sepanjang `κ_fit` menukar emisi antara dua komponen B2.

| Ukuran (50:50, julat seed) | Nilai |
|---|---|
| \|cos\| κ akhir IB2d0 vs κ_fit guru | **.75–.87** (draw init: .31–.47; rawak 6-d ≈ .3) |
| \|cos\| κ akhir IB2d0 vs κ akhir IB2d | .80–.92 |
| Hessian κ pada titik simetri: eigen minimum | −2.4 hingga −4.7 (3–5 arah negatif daripada 6) |
| \|cos\| arah eigen terkuat vs κ_fit | .36–.59 |
| P(IB2d0 salah \| B2(s) salah) — guru sendiri | .58 / .58 / .36 |
| P(B2(s′) salah \| B2(s) salah) — seed bebas | .41–.51 |
| P(oracle salah \| B2(s) salah) | .25–.33 |

[Inferens] Titik simetri ialah saddle yang mudah dilepasi ke banyak arah. Arah awal tidak ditetapkan, tetapi latihan **bergerak ke arah split guru**. Ralat guru diwarisi sedikit melebihi asas "window sukar" (seed 17 dan 29: +.07 hingga +.17 berbanding seed B2 bebas; seed 43: tiada).

### 1g. Kawalan diskriminatif post hoc (resipi beku, TRAIN, AUC window segar)

| Arm post hoc | Code daripada | `a` | AUC 50:50 init → akhir | Gain dua-sense | CE TRAIN |
|---|---|---|---|---|---|
| **C0** | distill B2 (sama dengan IB2d0) | draw P10 | .55 → **.77 / .79 / .84** | .08–.12 | 4.447 / 4.344 / 4.315 (IB1 4.327–4.336) |
| **M0** | distill pada **marginal** B2 (split komponen dibuang) | medan fit | .50–.52 → **.62 / .51 / .51** | .006–.036 | 4.296–4.303 |
| **R0** | distill pada guru **split rawak** (marginal B2, TV 50:50 .75 seperti B2) | titik tengah | .51–.52 → **.52 / .53 / .52** | ≈ 0 | 4.39–4.41 |
| IB2d0 (gate) | distill B2 | titik tengah | .60 → .79–.84 | .12–.14 | 4.216–4.254 |

- [Ukur] **C0:** `a` guru tidak diperlukan untuk pemisahan. Maklumat sense terletak dalam code cue. Namun CE TRAIN C0 lebih teruk daripada IB1 dalam 2/3 seed, jadi C0 berkemungkinan gagal gate (ii). `a` guru diperlukan untuk ramalan yang baik.
- [Ukur] **M0:** dengan guru dan kualiti marginal yang sama, tetapi tanpa split komponen (KL fit .057–.067, lebih rendah daripada fit dua komponen), IB kembali ke lembah P10 (AUC .51–.62, CE 4.30 ≈ IB2 P10). Code "bermarginal baik" **tidak** mencukupi.
- [Ukur] **R0:** dengan code yang mampu membuat split tetapi split itu tidak berkaitan sense, latihan **tidak** menemui sense daripada data (.52–.53). Ia juga tidak mengekalkan split guru (|corr| posterior dengan guru R .13–.18). Had: objektif fit R0 .24–.30, lebih tinggi daripada B2 .11–.12, jadi guru R kurang boleh diwakili.

**Jawapan 1:** Lulus bukan artefak pengukuran. Tetapi kandungan sense IB2d0 **dibekalkan oleh struktur split komponen guru B2** yang terbenam dalam code. IB2d0 mempelajari κ dan π (magnitud dan orientasi), bukan pemisahan sense secara bebas. Bagi dakwaan H_code, ini **tepat dakwaannya**. Bagi bacaan "IB menemui sense sendiri" dalam ISING_B_RESULTS, ini satu **overclaim**.

## 2. Kritik hipotesis

**Disokong** [Ukur + Inferens]:
- H1: code cue Ising6 **boleh membawa** maklumat sense; dengan code sedemikian, selector Ising (κ, π) dan medan dipelajari oleh resipi LOO beku sehingga setara B2 (AUC, gain). Keluarga emisi Ising6 dan objektif bukan bottleneck.
- H_code dalam bentuk sempit: bottleneck P10/P11 ialah **struktur split** dalam code, bukan kualiti marginal (M0) dan bukan kehadiran sebarang split (R0).

**Tidak disokong:**
- H2 "IB boleh dilatih hujung ke hujung": tiada bukti baharu. M0 dan R0 menunjukkan landskap LOO di sekitar code tanpa split sense **masih** tidak membawa ke sense, jadi kegagalan P10/P11 kekal.
- "Selector dipelajari, tidak disalin": hanya separa benar. Selector itu berorientasi semula ke arah split guru (|cos| .75–.87) dan mewarisi sebahagian ralat guru.

**Hipotesis pesaing terkecil (H_copy):** IB2d0 pada dasarnya melatih semula selector B2 di atas pemampatan emisi B2 ke dalam Ising6. Kejayaan bergantung pada kualiti guru. Status [Inferens]: konsisten dengan C0/M0/R0 dan penjajaran κ. Pewarisan ralat yang sederhana (seed 43 tiada) menunjukkan latihan juga membetulkan sebahagian. H_copy dan H_code-sempit tidak bercanggah; perbezaannya terletak pada dakwaan generalisasi.

**Ujian diskriminatif yang dicadangkan (tidak dijalankan, perlu pradaftar):** **lengkung pergantungan guru**. Ulang IB2d0 dengan guru B2 yang dilemahkan secara terkawal (contohnya checkpoint B2 pada 500 / 1500 / 6000 update, atau B2 dengan d dikurangkan), dengan AUC guru antara ~.6 dan .83. Jika AUC IB2d0 mengikut AUC guru (cerun ≈ 1, tiada penambahbaikan melebihi guru), H_copy disokong. Jika IB2d0 melebihi guru lemah secara konsisten, latihan IB menambah nilai.

## 3. Implikasi untuk R4 (pw3b, `f65d6702…`) dan R5 (THRML)

Pradaftar R4 mesti merangkumi:
1. **IB2d0 sebagai arm penentu** (κ draw, π = 0), seperti P12. IB2d sahaja tidak mencukupi.
2. **Kawalan M0** (distill marginal B2 R4, tanpa split) dan/atau **R0** (split rawak dengan TV sepadan). Lulus R4 bermakna hanya jika IB2d0 lulus **dan** M0 gagal. Ini menunjukkan maklumat datang daripada split guru, dan sekali gus mengukur pergantungan guru.
3. **Laporan guru:** AUC/CE B2 R4 bagi setiap seed, dan nisbah IB2d0/B2. Dakwaan mesti berbunyi "IB yang distill daripada guru klasik", bukan "IB dilatih sendiri".
4. **Perbandingan hujung ke hujung Ising** (IB2 P10 resipi pada pw3b) sebagai asas yang dijangka gagal, supaya jurang yang ditutup oleh guru dilaporkan.
5. Penjajaran κ akhir vs κ_fit, pewarisan ralat berbanding seed B2 bebas, dan gain co-occurrence init → akhir sebagai deskriptif.
6. Pemilihan restart distill hanya menggunakan objektif guru. Tiada bacaan EVAL atau holdout semasa distill.

R5 (THRML): ujian persetujuan menguji simulator pada **checkpoint** IB2d/IB2d0. Ia tidak bergantung pada cara code diperoleh. Namun model IB2d0 mewarisi guru klasik, jadi rekod R5 mesti menandakan `trained_with_classical_teacher = true` dan tidak boleh mendakwa latihan Ising-asli.

## Lean 4

- **Fail:** `theory/IsingBP12Critic.lean` (sha256 `2a498a54…`). Lean 4.36.0, Mathlib pinned projek.
- **Kenyataan:** Q1 `reparam : (M × M) ≃ₗ[ℝ] (M × M)`, `(t0, t1) ↦ ((t0 + t1)/2, (t0 − t1)/2)` dengan songsangan `(a, κ) ↦ (a + κ, a − κ)`, bagi sebarang ℝ-module `M`. `emission_preserved`: `F(a + κ) = F t0 ∧ F(a − κ) = F t1` bagi sebarang `F : M → X`. Q2 `prior_sign`: `e^{p0−p1}/(e^{p0−p1} + e^0) = e^{p0}/(e^{p0} + e^{p1})`. Q3 `symmetric_posterior`: `e^S/(e^S + e^S) = 1/2`. Contoh tidak vakum: `reparam (3, 1) = (2, 1)`.
- **Arahan:** `lake env lean IsingBP12Critic.lean` → exit 0, tiada diagnostik. Probe dengan `#print axioms` (salinan scratch) → exit 0. Keempat-empat deklarasi bergantung pada `[propext, Classical.choice, Quot.sound]` sahaja; tiada `sorryAx`.
- **Skop:** identiti nyata terhingga sahaja. Lean **tidak** meliputi kelengkungan, dinamik Adam, optimum distill, sampel terhingga, AUC atau pelaksanaan JAX. Dapatan utama (C0/M0/R0, penjajaran) ialah empirikal post hoc.

## Fail scratch dan run
Skrip dan output dalam `C:\Users\MUHAMA~1\AppData\Local\Temp\claude\f923afe8f7ff3cb5\e10ef8fd-21f3-4ebc-8f76-b0d511baf489\scratchpad\p12critic\` (`p12_diagnostics.py`, `p12_inherit.py`, `p12_wrong_teacher.py`, `*.json`, `*.log`, `lean_check.log`), dilog sebagai artifact run MLflow `ising-b-r3-p12-critic`.

## Satu tindakan seterusnya (terhad)
**Revise the explanation:** pinda bacaan Pindaan 12 dalam ISING_B_RESULTS.md (melalui pindaan bertulis, bukan menulis semula keputusan) daripada "IB menemui sense sendiri" kepada "dengan code Ising6 yang mewarisi split komponen guru B2, IB mempelajari selector; code marginal atau split rawak tidak mencukupi (post hoc M0/R0)". Pradaftar R4 hanya selepas itu, dengan kawalan M0 dan laporan guru (§3), jika pengguna memutuskan.

## Ringkasan bahasa mudah
Keputusan lulus itu sah: tiada data ujian bocor, dan nombornya berulang pada data baharu. Tetapi model Ising itu tidak "menemui" makna perkataan sendiri. Ia berjaya kerana kod perkataannya disalin daripada model klasik yang sudah tahu cara memisahkan dua makna. Apabila kod itu disalin tanpa maklumat pemisahan, atau dengan pemisahan rawak, model Ising gagal sama seperti dahulu. Jadi kita tahu model Ising *boleh* memegang makna perkataan, tetapi kita masih belum tahu cara melatihnya sendiri tanpa guru klasik.
