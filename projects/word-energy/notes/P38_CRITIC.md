# Critic P38: `p38_invalid` (ΔL_ex > 0 pada ketiga-tiga seed)

Tarikh: 30 November 2026. Spec: Pindaan 38 (`f151dc8`), keputusan pada `6fac097`. Cawangan `sense-mechanism-gate`. Critic: Opus, lokal CPU sahaja (tiada Modal, extro-sim, cloud berbayar atau hardware). Data: hanya `pw4_center`/`pw4_cues` melalui `run_p38.load_pw4`/`make_pw2` (KeyGuard; `keys_read == ['pw4_center','pw4_cues']` disemak dalam setiap skrip). SemCor, holdout dan PW-EVAL/`eval_*` tidak dibuka. Protokol beku, kod P38 dan keputusan P38 tidak diubah.

Label: **[Ukur]** = diukur di sini atau dalam artifact P38, **[Lean]** = disemak Lean 4, **[Inferens]** = tafsiran critic.

Semua diagnostik di bawah ialah **eksploratori**. Ia tidak membuat semula verdict P38, dan ia tidak boleh dipakai untuk memilih optimizer baharu atas FIT-dev bagi tuntutan baharu.

## 0. Artifact critic

| Fail | Peranan | sha256 |
|---|---|---|
| `scripts/p38_critic_diag.py` | ulang twin + rekod setiap langkah, semakan tanda gradien, kawalan optimizer, pembinaan semula gelung latihan beku | `b7bdf8dd…6831` |
| `scripts/p38_critic_context.py` | deskriptif: context gain atas FIT-dev bagi lengan 6,000 update | `2047fe06…82fc` |
| `theory/P38Critic.lean` | langkah pertama Adam baharu = sign step | `65f50ea9…a1b` |

Perintah: `.venv/Scripts/python scripts/p38_critic_diag.py <out.json>` (wall 76 s) dan `.venv/Scripts/python scripts/p38_critic_context.py <out.json>`. Output JSON disimpan dalam scratchpad sesi, dan boleh dijana semula secara deterministik.

## 1. Kritik eksperimen

### 1.1 Bukan bug: semakan konkrit

- **[Ukur] Reproduksi.** Kembar exact yang dijalankan semula di lokal memberi ΔL_ex = +0.0114466 / +0.0208689 / +0.0190645, sama dengan `.p38_results.json` hingga semua digit yang dicetak.
- **[Ukur] Tanda dan nilai gradien.** Pada setiap 48 langkah (3 seed × 16), gradien surrogate (posterior dipegang tetap) berbanding `jax.grad(F['loss'])` pada minibatch B = 16 yang sama memberi beza relatif maksimum ≤ 5.7e-15 dan kosinus ≥ 0.99999999. Semakan first-order pada langkah 0 lulus: L_b(θ − εg) − L_b(θ) = −2.330e-5 / −2.330e-4 / −2.329e-3 untuk ε = 1e-4, 1e-3, 1e-2, berbanding ramalan −ε‖g‖² = −2.330e-5 / −2.330e-4 / −2.330e-3 (seed 17; seed 29 dan 43 serupa). **Tiada sign error.**
- **[Ukur] Loss minibatch turun pada setiap langkah.** L_b(θ_{t+1}) < L_b(θ_t) pada 48/48 langkah, iaitu kira-kira −0.04 hingga −0.10 setiap langkah. Jumlah atas 16 langkah ialah −0.83 / −0.86 / −0.88. Optimizer menurun pada batch yang dilatih; Adam dikenakan pada pokok parameter yang betul (keenam-enam kunci dikemas kini dengan norma yang dijangka).
- **[Ukur] Data dan padding.** Hash pw2 sama dengan stage classical. Minibatch ialah `choice(190000, 16, replace=False)` atas indeks train. Slot cue 2–3 ialah −1 dan dimask dalam `loss`. F2 P38 (8 window, 3.6e-16) dan semakan di atas (16 window, setiap langkah) mengesahkan bahawa bentuk dua-posterior sama dengan autodiff `loss` pada baris berpadding.
- **[Ukur] θ_s boleh dibina semula.** Gelung beku `optimise_portable` (Adam .01, clip 5, B = 128, `batches(n, seed, ·)` dengan sifat prefix) yang dijalankan semula di lokal untuk 500 update memberi parameter dengan beza mutlak maksimum ≤ 3.0e-10 daripada checkpoint Modal, dan L_dev yang sama hingga 3e-14.

**Kesimpulan 1.1** [Inferens daripada Ukur]: `p38_invalid` bukan disebabkan bug dalam data, tanda, loss, indeks minibatch, padding cue, pengiraan dev loss atau pokok Adam.

### 1.2 Punca: reka bentuk syarat sah, bukan kod

**(a) [Lean + Ukur] Adam baharu ialah sign-SGD atas parameter cue yang padat.**
- Normalisasi `softmax_c` atas 2,000 cue menjadikan gradien `biases`, `internal` dan `b` padat: setiap minibatch 16 window memberi gradien bukan sifar kepada semua 44,000 koordinat sebelah cue. Sebaliknya, `a`, `kappa` dan `pi` hanya disentuh pada ≤ 16 baris centre.
- [Lean] Untuk Adam yang baru diinit, langkah pertama ialah −lr·g/(|g| + ε). Magnitudnya ≤ lr, dan bila ε = 0 dan g ≠ 0 magnitudnya **tepat lr tanpa mengira |g|**. Norma kuasa dua langkah ialah lr²·#{i : gᵢ ≠ 0}.
- [Ukur] Pada t = 0, pecahan koordinat dengan |Δ| ≥ 0.5 lr: `b` 100%, `biases` 97–98%, `internal` 96–97%, berbanding hanya 0.7% bagi `a`/`kappa`/`pi` (≈ 16/2000). Norma langkah sebelah cue ialah √(0.447² + 1.059² + 1.647²) ≈ 2.01, berbanding ramalan lr·√44000 ≈ 2.10.
- [Inferens] Jadi setiap langkah menolak *semua* kod cue sejauh ≈ lr ke arah yang ditentukan oleh 16 centre dalam batch. Itu sepadan dengan loss batch yang turun tajam (−0.05) sementara loss dev naik, iaitu overfit kepada minibatch.

**(b) [Ukur] Kawalan diagnostik (ΔL_dev selepas 16 langkah, seed 17 / 29 / 43).**

| Varian (bermula dari θ_s, minibatch P38 melainkan dinyatakan) | ΔL_dev |
|---|---|
| P38 twin: Adam baharu 1e-2, tanpa clip, B = 16 | +.0114 / +.0209 / +.0191 |
| + clip 5 (tiada kesan, ‖g‖ ≈ 0.5 < 5) | identik |
| Adam baharu 1e-2, **hanya** parameter centre (`a`,`kappa`,`pi`) | −.0002 / +.0019 / +.0012 |
| Adam baharu 1e-2, **hanya** parameter cue (`biases`,`internal`,`b`) | +.0115 / +.0193 / +.0175 |
| Adam baharu 1e-2, B = 128 | +.0045 / +.0039 / +.0073 |
| Keadaan Adam daripada gelung beku (warm), lr .01, B = 16 P38 | +.0079 / +.0119 / +.0100 |
| Adam baharu 1e-3, B = 16 | −.0005 / +.0001 / +.0000 |
| SGD lr 1 / lr 10 | +.004/+.005/+.019 ; +.51/+.61/+.56 |
| **Sambungan gelung latihan beku** (warm Adam, clip, B = 128, 16 update) | **−.0008 / −.0008 / +.0009** |

[Inferens] Hampir semua kenaikan datang daripada kemas kini cue yang padat. Dua faktor menyumbang secara berasingan:
- hingar B = 16: warm state dengan B = 16 masih naik;
- keadaan Adam yang baharu: menambah amplitud, dan B = 128 baharu masih naik.

Pengamatan paling penting ialah baris terakhir. **Gelung latihan asal sendiri tidak menurunkan L_dev dengan konsisten dalam 16 update** (tanda bercampur, |ΔL| < 1e-3). [Inferens] Purata cerun L_dev antara update 500 dan 6,000 ialah (7.088 − 6.991)/5500 ≈ 1.8e-5 setiap update (B = 128), jadi isyarat yang dijangka bagi 16 update ialah ~3e-4. Ini di bawah hingar minibatch. Rasional spec §3 ("loss masih bergerak dengan jelas" pada update 500) betul pada skala 5,500 update, tetapi tidak betul pada skala 16 langkah × 16 window.

**(c) [Ukur] IID ≈ exact.** |ΔL_iid − ΔL_ex| = 3.8e-4 / 1.5e-5 / 9.4e-5, iaitu jauh lebih kecil daripada ΔL_ex sendiri.
- [Inferens] Ukuran ΔL_dev 16 langkah dikuasai oleh dinamik optimizer, bukan oleh sumber posterior.
- Jadi walaupun syarat sah lulus, ujian pembelajaran berasaskan ΔL_dev mempunyai kuasa yang lemah untuk mengesan bias gadget. Toleransi 0.1|ΔL_ex| ≈ 1–2e-3 juga sebesar hingar optimizer itu sendiri.

**(d) [Inferens] Faktor lain yang disebut, tetapi bukan punca.**
- Window dev berkongsi artikel dengan train. Itu akan memudahkan dev bertambah baik, jadi ia tidak menerangkan kenaikan.
- Pilihan checkpoint 500 menyumbang hanya melalui (b): cerun kecil.
- F1–F4 dan Lean G3Linear lulus, dan ia tidak berkaitan dengan punca ini.

**Kesimpulan eksperimen:** `p38_invalid` disebabkan oleh **reka bentuk syarat sah**. Syarat itu ialah ΔL_dev < 0 selepas 16 langkah Adam baharu B = 16, satu observable yang nisbah isyarat-hingarnya < 1 walaupun bagi gelung latihan asal. Ia **bukan** disebabkan bug. Verdict `p38_invalid` kekal sah mengikut peraturan beku. Ia tidak menunjukkan sebarang kegagalan exact, IID atau gadget.

## 2. Kritik hipotesis

**(A) Bolehkah gradien hibrid gadget-PT melatih IB2 atas data sebenar? Belum diuji.** [Ukur] Tiada satu pun posterior gadget dijalankan atas window WikiText-2; `rows = []`.
- Bukti sedia ada terhad kepada G2/G3 (P21 sintetik, minibatch mudah dicampur, τ ≤ 18) dan audit IID pada t = 0 (max|z_d| 2.54, cos ≥ 0.998). Audit IID itu menyemak oracle IID terhadap MCSE sendiri, bukan gadget.
- Ramalan yang "gagal" (ΔL_ex < 0) ialah ramalan tentang optimizer, bukan tentang sampler.
- [Inferens] Hipotesis pesaing terkecil: "ΔL_dev 16 langkah dikuasai oleh sign-step Adam atas kod cue yang padat dan tidak bergantung pada sumber posterior". Ia disokong oleh IID ≈ exact dan oleh kawalan mask cue-only.
- Bukti yang akan mengubah kesimpulan: trajektori hibrid atas window sebenar yang (i) lulus gate mixing dan z/z_d, dan (ii) jaraknya daripada twin dalam ruang parameter berada dalam taburan replika IID.

**(B) Jadual deskriptif: IB2 (6.991) lebih buruk daripada B1w yang cue-blind (6.925).**
- [Ukur, deskriptif, FIT-dev] **Context-off CE** = −log Σ_z ρ_w(z) p(c|w,z), iaitu cue lain diabaikan:

  | Lengan | CE | context-off CE | context gain | params |
  |---|---|---|---|---|
  | IB2 | 6.990–6.992 | 6.999–7.005 | 0.009–0.014 | 70k |
  | B2 | 6.878–6.887 | 6.900–6.904 | 0.016–0.021 | 132k |
  | B2-d6 | 6.892–6.896 | 6.925–6.928 | 0.031–0.035 | 42k |
  | B1w | 6.920–6.930 | sama | 0 | 132k |

- [Inferens] Kekurangan IB2 terletak terutamanya pada **marginal p(c|w)**. Context-off CE IB2 (≈ 7.00) lebih buruk daripada B1w (≈ 6.925), jadi masalahnya bukan pada penggunaan konteks.
  - Ini lebih konsisten dengan had famili parametrik (kod cue Ising6, 64 keadaan, field terbatas `tanh`, gandingan centre-cue berdimensi 6) daripada dengan bilangan parameter semata-mata: B2-d6 dengan 42k parameter mengatasi IB2 dengan 70k.
  - IB2 juga mengekstrak lebih sedikit maklumat konteks (0.009–0.014 nat) berbanding B2/B2-d6.
- **Apa yang tidak diimplikasikan:**
  1. Tiada apa-apa tentang nilai semantik/sense. CE cue tertahan bukan metrik sense, dan PW-EVAL, holdout dan SemCor tidak disentuh.
  2. FIT-dev ialah data pembangunan yang berkongsi artikel dengan train, jadi ia bukan penilaian bebas.
  3. Kapasiti, parametrisasi dan masa latihan berbeza antara lengan. Tahap konvergens pada 6,000 update tidak disemak secara berasingan.
  4. pw2 (2 cue) tidak boleh dibandingkan terus dengan S1 (4 cue).

  Paling kuat, ini ialah prior lemah bahawa IB2 dalam bentuk sekarang ialah model CE yang lebih lemah, bukan bukti terhadap mekanisme sense.

## 3. Lean

- **Tuntutan** (`theory/P38Critic.lean`, namespace `WordEnergy.P38Critic`), atas ℝ:
  1. `adam_first_step`: dengan β₁ ≠ 1 dan β₂ ≠ 1, −lr·(((1−β₁)g)/(1−β₁)) / (√(((1−β₂)g²)/(1−β₂)) + ε) = −lr·g/(|g| + ε).
  2. `adam_first_step_abs_le`: untuk 0 ≤ lr dan 0 ≤ ε, |−lr·g/(|g| + ε)| ≤ lr.
  3. `adam_first_step_eps0`: untuk g ≠ 0 dan ε = 0, |·| = lr.
  4. `sign_step_sq_norm`: Σᵢ (lr·gᵢ/|gᵢ|)² = lr²·#{i | gᵢ ≠ 0}, untuk `Fin n`.
  5. Contoh tak remeh: g = −3, lr = 1/100 memberi +1/100.
- **Andaian:** pemetaan kepada optax `scale_by_adam` dengan m₀ = v₀ = 0 dan `eps_root = 0` ialah **andaian kod** yang dibaca daripada dokumentasi/struktur optax, bukan dibuktikan. Aritmetik titik apung tidak dimodelkan.
- **Perintah:** `cd theory && lake env lean P38Critic.lean` (toolchain `leanprover/lean4:v4.36.0`, Mathlib yang dipin, import `Mathlib.Analysis.SpecialFunctions.Log.Deriv`; tiada muat turun).
  - Percubaan pertama gagal dengan exit 1 ("No goals", sebab `ring` berlebihan). Selepas dibetulkan, **exit 0**, tanpa `sorry` dan tanpa amaran.
- **`#print axioms`:** keempat-empat teorem bergantung hanya pada `[propext, Classical.choice, Quot.sound]` (standard).
- **Skop:** proof ini menyemak identiti aljabar yang dikodkan. Ia tidak membuktikan bahawa optax melakukan perkara ini dalam float64, dan ia tidak membuktikan apa-apa tentang permukaan loss atau generalisasi. Kaitannya dengan data datang daripada pengukuran [Ukur] dalam §1.2(a), iaitu ≥ 96% koordinat cue bergerak ≥ 0.5 lr.

## 4. Satu tindakan seterusnya: **repair the measurement**

Cadangan **Pindaan 39 (P39)**. Ia tidak dilaksanakan atau dijalankan; pengguna dan agent utama perlu menerimanya dahulu.

**Kekalkan tanpa perubahan:**
- θ_s (sha P38), pw2 dan split, minibatch `SeedSequence([38, seed, t])`, T = 16, B = 16;
- Adam baharu lr 1e-2 tanpa clip (supaya twin dan IID P38 yang sudah diukur kekal sebagai rujukan, dan supaya optimizer tidak dipilih atas FIT-dev);
- sampler (κ-ladder, C = 32, warm 200, N_SEG 1000, kunci);
- gate mixing t = 0, ambang |z| ≤ 4.6 dan |z_d| ≤ 4.1, F1–F4, pengawal kos USD 4.75.

**Gantikan:**
1. **Buang syarat sah ΔL_dev < 0.** ΔL_dev bagi hibrid, twin dan IID dilaporkan secara deskriptif sahaja.
2. **Ujian kesetiaan trajektori** (menggantikan learning gate). Jalankan IID dengan R = 10 replika di lokal, dengan rng `SeedSequence([39, 9, r, seed, t])`. Untuk setiap seed:
   - D_hyb = ‖θ_T^hyb − θ_T^ex‖₂ ≤ 3 · median_r D_iid,r; **dan**
   - |ΣΔb_hyb − ΣΔb_ex| ≤ 3 · sd_r(ΣΔb_iid,r) + 1e-6, dengan Δb_t = L_{b_t}(θ_{t+1}) − L_{b_t}(θ_t) pada minibatch langkah t.

   Kedua-duanya dikira daripada host exact dan bebas daripada FIT-dev.
3. **Tuntutan yang dibenarkan jika lulus:** "posterior gadget-PT atas window WikiText-2 sebenar menghasilkan trajektori Adam 16 langkah yang tidak dapat dibezakan daripada oracle IID M = 1,000". Ini **bukan** "hibrid melatih IB2" kerana tiada penurunan dev yang dituntut.

   [Inferens] Tuntutan pembelajaran yang sebenar memerlukan warm optimizer state, B = 128 dan ratusan langkah, iaitu ≥ 18k posterior bagi 16 langkah sahaja (≈ USD 4.8 asas). Itu melebihi baki bajet.

**Anggaran kos Modal** [Inferens]: kadar 0.0000131 + 2 × 0.00000222 = 1.754e-5 USD setiap core-s.
- Dalam G3, satu posterior (warm 500 + 4,000 segmen) ≈ 35 s. Pada 1,200 segmen, anggaran ialah 12–18 s setiap posterior (overhead 5–10 s).
- Hibrid penuh: 3 × 16 × 48 = 2,304 posterior → 27.6k–41.5k core-s → **USD 0.48–0.73 asas, 1.45–2.18 pada 3×**.
- Gate t = 0 sahaja (144 posterior): ≤ USD 0.05 asas, ≤ 0.14 pada 3×. F4 ≈ 0.01.
- Kumulatif pada 3× ialah 2.07 + (1.46–2.19) = **3.53–4.26**. Ini ≤ pengawal 4.75 dan di bawah siling USD 5. Lengan IID dan twin dijalankan di lokal tanpa kos.

**Pilihan yang ditolak** [Inferens]: menukar kepada Adam 1e-3, B = 128 atau warm state supaya ΔL_dev < 0. Diagnostik ini menunjukkan perubahan itu mengurangkan kenaikan, tetapi memilihnya selepas melihat FIT-dev ialah tuning atas data pembangunan untuk tuntutan baharu. Gelung asal pun tidak memberi ΔL_dev 16 langkah yang bertanda konsisten.

**Rekod:** agent utama patut log nota ini sebagai artifact MLflow pada run `p38-hybrid` (`0c6c2386…`) atau run critic baharu. Placeholder `TERRA_P38_REVIEW.md` belum dicipta oleh critic ini.
