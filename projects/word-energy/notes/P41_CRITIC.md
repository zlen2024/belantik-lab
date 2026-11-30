# P41 critic: `p41_kernel_or_se` pada posterior sukar P40

Tarikh: 2026-11-30. Spec P41 `222b337`, keputusan `b9f0d12`, HEAD semasa semakan `3711ef5` (hanya menambah `TERRA_P41_REVIEW.md`). MLflow P41 `24aaf42f67ba42ffba2622f359aed4e3`.

Skop: CPU tempatan sahaja. Tiada Modal, extro-sim, cloud atau hardware. Hanya θ `.p40_critic_theta.npz` (dibina semula daripada `pw4_*`) dibaca; tiada SemCor, holdout, PW-EVAL atau `eval_*`. Protocol beku Pindaan 41, kod `run_p41.py` dan keputusan P41 tidak diubah. Semua diagnostik di bawah **eksploratori dan post hoc**; ia **tidak** mengubah verdict `p41_kernel_or_se`.

Tag: **[Ukur]** = dikira di sini atau dibaca daripada artifak; **[Lean]** = disemak kernel Lean; **[Inferens]** = tafsiran.

Nota laksana: batch diagnostik dihentikan awal atas arahan koordinator (laptop tidur ~4 jam semasa run). Data akhir: T1 E 30 kunci, T2 E 30 kunci, T3 E 7 kunci (dirancang 20), T1 D 2 kunci, satu replay kunci P41 (T1 E k0). T2 D tidak dijalankan. Jumlah 70 run, semuanya lokal.

## Fail diagnostik (baharu, tidak di-commit)

| Fail | Fungsi |
|---|---|
| `scripts/p41_critic_model.py` → `.p41_critic_model.json` | Penguraian basin exact per rung dan per kluster cue (termasuk joint dua kluster), pecahan basin bagi `hinton_init` secara exact, fixture swap (aux tidak berubah antara rung; ΔE_full = ΔE_logical), dan model semi-analitik "basin beku" |
| `scripts/p41_critic_runs.py` → `.p41_critic_runs.jsonl` | Kernel sama dengan `run_p41.pt_state`, ditambah bookkeeping sahaja: identiti replika dibawa melalui setiap swap, dan label basin setiap kluster direkod untuk setiap rung. Kunci baharu `key(4141)`; `argv[5]=41` me-replay kunci P41 |
| `scripts/p41_critic_summary.py` → `.p41_critic_summary.json` | Ringkasan: bias min anggaran, taburan z, kekerapan tiada-B, crossing, dan residual z selepas pembetulan occupancy |
| `theory/P41Critic.lean` | Lean: penganggar basin beku tidak bias, P(tiada B) = (1−m)^C, batas bawah ralat apabila tiada B |

[Ukur] Pemeriksaan kesetaraan: `pt_track` dengan kunci 4141 T1 k0 memberi min chain bitwise sama dengan `run_p41.pt_state` (beza maks 0.0). Replay kunci P41 T1 E k0 menghasilkan semula mean .381125 dan z −10.978 dengan tepat.

## 1. Kritik eksperimen

### 1.1 Swap dan auxiliary: tiada bukti pepijat
- [Ukur] Pada ladder T1, T2 dan T3, gandingan dan bias auxiliary sama tepat antara rung (`aux_invariance` = 0.0).
- [Ukur] Beza maks |ΔE_full − ΔE_logical| atas 1,000 pasangan keadaan rawak bagi setiap pasangan rung ialah ≤ 9.3e-15.
- [Inferens] Swap PT yang menggunakan tenaga logical adalah betul pada ruang lanjutan (logical + aux). Pemalar normalizer setiap rung terbatal dalam nisbah swap. Ini menutup soalan (d) setakat fixture ini. Ia bukan bukti invarians kernel Gibbs THRML secara penuh (rujuk §4).

### 1.2 Bukan sekadar terperangkap: chain hampir tidak menyeberang basin B
[Ukur] Crossing ialah perubahan label basin sesuatu replika yang dibuat oleh langkah Gibbs. Swap memindahkan keadaan, jadi ia tidak mengubah label.

| Sasaran (arm E) | Run | Crossing kluster sasaran (jumlah) | Ikut rung 1 → .25 | Kunci tanpa crossing | Crossing kluster lain / run |
|---|---|---|---|---|---|
| T1 (cue 1716) | 30 | 80 (~2.7/run atas 160 replika × 1,200 segmen) | 32 / 19 / 13 / 10 / 6 | 4 | 647 (cue 53) |
| T2 (cue 1716) | 30 | 23 | 2 / 2 / 3 / 6 / 10 | 17 | – |
| T3 (cue 1285) | 7 | 30 | 5 / 8 / 4 / 5 / 8 | 0 | 2,913 (cue 56) |
| Replay P41 T1 k0 | 1 | **0** | 0 | 1 | 690 |

[Ukur] Kadar crossing T1 ialah ~80/(30·160·1200) ≈ 1.4e-5 bagi setiap replika-segmen. Masa tinggal di B adalah jauh lebih panjang daripada panjang run. Rung panas **tidak** menambah crossing, selaras dengan halangan 12–15 nats yang tidak dilembutkan oleh ladder κ (P40 critic). Basin daun cue 53 bagi T1 pula bercampur dengan baik.

[Inferens] Jawapan (c): kernel menyeberang basin B dengan sangat jarang pada semua rung. Pada skala run N_SEG 1,000, setiap replika secara praktik kekal dalam basin awalnya. Model "basin beku" ialah anggaran pertama yang munasabah.

### 1.3 Penganggar tidak bias secara purata, tetapi z tidak dikalibrasi
[Ukur] Kunci baharu `key(4141)`:

| | T1 E (n=30) | T2 E (n=30) | T3 E (n=7) |
|---|---|---|---|
| Oracle | .40918 | .02633 | .18448 |
| Min anggaran − oracle | +.00054 (t = 0.21) | +.00013 (t = 0.26) | −.00037 (t = −0.50) |
| sd(anggaran) / min se dilapor | 1.11 | 1.24 | 0.69 |
| Min z / sd z | −0.86 / 2.58 | −1.10 / 1.62 | −0.28 / 0.60 |
| Kuantil z 5/25/50/75/95 | −6.9 / −.80 / .00 / .49 / 1.16 | −3.8 / −2.3 / −1.2 / .60 / .76 | – |
| P(\|z\| > 4) | .13 | .07 | 0 |
| Kunci tanpa B pada slot sejuk | .10 (min z −7.2) | .60 (min z −2.1) | .14 |
| Min pecahan B sejuk vs jisim exact | .0326 vs .0315 | .00195 vs .00207 | .0023 vs .0034 |

- [Ukur] Purata anggaran atas kunci bebas menghampiri oracle dalam ralat MC. Begitu juga purata pecahan B sejuk berbanding jisim exact.
- [Ukur] Taburan z sangat condong. Apabila tiada chain dalam B, z jatuh kepada (r_A − r)/se_dalam-basin. Apabila ada satu atau lebih chain dalam B, se membesar dan z ≈ 0..+1.
- [Ukur] Residual z selepas mengambil kira occupancy, iaitu (anggaran − Σ occupancy·r_komponen exact)/se: T1 min −0.08, sd 0.41; T2 0.25, sd 0.93; T3 0.20, sd 0.57.
- [Inferens] Hampir semua salah kalibrasi z diterangkan oleh *berapa banyak* masa sejuk dihabiskan dalam basin jarang, bukan oleh bias dalam basin. Jawapan (b): penganggar tidak bias dalam jangkaan, dalam ralat MC 30 kunci (|bias| ≲ .005 pada T1, ≲ .001 pada T2 pada 2σ). Yang salah ialah z/SE.

### 1.4 Model semi-analitik basin beku (soalan a)
[Ukur] Andaian model: n_B ~ Binomial(32, m) chain dalam B sepanjang run. Min chain ialah r_A atau r_B (exact) ditambah hingar r(1−r)/N. Anggaran = purata; se = sd(min chain)/√32. Dengan 400k draw:

| | P(n_B = 0) | z jika n_B = 0 | Min z | P(\|z\| > 4) | P(5 kunci lulus kalibrasi E) | E[anggaran] − r |
|---|---|---|---|---|---|---|
| T1, 2 basin (cue 1716) | .359 | −7.0 | −2.36 | .36 | .11 | ~0 |
| T1, joint 4 komponen (+ basin cue 53, r ≈ .002) | – | – | −0.58 | .03 | .79 | ~0 |
| T2 | .936 | −2.3 | −2.14 | .06 | **.09** | ~0 |
| T3, joint | – | – | −0.85 | .002 | .83 | ~0 |

- [Ukur] Untuk T2, model meramal z̄ ≈ −2.1 dan peluang 91% gagal peraturan kalibrasi E. P41 mencatat z̄ −2.51. Data baharu memberi min z −1.10, lebih kecil kerana replika B di rung panas boleh di-swap turun ke slot sejuk.
- [Ukur] Model aras chain terlalu pesimistik bagi kekerapan tiada-B. Model meramal .36 (T1) dan .94 (T2); diperhati .10 dan .60. Ini kerana PT membawa replika B dari lima rung (jangkaan replika B semasa init 1.8/run untuk T1 dan .37 untuk T2; diukur 1.8 dan .37).
- [Inferens] Mekanisme yang betul ialah model basin beku **pada aras replika** dengan routing swap. Arahnya sama: penganggar tidak bias, z condong. Peraturan beku P41 (|z̄| ≤ 1.34 dan setiap |z| ≤ 4) secara struktur **tidak boleh** dilepasi oleh sampler betul yang tidak bercampur antara basin pada T2 (≈ 9–30% peluang lulus). Jadi `p41_kernel_or_se` pada T2 dijangka walaupun kernel betul.

### 1.5 Titik Terra: T1 E kunci 0 (min .381 di bawah batas bawah .390)
- [Ukur] Replay tepat: tiada replika B (cue 1716) pada mana-mana rung semasa init. Bilangan crossing 0, jadi B tidak pernah wujud dalam run ini. Pecahan sejuk basin cue 53 ialah .0266, iaitu normal (jisim .0264).
- [Ukur] Ramalan daripada occupancy ialah .3902; diperhati .38113 dengan se .00256, jadi **residual z = −3.57**. Batas bawah Terra (q−p)/(1−p) = .38997 disahkan. Titik ini memang di bawah apa yang boleh diterangkan oleh ketiadaan B sahaja.
- [Ukur] Bagi kunci tiada-B lain di T1 (kunci baharu), residual z ialah −1.81, +0.21 dan −0.18. Atas 30 kunci T1, min residual −0.08 (sd 0.41), dan min anggaran − oracle +.0005.
- [Inferens] Ketiadaan B menerangkan ~60% sisihan titik ini (.4092 → .3902). Baki −.009 (≈ 3.6 se) tidak diterangkan. Calon:
  1. Ekor kebetulan. Lebih kurang p ≈ 4e-4 per kunci, tetapi ini titik yang dipilih kerana ekstrem daripada ~35 kunci, jadi p keluarga ≈ .01.
  2. se dalam-A terkurang anggar, mungkin kerana mod perlahan dalam A selain basin cue 53.
  3. Bias kecil kernel dalam A.
- [Inferens] Ensemble 30 kunci tidak menunjukkan bias dalam-A (residual min −0.08·se ≈ −.001). Ini melemahkan (3) sebagai kesan sistematik yang besar, tetapi tidak menyangkalnya. Saya **tidak** dapat menyelesaikan titik ini dengan data yang ada. Ia kekal satu-satunya bukti terbuka untuk H_kernel. Terra betul bahawa "hanya terlepas B" tidak cukup.

### 1.6 Mengapa `hinton_init` terlebih mengisi B
- [Ukur] `hinton_init` mengambil setiap spin secara bebas dengan P(+1) = σ(b_i), iaitu bias sahaja, tanpa gandingan dan tanpa faktor 2 bagi spin ±1. Bagi kluster cue 1716, P exact (overlap < 0) ialah .144 dan P(overlap = 0, puncak halangan) ialah .256. Jika σ(2b) digunakan, nilainya .044.
- [Ukur] Arm D T1 (2 kunci): pecahan B atas semua replika .128 pada t0 (selaras .144), naik ke .225 pada t10 apabila keadaan sempadan jatuh ke B, kemudian stabil (.22 pada t200). Slot sejuk pula .45 → .40 atas 10 blok segmen. Replika B pada akhir run: 28.5/160.
- [Inferens] Ada dua lapisan pengayaan:
  1. **Init:** init bebas jauh dari stationary meletakkan ~22% replika dalam B selepas relaksasi, berbanding jisim exact .003–.03 merentas rung.
  2. **Routing PT:** jisim B meningkat dengan κ (.003 di rung .25 → .0315 di rung 1), jadi swap secara sistematik membawa replika B ke slot sejuk. Pecahan sejuk (~.41) ≈ 2× pecahan semua replika.
  Kerana crossing keluar hampir sifar, bias ini kekal untuk ~10³–10⁴ segmen. Ini selaras dengan penyusutan perlahan dalam P40.

**Jawapan S1:** [Inferens] Ya, dengan satu pengecualian. Salah kalibrasi arm E diterangkan secara kuantitatif oleh perwakilan basin jarang dengan chain terhingga: penganggar tidak bias, tetapi taburan min 32-chain condong dan SE daripada min chain terlepas komponen antara-basin apabila tiada chain dalam B. Swap/aux tidak menunjukkan pepijat. Pengecualian ialah titik T1 k0, dengan baki −3.6 se selepas pembetulan occupancy, yang tidak diterangkan. Verdict beku itu sendiri betul mengikut peraturan, tetapi namanya mengelirukan: komponen "SE" disokong, komponen "kernel" tidak disokong tetapi belum ditolak.

## 2. Kritik hipotesis: latihan hibrid IB2 dengan gadget PT ini

- **Ramalan yang gagal:** [Ukur] Ramalan P41 ialah "init stationary → E dikalibrasi (|z̄| ≤ 1.34, |z| ≤ 4) pada T1–T3". Ia gagal pada T1 dan T2. Ramalan tersirat P40, bahawa "warm lebih panjang menyelesaikan masalah", juga tidak mencukupi. Walaupun bermula dari π, sampler tidak bercampur antara basin, jadi setiap anggaran satu-run mempunyai ralat condong yang besar dan SE yang tidak boleh dipercayai.
- **Implikasi untuk latihan:** [Inferens]
  1. Kecerunan hibrid ialah purata atas banyak posterior. Jika anggaran tidak bias, ralat pada window jarang (~0.35% window) menjadi hingar, bukan bias. Ini lebih baik daripada P40, di mana `hinton_init` memberi bias berarah +.2 hingga +.3.
  2. Dengan `hinton_init` (resipi semasa), bias berarah itu kekal dan **tidak** dapat dikesan oleh R-hat/ESS.
  3. Dengan init stationary, bias hilang, tetapi init exact hanya boleh dibuat untuk k ≤ 2 dan tidak boleh dibawa ke cip.
- **Penilaian pilihan:** [Inferens] Sampler **tidak** semestinya tidak boleh digunakan, tetapi resipi semasa tidak boleh dipercayai pada window bi-stabil.
  - *Lebih banyak chain (C):* menurunkan P(tiada B) secara eksponen, iaitu (1−m)^C [Lean]. Untuk m = .002, C ≈ 1,500 diperlukan supaya P(tiada B) < 5%, jadi C sahaja tidak praktikal.
  - *Ladder yang turut menskala gandingan dalaman dan bias daun:* menyerang halangan secara terus. Ini paling berprinsip, tetapi memerlukan semula normalizer per rung dan fixture aux.
  - *Gerakan sedar basin (flip kluster −A*, dengan penerimaan Metropolis exact):* murah dan selaras dengan struktur yang diketahui. Bagaimanapun ia khusus kepada geometri yang sudah dikenal pasti.
  - *Importance weighting* atas basin: memerlukan jisim basin, iaitu masalah yang sama.
  - *Diagnostik occupancy antara basin* (label kluster per replika, crossing count, `hinton_init` vs init lain): murah dan perlu sebagai gate sebelum dipercayai.
- **Bukti yang akan mengubah kesimpulan:**
  1. Audit invarians satu-segmen dari init stationary menunjukkan penyimpangan h atau h∩A di luar ralat MC → H_kernel, dan semua tafsiran di atas perlu dibuka semula.
  2. Gerakan flip kluster atau ladder gandingan memberi z dikalibrasi pada T1/T2 → masalah ialah mixing antara basin semata-mata.
  3. Kekerapan window bi-stabil meningkat sepanjang latihan → mod kegagalan tidak lagi jarang.
- **Hipotesis pesaing terkecil:** [Inferens] Kernel Gibbs + swap THRML adalah tepat (π-invariant), dan seluruh kegagalan P40/P41 ialah mixing antara basin yang tidak dilembutkan oleh ladder κ, ditambah kecondongan statistik z. Alternatifnya, wujud bias kecil dalam-A (~.009 pada T1 k0) daripada kernel atau readout.

## 3. Lean

[Lean] Fail: `theory/P41Critic.lean`. Toolchain `leanprover/lean4:v4.36.0`, Mathlib pin projek, import `Mathlib.Analysis.SpecialFunctions.Log.Deriv`, tiada muat turun.

Model: C chain; chain c berada dalam B (σ c = true) secara bebas dengan kebarangkalian m; berat produk `weight m σ = ∏_c (m atau 1−m)`; min chain `x (σ c)` (x true = r_B, x false = r_A; hingar dalam basin diabaikan); `est = (Σ_c x(σ c))/C`.

| Teorem | Pernyataan |
|---|---|
| `weight_total` | Σ_σ weight m σ = 1 |
| `marginal_mean` | Σ_σ weight m σ · x(σ c) = m·r_B + (1−m)·r_A |
| `estimate_unbiased` (0 < C) | Σ_σ weight m σ · est σ = m·r_B + (1−m)·r_A |
| `prob_no_B` | weight m (tiada B) = (1−m)^C |
| `no_B_error_lower` (0 ≤ m, \|e − r_A\| ≤ ε) | m·\|r_B − r_A\| − ε ≤ \|e − (m r_B + (1−m) r_A)\| |

- [Lean] Arahan `lake env lean P41Critic.lean` dari `theory/`: **exit 0**, tiada amaran atau ralat.
- [Lean] `#print axioms` bagi kelima-lima teorem: `[propext, Classical.choice, Quot.sound]`, tanpa `sorryAx`.
- [Lean] Contoh nilai diketahui: T1, m = .0315, |r_B − r_A| = .609, ε = .003 → batas > .016. Ini konsisten dengan ralat tiada-B yang diukur, .019 (T1, r_A − r).

Had:
- Teorem membuktikan sifat model basin beku yang ideal sahaja.
- Ia **tidak** membuktikan bahawa THRML membekukan chain, routing swap, kalibrasi SE, mixing dalam basin, atau apa-apa tentang cip.
- Batas `no_B_error_lower` tidak menerangkan baki −.009 pada T1 k0 (§1.5), kerana ia mengandaikan anggaran dalam-A adalah betul.

## 4. Satu tindakan seterusnya: **tambah kawalan yang ditetapkan** (lokal, USD 0)

[Inferens] Selaras dengan Terra §4. Bekukan dahulu, kemudian jalankan secara lokal, satu **audit invarians satu-segmen**:
- **Sasaran:** T1 dan T2 (θ `.p40_critic_theta.npz`).
- **Init:** ≥ 20,000 ensemble product-rung bebas daripada init stationary exact, termasuk aux.
- **Ukuran:** h, 1_B dan h∩A, per rung, pada tiga titik: sebelum update, selepas satu segmen Gibbs (`SWEEPS` = 2), dan selepas swap setiap pariti. Bandingkan dengan nilai exact rung.
- **Toleransi beku:** |z| ≤ 4 dengan pembetulan Bonferroni atas semua sel.
- **Tambahan khusus kepada critic ini:** ulang satu segmen bermula daripada *keadaan sebenar T1 k0 selepas warm* (replay `argv[5]=41`) untuk memeriksa sama ada h∩A sejajar dengan r_A = .3900.

Keputusan yang dijangka:
- Penyimpangan sistematik → H_kernel (audit implementasi).
- Tiada penyimpangan → pembaikan sampler mengikut §2 (ladder gandingan atau flip kluster) dalam Pindaan baharu.

Anggaran: ~2–5 minit CPU lokal. **Modal: tiada (USD 0).** Baki ke guard USD 4.75 kekal ~USD 1.27. Tidak dilaksanakan atau dijalankan di sini.
