# Critic: GPU PT+CF terhadap CPU

## 1. Gate Tier C — DIPRADAFTAR (dimuktamadkan dan di-commit SEBELUM keputusan Tier B/C dilihat)

Status: **BEKU pada commit yang mengandungi bahagian ini; tidak boleh diubah selepas melihat keputusan Tier B/C.** Pengguna membenarkan commit `gpu_port/` sahaja (2 Disember 2026) dan Modal GPU ≤ USD 0.50 kumulatif (Modal sahaja, tiada extro-sim). Sumber angka margin ialah artifak sejarah `.p44_results.json` (replikasi IID P44, T=8), bukan hasil GPU atau `.p48_*`. Penilai akhir mesti mengesahkan commit ini mendahului run Tier C. Peraturan ini tidak menjadikan ujian kecil non-inferiority populasi yang terbukti.

**Penetapan tambahan (dimuktamadkan sebelum keputusan B/C):**
- **Sampler dan kunci:** CPU rasmi (`fast_pt.pt_cf_cached`) dan calon GPU (`guarded_pt_cf`) kedua-duanya pada setting **M3 (warm 50, N_SEG 100)**, kunci `key(51)` di-fold dengan `(seed, t, pi)`, `rng` `SeedSequence([51, seed, t, pi])`, RNG CF menambah `7` di hujung. Optimizer: clip 5 + Adam .01 (optax) dipulihkan daripada 500 update, di host (CPU) untuk semua lengan; minibatch `SeedSequence([40, seed, t])`.
- **Cabang 1 (jika Tier B bitwise pada SEMUA kes: 116 kes identiti DAN 144 posterior satu langkah P48):** status Tier C ialah *sama-secara-binaan, bersyarat* (input, optimizer, dtype dan semua keputusan posterior sama). Smoke wajib: **2 langkah (t = 0, 1) × 3 seed = 288 posterior** pada GPU Modal, dengan kunci di atas. Lulus jika **semua 288 posterior bitwise sama** dengan CPU rasmi (cap jari output), min posterior bitwise sama, dan θ selepas 2 update **bitwise sama** antara lengan CPU dan GPU (kedua-duanya dikira dengan kod optimizer host yang sama), dengan semua rekod lengkap dan finite. Jika mana-mana tidak sama, beralih ke Cabang 2 dengan kos dianggar dahulu.
- **Cabang 2 (jika Tier B tidak bitwise, atau smoke Cabang 1 gagal):** perbandingan penuh seperti di bawah (T=8, 3 seed, 1,152 posterior GPU). Kos dianggar dahulu; jika unjuran melebihi baki siling USD 0.50, minta pengguna.
- Backend GPU mesti benar-benar GPU (nama GPU, versi JAX/jaxlib/CUDA direkod); job menolak berjalan jika bukan GPU.

- Objektif: IB2 pw2 FIT, T=8, B=16, seed 17/29/43, Adam dipulihkan dan minibatch sama seperti P44. Banding CPU rasmi, calon GPU dan exact pada θ selepas update 8. GPU mesti benar-benar menggunakan backend GPU; jangan label fallback CPU sebagai GPU.
- Untuk setiap seed, `Dgpu = ||θ_gpu−θ_exact||₂`, `Dcpu = ||θ_cpu−θ_exact||₂`. Kedua-duanya bermula daripada θ dan optimizer state yang sama; terbitkan nilai penuh, `||θ_gpu−θ_cpu||`, dan difference CPU/GPU terhadap exact.
- Margin engineering tetap `δ = 3 median(d_iid)` dari sepuluh replikasi IID P44 T=8: seed 17 `0.6901296791875344`, 29 `0.7414504409740017`, 43 `0.6399626867388829`. Kedua-dua `Dgpu ≤ Dcpu + δ` **dan** `Dgpu ≤ δ` mesti dipenuhi pada semua seed. Yang kedua menghalang CPU yang gagal daripada meluluskan GPU secara automatik.
- Margin loss tetap `ε = 3 median(|ΔL_iid−ΔL_exact|)` dari replikasi P44 yang sama: seed 17 `0.00006527376733789225`, 29 `0.00006625088056022577`, 43 `0.0001949502830540517`. `L_dev_gpu ≤ L_dev_cpu + ε` mesti dipenuhi semua seed; dev FIT bersifat deskriptif, bukan ujian semantik bebas. Rekod juga loss exact dan perbezaan mentah.
- Pada semua 8 langkah dan semua seed, semua posterior/audit mesti ada tepat sekali dan finite; semua lulus R-hat ≤1.05, ESS ≥400, |z|≤4.45, enam |z_d|≤3.98 dan cosine ≥.9 jika ||g||≥1e−3, seperti cutoff P44. Cutoff ini ialah gate engineering sejarah, bukan jaminan nominal 1% kerana SE dianggar dan dua keluarga. Tiada seed atau baris boleh dibuang. Nilai bukan finite, sampel hilang, backend salah, atau fixture gagal = invalid.
- Tier A mestilah 116/116 bitwise CPU. Jika Tier B bitwise pada keseluruhan set identiti sama, Tier C diberi status logik automatik hanya **bersyarat bahawa** input, optimizer, dtype dan seluruh keputusan posterior/gradient/updates benar-benar sama; masih wajib satu smoke end-to-end pendek dengan semua rekod dan perbandingan. Bitwise sampel sahaja tidak membuktikan kesamaan optimizer GPU. Selain itu jalankan perbandingan penuh yang diterangkan di atas. Fail mixing/bias bukan pass.
- Sepuluh IID/seed, tiga seed dan margin 3× median ialah toleransi praktikal yang diwarisi P44; belum dikalibrasi untuk bias kecil, tahap liputan 95%, atau kuasa non-inferiority pada populasi. Lulus hanya menyokong skop fixture. Jangan ubah selepas melihat Tier B/C; pembetulan memerlukan versi baharu dan pradaftar sebelum run baharu.

## 2. Keputusan Tier A / B / C

Dikemas kini oleh critic akhir **Opus 5.5**, pusingan 7 (2 Disember 2026, commit disemak 1886a8d). Semua angka di bawah disemak semula terhadap artifak. Critic tidak menjalankan sebarang job GPU.

| Tier | Keputusan | Bukti yang disemak sendiri | Had |
|---|---|---|---|
| A (CPU, bitwise) | **Lulus: 116/116**, `valid`, `pass`, entry `guarded_pt_cf` (guard swap + guard CF baharu); calon `bf15bc93…`, `guarded_sampler` `4bfe2ee7…`, `swap_guard` `849d4cdc…` | `tier_a_guarded.json` (dijalankan semula selepas guard CF); 116/116 hash = indeks rujukan; npz dikira semula 116/116; `pt_cf_cached` dijalankan semula 6/6; 16/16 kes CPU baharu (aliased, CF None, tape 1/3/40/74) | Kesamaan output, bukan aritmetik (log-weight XLA ≠ NumPy pada 68–78% penilaian, maks 7.1e-15) |
| B (GPU, bitwise) | **Lulus: 260/260** (116 identiti + 144 posterior langkah P48) | `tier_b_full.json`: 260 nama dan 260 hash output unik; Tesla T4, jax 0.12.0.1, CUDA 12.9.79 | Dijalankan sebelum SHA kod direkod (didedahkan, `README.md:28`); bukti A3 melalui garis masa dan masa per posterior; tiada medan `finite` |
| C (Cabang 1) | **Lulus dengan rekod lengkap:** 288/288 posterior sama (hash, min, se); θ selepas t=0 dan t=1 sama secara SHA-256 dan finite bagi 17/29/43 | `tier_c_smoke.json` run semula: 576 rekod, 2 `gpu_calls` dengan `code_sha256` remote = lokal = fail semasa. **Pengesahan bebas:** digest hash output (t, seed, pi) `9e00ed57…` dan hash θ sama dengan pengiraan semula CPU oleh critic | Sama-secara-binaan bersyarat bagi 2 update; bukan ujian non-inferiority populasi |

Garis masa: f6ed832 (gate beku, 07:23:29) < d6ac151 (A3) < `tier_b_full.json` (07:52:46) < run Tier C pertama (09:20–09:34; kiraan sahaja, disimpan sebagai `*_run1*`) < `0cfc1a6` (pembaikan kod 10:07) < Tier C run semula (`tier_c_smoke.json` 10:23:03) < 1886a8d. Smoke Tier B 4/4 dilihat sebelum gate dibekukan; perkara ini kini didedahkan dalam README. Bahagian 1 fail ini bait-sama dengan f6ed832. Run semula Tier C adalah deterministik (hash θ sama dengan run pertama dan dengan pengiraan critic), jadi tiada kesan pemilihan run.

Kos: anggaran konservatif berasaskan masa dinding ≈ USD 0.45–0.46 dan nominal ≈ 0.28, di bawah siling 0.50, tetapi baki hanya ≈ 0.04. Invois Modal tidak disemak. `BENCHMARKS.md:25` masih memaparkan jumlah lama 0.23/0.33.

## 3. Lean 4

Semua arahan dijalankan dari `theory/` (`leanprover/lean4:v4.36.0`, Mathlib dipin projek). Semuanya disemak semula pada pusingan 7.

| Pernyataan | Fail | Arahan | Exit / aksiom | Had |
|---|---|---|---|---|
| Komposisi Gibbs → CF → swap mengekalkan law jika setiap kernel mengekalkannya (`scan_invariant`) | `gpu_port/theory/KernelComposition.lean` | `lake env lean ../gpu_port/theory/KernelComposition.lean` | exit 0; `[propext, Classical.choice, Quot.sound]` | Premis invarians tidak dibuktikan |
| Pembatalan residual swap (`swap_residual_cancel`); faktor 2 spin pad (`padding_marginal`, `padding_normalized`) | `gpu_port/theory/SwapAndPadding.lean` | `lake env lean ../gpu_port/theory/SwapAndPadding.lean` | exit 0; aksiom standard | Identiti skalar; lema padding tiada padanan kod (didedahkan) |
| Keputusan `u<p` dan `u<q` berbeza tepat dalam `[min, max)`; `exp ∘ min 0` 1-Lipschitz; keputusan Metropolis berbeza hanya dalam selang panjang ≤ `|δ₁-δ₂|` | `gpu_port/theory/DecisionAgreement.lean` (critic, pusingan 6) | `lake env lean ../gpu_port/theory/DecisionAgreement.lean` | exit 0; lima teorem, aksiom standard | Tidak mengukur jurang float sebenar; tiada model kekisi `2^-53`, kebebasan atau Gibbs |
| **Baharu:** syarat guard CF (bias residual sifar pada set flip; gandingan residual sifar pada pasangan yang merentas set) ⇒ `R(flip s) = R(s)` untuk semua state real (`residual_flip_invariant`); maka log-ratio CF penuh = log-ratio logical (`cf_logratio_eq`) | `gpu_port/theory/CFResidual.lean` (critic, pusingan 7) | `lake env lean ../gpu_port/theory/CFResidual.lean` | exit 0; dua teorem, `[propext, Classical.choice, Quot.sound]`, tiada `sorryAx` | Kecukupan sahaja (bukan keperluan); tidak membuktikan bahawa `cf_sets` atau pengekstrakan koefisien Python sepadan dengan formula, dan tidak membuktikan invarians law oleh langkah CF |

Apa yang tidak dibuktikan: bahawa kod JAX/GPU mengira kuantiti ini; invarians law oleh swap MH dan CF (premis `KernelComposition`); kesamaan rantai pecahan kunci threefry (empirik sahaja); mixing, trajektori optimizer atau prestasi model.

## 4. Kritik eksperimen

Fakta terukur: Tier A 116/116 (dijalankan semula dengan guard CF), Tier B 260/260 dan Tier C 288/288 dengan 576 rekod, SHA kod dan semakan finite. Lengan GPU Tier C disahkan secara bebas terhadap pengiraan semula CPU oleh critic. Ujian unit 9/9. Tiada kebocoran data: `keys_read` = `['pw4_center', 'pw4_cues']`.

Kelemahan yang tinggal (semuanya minor):
1. `tier_b_full.json` tidak mempunyai SHA kod atau medan `finite` (didedahkan); bukti A3 bagi 260 kes itu masih tidak langsung, tetapi A3 di GPU kini disahkan SHA pada 288 posterior Tier C.
2. `CODE_FILES` (`modal_tier_b.py:28-29`) tidak meliputi `word_energy/ising/exact_training.py` (yang menghidupkan float64), `word_energy/ising_selector_b.py`, `modal_tier_b.py` sendiri dan beberapa modul `scripts/` yang diimport. Selain itu `main()` Tier B tidak gagal tertutup apabila SHA tidak sepadan.
3. Kelajuan: GPU 0.95× hot-lawan-hot berbanding A3 CPU (dilaporkan dengan jujur); satu kontena, tiada ulangan atau selang ketidakpastian.
4. Rekod kos: `BENCHMARKS.md:25` lama; invois Modal tidak disemak; baki siling ≈ 0.04. MLflow tidak digunakan (didedahkan sebagai arahan pengguna; tidak dapat disahkan daripada repo).

## 5. Kritik hipotesis

**H1 (kesetaraan output):** disokong pada skop fixture. Bukti: 116 + 144 + 288 posterior bitwise, 16 kes CPU baharu, dan pengesahan bebas digest Tier C. Kesamaan ini berlaku pada peringkat keputusan. Menurut `DecisionAgreement.lean`, kebarangkalian satu keputusan berbeza ≤ `|δ₁-δ₂|` (≈ 1e-14 di CPU). Jurang GPU tidak diukur. Bagi run sebesar P48, jangkaan bilangan perbezaan adalah kecil tetapi bukan sifar. Jika berlaku, rantai menyimpang kepada rantai lain yang sah, bukan rantai yang salah. Bukti yang boleh mengubah kesimpulan: satu mismatch hash dalam audit sampel semasa run sebenar.

**H2 (GPU mempercepatkan latihan):** **tidak disokong.** Speedup 3.7× lawan sampler rasmi datang daripada algoritma A3, dan A3 di CPU sama laju atau lebih laju. Hipotesis bersaing terkecil: beban dikuasai oleh scan kecil berjujukan per posterior dan tape NumPy hos. Ujian terkecil yang membezakan: `vmap` merentas posterior dengan tape per posterior (belum diuji, dan memerlukan bajet baharu).

**H3 (model tidak kalah):** Cabang 1 lulus dengan rekod lengkap. θ sama secara bitwise selepas 2 update dan disahkan secara bebas. Ini sama-secara-binaan bersyarat, bukan ujian non-inferiority statistik bagi latihan panjang; gate beku membenarkan bacaan ini.

## 6. Verdict dan tindakan

**VERDICT (Opus 5.5, pusingan 7): `gpu_equivalent`** (Tier A dan B bitwise; Tier C Cabang 1 lulus dengan rekod lengkap dan pengesahan bebas), pada skop fixture: kesamaan peringkat keputusan, Tesla T4, jax 0.12.0.1.

Gate keras: Tier A 100% ✔, Tier B jujur ✔, Tier C lulus ✔, Lean exit 0 tanpa `sorryAx` ✔, tiada blocker atau major ✔. **Markah 8.85/10 < 9.5**, jadi sasaran pengguna belum dicapai. Kesimpulan semakan: **PERLU PEMBAIKAN (minor sahaja)**; butiran dalam `ASTRA_REVIEW_LOG.md` pusingan 7.

Cadangan untuk G4: label `gpu_equivalent` membenarkan Pindaan secara prinsip, tetapi critic **tidak mengesyorkan sampler GPU untuk G4** kerana GPU tidak memberi kelebihan kelajuan (0.95×) dan membawa kos. Jika pengguna mahukan kelajuan, calon yang disokong data ialah **A3 di backend CPU** (`guarded_pt_cf`; Tier A 116/116 dan 144/144 bitwise di CPU; 5.5× lawan rujukan). Ia memerlukan Pindaan baharu yang diluluskan pengguna, termasuk audit hash sampel posterior lawan `pt_cf_cached` semasa run. Sampler rasmi kekal `fast_pt.pt_cf_cached`.

**Satu tindakan seterusnya yang terhad (repair the measurement, tanpa perbelanjaan GPU):** Sonnet (a) menambah `word_energy/ising/exact_training.py`, `word_energy/ising_selector_b.py`, `gpu_port/src/modal_tier_b.py` dan semua modul `scripts/` yang diimport ke `CODE_FILES`, dan menjadikan `main()` Tier B gagal tertutup apabila SHA tidak sepadan; (b) membetulkan jumlah kos dalam `BENCHMARKS.md:25`. Kerja kelajuan (`vmap`) atau ulangan Tier B dengan SHA memerlukan kelulusan bajet baharu daripada pengguna. Jangan ubah bahagian 1.
