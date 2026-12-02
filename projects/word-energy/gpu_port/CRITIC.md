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

Dikemas kini oleh critic akhir **Opus 5.5**, pusingan 9 (2 Disember 2026, commit disemak d802c96). Semua angka di bawah disemak semula terhadap artifak. Critic tidak menjalankan sebarang job GPU.

| Tier | A3 (`guarded_pt_cf`) | A4 (`pt_cf_gpu_batch` melalui `batch_harness`) | Had |
|---|---|---|---|
| A (CPU, bitwise) | **116/116** (`tier_a_guarded.json`) | **116/116**: artifak `tier_a_batch.json` (harness lama) dan pengesahan critic dengan harness semasa (`batch_harness.py` `1a7d1009…`, 116/116, `partial=False`) | Pemandu `tier_a_batch.py` kini rosak (`NameError`, isu 32); kesamaan output, bukan aritmetik |
| B (GPU T4, bitwise) | 260/260 (`tier_b_full.json`, tanpa SHA, didedahkan) | **116/116 + 5 × 144/144** (`tier_b_batch.json`); hash dibandingkan semula oleh critic; digest pokok `60ee6dce…` (312 fail) = pokok semasa, fail demi fail | Satu GPU, jax 0.12.0.1, chunk 48 |
| C (Cabang 1) | **Lulus** (`tier_c_smoke.json`) | **Lulus** (`tier_c_smoke_a4.json`) | Sama-secara-binaan bersyarat, 2 update |

Bagi kedua-dua lengan Tier C, digest hash output (t, seed, pi) ialah `9e00ed57…` dan hash θ selepas t=1 ialah `e8f1c9a7…/5fe609e6…/8ec60623…`. Kedua-duanya sama dengan pengiraan semula CPU bebas oleh critic. Ujian unit 12/12. Bahagian 1 fail ini bait-sama dengan f6ed832. Kos konservatif berasaskan masa fungsi ≈ USD 0.62 (nominal ≈ 0.42). Siling USD 5 dipetik daripada mesej sembang pengguna dan tidak boleh disahkan daripada repo. Invois Modal tidak disemak.

## 3. Lean 4

Arahan: `cd theory && lake env lean ../gpu_port/theory/<fail>.lean` (`leanprover/lean4:v4.36.0`, Mathlib dipin). Lapan fail, semuanya **exit 0**, aksiom `[propext, Classical.choice, Quot.sound]` sahaja, tiada `sorryAx`. Ada amaran nama deprecated sahaja.

| Fail | Pernyataan utama |
|---|---|
| `KernelComposition.lean` | Komposisi kernel π-invarian (bersyarat) |
| `SwapAndPadding.lean` | Pembatalan residual swap; faktor 2 spin pad (lema padding tiada padanan kod) |
| `DecisionAgreement.lean` (critic) | Keputusan Metropolis berbeza hanya dalam selang panjang ≤ `|δ₁-δ₂|` |
| `CFResidual.lean` (critic) | Syarat guard CF ⇒ residual invarian ⇒ δ CF logical = δ penuh |
| `MetropolisKernel.lean` (Sonnet) | Metropolis dengan cadangan involusi mengekalkan π |
| `GibbsKernel.lean` (Sonnet) | Kernel heat-bath blok: stokastik, detailed balance, mengekalkan π |
| `ScanInvariantMH.lean` (critic) | Ambang kod `exp(min 0 δ)` = penerimaan Metropolis; Gibbs π-invarian + senarai gerakan CF/swap mengekalkan π |
| **`ScanStepFull.lean` (critic, baharu)** | Tanpa premis Gibbs: senarai kemas kini blok heat-bath diikuti senarai gerakan CF/swap (δ = beza log-weight penuh, cadangan involusi) mengekalkan `π = exp ∘ lw` (`full_step_invariant`) |

Masih **tidak** dibuktikan: bahawa THRML `sample_states`, scan JAX atau CUDA melaksanakan kernel dan urutan ini (hanya disemak bitwise pada kes yang diuji); pewarnaan blok; gabungan rasmi lema residual ke dalam premis `hdiff` dalam satu teorem; float; RNG/threefry; mixing; latihan panjang; prestasi model.

## 4. Kritik eksperimen

Fakta terukur: A3 dan A4 lulus Tier A, B dan C. A4 GPU SHA-terikat fail demi fail kepada HEAD. Lima ulangan GPU memberi sampler 4.31–4.34 s dan ladder bercache ≈ 6.1 s. A4 di CPU memberi 16.5–20.4 s (hot), dan ladder tanpa cache 141.5 s. Tiada kebocoran data.

Kelemahan yang tinggal (semuanya minor; butiran di `ASTRA_REVIEW_LOG.md` pusingan 9):
1. `tier_a_batch.py:33`: regresi `NameError` (fail-closed), dan artifak A4 Tier A datang daripada harness lama. Critic sudah mengesahkan Tier A A4 dengan harness semasa (116/116).
2. Nisbah "3.8–4.7×" hanya menggunakan job GPU terbaik; julat penuh ≈ 2.8–4.8×. Ayat "batching sahaja di CPU tiada kelebihan" juga longgar (sehingga 1.24×). Mesin berbeza, tidak terkawal (didedahkan).
3. `bench_a4_cpu.py` tidak menyemak hash output.
4. Siling dan invois tidak boleh disahkan; MLflow tidak digunakan (didedahkan); gate menamakan `guarded_pt_cf`.

## 5. Kritik hipotesis

**H1 (kesetaraan output):** disokong pada skop fixture bagi A3 dan A4. Bukti: 116 + 144 × 5 + 288 posterior bitwise di GPU, dengan pengesahan bebas. Kesamaan ini berlaku pada peringkat keputusan (`DecisionAgreement.lean`). Generalisasi ke GPU lain, versi JAX lain, saiz chunk lain atau run panjang tidak dibuktikan. Satu mismatch hash dalam audit sampel semasa run sebenar akan mengubah kesimpulan.

**H2 (GPU mempercepatkan latihan):** **disokong** untuk A4. Sampler bagi satu langkah 144 posterior ialah 4.3–5.9 s di T4, berbanding 16.5–20.4 s bagi A4 atau A3 di CPU laptop (≈ 2.8–4.8×) dan 81.5 s bagi rujukan (≈ 14–19×). Hujung-ke-hujung: ≈ 10.4 s lawan 223 s bagi saluran rasmi, tetapi kebanyakan keuntungan itu datang daripada cache ladder, yang juga berguna di CPU (≈ 25.5 s). Had: mesin berbeza dan tidak terkawal.

**H3 (model tidak kalah):** Cabang 1 lulus bagi A3 dan A4 dengan rekod lengkap. Ini sama-secara-binaan bersyarat selepas 2 update, bukan non-inferiority statistik latihan panjang.

## 6. Verdict dan tindakan

**VERDICT (Opus 5.5, pusingan 9): `gpu_equivalent`** bagi A3 dan A4 (Tier A dan B bitwise, Tier C Cabang 1 lulus), pada skop fixture: peringkat keputusan, Tesla T4, jax 0.12.0.1, chunk 48.

Gate keras: Tier A 100% ✔ (A4 dengan harness semasa disahkan oleh critic); Tier B jujur dan SHA-terikat ✔; Tier C lulus ✔; Lean 8/8 exit 0 tanpa `sorryAx` ✔; tiada blocker atau major ✔. **Markah 9.40/10 < 9.5**, jadi sasaran pengguna belum dicapai. Kesimpulan semakan: **PERLU PEMBAIKAN (minor sahaja)**.

Cadangan untuk G4: A4 di GPU ialah calon yang disokong data (kesetaraan output pada fixture dan kelajuan sebenar). Ia **layak dicadangkan melalui Pindaan baharu yang diluluskan pengguna setelah markah ≥ 9.5**. Pindaan itu mesti merangkumi audit hash sampel posterior lawan `pt_cf_cached` semasa run, rekod digest pokok kod setiap job, dan backend/versi yang sama (T4, jax 0.12.0.1, chunk 48); jika tidak, Tier B baharu diperlukan. Sampler rasmi kekal `fast_pt.pt_cf_cached` sehingga Pindaan diluluskan.

**Satu tindakan seterusnya yang terhad (repair the measurement, tanpa GPU):** Sonnet (a) membaiki `tier_a_batch.py:33` (letak `elapsed` sebelum semakan `partial`) dan menjalankan semula `tier_a_batch.json` dengan harness semasa; (b) melaporkan nisbah GPU lawan CPU sebagai julat penuh ≈ 2.8–4.8× dan membetulkan ayat batching; (c) menambah semakan hash rujukan dalam `bench_a4_cpu.py` (dan menjalankannya semula jika mahu). Kemudian semakan critic baharu. Jangan ubah bahagian 1.
