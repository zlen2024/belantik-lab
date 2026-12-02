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

Dikemas kini oleh critic akhir **Opus 5.5**, pusingan 8 (2 Disember 2026, commit disemak 94c8e57). Semua angka di bawah disemak semula terhadap artifak. Critic tidak menjalankan sebarang job GPU.

| Tier | A3 (`guarded_pt_cf`) | A4 (`pt_cf_gpu_batch` melalui `batch_harness`) | Had |
|---|---|---|---|
| A (CPU, bitwise) | **116/116** (`tier_a_guarded.json`) | **116/116** (`tier_a_batch.json`; juga tanpa cache), hash calon = fail semasa | Kesamaan output, bukan aritmetik |
| B (GPU T4, bitwise) | 260/260 (`tier_b_full.json`, tanpa SHA, didedahkan) | **260/260** (+ 144 hot), hash dibandingkan semula oleh critic dengan rujukan, semua finite; digest pokok `500d1eed…` sepadan, dan critic membina semula digest itu daripada `ca67d43`/`494b8af` | Satu GPU, jax 0.12.0.1, chunk 48 |
| C (Cabang 1) | **Lulus** (`tier_c_smoke.json`) | **Lulus** (`tier_c_smoke_a4.json`) | Sama-secara-binaan bersyarat, 2 update |

Bagi kedua-dua lengan Tier C, digest hash output per posterior (t, seed, pi) ialah `9e00ed57…` dan hash θ selepas t=1 ialah `e8f1c9a7…/5fe609e6…/8ec60623…`. Kedua-duanya sama dengan pengiraan semula CPU bebas oleh critic. Padding diuji di GPU (kumpulan 40 dan 18 dipad kepada 48). Ujian unit 12/12. Bahagian 1 fail ini bait-sama dengan f6ed832. Kos konservatif berasaskan masa fungsi ≈ USD 0.57 (nominal ≈ 0.39); siling USD 5 dilaporkan tetapi tidak dapat disahkan daripada repo; invois Modal tidak disemak.

## 3. Lean 4

Semua arahan: `cd theory && lake env lean ../gpu_port/theory/<fail>.lean` (`leanprover/lean4:v4.36.0`, Mathlib dipin). Semua enam fail disemak semula pada pusingan 8: **exit 0**, aksiom `[propext, Classical.choice, Quot.sound]` sahaja, tiada `sorryAx`.

| Fail | Pernyataan utama | Had |
|---|---|---|
| `KernelComposition.lean` | Komposisi tiga kernel π-invarian adalah π-invarian | Bersyarat |
| `SwapAndPadding.lean` | Pembatalan residual swap; faktor 2 spin pad | Lema padding tiada padanan kod |
| `DecisionAgreement.lean` (critic) | Keputusan Metropolis berbeza hanya dalam selang panjang ≤ `|δ₁-δ₂|` | Tiada ukuran jurang float sebenar |
| `CFResidual.lean` (critic) | Syarat guard CF ⇒ residual invarian di bawah flip ⇒ log-ratio CF penuh = logical | Kecukupan sahaja |
| `MetropolisKernel.lean` (Sonnet) | Metropolis dengan cadangan involusi: stokastik, detailed balance, π-invarian | Amaran nama deprecated |
| **`ScanInvariantMH.lean` (critic, baharu)** | `exp(min 0 δ) = min 1 (exp δ)`; jika δ = beza log-weight penuh, kernel kod = kernel Metropolis bagi `π = exp ∘ lw`; Gibbs π-invarian diikuti **sebarang senarai** gerakan CF/swap involutif mengekalkan π (`scan_step_invariant`) | Premis `hG` (Gibbs THRML) tidak dibuktikan; lema Metropolis dinyatakan semula, bukan diimport |

Tidak dibuktikan: invarians sapuan Gibbs THRML; bahawa kod Python/JAX/CUDA melaksanakan kernel ini (hanya disemak melalui perbandingan bitwise pada kes diuji); kesamaan float; kesamaan rantai kunci threefry (empirik sahaja); mixing; trajektori latihan panjang; prestasi model.

## 4. Kritik eksperimen

Fakta terukur: A3 dan A4 lulus Tier A, B dan C. Provenance A4 SHA-terikat dan dibina semula secara bebas. Lengan GPU Tier C disahkan secara bebas. Tiada kebocoran data (`keys_read` = `pw4_center`, `pw4_cues`).

Kelemahan yang tinggal (semuanya minor; butiran di `ASTRA_REVIEW_LOG.md` pusingan 8, isu 22-31):
1. Kelajuan A4: tiada penanda aras A4 di CPU bagi langkah 144 posterior hot, jadi sumbangan GPU berbanding batching tidak dipisahkan. Satu larian sahaja setiap konfigurasi, walaupun masa sampler berbeza ≈ 30% antara dua kontena (4.51 lawan 5.94 s). Angka hujung-ke-hujung "≈ 200 s" bergantung pada masa ladder laptop yang tiada artifak.
2. Rekod: `README.md:29` bercanggah dengan Pendedahan di `README.md:37`. Artifak membuang senarai hash per fail, dan digest pokok merangkumi fail tidak dijejak. Kos konservatif melepasi siling asal 0.50, dan kenaikan siling tidak dapat disahkan.
3. Ujian: `gpu_batch_posteriors` mengabaikan bajet dan menetapkan `partial` secara tegar; `assertRaises(Exception)` terlalu luas.
4. Gate beku menamakan `guarded_pt_cf`; Tier C A4 menggunakan harness lain dengan guard dan kriteria yang sama (sisihan kecil).

## 5. Kritik hipotesis

**H1 (kesetaraan output):** disokong pada skop fixture bagi A3 dan A4. Bukti: 116 + 144(×2) + 288 posterior bitwise di GPU dan disahkan secara bebas. Kesamaan ini berlaku pada peringkat keputusan. Batching boleh mengubah aritmetik dalam lorong tanpa mengubah keputusan. Generalisasi ke GPU lain, versi JAX lain, saiz chunk lain atau run panjang tidak dibuktikan. Satu mismatch hash dalam audit sampel akan mengubah kesimpulan.

**H2 (GPU mempercepatkan latihan):** kini **disokong secara sederhana** untuk A4. Masa sampler bagi satu langkah 144 posterior ialah 5.9 s di T4, berbanding 20.45 s bagi A3 di CPU laptop (3.4×) dan 81.5 s bagi rujukan (13.7×), hot-lawan-hot, dengan ladder dipisahkan. Had: mesin berbeza, satu larian, dan A4 di CPU belum diukur. Hipotesis bersaing terkecil: batching sahaja (di CPU) memberi sebahagian besar keuntungan. Ujian yang membezakan: A4 di CPU pada 144 posterior hot.

**H3 (model tidak kalah):** Cabang 1 lulus bagi A3 dan A4 dengan rekod lengkap. Ini sama-secara-binaan bersyarat selepas 2 update, bukan non-inferiority statistik latihan panjang.

## 6. Verdict dan tindakan

**VERDICT (Opus 5.5, pusingan 8): `gpu_equivalent`** bagi A3 dan A4 (Tier A dan B bitwise, Tier C Cabang 1 lulus), pada skop fixture: peringkat keputusan, Tesla T4, jax 0.12.0.1, chunk 48.

Gate keras: Tier A 100% ✔; Tier B jujur dan SHA-terikat (A4) ✔; Tier C lulus ✔; Lean 6/6 exit 0 tanpa `sorryAx` ✔; tiada blocker atau major ✔. **Markah 9.20/10 < 9.5**, jadi sasaran pengguna belum dicapai. Kesimpulan semakan: **PERLU PEMBAIKAN (minor sahaja)**.

Cadangan untuk G4: A4 di GPU ialah calon pertama yang memberi kelebihan kelajuan sebenar. Ia **layak dicadangkan melalui Pindaan baharu yang diluluskan pengguna setelah markah ≥ 9.5**. Pindaan itu mesti merangkumi audit hash sampel posterior lawan `pt_cf_cached` semasa run, rekod digest pokok kod, dan backend/versi yang sama (T4, jax 0.12.0.1); jika tidak, ujian Tier B baharu diperlukan. Sampler rasmi kekal `fast_pt.pt_cf_cached` sehingga Pindaan diluluskan.

**Satu tindakan seterusnya yang terhad (repair the measurement):** Sonnet (a) membetulkan `README.md:29` dan angka hujung-ke-hujung `BENCHMARKS.md:49` (guna artifak atau buang); (b) menyimpan senarai hash per fail dalam artifak dan menghormati `budget_s`/`partial` dalam `gpu_batch_posteriors`; (c) menjadikan `assertRaises` khusus; (d) mengukur A4 di CPU pada langkah 144 posterior hot (laptop, tanpa GPU) dan mengulang fasa P48 A4 di GPU ≥ 3 kali untuk julat masa (anggaran < USD 0.10). Kemudian semakan critic baharu. Jangan ubah bahagian 1.
