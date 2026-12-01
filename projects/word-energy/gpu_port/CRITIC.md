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

- Tier A: **116/116 bitwise, valid, exit 0 pada CPU**, daripada `results/tier_a.json`; pembinaan semula oracle maks `2.45e-15`, hanya `pw4_center` dan `pw4_cues`. Calon SHA-256 `ea3d54963e45f086ce409b4a8d5dde1944f921afc0c977e1cc4444dfd5cab62e` sama seperti fail semasa. Tier B: belum dijalankan. Tier C: belum dijalankan. Tiada verdict kejayaan menyeluruh. JAX memberi `FutureWarning` untuk scatter int64 ke int32; ia tidak menjejaskan keputusan ini dalam persekitaran diuji, tetapi perlu diselesaikan dan divalidasi semula untuk versi JAX akan datang.

## 3. Lean 4

| Pernyataan | Fail | Arahan dari `theory/` | Exit / aksiom | Had |
|---|---|---|---|---|
| Komposisi Gibbs → CF → swap mengekalkan law jika ketiga-tiga kernel masing-masing mengekalkannya | `gpu_port/theory/KernelComposition.lean` | `lake env lean ../gpu_port/theory/KernelComposition.lean` | exit 0; `[propext, Classical.choice, Quot.sound]`, tiada `sorryAx` | Premis invarians tidak membuktikan kod JAX, float, RNG, mixing atau prestasi model. |

## 4. Kritik eksperimen

Astra pusingan 3 mengesahkan 116 kes dan mengenal pasti pepijat serialisasi diagnosis mismatch; ia telah dibaiki dan diuji selepas review. Jaga RNG NumPy swap/CF, JAX key dan dtype; baca hanya kunci `pw4_*`. Artifak Tier A yang lulus menyimpan hasil perbandingan tetapi bukan output atau fingerprint CPU per kes, kerana harness ditambah fingerprint selepas run bermula. Sebelum Tier B perlu sediakan rujukan per kes yang boleh dibandingkan pada GPU dan merekod lokasi mismatch; fingerprint sahaja tidak membekalkan lokasinya. Jangan menghantar data terlarang atau fail P48. Job GPU perlu kelulusan pengguna, rancangan kos dan kawalan supaya jumlah ujian kekal di bawah USD 0.50; mekanisme itu belum disahkan.

## 5. Kritik hipotesis

Kernel matematik yang memelihara distribution tidak menjamin finite-run mixing, kesamaan trajectory atau speedup GPU. Astra juga meminta bukti pembatalan faktor auxiliary bagi swap state gadget penuh menggunakan tenaga logical antara rung; parity CPU hanya menyokong kesamaan dengan reference, bukan kesahihan reference. Identiti pada 116 fixture atau satu smoke pendek tidak membuktikan identiti semua update optimizer. Perkara ini memerlukan bukti/fixture dan Tier B/C serta benchmark.

Semakan susulan: residual `logweight_gadget - logweight_logical` dengan perbezaan koefisien sifar antara semua rung membatalkan residual untuk sebarang pasangan state dalam log-ratio swap. `swap_guard.py` mengesahkan syarat yang mencukupi ini secara coefficient-by-coefficient; setelah Astra mengenal pasti pembundaran, pengiraan koefisien kini menggunakan pecahan tepat bagi nilai binary64. Toy ladder k=1/k=2 lulus dan perubahan coupling auxiliary serta contoh `2**-60` ditolak; Astra mengesahkan pembaikan tersebut. `guarded_sampler.py` menggunakan guard sebelum memanggil sampler. Keputusan ini tidak mengesahkan pelaksanaan swap JAX/float, tidak meliputi ladder lain yang belum diuji, dan wrapper belum melalui 116 kes atau latihan.

## 6. Verdict dan tindakan

**Sementara: gpu_invalid / incomplete**, kerana gate belum dinilai. Bukan verdict akhir. G4 tidak dibenarkan menggunakan calon ini. Tiada Modal tanpa kelulusan khusus pengguna.
