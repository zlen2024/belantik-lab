# Log semakan Astra

Satu bahagian bagi setiap pusingan. Gelung berterusan sehingga Astra menulis **"LULUS: tiada isu terbuka"**.

Templat:

```
## Pusingan <n>: <tarikh>, commit yang disemak <hash>, pendekatan A<k>
Isu:
| # | Keparahan (blocker/major/minor) | Fail:baris | Isu | Bukti | Status (terbuka/dibaiki di <hash>/ditolak + sebab) |
Kesimpulan pusingan: PERLU PEMBAIKAN / LULUS: tiada isu terbuka
```

---

## Pusingan 1 — 2026-12-01, A1, candidate SHA-256 `c685e54a66374e13f7575df279230d8d08e4ff565e58af96531cfcfeaeab428f`

Skor **2.40/10**: ketepatan 0.80/3, Tier C 0.40/2, Lean 0.30/1.5, ujian 0.50/1.5, kelajuan 0/1, rekod 0.40/1. Tiada skor menggantikan gate keras. Tiada claim bahawa model gagal; kebanyakan bukti belum ada.

| # | Keparahan | Fail:baris | Isu / bukti | Status |
|---|---|---|---|---|
| 1 | blocker | `src/pt_cf_gpu.py:33`, `src/tier_a.py` | Belum ada 116/116; perbandingan asal NumPy boleh menganggap dtype atau signed-zero berbeza sebagai sama; alias RNG disokong rasmi tetapi ditolak A1. | Perbandingan byte diperketat; alias menunggu A2 dan semakan semula |
| 2 | blocker | `CRITIC.md:5` | Gate Tier C draf belum di-commit; tiada hasil C. Astra menyemak semula enam margin daripada P44 dan menyarankan ceiling absolut tambahan. | Gate draf telah dikemas kini; commit dan C belum |
| 3 | blocker | `theory/KernelComposition.lean:11` | Bukti bersyarat belum ada exit/axiom terlapor; perlu juga memastikan pembatalan auxiliary pada swap. | Lean masih berjalan; fixture dan semakan susulan diperlukan |
| 4 | major | `src/pt_cf_gpu.py:49`, `:109` | Parameter nonfinite boleh menghasilkan acceptance tidak sah; coverage NaN/Inf serta bukti parity belum ada. | Terbuka, A2 diminta |
| 5 | blocker | `src/pt_cf_gpu.py:99–134` | `jax.jit` baharu menangkap parameter setiap panggilan; scan belum selesai compile selepas kira-kira 2–3 min pada fixture pertama. Tiada speedup atau GPU. | Terbuka, A2 diminta |
| 6 | major | `README.md`, `APPROACHES.md`, `BENCHMARKS.md` | Rekod masa dan semua tier masih kosong; bahan Tier B/C belum wujud. | Rekod pusingan ini ditambah; tier/benchmark masih terbuka |

Kesimpulan: **PERLU PEMBAIKAN**. Ujian alias A1 lulus; parity dihentikan semasa compile, bukan lulus atau gagal. JAX/NumPy floating rounding juga boleh mengubah keputusan MH berhampiran threshold; perlu ujian bitwise sebenar. User memerlukan kelulusan sebelum sebarang Modal GPU.

## Pusingan 2 — 2026-12-01, A2, SHA-256 `ea3d54963e45f086ce409b4a8d5dde1944f921afc0c977e1cc4444dfd5cab62e`

Skor **3.35/10** (+0.95): ketepatan 1.10/3, Tier C 0.40/2, Lean 0.30/1.5, ujian 0.80/1.5, kelajuan 0/1, rekod 0.75/1. Astra meneliti perubahan dinamik cache, susunan RNG alias, validasi input dan Tier A; ujian nonfinite lulus 1/1, bukan bukti parity.

| # | Keparahan | Fail:baris | Isu / bukti | Status |
|---|---|---|---|---|
| 1 | blocker | `src/tier_a.py:65` | Tiada artifak 116/116, Tier B atau diagnostik titik mula mismatch. | Terbuka |
| 2 | blocker | `CRITIC.md:5` | Gate belum di-commit dan tiada Tier C. Commit ditolak oleh auto-review. | Terbuka |
| 3 | blocker | `theory/KernelComposition.lean:11` | Teorem bersyarat belum mempunyai hasil build/axiom yang boleh dilapor; kesahihan ratio swap tambahan perlu diaudit. | Terbuka |
| 4 | major | `src/tier_a.py:24` | Bandingan byte menerima NaN yang sama dan `max` oracle NaN boleh terlepas. | Dibaiki selepas review: tambah `isfinite` dan ujian `tests/test_tier_a_guard.py`; menunggu semakan semula |
| 5 | blocker | `src/pt_cf_gpu.py:142` | Masa cold/hot CPU/GPU tiada; split JAX di host masih setiap segmen/rung. | Terbuka |
| 6 | minor | `README.md`, `BENCHMARKS.md` | Rekod trend dan benchmark belum lengkap. | Trend ini direkod; benchmark belum ada |

Kesimpulan: **PERLU PEMBAIKAN**. Skor tidak menggantikan bukti 116 kes, GPU, Tier C atau Lean. Tiada G4.

## Pusingan 3 — 2026-12-02, A2 SHA-256 `ea3d54963e45f086ce409b4a8d5dde1944f921afc0c977e1cc4444dfd5cab62e`

Skor **5.45/10**: ketepatan 2.10/3, Tier C 0.40/2, Lean 0.80/1.5, ujian 1.15/1.5, kelajuan 0.15/1, rekod 0.85/1. Astra menyemak artifak 116/116, hash calon dan nilai oracle; skor ini sebelum pembaikan di bawah. Sasaran pengguna kini 9.5, tetapi gate wajib kekal.

| # | Keparahan | Lokasi | Dapatan / bukti | Status |
|---|---|---|---|---|
| 1 | major | `src/tier_a.py`, `mismatch_detail` | Koordinat NumPy `int64` tidak boleh di-serialize sebagai JSON, menyebabkan laporan kes mismatch gagal disimpan. | Dibaiki selepas review dengan `int`; ujian JSON dan lokasi mismatch lulus. Calon sampler tidak berubah. |
| 2 | blocker | `results/tier_a.json` | Artifak 116 kes tidak mengandungi fingerprint atau output CPU per kes untuk perbandingan GPU offline. | Terbuka; perlu export rujukan per kes dan rancangan GPU dalam had kos. |
| 3 | blocker | `CRITIC.md` | Tier B GPU dan Tier C belum dijalankan; pengguna mengarahkan tiada commit sekarang. | Terbuka; Tier C bergantung pada pradaftar yang di-commit dan kebenaran pengguna. |
| 4 | major | `src/pt_cf_gpu.py` | Scatter menjumlah `int64` ke kaunter `int32` dengan amaran JAX; versi masa depan mungkin menolak. | Terbuka; jika kandidat ditukar, hash dan pengesahan parity 116 kes perlu dinilai semula. |
| 5 | major | `src/pt_cf_gpu.py` | Swap menggunakan tenaga logical untuk state gadget penuh: pembatalan faktor auxiliary antara rung perlu dibuktikan bagi pelaksanaan. Lean komposisi hanya bersyarat. | Terbuka untuk semakan matematik/fixture; parity terhadap CPU tidak membuktikan kedua-dua implementasi betul. |
| 6 | major | `CRITIC.md` | Identiti 116 fixture atau smoke pendek tidak membuktikan lapan update optimizer bagi semua seed. | Bacaan dipertegas: trajektori mesti diukur atau identiti umum dibuktikan; ujian penuh draf kekal. |
| 7 | minor | `README.md` | Status parity CPU tidak konsisten. | Dibaiki selepas review; parity GPU kekal belum disahkan. |
| 8 | major | `BENCHMARKS.md` | GPU dan langkah 144 posterior cold/hot belum diukur. | Terbuka. |

Kesimpulan: **PERLU PEMBAIKAN**. Tiada latihan dibenarkan atas asas skor ini. Tiada kenaikan skor selepas pembaikan boleh didakwa tanpa semakan semula Astra.

## Pusingan 4 — 2026-12-02, semakan susulan guard

Skor **5.75/10**: ketepatan 2.25/3, Tier C 0.40/2, Lean 0.80/1.5, ujian 1.25/1.5, kelajuan 0.15/1, rekod 0.90/1. Astra mengesahkan pembaikan serialisasi dan menjelaskan 116 kes tidak meliputi wrapper baharu.

| # | Keparahan | Lokasi | Dapatan | Status |
|---|---|---|---|---|
| 1 | major | `src/swap_guard.py` | Penolakan residual binary64 boleh membulatkan perbezaan `2**-60` kepada sifar dan salah meluluskan. | Dibaiki selepas review dengan `Fraction.from_float` untuk penjumlahan dan penolakan tepat terhadap nilai binary64; regression test contoh tersebut lulus. Perubahan belum disemak semula. |
| 2 | blocker | `CRITIC.md` | Tier B, Tier C dan pradaftar yang di-commit belum selesai; pengguna menangguhkan commit dan GPU perlu kelulusan. | Terbuka. |
| 3 | major | `src/guarded_sampler.py` | Wrapper baharu diuji pada toy dan fail-closed, bukan pada 116 fixture, GPU atau trajectory. | Terbuka. |
| 4 | major | `src/pt_cf_gpu.py` | Amaran scatter dtype belum diselesaikan. | Terbuka; mengubah sampler memerlukan pengesahan semula. |
| 5 | major | `BENCHMARKS.md` | Masa GPU dan satu langkah 144 posterior belum diukur. | Terbuka. |
| 6 | major | `theory/KernelComposition.lean` | Bukti komposisi bersyarat; tidak membuktikan semua premis atau pelaksanaan JAX. | Terbuka bagi tuntutan lebih kuat. |

Kesimpulan: **PERLU PEMBAIKAN**. Ujian susulan selepas pembaikan residual: 5/5 lulus; skor baharu memerlukan semakan Astra lagi.

## Pusingan 5 — 2026-12-02, semakan terhad residual

Skor **5.95/10**: ketepatan 2.40/3, Tier C 0.40/2, Lean 0.80/1.5, ujian 1.30/1.5, kelajuan 0.15/1, rekod 0.90/1. Astra menyemak semula `swap_guard.py` dan regression `2**-60`: koefisien binary64 kini ditukar kepada pecahan tepat sebelum dijumlah dan ditolak; contoh gagal terdahulu kini ditolak. Tiada kelemahan material tambahan ditemui bagi pengiraan itu pada input yang dimaksudkan.

| Keparahan | Isu / bukti | Status |
|---|---|---|
| blocker | Tier B GPU belum dijalankan dan memerlukan kelulusan kos khusus. | Terbuka. |
| blocker | Tier C belum dijalankan; pradaftar belum di-commit kerana pengguna meminta tiada commit. | Terbuka. |
| major | 116 kes merangkumi sampler asal A2, bukan wrapper guard baharu atau latihan. | Terbuka. |
| major | Masa GPU dan 144 posterior, serta amaran scatter dtype belum diselesaikan. | Terbuka. |
| major | Bukti Lean komposisi adalah bersyarat dan tidak mengesahkan pelaksanaan. | Terbuka bagi tuntutan lebih kuat. |

Kesimpulan: **PERLU PEMBAIKAN**; skor belum mencapai 9.5 dan bukan kelulusan latihan. Mengulang kritik tanpa bukti baharu untuk gate yang disekat tidak akan menyelesaikan blocker.

## Pusingan 6 (Opus 5.5): 2026-12-02, commit yang disemak 96b1122, pendekatan A3 (calon SHA-256 `bf15bc93976d483a9445dd225328dd557b83a6e7c34fea9f05304f32a58cb23c`)

Penyemak: **Opus 5.5** (critic akhir, effort HIGH), bukan Astra. Semua semakan dibuat terhadap kod dan artifak, bukan status. Tiada Modal, GPU, cloud atau hardware dijalankan; hanya CPU laptop dan kunci `pw4_*`.

**Semakan sendiri (fakta terukur):**
- SHA-256 `src/pt_cf_gpu.py` = `bf15bc93…cb23c`, sama dengan `tier_a_guarded.json`; `git diff d6ac151 HEAD -- gpu_port/src gpu_port/tests` kosong; `scripts/fast_pt.py` tidak berubah sejak `8db7352`.
- `tier_a_guarded.json`: `entry=guarded_pt_cf`, n=116, 116 nama unik, `valid=true`, `pass=true`, 116/116 `candidate_hashes == reference_hashes`, `reference_hashes` = `cpu_ref_index.json` 116/116; fixture swap gadget penuh 54 ladder, maks `9.99e-15`.
- Rujukan CPU: 116 `cpu_ref/*.npz` dikira semula → fingerprint sama dengan indeks 116/116; critic menjalankan semula `fast_pt.pt_cf_cached` pada 6 kes (M3 H0/H1/H3, S0/S1/S53, k=1 dan k=2): 6/6 fingerprint sama. Jadi `ref_hashes` yang dihantar ke GPU memang daripada sampler rasmi.
- `tier_b_full.json`: 260 baris, 260 nama unik, 260 triple hash unik; 116/116 sama dengan `cpu_ref_index.json` (M3_*/R_*) dan 144/144 sama dengan `cpu_bench.json` (B_*; `cand_equal` semua true). Backend `gpu`, `gpu:Tesla T4`, driver 620.70.06, jax/jaxlib/plugin 0.12.0.1, CUDA runtime 12.9.79; `devices_after=['cuda:0']`. Tiada fallback CPU (job menolak backend bukan GPU, `modal_tier_b.py:41-42`).
- `fingerprint.py` menangkap shape, dtype (`dtype.str`) dan bait mentah (signed zero dan NaN payload); kadar sebagai `!d` dengan bait penanda `None`.
- Tier C (`modal_tier_b.py:121-173`): kunci `[51, seed, t, pi]` melalui `run_p47.run` (fold_in, `SeedSequence(path)`, CF `+[7]`), M3 50/100, minibatch `P40.minibatch` = `SeedSequence([40, seed, t])`, Adam dipulihkan `P40.restored_state` (500 update), kod optimizer host yang sama untuk kedua-dua lengan, dan lengan GPU memakai `x` daripada GPU (`return_x`, baris 156-159 dan 163). Ini sepadan dengan gate beku. Bahagian 1 `CRITIC.md` bait-sama dengan `f6ed832`.
- Kes baharu di luar 116 (CPU sahaja, ladder pw4 sebenar, kunci 99): tape 1, 3, 40 dan 74 segmen; `cf_rng` berasingan, **aliased** dan **None**; k=1 dan k=2: **16/16** bitwise, termasuk keadaan RNG selepas run. Ujian unit: 5/5 (guard, perbandingan) dan 3/3 (parity sintetik, 24 s).
- Aritmetik **tidak** bitwise: log-weight XLA-CPU lawan NumPy `R.log_weight` berbeza pada tahap ulp bagi 68.2% (k=1) dan 78.1% (k=2) daripada 10^6 penilaian setiap satu, maks `7.1e-15`. Output tetap sama kerana keputusan Metropolis/Bernoulli tidak sensitif kepada jurang ulp. Lean `DecisionAgreement.lean`: kebarangkalian keputusan berbeza bagi satu perbandingan ≤ `|δ₁-δ₂|`.
- Kelajuan hot-lawan-hot pada 142 kes P48 yang sama: A3 CPU 20.45 s lawan A3 GPU 21.46 s (GPU 0.95×). Median per posterior: M3 0.087 s CPU lawan 0.128 s GPU; R 0.612 lawan 0.844 s.
- Lengan CPU Tier C dikira semula oleh critic (CPU, 288 posterior): 288 posterior; semua output, min posterior dan θ finite selepas t=0 dan t=1 bagi seed 17/29/43 (SHA-256 θ selepas t=1: 17 `e8f1c9a7…`, 29 `5fe609e6…`, 43 `8ec60623…`; digest gabungan hash output `9e00ed57…`). Kerana `tier_c_smoke.json` menyatakan θ GPU bitwise sama dengan θ CPU, θ GPU juga finite; tetapi hash per posterior GPU tidak disimpan, jadi digest ini tidak boleh dibandingkan dengan artifak GPU.

Skor **7.30/10**: ketepatan 2.60/3, Tier C 1.50/2, Lean 1.00/1.5, ujian 1.00/1.5, kelajuan 0.50/1, rekod 0.70/1. Skor tidak menggantikan gate. Sasaran 9.5 belum dicapai.

Isu dari pusingan 1-5 (disahkan dengan bukti, bukan status):

| Isu asal | Status disahkan |
|---|---|
| Tier B belum | Dibaiki di 1598196: 260/260 bitwise, disahkan hash demi hash (di atas) |
| Tier C belum | Dijalankan di 96b1122: Cabang 1 lulus mengikut kiraan (288/288; θ 3/3 seed × 2 langkah); rekod tidak lengkap, lihat isu 3 |
| Tiada masa cold/hot | Dibaiki: cold ≈ 9 s per struktur, hot direkod (`tier_b_full.json`, `cpu_bench.json`); tafsiran salah, lihat isu 4 |
| FutureWarning int64→int32 | Dibaiki di a769e2a: `dtype=jnp.int32` pada `pt_cf_gpu.py:81,89,95,100` |
| Rujukan CPU per kes tiada | Dibaiki di a769e2a: 116 npz + indeks; dikira semula 116/116 dan 6/6 dijalankan semula |
| Wrapper guarded belum melalui 116 kes | Dibaiki: `tier_a_guarded.json` entry `guarded_pt_cf`, 116/116 dengan A3 |
| Lean bersyarat sahaja | Kekal terbuka bagi tuntutan lebih kuat (isu 9); critic menambah `DecisionAgreement.lean` |
| Pembatalan aux pada swap gadget penuh | Dibaiki pada tahap syarat: guard koefisien tepat, `swap_residual_cancel` dan fixture 54 ladder ≤ 1e-14; tidak membuktikan float JAX |

Isu pusingan 6:

| # | Keparahan | Fail:baris | Isu | Bukti | Status |
|---|---|---|---|---|---|
| 1 | major | `README.md:1`, `README.md:27`, `APPROACHES.md:43` | "P48-identical"/"bitwise" ialah kesamaan **keputusan** pada fixture, bukan kesamaan aritmetik. Bitwise pada 260 + 288 posterior tidak membuktikan identiti untuk run G4 yang lebih panjang, GPU lain atau versi JAX lain; jurang GPU lawan NumPy tidak pernah diukur. | 68–78% log-weight XLA-CPU ≠ NumPy (maks 7.1e-15); Lean `metropolis_decision_differs`. | terbuka |
| 2 | major | `src/modal_tier_b.py:38-40`, `:61`, `:170-171` | Artifak GPU tidak merekod SHA-256 calon, harness atau `fast_pt.py`. A2 dan A3 memberi hash output yang sama, jadi `tier_b_full.json` dan `tier_c_smoke.json` tidak boleh membuktikan sendiri bahawa A3 yang dijalankan. | Bukti tidak langsung sahaja: commit d6ac151 (07:45:44) < mtime `tier_b_full.json` (07:52:46, elapsed 292 s); 0.149 lawan 0.545 s per posterior; src tidak berubah sejak d6ac151. | terbuka |
| 3 | major | `src/modal_tier_b.py:166-171` | Rekod Tier C tidak memenuhi klausa gate "semua rekod lengkap dan finite" dan "min posterior bitwise sama": JSON hanya mengandungi kiraan; tiada hash per posterior, min, hash θ, semakan finite atau SHA calon; `gpu_info` hanya untuk panggilan pertama daripada dua; perbandingan θ melalui `tobytes` lulus jika kedua-dua lengan NaN (fail-open). | `tier_c_smoke.json` (971 bait). Semakan semula critic bagi lengan CPU di atas. | terbuka |
| 4 | major | `README.md:30`, `BENCHMARKS.md:23`, `:27`, `APPROACHES.md:43` | "1.4× lawan A3 CPU" membandingkan GPU hot 21.8 s dengan jumlah CPU 30.4 s yang termasuk compile cold 9.95 s (5.20 + 4.75 s). Hot-lawan-hot, GPU **0.95×** (lebih perlahan). Speedup 3.7× lawan rujukan datang daripada algoritma A3, bukan GPU. | `cpu_bench.json` (`cpu_cand_seconds` bagi baris cold), `tier_b_full.json` (B_* tiada cold); median Tier A/B di atas. | terbuka |
| 5 | minor | `CRITIC.md:3`, `:5` (bahagian 1 beku, tidak diubah) | Tajuk menyatakan beku "SEBELUM keputusan Tier B/C dilihat", tetapi `tier_b_smoke.json` (4/4 bitwise, 07:16:10) mendahului commit f6ed832 (07:23:29), yang menyebutnya dalam mesej commit. Smoke pendek Cabang 1 sudah ada dalam draf a769e2a dan kriteria bitwise adalah ketat, jadi kesannya kecil, tetapi pendedahan tidak tepat. | `git log`, mtime. | terbuka (rekod sahaja) |
| 6 | minor | `src/swap_guard.py:39-63` | Guard hanya menyemak residual swap. CF memakai delta logical sambil menterbalikkan leaves + aux, dan ini memerlukan residual tidak berubah di bawah flip; syarat itu tidak dikawal fail-closed. | Critic: maks `|R(flip g) − R(g)|` ≤ 8.9e-15 pada ladder toy k=1/2, semua rung, 5000 state; benar hingga pembundaran. | terbuka |
| 7 | minor | `src/tier_a_ref.py:159`, `src/modal_tier_b.py:55` | CF NaN dalam rujukan ditukar kepada `None` (laluan fail-open); kesamaan GPU hanya melalui hash tanpa semakan finite. | Kod. | terbuka |
| 8 | minor | `tests/test_pt_cf_gpu.py:27-29` | `np.array_equal` mengabaikan dtype; lebih lemah daripada `tier_a.identical`. | Kod. | terbuka |
| 9 | minor | `theory/KernelComposition.lean:11-14`, `theory/SwapAndPadding.lean:41-48` | Komposisi kekal bersyarat (premis invarians swap dan CF tidak diformalkan); lema padding tiada padanan dalam `pt_cf_gpu.py` (tiada spin pad sifar). | Kod. | terbuka bagi tuntutan lebih kuat |
| 10 | minor | `src/modal_tier_b.py:97`, `:159`, `BENCHMARKS.md:25` | Kos dikira daripada `elapsed_s` dalam fungsi sahaja; masa dinding tambahan 12.5/17.5/32.2 s (smoke/A2/A3). Anggaran konservatif berasaskan masa dinding ≈ USD 0.36, masih < 0.50. Invois Modal tidak disemak. | `wall_local_s` lawan `elapsed_s`. | terbuka |
| 11 | minor | `src/export_cpu_ref.py:3` | Docstring menyatakan npz "git-ignored", tetapi 116 npz dijejak git. | `git ls-files`. | terbuka |
| 12 | minor | `README.md:7` | Tiada run MLflow untuk Tier A/B/C walaupun `AGENT.md` menjadikan MLflow sistem rekod. | `grep mlflow gpu_port/src` kosong. | terbuka |
| 13 | minor | `APPROACHES.md:45` | Dakwaan bahawa `vmap` merentas posterior memecahkan identiti bitwise tidak dibuktikan (tape setiap posterior boleh dibatch); ini laluan paling jelas untuk speedup GPU sebenar. | Tiada ujian. | terbuka (hipotesis) |

Kesimpulan pusingan: **PERLU PEMBAIKAN**. Gate Tier A dan B lulus (bitwise pada fixture). Tier C Cabang 1 lulus mengikut kiraan, tetapi rekodnya tidak lengkap. Empat isu major masih terbuka. Verdict ada dalam `CRITIC.md` §6.
