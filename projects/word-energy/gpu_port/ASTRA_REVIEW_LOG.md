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

## Pusingan 7 (Opus 5.5): 2026-12-02, commit yang disemak 1886a8d (pembaikan di 0cfc1a6 dan 1886a8d), pendekatan A3 (calon `bf15bc93…cb23c`, tidak berubah)

Penyemak: **Opus 5.5**. Saya menyemak pembaikan terhadap pusingan 6 berdasarkan kod dan artifak. Tiada Modal, GPU, cloud atau hardware dijalankan; hanya CPU dan kunci `pw4_*`.

**Semakan sendiri (fakta terukur):**
- Ujian unit `JAX_PLATFORMS=cpu python -m unittest gpu_port.tests.test_pt_cf_gpu gpu_port.tests.test_swap_guard gpu_port.tests.test_tier_a_guard`: **9/9 OK** (20.9 s).
- `tier_a_guarded.json` (mtime 10:06:48, selepas `swap_guard.py` 10:00:16): 116/116, `valid`, `pass`, `error=None`, entry `guarded_pt_cf`. Hash calon dalam artifak sama dengan fail semasa: `pt_cf_gpu` `bf15bc93…`, `guarded_sampler` `4bfe2ee7…`, `swap_guard` `849d4cdc…`. Hash output 116/116 = rujukan = `cpu_ref_index.json`. Fixture swap: 54 ladder, maks 9.99e-15.
- `tier_c_smoke.json` (run semula): `pass=true`, 288 posterior, **576 rekod** (144 × 2 lengan × 2 langkah), 288 posterior unik, dan semua 288 sama pada hash, `mean` dan `se` antara CPU dan GPU. Semua statistik finite dan semua `converged=true`. Hash θ SHA-256 sama antara lengan dan finite (t=0: 17 `f91101a9…`, 29 `de4c0f06…`, 43 `636e02f0…`; t=1: `e8f1c9a7…`, `5fe609e6…`, `8ec60623…`). Dua `gpu_calls` (t=0 136.2 s, t=1 137.5 s): backend `gpu`, Tesla T4, driver 620.70.06, jax 0.12.0.1, CUDA 12.9.79, dan `code_sha256` remote = `code_sha256_local` = fail semasa.
- **Pengesahan bebas:** hash θ di atas sama dengan hash yang saya kira sendiri di CPU pada pusingan 6. Digest gabungan hash output per posterior, dalam susunan (t, seed, pi), ialah `9e00ed57…` bagi lengan CPU, lengan GPU **dan** pengiraan semula bebas saya. Ini mengesahkan secara bebas bahawa lengan GPU sama dengan sampler rasmi bagi 288 posterior ini.
- Guard CF (`swap_guard.py:55-82`): syaratnya ialah bias residual sifar pada spin yang diflip dan gandingan residual sifar pada pasangan yang hanya satu hujungnya diflip. Syarat ini perlu dan cukup bagi invarians residual polinomial darjah ≤ 2 di bawah flip. Ia tidak terlalu ketat, kerana menerima semua 116 ladder Tier A dan 288 posterior Tier C, dan tidak terlalu longgar, kerana bias aux dan bias leaf yang diubah ditolak dalam ujian. Kecukupannya dibuktikan dalam Lean baharu `CFResidual.lean`.
- Lean: empat fail exit 0, aksiom `[propext, Classical.choice, Quot.sound]` sahaja, tiada `sorryAx` (`KernelComposition`, `SwapAndPadding`, `DecisionAgreement`, `CFResidual`).

Skor **8.85/10** (+1.55): ketepatan 2.90/3, Tier C 1.95/2, Lean 1.25/1.5, ujian 1.30/1.5, kelajuan 0.60/1, rekod 0.85/1. **Belum mencapai 9.5.** Semua gate keras lulus dan tiada isu blocker atau major terbuka.

Status isu pusingan 6 (disahkan dengan bukti):

| # | Keparahan asal | Status disahkan |
|---|---|---|
| 1 | major | **Dibaiki di 1886a8d:** tajuk `README.md:1` dan baris "Identical bermaksud" (`README.md:26`) kini menyatakan kesamaan output pada fixture, bukan aritmetik. Had yang tinggal (jurang GPU tidak diukur) menjadi isu minor 14 |
| 2 | major | **Dibaiki untuk Tier C** (SHA remote = lokal, fail-closed `modal_tier_b.py:174-175`). `tier_b_full.json` masih tanpa SHA dan didedahkan di `README.md:28`. Diturunkan kepada minor 15 kerana A3 GPU kini disahkan SHA pada 288 posterior dan tandatangan masa 0.149 lawan 0.545 s membezakan A3 daripada A2 |
| 3 | major | **Dibaiki di 1886a8d:** 576 rekod, hash θ, finite, `gpu_calls` lengkap, dan θ setara hanya jika SHA sama **dan** finite (`modal_tier_b.py:188-190`) |
| 4 | major | **Dibaiki:** `README.md:31`, `BENCHMARKS.md:27`, `APPROACHES.md:43` kini membandingkan hot-lawan-hot (GPU 0.95×) |
| 5 | minor | Dibaiki melalui pendedahan dalam `README.md` (Pendedahan 1); bahagian 1 `CRITIC.md` bait-sama dengan f6ed832 |
| 6 | minor | Dibaiki: `assert_cf_flip_residual_invariant` dipanggil dalam `guarded_pt_cf`, dengan ujian `test_cf_flip_residual_guard` |
| 7 | minor | Dibaiki: `tier_a_ref.py:32-33` menolak CF NaN; `gpu_job` merekod `finite` dan `equal` memerlukan finite |
| 8 | minor | Dibaiki: `tests/test_pt_cf_gpu.py:27-28` menggunakan `tier_a.identical` |
| 9 | minor | Sebahagian: lema padding didedahkan tanpa padanan kod; premis komposisi masih belum diformalkan (isu 17) |
| 10 | minor | Sebahagian: kos kini konservatif ≈ 0.45–0.46 dalam README, tetapi `BENCHMARKS.md:25` masih menyatakan 0.23/0.33 (isu 18) |
| 11 | minor | Dibaiki: `export_cpu_ref.py:3` |
| 12 | minor | Didedahkan sebagai sisihan sedar atas arahan pengguna (`README.md`, Pendedahan 2); critic tidak dapat mengesahkan arahan itu (isu 19) |
| 13 | minor | Dibaiki: `APPROACHES.md:45` menandakannya sebagai hipotesis belum diuji |

Isu pusingan 7 (semua minor):

| # | Keparahan | Fail:baris | Isu | Bukti | Status |
|---|---|---|---|---|---|
| 14 | minor | `README.md:26` | Jurang delta GPU lawan NumPy tidak pernah diukur. Kes aliased, CF None dan tape lain hanya diuji di CPU. Generalisasi ke GPU/JAX lain atau run panjang tidak dibuktikan (sudah didedahkan) | Kebarangkalian per perbandingan ≤ `|δ₁-δ₂|` (`DecisionAgreement.lean`) | terbuka (had skop) |
| 15 | minor | `results/tier_b_full.json`, `README.md:28` | Tier B 260 tidak mempunyai SHA kod atau medan `finite` kerana dijalankan sebelum pembaikan; mengulanginya memerlukan ≈ USD 0.08 dan melebihi baki siling | Garis masa + tandatangan masa; Tier C kini disahkan SHA | terbuka (didedahkan) |
| 16 | minor | `src/modal_tier_b.py:28-29`, `:110-111` | `CODE_FILES` tidak meliputi semua kod dalam laluan pelaksanaan: `word_energy/ising/exact_training.py` (menghidupkan `jax_enable_x64`), `word_energy/ising_selector_b.py` (`R.classical` dalam `B.ladder`), `modal_tier_b.py` sendiri, `run_p38/p40/p41/p42/p44/p46` dan `g23_common`. `main()` (Tier B) hanya merekod `code_sha256_match` tanpa gagal tertutup | Senarai import `run_p47.py:8`, `run_p43.py:11`, `run_r5_thrml.py:19-20` | terbuka |
| 17 | minor | `theory/KernelComposition.lean:11-14` | Premis invarians swap MH dan CF masih tidak diformalkan. `CFResidual.lean` membuktikan kecukupan syarat guard sahaja | Kod Lean | terbuka bagi tuntutan lebih kuat |
| 18 | minor | `BENCHMARKS.md:25` | Jumlah kos lama "0.23 / 0.33" bercanggah dengan `README.md:32` (≈ 0.45–0.46 konservatif); invois Modal tidak disemak; baki siling hanya ≈ USD 0.04 | `tier_c_smoke.json` `gpu_cost_upper_usd` 0.077 | terbuka |
| 19 | minor | `README.md` (Pendedahan 2) | Tiada rekod MLflow; arahan pengguna yang disebut tidak dapat disahkan daripada repo | `grep mlflow gpu_port/src` kosong | terbuka (didedahkan) |
| 20 | minor | `README.md:31`, `BENCHMARKS.md:27` | GPU tidak memberi speedup (0.95× hot-lawan-hot lawan A3 CPU). Ini keputusan hipotesis yang dilaporkan dengan jujur, bukan kecacatan; ukuran ialah satu kontena tanpa pengulangan atau selang ketidakpastian | Pusingan 6 | terbuka (hipotesis H2 tidak disokong) |
| 21 | minor | `results/tier_c_smoke.json` | Tier C kekal sama-secara-binaan bagi 2 update; identiti trajektori yang lebih panjang hanya bersandar pada hujah peringkat keputusan | Gate beku membenarkan bacaan ini | terbuka (had skop) |

Potongan skor: ketepatan −0.10 (isu 14); Tier C −0.05 (21); Lean −0.20 (17) dan −0.05 (lema padding, 9); ujian −0.10 (15), −0.05 (16, liputan SHA), −0.05 (16, `main()` tidak fail-closed); kelajuan −0.30 (20) dan −0.10 (ukuran tanpa ulangan); rekod −0.05 (18, kos lama), −0.05 (18, invois/margin), −0.05 (19).

Gate keras: Tier A 116/116 (100%) ✔; Tier B jujur, 260/260 dengan had SHA didedahkan ✔; Tier C Cabang 1 lulus dengan rekod lengkap ✔; Lean exit 0, tiada `sorryAx` ✔; tiada blocker atau major ✔. **Markah 8.85 < 9.5**, jadi sasaran pengguna belum dicapai.

Kesimpulan pusingan: **PERLU PEMBAIKAN (minor sahaja)**. Semua gate keras lulus, tetapi isu minor masih terbuka, jadi belum "LULUS: tiada isu terbuka". Mencapai 9.5 secara realistik memerlukan speedup GPU sebenar (contohnya ujian `vmap`) atau bukti Lean bagi premis invarians. Kedua-duanya di luar baki bajet atau skop pembaikan rekod.

## Pusingan 8 (Opus 5.5): 2026-12-02, commit yang disemak 94c8e57 (kerja baharu 45d8733, ca67d43, 494b8af, 94c8e57), pendekatan A3 + A4 (batch `vmap`)

Penyemak: **Opus 5.5**. Saya menyemak kod dan artifak. Tiada Modal, GPU, cloud atau hardware dijalankan; hanya CPU dan kunci `pw4_*`. Kenaikan siling GPU kepada USD 5 dilaporkan oleh penyelaras; saya tidak dapat mengesahkannya daripada repo.

**Semakan sendiri (fakta terukur):**
- Ujian unit (5 modul, termasuk `test_pt_cf_gpu_batch` dan `test_ladder_cache`): **12/12 OK** (41.2 s).
- **Tier A A4** (`tier_a_batch.json`): 116/116, `valid`, `pass`. Hash calon dalam artifak sama dengan fail semasa (`pt_cf_gpu` `bf15bc93…`, `pt_cf_gpu_batch` `d837e53f…`, `batch_harness` `9f4365ed…`, `guarded_sampler` `4bfe2ee7…`, `swap_guard` `849d4cdc…`). Hash output 116/116 = `cpu_ref_index.json`. Larian tanpa cache juga 116/116.
- **Tier B A4** (`tier_b_batch.json`): fasa identiti 116/116, P48 cold 144/144 dan hot 144/144. Saya membandingkan semula setiap hash dengan `cpu_ref_index.json` dan `cpu_bench.json` (bukan medan `equal` sahaja): semuanya sama dan semuanya finite. Tesla T4, jax 0.12.0.1, CUDA 12.9.79. `code_sha256_match=true` (digest pokok `500d1eed…`, 310 fail).
- **Provenance dibina semula secara bebas:** saya mengira semula digest pokok daripada git. Digest `500d1eed…` (Tier B A4 dan kedua-dua panggilan Tier C A4) **sama tepat** dengan pokok pada `ca67d43`/`494b8af` (`modal_tier_b.py` versi itu, tanpa `_update_docs_a4.py`, ditambah dua skrip tidak dijejak dalam `scripts/`). Satu-satunya perbezaan berbanding HEAD ialah baris fail-closed `94c8e57` dan skrip dokumen. Kod sampler yang dijalankan di GPU = HEAD. Digest larian tanpa cache (`d219edb6…`) tidak dapat dihasilkan daripada mana-mana commit; ia hanya bukti masa.
- **Tier C A4** (`tier_c_smoke_a4.json`): 288/288 posterior sama, 576 rekod, hash θ sama dan finite, 2 panggilan GPU dengan digest pokok sepadan. Digest hash output (t, seed, pi) = `9e00ed57…`, **sama dengan pengiraan semula CPU bebas saya** (pusingan 6) dan dengan Tier C A3.
- Padding benar-benar diuji di GPU: kumpulan identiti 40 (k=1) dan 18 (k=2) bagi setiap tetapan, dipad kepada 48. Langkah P48 (96 dan 48) tidak dipad. Padding mengulang argumen item terakhir tanpa mengambil RNG lagi, dan hasilnya dibuang; di bawah `vmap` tiada reduksi merentas lorong.
- `_BATCH_CACHE` berkunci `(id(scan), chunk)`. Objek `scan` hidup selamanya dalam `_SCAN_CACHE`, jadi `id` tidak diguna semula; panjang tape berbeza ditangani oleh retrace `jit`. Struktur campuran (k, CF on/off, rung) ditolak (`pt_cf_gpu_batch.py:98-99`).
- `cached_classical`: kunci memo ialah bait, shape dan dtype setiap parameter, jadi tiada kebocoran antara θ; memo dicipta semula bagi setiap kumpulan; fungsi asal dipulihkan dalam `finally`. Ujian membuktikan ladder bitwise sama, termasuk selepas guna semula.
- Kos: jumlah konservatif 0.573 berasaskan masa fungsi (0.009 + 0.158 + 0.082 + 0.085 + 0.077 + 0.096 + 0.042 + 0.024), nominal ≈ 0.39. Ini sepadan dengan artifak.
- Lean: `MetropolisKernel.lean` exit 0 (aksiom standard; ada amaran nama deprecated). Critic menambah **`ScanInvariantMH.lean`** (exit 0, tiada `sorryAx`). Ia menghubungkan secara rasmi: ambang kod `exp(min 0 δ) = min 1 (exp δ)`; jika δ logical = beza log-weight penuh (lema residual), kernel kod ialah kernel Metropolis bagi `π = exp ∘ lw`; maka Gibbs yang π-invarian diikuti **sebarang senarai** gerakan CF/swap involutif mengekalkan π (`scan_step_invariant`). Kesemua enam fail Lean exit 0.

Skor **9.20/10** (+0.35): ketepatan 2.90/3, Tier C 1.95/2, Lean 1.35/1.5, ujian 1.35/1.5, kelajuan 0.80/1, rekod 0.85/1. **Belum mencapai 9.5.** Semua gate keras lulus dan tiada isu blocker atau major.

Status isu pusingan 7:

| # | Status disahkan |
|---|---|
| 14 (jurang GPU, generalisasi) | Kekal minor (had skop); kini juga meliputi batching (isu 22) |
| 15 (Tier B A3 tanpa SHA) | Sebahagian besar diatasi: A4 Tier B kini SHA-terikat; A3 di GPU SHA-terikat melalui Tier C run semula. `tier_b_full.json` kekal tanpa SHA (didedahkan) |
| 16 (`CODE_FILES` tidak lengkap; `main()` tidak fail-closed) | **Dibaiki:** digest pokok bagi semua `.py` yang dimuat naik (`modal_tier_b.py:28-42`; tiada fail bukan `.py` dalam direktori itu), dan `SystemExit` di `:136`, `:138`, `:300` |
| 17 (premis Lean) | **Sebahagian besar dibaiki:** `MetropolisKernel.lean` (Sonnet) dan `ScanInvariantMH.lean` (critic). Hanya premis Gibbs (kernel pustaka) yang tinggal |
| 18 (kos lama) | Dibaiki dalam `BENCHMARKS.md:51` dan `README.md:32` |
| 19 (MLflow) | Kekal didedahkan |
| 20 (tiada speedup GPU) | **Dibaiki oleh A4:** sampler 5.94 s lawan A3 CPU hot 20.45 s (3.4×) dan rujukan 81.5 s (13.7×), hot-lawan-hot, ladder dipisahkan. Had yang tinggal dalam isu 24-26 |
| 21 (Tier C 2 update) | Kekal (gate beku membenarkannya) |

Isu pusingan 8 (semua minor):

| # | Keparahan | Fail:baris | Isu | Bukti | Status |
|---|---|---|---|---|---|
| 22 | minor | `src/pt_cf_gpu_batch.py:106-109` | Batching boleh mengubah aritmetik dalam lorong (GEMV lawan GEMM berbatch). Bitwise hanya disahkan untuk chunk 48, T4 dan jax 0.12.0.1; ujian padding chunk 4 hanya di CPU | `tier_b_batch.json`, ujian | terbuka (had skop) |
| 23 | minor | `README.md:29` lawan `README.md:37` | Baris Tier C sekali lagi menyatakan gate beku "sebelum keputusan B/C dilihat", bercanggah dengan Pendedahan (1) | Teks | terbuka |
| 24 | minor | `README.md:31`, `APPROACHES.md:52` | Tiada penanda aras A4 di **CPU** bagi langkah 144 posterior hot, jadi sumbangan GPU berbanding batching tidak dapat dipisahkan (`tier_a_batch.json` hanya mempunyai masa kumpulan yang termasuk compile) | Artifak | terbuka |
| 25 | minor | `BENCHMARKS.md:40`, `README.md:31` | Satu larian setiap konfigurasi; masa sampler A4 hot berbeza 4.51 s (tanpa cache) lawan 5.94 s (dengan cache) untuk kod sampler yang sama (≈ 30%) tetapi dilaporkan sebagai satu nilai. Fasa "cold" bukan cold kerana struktur sudah dikompil dalam fasa identiti | `tier_b_batch*.json` | terbuka |
| 26 | minor | `BENCHMARKS.md:49`, `README.md:31` | Angka hujung-ke-hujung "≈ 200 s" bergantung pada masa ladder laptop "144 × 0.84 s" yang tiada artifak, dan membandingkan ladder bercache dengan ladder tanpa cache walaupun cache sah untuk mana-mana lengan | Tiada sumber dalam `results/` | terbuka |
| 27 | minor | `src/modal_tier_b.py:116`, `:120`, `:285-287` | Senarai hash per fail dibuang daripada artifak, dan digest pokok merangkumi fail tidak dijejak. Akibatnya, mengesahkan semula daripada commit memerlukan pokok kerja (critic berjaya membina semula, tetapi `d219edb6…` tidak dapat dihasilkan) | Pembinaan semula critic | terbuka |
| 28 | minor | `src/modal_tier_b.py:175`, `tests/test_pt_cf_gpu_batch.py:41` | `gpu_batch_posteriors` mengabaikan `budget_s` dan menetapkan `partial: False` secara tegar; ujian struktur campuran menggunakan `assertRaises(Exception)` yang luas | Kod | terbuka |
| 29 | minor | `README.md:32` | Kos konservatif 0.57 melepasi siling asal 0.50. Kenaikan kepada USD 5 dan masanya berbanding larian A4 tanpa cache (10:48) tidak dapat disahkan daripada repo. Invois Modal tidak disemak | Masa fail, BENCHMARKS | terbuka (didedahkan) |
| 30 | minor | `src/batch_harness.py`, `CRITIC.md` §1 | Gate beku menamakan `guarded_pt_cf`; Tier C A4 menggunakan `batch_harness.run_cases` (guard yang sama, kriteria bitwise yang sama). Sisihan kecil daripada pradaftar | Kod | terbuka (rekod) |
| 31 | minor | `theory/KernelComposition.lean`, `theory/MetropolisKernel.lean:67-73` | Premis Gibbs (THRML) tidak dibuktikan; lema padding tiada padanan kod; amaran nama deprecated | Lean | terbuka |

Potongan skor: ketepatan −0.10 (22, 14); Tier C −0.05 (21); Lean −0.10 (31, Gibbs) dan −0.05 (31, padding/amaran); ujian −0.05 (15), −0.05 (27), −0.05 (28); kelajuan −0.10 (24), −0.05 (25), −0.05 (26); rekod −0.05 (23), −0.05 (29), −0.05 (19).

Gate keras: Tier A 116/116 (A3 dan A4) ✔; Tier B jujur, 260/260 SHA-terikat (A4) ✔; Tier C Cabang 1 lulus (A3 dan A4, rekod lengkap, disahkan secara bebas) ✔; Lean 6/6 exit 0 tanpa `sorryAx` ✔; tiada blocker atau major ✔. **Markah 9.20 < 9.5.**

Kesimpulan pusingan: **PERLU PEMBAIKAN (minor sahaja)**. Jalan ke ≥ 9.5 (anggaran +0.35): betulkan isu 23, 26 dan 28; simpan senarai hash per fail; ukur A4 di CPU bagi langkah 144 posterior hot; dan ulang fasa P48 di GPU ≥ 3 kali untuk julat masa (kos kecil).

## Pusingan 9 (Opus 5.5): 2026-12-02, commit yang disemak d802c96 (baharu: 5b83264, d802c96), pendekatan A4 (A3 + batch `vmap`)

Penyemak: **Opus 5.5**. Saya menyemak kod dan artifak. Tiada Modal, GPU, cloud atau hardware dijalankan; hanya CPU dan kunci `pw4_*`.

**Semakan sendiri (fakta terukur):**
- Ujian unit (5 modul): **12/12 OK** (78.9 s). Ujian struktur campuran kini `assertRaisesRegex(ValueError, ...)`.
- **Tier B A4, run lima ulangan** (`tier_b_batch.json`): identiti 116/116 dan 5 × 144/144. Saya membandingkan semula setiap hash dengan `cpu_ref_index.json`/`cpu_bench.json`: semuanya sama dan finite. Tesla T4, jax 0.12.0.1. Digest pokok `60ee6dce…` (312 fail) sepadan; senarai hash per fail kini disimpan, dan **semua 312 hash sama dengan pokok kerja semasa**, jadi kod yang dijalankan di GPU = HEAD. Masa sampler 4.31–4.34 s, ladder bercache 6.08–6.21 s.
- **Tier A A4 dengan harness semasa** (critic, CPU, `batch_harness.py` `1a7d1009…`): **116/116** bitwise terhadap rujukan yang disimpan, `partial=False` (439 s). Ini perlu kerana `tier_a_batch.json` (10:55) dihasilkan sebelum `batch_harness.py` berubah (11:28), dan pemandu `tier_a_batch.py` kini rosak (isu 32).
- `cpu_bench_a4.json`: sampler A4 di CPU 36.4 s (cold), 20.4 s dan 16.5 s; ladder tanpa cache 141.45 s; hujung-ke-hujung rasmi 81.47 + 141.45 = 222.9 s. Semuanya sepadan dengan README/BENCHMARKS.
- Kos: 0.573 + 0.047 = 0.62 konservatif (nominal ≈ 0.42), sepadan dengan artifak. Siling USD 5 dipetik daripada mesej sembang pengguna; ia didedahkan dan tidak boleh disahkan daripada repo.
- `README.md:29` kini konsisten dengan Pendedahan `README.md:37`.
- `run_cases` (`batch_harness.py:53-79`) mengembalikan bendera `partial`. `gpu_batch_posteriors` hanya memulangkan baris yang siap dan `partial` sebenar (`modal_tier_b.py:167-175`), dan `tier_c` gagal tertutup jika separa. `gpu_job_batch` menggugurkan fasa separa, dan `batch()` gagal tertutup jika ada fasa yang digugurkan.
- **Lean:** `GibbsKernel.lean` (Sonnet) exit 0, aksiom standard. Critic menambah **`ScanStepFull.lean`** (exit 0, `[propext, Classical.choice, Quot.sound]`, tiada `sorryAx`). Ia menggugurkan premis `hG`: satu langkah penuh, iaitu senarai kemas kini blok heat-bath diikuti senarai gerakan CF/swap Metropolis dengan ambang kod `exp(min 0 δ)` dan δ = beza log-weight penuh, mengekalkan `π = exp ∘ lw` (`full_step_invariant`). Lapan fail Lean, semuanya exit 0.

Skor **9.40/10** (+0.20): ketepatan 2.90/3, Tier C 1.95/2, Lean 1.40/1.5, ujian 1.35/1.5, kelajuan 0.90/1, rekod 0.90/1. **Belum mencapai 9.5.** Semua gate keras lulus dan tiada isu blocker atau major.

Status isu pusingan 8:

| # | Status disahkan |
|---|---|
| 22 (aritmetik batch, skop) | Kekal minor (had skop) |
| 23 (`README.md:29`) | **Dibaiki** |
| 24 (tiada A4 CPU) | **Dibaiki:** `cpu_bench_a4.json`, 3 ulangan |
| 25 (satu larian; "cold" bukan cold) | **Dibaiki:** 5 ulangan dalam satu job, julat antara job dilaporkan; fasa dinamakan semula `bench_1..5` |
| 26 (hujung-ke-hujung tanpa sumber) | **Dibaiki:** 81.5 + 141.5 = 223 s, kedua-duanya bersumberkan artifak |
| 27 (hash per fail dibuang) | **Dibaiki:** disimpan; critic mengesahkan 312/312 sama dengan pokok semasa |
| 28 (bajet/`partial`; `assertRaises` luas) | **Dibaiki** |
| 29 (siling USD 5) | Didedahkan dengan petikan sembang dan kronologi; tidak boleh disahkan daripada repo (kekal minor) |
| 30 (gate menamakan `guarded_pt_cf`) | Kekal minor (rekod) |
| 31 (premis Gibbs) | **Dibaiki pada tahap algoritma:** `GibbsKernel.lean` + `ScanStepFull.lean` |

Isu pusingan 9 (semua minor):

| # | Keparahan | Fail:baris | Isu | Bukti | Status |
|---|---|---|---|---|---|
| 32 | minor | `src/tier_a_batch.py:31-33`, `:44`, `:48` | Regresi: `elapsed = time.monotonic() - t0` diletakkan selepas `raise` dalam blok `if partial:`, jadi kod itu tidak pernah dicapai, dan laluan biasa akan gagal dengan `NameError` di baris 44. Pemandu Tier A A4 kini tidak boleh dijalankan. Kegagalannya tertutup (crash, bukan lulus palsu), dan artifak rekod `tier_a_batch.json` datang daripada harness lama | Kod; mtime 10:55 < 11:28; critic menjalankan Tier A A4 semasa secara berasingan: 116/116 | terbuka |
| 33 | minor | `README.md:31`, `BENCHMARKS.md` (tafsiran pusingan 8) | "≈ 3.8–4.7× berbanding A4/A3 di CPU" hanya menggunakan job GPU terbaik (4.3 s). Dengan julat antara job 4.3–5.9 s, nisbahnya ≈ 2.8–4.8×. Ayat "batching sahaja di CPU tiada kelebihan" juga longgar, kerana A4 CPU 16.5–20.4 s lawan A3 20.45 s (sehingga 1.24×) | `cpu_bench_a4.json`, `tier_b_batch*.json` | terbuka |
| 34 | minor | `src/bench_a4_cpu.py:29-31` | Penanda aras A4 CPU tidak menyemak bahawa output bitwise sama dengan rujukan (masa sahaja) | Kod | terbuka |
| 35 | minor | `theory/CFResidual.lean`, `theory/SwapAndPadding.lean`, `theory/ScanStepFull.lean` | Premis `hdiff` (δ logical = δ penuh) dibekalkan oleh lema residual dalam fail berasingan dan tidak digabungkan secara rasmi dalam satu teorem; lema padding tiada padanan kod; amaran nama deprecated | Lean | terbuka |

Isu minor yang kekal: 14/22 (kesamaan peringkat keputusan; satu GPU dan versi; chunk 48), 21 (Tier C bagi 2 update), 29 (siling dan invois), 30 (nama entri dalam gate), 19 (MLflow, didedahkan).

Potongan skor: ketepatan −0.10 (14/22); Tier C −0.05 (21); Lean −0.05 (35, gabungan `hdiff`) dan −0.05 (35, padding/amaran); ujian −0.10 (32) dan −0.05 (34); kelajuan −0.05 (33) dan −0.05 (mesin berbeza, tidak terkawal); rekod −0.05 (29) dan −0.05 (19).

Gate keras: Tier A 116/116 (A3; A4 dengan harness semasa, disahkan critic) ✔; Tier B jujur, SHA-terikat, 116/116 + 5 × 144/144 ✔; Tier C Cabang 1 lulus (A3 dan A4) ✔; Lean 8/8 exit 0 tanpa `sorryAx` ✔; tiada blocker atau major ✔. **Markah 9.40 < 9.5.**

Kesimpulan pusingan: **PERLU PEMBAIKAN (minor sahaja)**. Pembaikan yang disyorkan untuk mencapai ≥ 9.5, semuanya tanpa GPU: baiki `tier_a_batch.py:33` dan jalankan semula `tier_a_batch.json` dengan harness semasa (+0.10); laporkan nisbah kelajuan sebagai julat penuh 2.8–4.8× dan betulkan ayat batching (+0.05); tambah semakan hash dalam `bench_a4_cpu.py` (+0.05).

## Pusingan 10 (Opus 5.5): 2026-12-02, commit yang disemak 863eeaa (baharu: 2d65b5f, 863eeaa), pendekatan A4

Penyemak: **Opus 5.5**. Saya menyemak kod dan artifak. Tiada Modal, GPU, cloud atau hardware dijalankan; hanya CPU dan kunci `pw4_*`.

**Semakan sendiri (fakta terukur):**
- Ujian unit (6 modul, termasuk `test_batch_harness` yang baharu): **14/14 OK** (170 s). Ujian `test_tier_a_batch_smoke_path` menulis semula `results/tier_a_batch_limit.json`; critic menyimpan dan memulihkan fail itu, jadi pokok kerja kekal bersih.
- `tier_a_batch.py:33-37`: `elapsed` kini dikira sebelum semakan `partial`, jadi regresi `NameError` sudah dibaiki. Mod `limit` tidak pernah lulus (`valid` palsu).
- `tier_a_batch.json` (12:02:36, selepas `batch_harness.py` 11:28 dan `tier_a_batch.py` 11:52): **116/116**, `valid`, `pass`, elapsed 401 s. Hash output 116/116 = `cpu_ref_index.json`, dan semua lima hash calon sama dengan fail semasa. Ini sepadan dengan pengesahan bebas critic pada pusingan 9.
- `cpu_bench_a4_run1.json` bait-sama dengan `cpu_bench_a4.json` pada d802c96 (SHA-256 `6edea38a…`). Sesi 2 (`cpu_bench_a4.json`): setiap ulangan `all_144_equal=true` (semakan cap jari terhadap rujukan, `bench_a4_cpu.py:28-35`); sampler 53.9 (cold), 27.95 dan 27.19 s; ladder tanpa cache 177.5 s.
- `README.md:31`: julat ≈ 2.8–6.5× betul dari segi aritmetik (16.5/5.9 = 2.8; 27.9/4.3 = 6.5). Ayat batching kini menyatakan "tidak konsisten", dan sesi 1 dan 2 disebut berasingan.

Skor **9.50/10** (+0.10): ketepatan 2.90/3, Tier C 1.95/2, Lean 1.40/1.5, ujian 1.45/1.5, kelajuan 0.95/1, rekod 0.85/1.

Status isu pusingan 9:

| # | Status disahkan |
|---|---|
| 32 (regresi `tier_a_batch.py`) | **Dibaiki:** kod, ujian asap dan artifak 116/116 dengan harness semasa |
| 33 (nisbah hanya pasangan terbaik) | **Dibaiki:** julat penuh 2.8–6.5× dan ayat batching dibetulkan |
| 34 (tiada semakan hash dalam penanda aras CPU) | **Dibaiki** untuk sesi 2 (`all_144_equal=true`); sesi 1 tanpa semakan dan didedahkan |
| 35 (gabungan `hdiff`; padding/amaran Lean) | Kekal minor |

Isu pusingan 10 (minor):

| # | Keparahan | Fail:baris | Isu | Bukti | Status |
|---|---|---|---|---|---|
| 36 | minor | `README.md:31` | Angka sesi 1 (A4 CPU 16.5–20.4 s, 3 ulangan) dipetik dengan rujukan `results/cpu_bench_a4.json`, tetapi fail itu kini sesi 2 (27.2–27.9 s); angka sesi 1 berada dalam `cpu_bench_a4_run1.json` | Artifak | terbuka |
| 37 | minor | `tests/test_batch_harness.py:25-27` | Ujian unit menulis semula artifak yang dijejak (`results/tier_a_batch_limit.json`), jadi setiap larian ujian mengubah pokok kerja | Kod | terbuka |

Isu minor yang kekal: 14/22 (kesamaan peringkat keputusan; satu GPU dan versi; chunk 48), 21 (Tier C bagi 2 update), 29 (siling USD 5 dan invois tidak boleh disahkan daripada repo), 30 (nama entri dalam gate), 19 (MLflow, didedahkan), 35 (Lean), dan mesin CPU/GPU berbeza serta tidak terkawal.

Potongan skor: ketepatan −0.10 (14/22); Tier C −0.05 (21); Lean −0.05 (35, `hdiff`) dan −0.05 (35, padding/amaran); ujian −0.05 (37); kelajuan −0.05 (mesin berbeza, beban laptop berubah antara sesi); rekod −0.05 (36), −0.05 (29) dan −0.05 (19).

Gate keras: Tier A 116/116 (A3 dan A4, artifak semasa) ✔; Tier B jujur dan SHA-terikat (116/116 + 5 × 144/144) ✔; Tier C Cabang 1 lulus (A3 dan A4) ✔; Lean 8/8 exit 0 tanpa `sorryAx` ✔; tiada blocker atau major ✔. **Markah 9.50 ≥ 9.5.**

Kesimpulan pusingan: kriteria pengguna (skor ≥ 9.5, semua gate keras lulus, tiada blocker atau major) **dipenuhi**. Mengikut templat log ini, kesimpulan formal ialah **PERLU PEMBAIKAN (minor sahaja)**, kerana isu minor 36 dan 37 serta had skop masih terbuka. Ini bukan "LULUS: tiada isu terbuka". Isu 36 dan 37 boleh dibaiki dalam dokumen dan ujian tanpa GPU.
