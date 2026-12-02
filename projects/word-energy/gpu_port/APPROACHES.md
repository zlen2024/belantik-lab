# Log pendekatan port GPU

Satu entri bagi setiap pendekatan. Entri lama **jangan dipadam**; tandakan status sahaja.

Templat:

```
## A<n>: <nama ringkas>   [status: dicuba / ditolak / diterima / digantikan oleh A<m>]
Tarikh, commit:
Idea:
Perubahan berbanding pt_cf_cached:
Kesan pada urutan kunci RNG:
Keputusan Tier A (bitwise CPU):
Keputusan Tier B (GPU):
Masa (rujuk BENCHMARKS.md):
Isu Astra (rujuk ASTRA_REVIEW_LOG.md):
Sebab diterima / ditolak:
```

---

## A1: JAX scan + host random tape [status: digantikan oleh A2 dalam pembangunan]

Tarikh: 2026-12-01; candidate hash `c685e54a66374e13f7575df279230d8d08e4ff565e58af96531cfcfeaeab428f` sebelum perubahan susulan. Idea: prajana NumPy CF/swap dalam urutan asal, kemudian jalankan Gibbs → CF → swap melalui `lax.scan`. RNG JAX displit mengikut urutan sampler rasmi. Tier A: belum lulus atau gagal; ujian parity sintetik dihentikan semasa kompilasi selepas ~2–3 min untuk mengelakkan gangguan pada mesin yang dikongsi. Ujian alias RNG sahaja lulus, tetapi penolakan alias itu sendiri menyempitkan antara muka. Tier B/C tidak dijalankan. Astra pusingan 1: **2.40/10**, enam isu dalam `ASTRA_REVIEW_LOG.md`; JIT semula setiap posterior dan nonfinite antara blocker/major. Belum diukur speedup.

## A2: cache scan mengikut struktur [status: digantikan oleh A3; 116/116 bitwise CPU dan 260/260 bitwise GPU tetapi tiada speedup GPU]

Parameter/bias/tape ialah input dinamik, dengan cache kompilasi dan sokongan RNG alias menurut urutan kod. Astra semak SHA-256 `ea3d54963e45f086ce409b4a8d5dde1944f921afc0c977e1cc4444dfd5cab62e` dan memberi **3.35/10**; ujian input nonfinite lulus 1/1. Tiada bukti parity, kelajuan, Tier B atau Tier C. `ASTRA_REVIEW_LOG.md` merekod blocker.

Susulan semakan: ujian sintetik A2 `SyntheticParity.test_aliased_generators` lulus (1 ujian, 204.232 s); ujian pertukaran struktur A/B/A, k=1/k=2 dan CF off juga lulus (118.692 s). Ini bukti terhad untuk fixture CPU, bukan pengganti 116 kes atau ujian GPU. Pengawal perbandingan bukan finite/dtype/signed-zero juga lulus. Lean komposisi invariant lulus secara bersyarat; butir dan aksiom dalam `CRITIC.md`. Tier A berjalan dan log kemajuannya ditulis sebagai `pass=false` selepas setiap kes untuk kekal fail-closed jika proses terganggu. Semua perubahan susulan belum disemak semula oleh Astra.

Harness dikemas kini dengan diagnosis byte/indeks mismatch dan fingerprint output selepas proses Tier A bermula; proses sedia ada menggunakan versi harness yang telah dimuat tanpa tambahan ini. Ini tidak mengubah calon sampler atau aturan lulus; jika ada mismatch, ulang kes tersebut dengan harness baharu untuk menyiasatnya. Fingerprint sahaja tidak menunjukkan lokasi mismatch atau menggantikan fixture GPU. Dua ujian pengawal dan lokasi mismatch lulus.

Keputusan akhir CPU 2026-12-02: `results/tier_a.json` lengkap, `valid=true`, `equal=116`, `pass=true`, proses exit 0; oracle maksimum `2.4424906541753444e-15`. Hash calon sama dengan versi A2 yang dinyatakan. Ini tidak merangkumi GPU, latihan atau semakan Astra susulan. Proses lama tidak menyimpan fingerprint bagi 116 kes, maka keputusan ini sahaja tidak menyediakan fingerprint CPU untuk dibandingkan secara offline dengan GPU.

Susulan kritik pusingan 3: `src/swap_guard.py` membandingkan secara tepat koefisien residual tenaga gadget tolak logical merentas rung; `src/guarded_sampler.py` menolak ladder sebelum memanggil sampler jika syarat gagal. `python -m unittest gpu_port.tests.test_swap_guard gpu_port.tests.test_tier_a_guard -v` lulus 4 ujian, termasuk ladder toy k=1/k=2, perubahan coupling auxiliary dan wrapper yang tidak memanggil sampler apabila input invalid. Guard/wrapper ini tidak disertakan dalam 116 panggilan yang sudah selesai, tidak membuktikan pelaksanaan swap dan belum diintegrasikan ke latihan.


## A3: tape kunci dijana pada peranti [status: calon semasa]

Tarikh 2 Disember 2026; candidate SHA-256 `bf15bc93976d483a…` (`src/pt_cf_gpu.py`). Idea: profil menunjukkan ~44% masa sampler (kes R) ialah 12,000 panggilan `jax.random.split` dari host. A3 menjana keseluruhan tape kunci `(langkah, rung, rantai)` dengan satu `lax.scan` yang mengulang rantai pecahan rujukan (`key, kr = split(key); keys = split(kr, chains)`), jadi threefry deterministik memberi kunci sama. Perubahan lain: scatter kaunter dengan `dtype=int32` (menghapuskan FutureWarning). Aliran NumPy swap/CF tidak berubah.

Kesan pada urutan kunci RNG: tiada (rantai pecahan sama, hanya dijalankan pada peranti). Tier A: 116/116 bitwise (CPU) terhadap rujukan yang disimpan, melalui `guarded_pt_cf`. Tier B: 260/260 bitwise pada Tesla T4. Masa: lihat `BENCHMARKS.md`. Sebab diterima: bitwise pada semua kes yang diuji. Speedup 3.7× berbanding sampler rasmi datang daripada algoritma A3 (tape kunci pada peranti) dan juga diperoleh di CPU (5.5× M3, 5.8× R pada median); GPU T4 sendiri hot-lawan-hot 0.95× berbanding A3 CPU, jadi A3 tidak memberi kelebihan GPU. Pusingan 6 Opus: 7.30; pembaikan dalam `0cfc1a6` (guard CF, rekod SHA/finite, pengulangan Tier C).

Tidak dicuba (hipotesis, belum diuji): `vmap` merentas posterior dengan tape setiap posterior dibatch (Opus: tape boleh dibatch tanpa mengubah aliran RNG; ini laluan paling jelas untuk speedup GPU sebenar tetapi tidak dibuktikan sama ada ia kekal bitwise); RNG peranti penuh akan memecahkan identiti aliran NumPy dan dikecualikan.


## A4: scan batch (vmap) merentas posterior + cache ladder [status: calon semasa untuk GPU]

Tarikh 2 Disember 2026; `src/pt_cf_gpu_batch.py` (SHA-256 dalam `results/tier_a_batch.json`), harness `src/batch_harness.py`. Idea (daripada profil dan ukuran sendiri): masa A3 ialah scan peranti untuk satu posterior (100–313 ms di CPU, host ~10 ms), jadi GPU tidak membantu satu posterior pada satu masa. A4 menyediakan setiap posterior secara berasingan (kunci, hinton_init, tape NumPy daripada generator posterior itu sendiri, urutan rujukan), menyusunnya pada paksi baharu dan menjalankan satu `vmap` bagi scan A3 yang sama; chunk 48 diisi dengan item terakhir (dibuang) supaya setiap struktur dikompil sekali. Ladder: `cached_classical()` memo-kan `R.classical(p)` (fungsi tulen parameter) dan ladder dibuktikan bitwise sama.

Kesan pada urutan kunci RNG: tiada. Tier A: 116/116 (CPU). Tier B (GPU): 260/260 bitwise, SHA pokok kod sepadan. Tier C smoke: 288/288. Sebab diterima: bitwise pada semua kes yang diuji dan kelajuan sampler 13.7x (lawan rujukan) dan 3.4x (lawan A3 CPU) pada satu langkah P48. Had: bitwise pada tahap output bukan aritmetik; batch mesti seragam (k, warm, n, mod CF) dan diisi padding; GPU lain atau versi lain tidak diuji.
