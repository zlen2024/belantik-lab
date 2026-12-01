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
