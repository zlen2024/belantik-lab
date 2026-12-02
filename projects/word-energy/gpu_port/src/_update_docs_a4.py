"""One-off docs updater for A4 (kept for provenance of the numbers written to README/APPROACHES/BENCHMARKS)."""
import pathlib

R = pathlib.Path(__file__).resolve().parents[1]
s = (R/'README.md').read_text(encoding='utf-8')
a = s.index('## Keputusan semasa'); b = s.index('**Pendedahan:**')
status = """## Keputusan semasa (dikemas kini 2 Disember 2026, selepas pusingan Opus 7 dan A4)

| Perkara | Nilai |
|---|---|
| Sampler rasmi untuk eksperimen | `fast_pt.pt_cf_cached` (P47/P48). **Belum diganti**; penggantian memerlukan Pindaan baharu yang diluluskan pengguna |
| Versi terkini | **A4** = A3 (`pt_cf_gpu.py`, SHA-256 `bf15bc93976d483a…`, tidak berubah) + `pt_cf_gpu_batch.py`: banyak posterior dengan struktur sama dalam satu scan yang di-`vmap`; tape RNG setiap posterior kekal dijana daripada generator posterior itu sendiri dalam urutan rujukan. Pintu masuk dengan guard: `batch_harness.run_cases` (guard swap + guard residual CF) |
| "Identical" bermaksud | **Output sampler** (x, L, kadar swap, kadar CF) **bitwise sama** dengan rujukan pada kes yang diuji, bukan aritmetik sama (log-weight XLA berbeza daripada NumPy pada tahap ulp pada 68–78% penilaian; keputusan Metropolis/Bernoulli tidak berubah; `theory/DecisionAgreement.lean`). Tidak dibuktikan untuk GPU lain, versi JAX lain, rantai lebih panjang atau latihan panjang |
| Tier A (CPU, bitwise) | **116/116** untuk A3 (`results/tier_a_guarded.json`) dan untuk A4 (`results/tier_a_batch.json`, guard dan cache ladder, chunk 48 dengan padding); fixture swap gadget penuh pada 54 ladder: beza maks 1.0e-14 |
| Tier B (GPU Modal T4) | A3 (tanpa SHA direkod): 260/260 bitwise. **A4: 260/260 bitwise** (116 identiti + 144 posterior satu langkah P48, dua kali: cold dan hot), Tesla T4, jax/jaxlib 0.12.0.1, CUDA runtime 12.9.79, **SHA digest pokok kod (310 fail .py) sepadan** (`results/tier_b_batch.json`) |
| Tier C (model tidak kalah) | Gate dibekukan dan di-commit dalam `f6ed832` sebelum keputusan B/C dilihat. **Cabang 1 (smoke 288 posterior) lulus untuk A3 (`tier_c_smoke.json`) dan untuk A4 (`tier_c_smoke_a4.json`)**: 288/288 output bitwise sama, 576 rekod, hash θ dan semakan finite per seed per langkah, θ selepas 2 update bitwise sama untuk 3 seed, SHA kod GPU = lokal, Tesla T4. Sama-secara-binaan bersyarat, bukan ujian non-inferiority populasi |
| Lean | `KernelComposition`, `SwapAndPadding`, `DecisionAgreement`, `CFResidual`, dan **`MetropolisKernel.lean`** (baharu: kernel Metropolis dengan cadangan involusi stokastik, memenuhi detailed balance dan mengekalkan π pada ruang terhingga; meliputi CF dan swap pada tahap algoritma). Semua exit 0, aksiom standard. Tidak dibuktikan: kod JAX/GPU melaksanakan kernel itu, invarians sapuan Gibbs (kernel pustaka), float, mixing atau prestasi model |
| Kelajuan (jujur) | Satu langkah 144 posterior M3: **sampler** A4 di GPU T4 = **5.9 s** (hot) lawan sampler rasmi CPU 81.5 s (**13.7×**), A3 CPU hot 20.45 s (3.4×) dan A3 GPU tanpa batch 21.5 s (3.6×). Pembinaan ladder di host (`R.classical` dikira semula tiap posterior) ialah kos berasingan yang sama untuk semua lengan: 98 s di Modal tanpa cache, **7.6 s dengan cache memo** (ladder bitwise sama; `tests/test_ladder_cache.py`). Satu langkah hujung-ke-hujung A4 di GPU ≈ 13.5 s, berbanding ≈ 200 s untuk saluran rasmi (sampler 81.5 + ladder ~121 s di laptop; mesin berbeza). Kelebihan sebenar GPU datang daripada batching merentas posterior, bukan daripada GPU semata-mata |
| Kos GPU kumulatif | Konservatif berasaskan masa fungsi ≈ **USD 0.57** (≈ 0.62 dengan permulaan kontena), nominal ≈ 0.39. Siling pengguna dinaikkan kepada **USD 5** (2 Disember 2026); invois Modal tidak disemak |
| Verdict critic | Lihat `CRITIC.md` §6 dan `ASTRA_REVIEW_LOG.md` (pusingan Opus 5.5) |

Trend markah: Astra 2.40 → 3.35 → 5.45 → 5.75 → 5.95 (pusingan 1–5); Opus 5.5: pusingan 6 = 7.30, pusingan 7 = **8.85**; pusingan 8 direkod dalam `ASTRA_REVIEW_LOG.md`.

"""
s = s[:a] + status + s[b:]
s = s.replace("dan membenarkan Modal GPU (≤ USD 0.50, Modal sahaja) dan commit `gpu_port/` sahaja (tiada push).", "membenarkan Modal GPU (Modal sahaja; siling asal USD 0.50, dinaikkan kepada **USD 5**) dan commit `gpu_port/` sahaja (tiada push).")
(R/'README.md').write_text(s, encoding='utf-8')

ap = (R/'APPROACHES.md').read_text(encoding='utf-8')
ap += """

## A4: scan batch (vmap) merentas posterior + cache ladder [status: calon semasa untuk GPU]

Tarikh 2 Disember 2026; `src/pt_cf_gpu_batch.py` (SHA-256 dalam `results/tier_a_batch.json`), harness `src/batch_harness.py`. Idea (daripada profil dan ukuran sendiri): masa A3 ialah scan peranti untuk satu posterior (100–313 ms di CPU, host ~10 ms), jadi GPU tidak membantu satu posterior pada satu masa. A4 menyediakan setiap posterior secara berasingan (kunci, hinton_init, tape NumPy daripada generator posterior itu sendiri, urutan rujukan), menyusunnya pada paksi baharu dan menjalankan satu `vmap` bagi scan A3 yang sama; chunk 48 diisi dengan item terakhir (dibuang) supaya setiap struktur dikompil sekali. Ladder: `cached_classical()` memo-kan `R.classical(p)` (fungsi tulen parameter) dan ladder dibuktikan bitwise sama.

Kesan pada urutan kunci RNG: tiada. Tier A: 116/116 (CPU). Tier B (GPU): 260/260 bitwise, SHA pokok kod sepadan. Tier C smoke: 288/288. Sebab diterima: bitwise pada semua kes yang diuji dan kelajuan sampler 13.7x (lawan rujukan) dan 3.4x (lawan A3 CPU) pada satu langkah P48. Had: bitwise pada tahap output bukan aritmetik; batch mesti seragam (k, warm, n, mod CF) dan diisi padding; GPU lain atau versi lain tidak diuji.
"""
(R/'APPROACHES.md').write_text(ap, encoding='utf-8')

bm = (R/'BENCHMARKS.md').read_text(encoding='utf-8')
bm += """

## A4 batch pada GPU T4 (2 Disember 2026)

Sumber: `results/tier_b_batch.json` (dengan cache ladder; larian tanpa cache disimpan sebagai `tier_b_batch_nocache.json`). `candidate_s` = masa `pt_cf_gpu_batch` (persediaan per posterior, tape, scan, finalisasi); `ladder_s` = pembinaan ladder di host (kos berasingan, sama untuk semua lengan).

| Fasa | Kes | candidate_s | ladder_s | Catatan |
|---|---|---|---|---|
| Identiti (116 kes, 58 θ berbeza) | 116 | 59.8 | 55.3 | termasuk 4 kompilasi batch (k = 1, 2; M3, R) |
| Langkah P48, cold | 144 | 6.01 | 7.7 | 3 θ sahaja, jadi cache ladder berkesan |
| **Langkah P48, hot** | 144 | **5.94** | **7.6** | 98.0 s ladder tanpa cache (`tier_b_batch_nocache.json`) |

| Lengan (satu langkah 144 posterior, M3) | Sampler (s) | Nisbah sampler lawan rujukan |
|---|---|---|
| Rujukan CPU `pt_cf_cached` (laptop, bersiri) | 81.5 | 1x |
| A3 CPU (laptop, hot) | 20.45 | 4.0x |
| A3 GPU T4 (tanpa batch, hot) | 21.46 | 3.8x |
| **A4 GPU T4 (batch, hot)** | **5.94** | **13.7x** |

Hujung-ke-hujung (sampler + ladder): A4 GPU ≈ 5.9 + 7.6 = 13.5 s; saluran rasmi di laptop ≈ 81.5 + ~121 (ladder tanpa cache, 144 × 0.84 s) ≈ 200 s. Mesin berbeza (T4 2 teras lawan laptop), jadi angka ini ialah gambaran, bukan perbandingan terkawal. Tier C A4: dua panggilan GPU 38.9 s dan 47.0 s.

Kos GPU (konservatif berasaskan masa fungsi; nominal dalam kurungan): ujian asap 0.009; Tier B A2 0.158 (0.109); Tier B A3 0.082 (0.057); Tier C A3 run1 0.085, run semula 0.077; Tier B A4 pertama 0.096, kedua 0.042 (0.029); Tier C A4 0.024. **Jumlah ≈ 0.57 konservatif (≈ 0.62 dengan permulaan kontena), ≈ 0.39 nominal**, di bawah siling USD 5.
"""
(R/'BENCHMARKS.md').write_text(bm, encoding='utf-8')
print('docs updated')
