# GPU port: sampler PT+CF untuk IB2 (keputusan bitwise sama dengan sampler P48 pada fixture yang diuji)

Status: **pembangunan; belum layak digunakan untuk G4.** Dicipta 2026-12-01.

**Pemilik:**
- **Terra (GPT-6.1):** pelaksanaan.
- **Astra (GPT-6.2, HIGH):** semakan berulang.

Folder ini ialah **satu-satunya rekod** kerja port GPU. Jika ada keraguan tentang versi mana yang perlu diikut, rujuk bahagian "Keputusan semasa" di bawah.

## Matlamat

Sampler `pt_cf_gpu` yang:
1. **Tier A (wajib):** di CPU, **bitwise sama** dengan `fast_pt.pt_cf_cached` (sampler P48) pada x, L, kadar swap dan kadar penerimaan CF, dengan kunci yang sama.
2. **Tier B:** di GPU, sama ada bitwise dengan Tier A, atau (jika float GPU berbeza) setara secara statistik berbanding oracle tepat, dengan gate dipradaftar.
3. Jauh lebih laju untuk satu langkah latihan (144 posterior), dengan speedup diukur.
4. **Tier C (tidak kalah pada tahap model):** latihan dengan sampler GPU tidak lebih buruk daripada latihan dengan sampler CPU (P48), dengan margin non-inferiority yang dipradaftar.
5. **Lean:** setiap tuntutan matematik pada kernel baru (swap dalam JAX, CF, komposisi) disemak dalam Lean 4. Had Lean dinyatakan secara jelas.

## Keputusan semasa (dikemas kini 2 Disember 2026, selepas pusingan Opus 7 dan A4)

| Perkara | Nilai |
|---|---|
| Sampler rasmi untuk eksperimen | `fast_pt.pt_cf_cached` (P47/P48). **Belum diganti**; penggantian memerlukan Pindaan baharu yang diluluskan pengguna |
| Versi terkini | **A4** = A3 (`pt_cf_gpu.py`, SHA-256 `bf15bc93976d483a…`, tidak berubah) + `pt_cf_gpu_batch.py`: banyak posterior dengan struktur sama dalam satu scan yang di-`vmap`; tape RNG setiap posterior kekal dijana daripada generator posterior itu sendiri dalam urutan rujukan. Pintu masuk dengan guard: `batch_harness.run_cases` (guard swap + guard residual CF) |
| "Identical" bermaksud | **Output sampler** (x, L, kadar swap, kadar CF) **bitwise sama** dengan rujukan pada kes yang diuji, bukan aritmetik sama (log-weight XLA berbeza daripada NumPy pada tahap ulp pada 68–78% penilaian; keputusan Metropolis/Bernoulli tidak berubah; `theory/DecisionAgreement.lean`). Tidak dibuktikan untuk GPU lain, versi JAX lain, rantai lebih panjang atau latihan panjang |
| Tier A (CPU, bitwise) | **116/116** untuk A3 (`results/tier_a_guarded.json`) dan untuk A4 (`results/tier_a_batch.json`, guard dan cache ladder, chunk 48 dengan padding); fixture swap gadget penuh pada 54 ladder: beza maks 1.0e-14 |
| Tier B (GPU Modal T4) | A3 (tanpa SHA direkod): 260/260 bitwise. **A4: 260/260 bitwise** (116 identiti + 144 posterior satu langkah P48, dua kali: cold dan hot), Tesla T4, jax/jaxlib 0.12.0.1, CUDA runtime 12.9.79, **SHA digest pokok kod (310 fail .py) sepadan** (`results/tier_b_batch.json`) |
| Tier C (model tidak kalah) | Gate dibekukan dan di-commit dalam `f6ed832` sebelum keputusan Tier B penuh dan Tier C dilihat (ujian asap Tier B 4/4 sudah dilihat; lihat Pendedahan). **Cabang 1 (smoke 288 posterior) lulus untuk A3 (`tier_c_smoke.json`) dan untuk A4 (`tier_c_smoke_a4.json`)**: 288/288 output bitwise sama, 576 rekod, hash θ dan semakan finite per seed per langkah, θ selepas 2 update bitwise sama untuk 3 seed, SHA kod GPU = lokal, Tesla T4. Sama-secara-binaan bersyarat, bukan ujian non-inferiority populasi |
| Lean | `KernelComposition`, `SwapAndPadding`, `DecisionAgreement`, `CFResidual`, dan **`MetropolisKernel.lean`** (baharu: kernel Metropolis dengan cadangan involusi stokastik, memenuhi detailed balance dan mengekalkan π pada ruang terhingga; meliputi CF dan swap pada tahap algoritma). Semua exit 0, aksiom standard. Tidak dibuktikan: kod JAX/GPU melaksanakan kernel itu, invarians sapuan Gibbs (kernel pustaka), float, mixing atau prestasi model |
| Kelajuan (jujur) | Satu langkah 144 posterior M3: **sampler** A4 di GPU T4 = **5.9 s** (hot) lawan sampler rasmi CPU 81.5 s (**13.7×**), A3 CPU hot 20.45 s (3.4×) dan A3 GPU tanpa batch 21.5 s (3.6×). Pembinaan ladder di host (`R.classical` dikira semula tiap posterior) ialah kos berasingan yang sama untuk semua lengan: 98 s di Modal tanpa cache, **7.6 s dengan cache memo** (ladder bitwise sama; `tests/test_ladder_cache.py`). Satu langkah hujung-ke-hujung A4 di GPU ≈ 13.5 s, berbanding ≈ 200 s untuk saluran rasmi (sampler 81.5 + ladder ~121 s di laptop; mesin berbeza). Kelebihan sebenar GPU datang daripada batching merentas posterior, bukan daripada GPU semata-mata |
| Kos GPU kumulatif | Konservatif berasaskan masa fungsi ≈ **USD 0.57** (≈ 0.62 dengan permulaan kontena), nominal ≈ 0.39. Siling pengguna dinaikkan kepada **USD 5** (2 Disember 2026); invois Modal tidak disemak |
| Verdict critic | Lihat `CRITIC.md` §6 dan `ASTRA_REVIEW_LOG.md` (pusingan Opus 5.5) |

Trend markah: Astra 2.40 → 3.35 → 5.45 → 5.75 → 5.95 (pusingan 1–5); Opus 5.5: pusingan 6 = 7.30, pusingan 7 = **8.85**; pusingan 8 direkod dalam `ASTRA_REVIEW_LOG.md`.

**Pendedahan:** (1) Ujian asap Tier B (4/4 bitwise) selesai sebelum gate Tier C di-commit (`f6ed832`); gate ialah draf `a769e2a` yang dimuktamadkan tanpa melihat keputusan Tier B penuh/Tier C. (2) MLflow tidak digunakan untuk port ini: arahan pengguna menyatakan `gpu_port/` ialah satu-satunya rekod dan tiada perubahan MLflow; ini satu sisihan sedar daripada AGENT.md. (3) Tiada penggantian sampler P48/G4 dibuat.

Pengguna menukar sasaran skor minimum kepada **9.5/10** (2 Disember 2026) membenarkan Modal GPU (Modal sahaja; siling asal USD 0.50, dinaikkan kepada **USD 5**) dan commit `gpu_port/` sahaja (tiada push). Gate keras tetap diperlukan; skor tidak menggantikan gate.

## Fail

| Fail | Isi |
|---|---|
| `README.md` | indeks + keputusan semasa (fail ini) |
| `APPROACHES.md` | log setiap pendekatan yang dicuba: idea, kod/commit, keputusan, sebab diterima atau ditolak |
| `ASTRA_REVIEW_LOG.md` | setiap pusingan semakan Astra: isu, keparahan, status dibaiki |
| `BENCHMARKS.md` | ukuran masa: mesin, tetapan, CPU lawan GPU |
| `CRITIC.md` | laporan critic: non-inferiority model + Lean |
| `src/`, `tests/` | kod port dan ujian (bukan dalam `scripts/` utama sehingga diterima) |
