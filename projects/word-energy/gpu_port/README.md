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
| Lean | `KernelComposition` (komposisi bersyarat), `ScanInvariantMH` (menghubungkan komposisi dengan premis yang dibuktikan), `MetropolisKernel` (kernel Metropolis dengan cadangan involusi mengekalkan π; CF dan swap pada tahap algoritma), **`GibbsKernel`** (baharu: kernel heat-bath/Gibbs blok mengekalkan π; premis Gibbs pada tahap algoritma), `SwapAndPadding`, `DecisionAgreement`, `CFResidual`. Semua exit 0, aksiom standard sahaja. Tidak dibuktikan: bahawa THRML/JAX/CUDA melaksanakan kernel-kernel itu (hanya disemak bitwise terhadap rujukan pada kes yang diuji), pensampelan warna/urutan blok, float, mixing atau prestasi model. Lema padding tiada padanan dalam kod |
| Kelajuan (jujur) | Satu langkah 144 posterior M3. **Sampler:** A4 GPU T4 hot **4.3 s** (5 ulangan dalam satu job: 4.31–4.34 s; dua job lain 4.5 dan 5.9 s, jadi julat antara kontena ≈ 4.3–5.9 s) lawan sampler rasmi CPU laptop 81.5 s (**14–19×**), A3 CPU hot 20.45 s, A4 di CPU laptop hot 16.5–20.4 s (sesi 1, 3 ulangan, `results/cpu_bench_a4_run1.json`; sesi 2: 27.2–27.9 s, `results/cpu_bench_a4.json`) dan A3 GPU tanpa batch 21.5 s: GPU + batching memberi **≈ 2.8–6.5×** berbanding A4/A3 di CPU laptop (julat penuh: job GPU 4.3–5.9 s lawan CPU 16.5–27.9 s merentas dua sesi ukuran CPU yang berbeza kerana laptop dikongsi dan beban berubah; 3.8–4.7× hanya untuk pasangan terbaik), dan peningkatan 4× sebelumnya (81.5 → 20.45 s) datang daripada algoritma A3 (tape kunci pada peranti). Batching di CPU tidak konsisten: A4 16.5–20.4 s dalam sesi pertama dan 27.2–27.9 s dalam sesi kedua, lawan A3 20.45 s. **Ladder** (`R.classical` dikira semula tiap posterior dalam saluran rasmi) diukur sebagai kos berasingan: **141.5–177.6 s** di laptop tanpa cache (dua sesi: `cpu_bench_a4_run1.json` dan `cpu_bench_a4.json`), 98 s di Modal tanpa cache, 6.1–7.6 s dengan cache memo (bitwise sama; `tests/test_ladder_cache.py`). **Hujung-ke-hujung:** saluran rasmi di laptop ≈ 81.5 + 141.5 = **223 s** (sesi 1) atau 81.5 + 177.6 = **259 s** (sesi 2); A4 GPU ≈ 4.3 + 6.1 = **10.4 s**; A4 CPU hot ≈ 25.5 s (sesi 1) atau 37.9 s (sesi 2) (mesin berbeza, jadi gambaran bukan perbandingan terkawal) |
| Kos GPU kumulatif | Konservatif berasaskan masa fungsi ≈ **USD 0.62** (≈ 0.67 dengan permulaan kontena), nominal ≈ 0.42. **Siling:** asal USD 0.50; pengguna menulis dalam sembang pada 2 Disember 2026 "takpa,,,siling aku boleh naikkan sampai 5 dolar" selepas kumulatif ≈ 0.45–0.46 (tidak boleh disahkan daripada repo, kerana ia mesej sembang) dan sebelum semua run A4; jumlah konservatif kini melepasi 0.50 hanya selepas kenaikan itu. Invois Modal tidak disemak |
| Verdict critic | Lihat `CRITIC.md` §6 dan `ASTRA_REVIEW_LOG.md` (pusingan Opus 5.5) |

Trend markah: Astra 2.40 → 3.35 → 5.45 → 5.75 → 5.95 (pusingan 1–5); Opus 5.5: pusingan 6 = 7.30, pusingan 7 = 8.85, pusingan 8 = **9.20**; pusingan 9 direkod dalam `ASTRA_REVIEW_LOG.md`.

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


## Ringkasan akhir (2 Disember 2026)

**Status:** syarat berhenti dipenuhi: Opus 5.5 pusingan 10 memberi **9.50/10** (Tier A bitwise 100%, Tier B bitwise dilaporkan jujur, Tier C Cabang 1 lulus, Lean exit 0 tanpa `sorryAx`, tiada blocker atau major). Verdict `CRITIC.md`: **`gpu_equivalent` untuk A3 dan A4 pada skop fixture**.

**Trend markah:** Astra 2.40 → 3.35 → 5.45 → 5.75 → 5.95 (pusingan 1–5); Opus 5.5: 7.30 → 8.85 → 9.20 → 9.40 → **9.50** (pusingan 6–10).

**Diterima:**
- **A3** (tape kunci pada peranti): output bitwise sama pada 116/116 kes CPU; sampler ≈ 4× lebih pantas daripada sampler rasmi.
- **A4** (scan di-`vmap` merentas posterior + cache ladder): bitwise 116/116 (CPU) dan 260/260 + 5 × 144/144 (GPU Tesla T4, digest 312 fail kod sepadan); Tier C smoke 288/288 dengan rekod lengkap; sampler satu langkah 144 posterior 4.3–5.9 s di T4 lawan 81.5 s sampler rasmi.
- Guard fail-closed (swap dan residual CF, pecahan tepat), cache ladder (bitwise sama), rekod SHA kod per job, ujian unit 14/14.
- Lean (8 fail, exit 0): komposisi, kernel Metropolis dengan cadangan involusi, kernel Gibbs heat-bath, langkah imbasan penuh tanpa premis Gibbs, pembatalan residual swap, kecukupan guard CF, persetujuan keputusan.

**Ditolak atau dihadkan:**
- **A1:** JIT semula setiap posterior (compile tidak praktikal). **A2:** cache scan tetapi tiada speedup GPU (0.96–1.0×); disimpan sebagai bukti.
- Batching di CPU tidak konsisten (16.5–27.9 s lawan A3 20.45 s); kelebihan GPU ≈ **2.8–6.5×** hanya pada sampler dan bergantung pada pasangan ukuran.
- **Had:** "identical" ialah output bitwise pada fixture yang diuji, bukan aritmetik sama; tidak dibuktikan untuk GPU lain, versi JAX lain, rantai lebih panjang atau latihan panjang; Tier C ialah smoke bersyarat, bukan non-inferiority populasi; bukti Lean ialah tahap algoritma sahaja; invois Modal tidak disemak; Tier B A3 asal tiada SHA kod (A4 ada).
- **Tidak digunakan:** extro-sim, cip. Sampler rasmi P48/G4 **tidak diganti**.

**Cadangan untuk G4 (memerlukan Pindaan baharu yang diluluskan pengguna):**
1. Jika kelajuan diperlukan, A4 di T4/jax 0.12.0.1/chunk 48 ialah calon; sertakan audit hash sampel semasa run (cap jari posterior terpilih dibandingkan dengan sampler rasmi CPU), digest kod setiap job, dan keluar dengan ralat jika SHA, backend atau cap jari berbeza.
2. Sebahagian besar kelebihan hujung-ke-hujung datang daripada **cache ladder** (≈ 223–259 s → ≈ 10–38 s satu langkah), yang bitwise sama dan tidak memerlukan GPU; A3/A4 di CPU + cache ialah pilihan lebih murah dan lebih sedikit risiko.
3. Sampler rasmi kekal lalai sehingga pengguna meluluskan Pindaan.
