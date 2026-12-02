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

## Keputusan semasa (dikemas kini 2 Disember 2026, selepas pusingan Opus 6 dan pembaikan)

| Perkara | Nilai |
|---|---|
| Sampler rasmi untuk eksperimen | `fast_pt.pt_cf_cached` (P47/P48). **Belum diganti**; penggantian memerlukan Pindaan baharu yang diluluskan pengguna |
| Versi terkini | **A3** (calon `pt_cf_gpu.py` SHA-256 `bf15bc93976d483a…`, tidak berubah sejak A3): A2 + tape kunci dijana pada peranti dengan satu `lax.scan`. Pintu masuk `guarded_pt_cf` = guard swap + guard residual CF (baharu, `swap_guard.py`) + sampler |
| "Identical" bermaksud | **Output sampler** (x, L, kadar swap, kadar CF) **bitwise sama** dengan rujukan pada kes yang diuji, bukan aritmetik sama: log-weight XLA berbeza daripada NumPy pada tahap ulp (68–78% penilaian, maks 7.1e-15, ukuran Opus pusingan 6), tetapi keputusan Metropolis/Bernoulli tidak berubah (lihat `theory/DecisionAgreement.lean` untuk had atas kebarangkalian perbezaan). Tidak dibuktikan untuk GPU lain, versi JAX lain, rantai lebih panjang atau latihan panjang |
| Tier A (CPU, bitwise) | **116/116** terhadap rujukan CPU yang disimpan (`results/cpu_ref/`, `results/tier_a_guarded.json`), melalui `guarded_pt_cf` selepas guard CF ditambah; fixture swap gadget penuh pada 54 ladder: beza maks 1.0e-14 |
| Tier B (GPU Modal T4) | **260/260 bitwise** (116 identiti + 144 posterior satu langkah P48), Tesla T4, jax/jaxlib 0.12.0.1, CUDA runtime 12.9.79 (`results/tier_b_full.json`). Artifak ini dijalankan SEBELUM job GPU merekod SHA kod; bukti A3 untuk run ini ialah garis masa commit (`d6ac151` lebih awal daripada fail keputusan) dan masa per posterior; SHA kod direkod dalam Tier C di bawah |
| Tier C (model tidak kalah) | Gate dibekukan dan di-commit dalam `f6ed832`. **Cabang 1 (smoke 288 posterior): lulus** dalam run semula dengan rekod lengkap (`results/tier_c_smoke.json`): 288/288 output bitwise sama, 576 rekod (hash, min, se, z per posterior), hash θ dan semakan finite per seed per langkah, θ selepas 2 update bitwise sama untuk 3 seed, SHA kod GPU = SHA kod lokal, backend Tesla T4. Ini sama-secara-binaan bersyarat, bukan ujian non-inferiority populasi. Run pertama (kiraan sahaja) disimpan sebagai `*_run1*` |
| Lean | `KernelComposition.lean` (bersyarat), `SwapAndPadding.lean`, `DecisionAgreement.lean`: exit 0, aksiom standard sahaja; tidak membuktikan kod JAX/GPU. Lema padding tidak mempunyai padanan dalam kod (tiada spin pad) |
| Kelajuan (jujur) | Satu langkah 144 posterior M3: GPU T4 21.8 s lawan 81.5 s sampler rasmi CPU (3.7×), tetapi **peningkatan ini datang daripada algoritma A3 (tape kunci pada peranti), bukan GPU**: calon A3 di CPU laptop hot-lawan-hot ialah 20.45 s lawan 21.46 s di GPU (**GPU 0.95×, tidak lebih pantas**; 142 kes yang sama, ukuran Opus pusingan 6). Jumlah CPU 30.4 s dalam `BENCHMARKS.md` termasuk compile cold ~10 s, jadi nisbah 1.4× tidak boleh dibaca sebagai kelebihan GPU. Tape RNG NumPy kekal di host untuk mengekalkan identiti, jadi GPU tidak dapat mempercepatkan beban ini |
| Kos GPU kumulatif | Anggaran konservatif berasaskan masa dinding ≈ USD 0.36 (Opus) + pengulangan Tier C (0.077 konservatif berasaskan masa fungsi, ~0.09–0.10 dengan permulaan) ≈ **0.45–0.46**; nominal ≈ 0.27. Siling pengguna 0.50. Invois Modal tidak disemak |
| Verdict critic | Lihat `CRITIC.md` §6 dan `ASTRA_REVIEW_LOG.md` (pusingan Opus 5.5) |

Trend markah: Astra 2.40 → 3.35 → 5.45 → 5.75 → 5.95 (pusingan 1–5); Opus 5.5: pusingan 6 = **7.30**; pusingan 7 direkod dalam `ASTRA_REVIEW_LOG.md`.

**Pendedahan:** (1) Ujian asap Tier B (4/4 bitwise) selesai sebelum gate Tier C di-commit (`f6ed832`); gate ialah draf `a769e2a` yang dimuktamadkan tanpa melihat keputusan Tier B penuh/Tier C. (2) MLflow tidak digunakan untuk port ini: arahan pengguna menyatakan `gpu_port/` ialah satu-satunya rekod dan tiada perubahan MLflow; ini satu sisihan sedar daripada AGENT.md. (3) Tiada penggantian sampler P48/G4 dibuat.

Pengguna menukar sasaran skor minimum kepada **9.5/10** (2 Disember 2026) dan membenarkan Modal GPU (≤ USD 0.50, Modal sahaja) dan commit `gpu_port/` sahaja (tiada push). Gate keras tetap diperlukan; skor tidak menggantikan gate.

## Fail

| Fail | Isi |
|---|---|
| `README.md` | indeks + keputusan semasa (fail ini) |
| `APPROACHES.md` | log setiap pendekatan yang dicuba: idea, kod/commit, keputusan, sebab diterima atau ditolak |
| `ASTRA_REVIEW_LOG.md` | setiap pusingan semakan Astra: isu, keparahan, status dibaiki |
| `BENCHMARKS.md` | ukuran masa: mesin, tetapan, CPU lawan GPU |
| `CRITIC.md` | laporan critic: non-inferiority model + Lean |
| `src/`, `tests/` | kod port dan ujian (bukan dalam `scripts/` utama sehingga diterima) |
