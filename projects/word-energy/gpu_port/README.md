# GPU port: sampler PT+CF untuk IB2 (P48-identical)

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

## Keputusan semasa (dikemas kini 2 Disember 2026, selepas A3)

| Perkara | Nilai |
|---|---|
| Sampler rasmi untuk eksperimen | `fast_pt.pt_cf_cached` (P47/P48). **Belum diganti**; penggantian memerlukan Pindaan baharu yang diluluskan pengguna |
| Versi terkini | **A3** (calon `pt_cf_gpu.py` SHA-256 `bf15bc93976d483a…`): A2 + tape kunci dijana pada peranti dengan satu `lax.scan`; pintu masuk `guarded_pt_cf` (guard swap + sampler) |
| Tier A (CPU, bitwise) | **116/116** bitwise terhadap rujukan CPU yang disimpan (`results/cpu_ref/`, `tier_a_guarded.json`); fixture swap gadget penuh pada 54 ladder berbeza: beza maks 1.0e-14 |
| Tier B (GPU Modal T4) | **260/260 bitwise** (116 identiti + 144 posterior satu langkah P48), backend sebenar Tesla T4, jax/jaxlib 0.12.0.1, CUDA runtime 12.9.79 (`results/tier_b_full.json`) |
| Tier C (model tidak kalah) | Gate dibekukan dan di-commit dalam `f6ed832` sebelum keputusan B/C dilihat. **Cabang 1 (smoke 288 posterior): lulus**, semua 288 bitwise sama dan θ selepas 2 update bitwise sama untuk 3 seed (`results/tier_c_smoke.json`). Ini sama-secara-binaan bersyarat, bukan ujian non-inferiority populasi |
| Lean | `KernelComposition.lean` (bersyarat) dan `SwapAndPadding.lean`, exit 0, aksiom standard; tidak membuktikan kod JAX/GPU |
| Kelajuan | Satu langkah 144 posterior M3: GPU T4 21.8 s lawan 81.5 s sampler rasmi CPU (3.7×) dan 30.4 s calon A3 di CPU laptop (1.4×). A2 tanpa tape peranti ialah 79.1 s di GPU (tiada speedup). Lihat `BENCHMARKS.md` |
| Kos GPU kumulatif | ≈ USD 0.23 nominal / ≈ 0.33 konservatif (siling pengguna 0.50) |
| Verdict critic | Lihat `CRITIC.md` §6 dan `ASTRA_REVIEW_LOG.md` (pusingan Opus 5.5) |

Trend markah: Astra 2.40 → 3.35 → 5.45 → 5.75 → 5.95 (pusingan 1–5); pusingan Opus 5.5 direkod dalam `ASTRA_REVIEW_LOG.md`.

Pengguna menukar sasaran skor minimum kepada **9.5/10** (2 Disember 2026) dan membenarkan Modal GPU (≤ USD 0.50, Modal sahaja) dan commit `gpu_port/` sahaja (tiada push). Gate keras Tier A/B/C dan Lean serta syarat tiada blocker/major tetap diperlukan; skor tidak menggantikan gate.

## Fail

| Fail | Isi |
|---|---|
| `README.md` | indeks + keputusan semasa (fail ini) |
| `APPROACHES.md` | log setiap pendekatan yang dicuba: idea, kod/commit, keputusan, sebab diterima atau ditolak |
| `ASTRA_REVIEW_LOG.md` | setiap pusingan semakan Astra: isu, keparahan, status dibaiki |
| `BENCHMARKS.md` | ukuran masa: mesin, tetapan, CPU lawan GPU |
| `CRITIC.md` | laporan critic: non-inferiority model + Lean |
| `src/`, `tests/` | kod port dan ujian (bukan dalam `scripts/` utama sehingga diterima) |
