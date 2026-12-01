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

## Keputusan semasa

| Perkara | Nilai |
|---|---|
| Sampler rasmi untuk eksperimen | `fast_pt.pt_cf_cached` (P47/P48). **Belum diganti** |
| Versi GPU terkini | A2 prototaip; cache scan dinamik, parity CPU 116 kes lulus; GPU belum divalidasi |
| Status Tier A | **116/116 sepadan bitwise pada CPU**; valid, exit 0. Ujian sintetik RNG alias dan pertukaran struktur/CF off lulus |
| Status Tier B | Belum dijalankan; Modal GPU memerlukan kelulusan |
| Status Tier C (non-inferiority model) | Gate draf belum di-commit; belum dijalankan |
| Status Lean | Komposisi kernel invariant disemak Lean, exit 0; bukti bergantung pada andaian setiap kernel invariant |
| Verdict critic | Pusingan 5: **5.95/10**; blocker GPU/Tier C terbuka |
| Speedup diukur | Median CPU per posterior tersedia dalam `BENCHMARKS.md`; speedup GPU dan per langkah belum diukur |

Trend Astra: pusingan 1 = **2.40/10**, pusingan 2 = **3.35/10**, pusingan 3 = **5.45/10**, pusingan 4 = **5.75/10**, pusingan 5 = **5.95/10**. Lihat `ASTRA_REVIEW_LOG.md` untuk isu dan syarat berhenti; tiada gate kejayaan boleh disimpulkan daripada skor.

Pada 2026-12-02 pengguna menukar sasaran skor minimum daripada 9.8 kepada **9.5/10**. Semua gate keras Tier A/B/C, Lean, dan syarat tiada blocker/major tetap diperlukan; skor sahaja tidak menjadikan port sedia untuk latihan. Pengguna mengarahkan tiada commit buat masa ini, jadi pradaftar Tier C belum boleh dipenuhi.

Jika Tier B GPU tidak bitwise, gate statistik yang ditetapkan sebelum run ialah P46: H empat sasaran × 20 kunci setiap satu, `|z̄| ≤ .67`, setiap `|z| ≤ 3.84` dan semua converged; S 54 posterior, semua converged, `|z| ≤ 3.74` dan `|z̄| ≤ .41`. Semua angka dan seed perlu direkod; lulus pada target ini bukan bukti kesetaraan universal. Tiada job Modal sebelum kelulusan pengguna.

## Fail

| Fail | Isi |
|---|---|
| `README.md` | indeks + keputusan semasa (fail ini) |
| `APPROACHES.md` | log setiap pendekatan yang dicuba: idea, kod/commit, keputusan, sebab diterima atau ditolak |
| `ASTRA_REVIEW_LOG.md` | setiap pusingan semakan Astra: isu, keparahan, status dibaiki |
| `BENCHMARKS.md` | ukuran masa: mesin, tetapan, CPU lawan GPU |
| `CRITIC.md` | laporan critic: non-inferiority model + Lean |
| `src/`, `tests/` | kod port dan ujian (bukan dalam `scripts/` utama sehingga diterima) |
