# Word2Energy v4 E1: keputusan dev (23 December 2026)

Protokol beku: `W2E_V4_E1_PROTOCOL.md` (SHA `17fdef27…e0cb1ae9`). Hanya set dev dinilai; **set final belum diskor**. CPU klasik, closed form, bukan THRML atau cip. MLflow run `e11d0ea2078b45eaaea0917e9486d26e`; `experiments/w2e/v4_e1/dev.json`.

## [Ukur] 100 × Spearman

| Arm (λ) | SimVerb-dev (n=376) | MTurk-287 (n=236) | Purata |
|---|---:|---:|---:|
| v3 | 27.43 | 33.84 | 30.64 |
| v2-wide | 25.88 | 60.96 | 43.42 |
| SGNS 300D | 25.47 | 60.43 | 42.95 |
| **v4, 900 spin (0.5)** | 29.25 | 55.95 | 42.60 |
| sum1800 (0.5) | 32.23 | 59.96 | 46.10 |
| random132 (1.0) | 27.61 | 49.39 | 38.50 |
| cosine SGNS132, kawalan klasik (1.0) | 26.39 | 63.39 | 44.89 |

## Tafsiran

- [Ukur] v4 jauh melepasi v3 pada relatedness dev, tetapi purata dev v4 **tidak** melepasi v2-wide sahaja atau kawalan klasik.
- [Ukur] Had field .5 mengikat: λ ≥ 1 tidak layak untuk v4 (max field pada λ=.5 ialah .384). Skor masih naik pada had itu (36.27 → 42.60).
- [Inferens] Projection SVD menumpukan magnitud pada beberapa kolum pertama, jadi had tercapai awal. Rotation orthogonal dalam blok 132 boleh meratakan magnitud; ini belum diuji dan perlu pindaan protokol.
- [Inferens] sum1800 tertinggi, konsisten dengan sembilan benchmark lama. Kehilangan datang sekurang-kurangnya sebahagiannya daripada mampatan ke 132 spin.
- Had: set dev kecil, tiada CI dikira, jadi beza beberapa mata antara v4, v2-wide dan SGNS tidak boleh disusun dengan yakin.
- Kriteria kejayaan beku hanya membandingkan dengan v3. v2-wide sendiri boleh memenuhinya, jadi lulus kriteria itu tidak cukup untuk claim bahawa gabungan berguna. Ini perlu dibetulkan sebelum final dibuka.

## Data

Sumber, lesen dan bilangan pasangan ada dalam protokol beku dan `data/similarity_v4/clean/manifest.json`. Hos asal MTurk-771, MTurk-287 (Technion) dan RW (Stanford) tidak boleh dicapai; salinan Internet Archive bagi URL asal digunakan. SimVerb datang terus daripada Cambridge (CC BY 4.0).
