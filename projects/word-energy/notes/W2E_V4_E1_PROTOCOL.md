# Word2Energy v4 E1: protokol beku (23 December 2026)

Dibekukan **sebelum** sebarang skor model pada set baharu. Menggantikan draf `W2E_V4_PROTOCOL_DRAFT.md` untuk Eksperimen 1. CPU klasik, closed form.

## Data (`data/similarity_v4/`, SHA dalam `clean/manifest.json`)

| Peranan | Set | Pasangan asal → bersih (dalam vocab) | Sumber / lesen |
|---|---|---|---|
| Dev similarity | SimVerb-500-dev | 500 → 380 (376) | [Cambridge repository](https://www.repository.cam.ac.uk/handle/1810/264124), CC BY 4.0 |
| Dev relatedness | MTurk-287 | 287 → 239 (236) | fail pengarang melalui Internet Archive; lesen tidak dinyatakan |
| Final similarity | SimVerb-3000-test | 3000 → 2104 (2079) | seperti di atas |
| Final relatedness | MTurk-771 | 771 → 546 (544) | halaman pengarang melalui Internet Archive; lesen tidak dinyatakan |
| Final rare words | Stanford RW | 2034 → 1822 (1156) | zip asal melalui Internet Archive; lesen tidak dinyatakan |

Dibuang: pasangan atau pasangan famili morfologi yang muncul dalam sembilan benchmark lama, training positives v3/Wikilex, atau (untuk final) dev. Data tidak diedarkan semula.

## Arm

v3 menduduki 768 kolum bukan sifar; 132 kosong. `V` = field v3 (768), `W` = field v2-wide (900). `P` = 132 right singular vector teratas bagi `W` pada baris FIT (`fit_allowed`), tanpa centering.

| Arm | Takrifan |
|---|---|
| `v4` | concat(V, λ·W·P), 900 spin, log-BC |
| `v3`, `v2_wide` | baseline, tiada λ |
| `sum1800` | logBC(V) + logBC(λW), ceiling |
| `random132` | concat(V, λ·W·R), R orthonormal rawak 900×132, seed 17 |
| `cosine_sgns132` | cosine concat(V, λ·S·P_S); S = SGNS 300D dinormalkan × 0.866, P_S difit sama seperti P; kawalan klasik |

λ ∈ {0.25, 0.5, 1, 2, 4}, dipilih **berasingan bagi setiap arm**. λ yang menghasilkan field > .5 tidak layak (arm field sahaja).

## Pemilihan dan final

- Metrik dev: purata Spearman(SimVerb-dev) dan Spearman(MTurk-287), pasangan dalam vocab W2E dan SGNS. Seri → λ lebih kecil.
- Final dibuka **sekali**, hanya selepas pengguna bersetuju. Paired bootstrap (10k, seed 20261223): v4 − v3, v4 − v2_wide, v4 − SGNS 300D.
- **Berjaya** jika: (i) v4 − v3 pada MTurk-771 mempunyai CI95 di atas 0, dan (ii) point estimate v4 tidak lebih 1 mata di bawah v3 pada SimVerb-test dan pada RW. Selain itu gagal.
- Had: idea gabungan diilhamkan oleh sembilan benchmark lama; dev kecil; pretraining luaran tidak diaudit.
