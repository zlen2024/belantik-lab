# Word2Energy v4: draf protokol (belum dibekukan)

23 December 2026. Asas: `W2E_GAUSSIAN_AUDIT_2026-12-23.md`.

## Hipotesis

Satu checkpoint standalone ≤900 unary spin boleh mengekalkan synonym similarity v3 dan relatedness distributional v2-wide serentak.

## Eksperimen 1: gabungan field tanpa latihan (CPU local, tiada kos cloud)

v3 menggunakan 768 spin; 132 kosong. Field v4 = `concat(v3[768], λ·P132(v2-wide))`, `P132` ialah projection SVD rank-132 (tanpa centering) yang difit pada perkataan FIT sahaja. Field ≤ .5. `E(s) = −h·s`, s ∈ {−1,+1}, β = 1, J = 0, readout exact log-BC.

| Arm | Tujuan |
|---|---|
| v4 (λ dipilih pada dev) | calon |
| v3 sahaja; v2-wide sahaja | baseline |
| v3 + v2-wide, 1800 spin, λ sama cara dipilih | ceiling tanpa mampatan |
| v3 + random projection 132 daripada v2-wide | kawalan: adakah SVD penting |
| cosine klasik: v3 vectors + SGNS SVD-132, data dan dimensi sama | kawalan architecture |

Grid λ ∈ {0.25, 0.5, 1, 2, 4}. Tiada grid lain. Seed 17 untuk random projection.

## Dev dan final (perlu kelulusan download; lesen dan saiz belum disahkan)

| Peranan | Cadangan set |
|---|---|
| Dev | SimVerb-3500 split dev (similarity), MTurk-287 (relatedness) |
| Final, dibuka sekali | SimVerb-3500 split test, MTurk-771, Stanford Rare Word |

- Sebelum sebarang skor: buang pasangan yang bertindih (dua arah, termasuk lemma) dengan sembilan benchmark dan dengan training positives; rekod SHA setiap fail.
- Pemilihan: purata Spearman dev-similarity dan dev-relatedness; seri → λ lebih kecil.
- Final: paired bootstrap v4 − v3, v4 − v2-wide, v4 − SGNS. OOV dikecualikan secara berpasangan dan dilaporkan.
- **Berjaya** jika pada final: v4 melepasi v3 pada set relatedness dengan CI95 di atas 0, dan penurunan point estimate pada set similarity ≤ 1 mata berbanding v3. Selain itu lapor sebagai gagal.
- Sembilan benchmark lama: dilaporkan sebagai exploratory sahaja, tidak digunakan untuk memilih apa-apa.
- Nota: λ dan idea gabungan ini diilhamkan oleh pemerhatian pada sembilan benchmark; hanya set final yang boleh menyokong claim.

## Hardware

- Semakan tambahan sebelum claim: nilai field selepas scaling, graph degree 0 pada 900 site, fixture exact lawan THRML pada beberapa pasangan. Precision bias, isolation, readout dan execution Z1 sebenar kekal belum diuji.

## Eksperimen 2 (hanya jika Eksperimen 1 gagal kerana mampatan)

Distill 900 field terus daripada teacher gabungan (target 1800-spin). Perlu GPU Modal; anggaran kos dan kelulusan diminta dahulu.
