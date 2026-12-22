# Word2Energy v4 E1b: keputusan dev (23 December 2026)

Pindaan beku: `W2E_V4_E1B_AMENDMENT.md` (SHA `508d5ba7…eae0b588`). Hanya dev dinilai; **set final belum diskor**. CPU klasik, closed form. MLflow run `fc9ea4cc2e554f96afd5a7c4f7beb105`; `experiments/w2e/v4_e1b/dev.json`.

## [Ukur] 100 × Spearman

| Arm | SimVerb-dev | MTurk-287 | Purata | v4 − arm (CI95) |
|---|---:|---:|---:|---|
| **v4**, 900 spin (k=450, λ=.5) | 32.07 | 59.65 | 45.86 | |
| v3 | 27.43 | 33.84 | 30.64 | +15.22 [8.59, 21.76] |
| v2-wide | 25.88 | 60.96 | 43.42 | +2.44 [−1.47, 6.25] |
| SGNS 300D | 25.47 | 60.43 | 42.95 | +2.91 [−1.07, 6.84] |
| random (k=600, λ=.75) | 29.86 | 60.72 | 45.29 | +0.57 [−1.30, 2.44] |
| cosine SGNS klasik (k=300, λ=.5) | 31.58 | 60.18 | 45.88 | −0.03 [−0.96, 0.95] |
| sum1800 (λ=.5) | 32.23 | 59.96 | 46.10 | −0.24 [−0.84, 0.34] |

## Tafsiran

- [Ukur] Selepas pembahagian spin diubah, v4 900 spin setanding dengan sum1800. Mampatan bukan lagi kekangan yang dapat diukur pada dev.
- [Ukur] Had field .5 tidak lagi mengikat arm terpilih (max .123).
- [Ukur] v4 melepasi v3 pada dev. Kelebihan berbanding v2-wide (+2.44) **tidak** jelas: CI merangkumi 0.
- [Ukur] Projection SVD tidak jelas lebih baik daripada random, dan cosine klasik dengan SGNS setanding. [Inferens] Gain datang daripada menggabungkan dua representasi, bukan daripada Ising atau daripada SVD. Claim "Ising-specific advantage" tidak disokong.
- [Ukur] k = 300, 450, 600 berada dalam ~0.3 mata; pilihan tepat k tidak bermakna.
- Had: 32 konfigurasi per arm pada 376 + 236 pasangan; CI selepas pemilihan, deskriptif.

## Seterusnya

Konfigurasi untuk final: v4 k=450, λ=.5, kawalan seperti di atas, kriteria dalam pindaan. Final dibuka sekali selepas pengguna bersetuju.
