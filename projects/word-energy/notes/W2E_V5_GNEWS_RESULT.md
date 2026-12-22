# Word2Energy v5 (Google News): keputusan (23 December 2026)

Protokol: `W2E_V5_GNEWS_PROTOCOL.md`. CPU klasik, **exploratory**: tiada set ujian yang belum dilihat untuk v5. MLflow `86a3b5e1268845aea3b3a8153c753449`; `experiments/w2e/v5_gnews/`.

Bentuk sama seperti v3: 900 unary spin, J=0, max |h| .27, log-BC, standalone. Coverage Google News 122,435/149,459 (selebihnya ridge map daripada v2-wide).

| Arm | Spin v3 / wide / GNews | λw, λg |
|---|---|---|
| v5 (purata dev) | 300 / 300 / 300 | .5, 1 |
| v5r (MTurk-287) | 300 / 300 / 300 | 1, 1 |

| Set | v5 | v5r | cosine GNews 300D | SGNS 300D | Gaussian terbaik |
|---|---:|---:|---:|---:|---:|
| SimLex | 44.55 | 43.20 | 44.06 | 36.28 | 32.23 |
| WordSim | 71.08 | 72.76 | 69.47 | 69.35 | 65.49 |
| WordSim-S | 79.30 | 79.98 | 77.61 | 75.97 | 76.15 |
| WordSim-R | 64.34 | 66.15 | 62.49 | 62.42 | 58.96 |
| MEN | 78.26 | 78.03 | 76.24 | 70.89 | 71.31 |
| MC | 78.36 | 78.89 | 78.80 | 78.65 | 70.41 |
| RG | 78.15 | 78.37 | 76.01 | 73.53 | 77.00 |
| YP | 57.67 | 55.52 | 56.95 | 46.83 | 42.55 |
| Rel-122 | 70.86 | 68.79 | 68.88 | 59.61 | 53.74 |
| SimVerb-test (dilihat) | 40.36 | 37.29 | 40.33 | | |
| MTurk-771 (dilihat) | 65.49 | 65.44 | 63.31 | | |
| RW (dilihat) | 50.62 | 48.97 | 50.33 | | |

## Had

- v5r melepasi SGNS dan Gaussian terbaik pada 9/9 dari segi point estimate. MC hanya +0.24 atas SGNS (CI [−8.87, 10.00]): seri.
- **Kebanyakan gain datang daripada vektor Google News** (dilatih pada ~100 bilion perkataan). Cosine GNews sendiri sudah melepasi SGNS pada hampir semua set. v5r menambah 2–4 mata atas GNews pada keluarga WordSim; MC sama.
- v5r − SGNS (CI95, bootstrap pasangan): WordSim +3.41 [0.25, 6.67], S +4.02 [0.95, 7.46], R +3.73 [−0.53, 8.24].
- Perbandingan dengan SGNS/Gaussian tidak sama corpus. λg=2 tidak layak (had field .5).
- Belum diuji: set baharu, THRML, Z1 sebenar. Lesen pengedaran vektor Google News perlu disemak sebelum publish.
