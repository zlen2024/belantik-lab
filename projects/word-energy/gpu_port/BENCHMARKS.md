# Ukuran masa

Semua masa ialah masa sampler sahaja (`run_p47.run`: ladder dibina sebelum pemasa). CPU = laptop pengguna, satu proses; GPU = Modal Tesla T4 (2 teras, 8 GiB), jax/jaxlib 0.12.0.1, CUDA runtime 12.9.79. Compile pertama (cold) ~9 s bagi setiap struktur (k, panjang tape); angka "hot" tidak termasuk ia.

| Tarikh | Pendekatan | Backend | Tetapan | Kes | Cold (s) | Hot s / posterior | Speedup lawan `pt_cf_cached` |
|---|---|---|---|---|---|---|---|
| 2026-12-02 | rujukan `pt_cf_cached` | CPU laptop | M3, 58 kes | 58 | n/a | median 0.475 | 1× |
| 2026-12-02 | rujukan `pt_cf_cached` | CPU laptop | R, 58 kes | 58 | n/a | median 3.567 | 1× |
| 2026-12-02 | A3 (`guarded_pt_cf`) | CPU laptop | M3 | 58 | n/a | median 0.087 | 5.5× |
| 2026-12-02 | A3 | CPU laptop | R | 58 | n/a | median 0.612 | 5.8× |
| 2026-12-02 | A2 | GPU T4 | M3 | 58 | 8.8, 9.5 | purata 0.545 | 1.0× (0.55 s/posterior) |
| 2026-12-02 | A2 | GPU T4 | R | 58 | 12.4, 12.5 | purata 4.28 (rujukan 4.11) | 0.96× |
| 2026-12-02 | A3 | GPU T4 | M3 | 58 | 9.5, 8.6 | purata 0.149 (median 0.128) | ~3.7× |
| 2026-12-02 | A3 | GPU T4 | R | 58 | 9.0, 8.8 | purata 1.012 (median 0.844) | ~4.1× |

## Satu langkah P48 (144 posterior, M3, langkah 0, kunci (48, seed, 0, pi))

| Lengan | Jumlah (s) | Hot s / posterior | Nisbah |
|---|---|---|---|
| Rujukan CPU `pt_cf_cached` (laptop, bersiri) | 81.5 | 0.551 | 1× |
| A3 CPU (laptop, bersiri) | 30.4 | 0.144 | 2.7× |
| A2 GPU T4 | 79.1 | 0.549 | 1.03× |
| **A3 GPU T4** | **21.8** | 0.152 | **3.7× lawan rujukan (kelebihan A3, bukan GPU)** |

Kos GPU (Modal; nominal = kadar tersiar GPU T4 + 2 teras + 8 GiB = USD 0.000194/s; konservatif = bahagian CPU/memori ×3 = 0.000282/s): ujian asap 0.006 / 0.009; Tier B A2 penuh 0.109 / 0.158; Tier B A3 penuh 0.057 / 0.082; Tier C smoke ≈ 0.058 / 0.085 (diukur 0.085 konservatif); **jumlah ≈ 0.23 / 0.33** daripada siling 0.50.

Had: masa CPU ialah laptop yang dikongsi (angka rujukan dieksport semasa beban berbeza daripada A3); masa GPU ialah satu kontena T4 tanpa pengulangan; kelajuan sampler tidak termasuk pembinaan ladder (`R.classical`), yang sama untuk semua lengan. **Hot-lawan-hot, GPU T4 ialah 0.95× (lebih perlahan) berbanding A3 di CPU laptop** pada 142 kes P48 yang sama: 20.45 s lawan 21.46 s (ukuran Opus pusingan 6); median per posterior M3 0.087 s CPU lawan 0.128 s GPU, R 0.612 lawan 0.844 s. Jumlah CPU A3 30.4 s dalam jadual di atas termasuk compile cold ~10 s (5.20 + 4.75 s), maka nisbah 1.4× lawan A3 CPU tidak sah sebagai dakwaan GPU. Tape RNG NumPy (swap/CF) kekal di host untuk mengekalkan identiti bitwise, jadi GPU tidak mempercepatkan beban ini.

Tier C smoke (dijalankan semula, 288 posterior GPU dalam dua panggilan): masa fungsi 136.2 s dan 137.5 s (termasuk compile cold dalam kontena baharu), kos konservatif berasaskan masa fungsi 0.077; jumlah GPU kumulatif ≈ 0.45–0.46 konservatif berasaskan masa dinding (siling 0.50).
