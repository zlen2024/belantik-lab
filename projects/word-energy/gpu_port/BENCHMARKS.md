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


## A4 batch pada GPU T4 (2 Disember 2026)

Sumber: `results/tier_b_batch.json` (dengan cache ladder; larian tanpa cache disimpan sebagai `tier_b_batch_nocache.json`). `candidate_s` = masa `pt_cf_gpu_batch` (persediaan per posterior, tape, scan, finalisasi); `ladder_s` = pembinaan ladder di host (kos berasingan, sama untuk semua lengan).

| Fasa | Kes | candidate_s | ladder_s | Catatan |
|---|---|---|---|---|
| Identiti (116 kes, 58 θ berbeza) | 116 | 59.8 | 55.3 | termasuk 4 kompilasi batch (k = 1, 2; M3, R) |
| Langkah P48, cold | 144 | 6.01 | 7.7 | 3 θ sahaja, jadi cache ladder berkesan |
| **Langkah P48, hot** | 144 | **5.94** | **7.6** | 98.0 s ladder tanpa cache (`tier_b_batch_nocache.json`) |

| Lengan (satu langkah 144 posterior, M3) | Sampler (s) | Nisbah sampler lawan rujukan |
|---|---|---|
| Rujukan CPU `pt_cf_cached` (laptop, bersiri) | 81.5 | 1x |
| A3 CPU (laptop, hot) | 20.45 | 4.0x |
| A3 GPU T4 (tanpa batch, hot) | 21.46 | 3.8x |
| **A4 GPU T4 (batch, hot)** | **5.94** | **13.7x** |

Hujung-ke-hujung (sampler + ladder): A4 GPU ≈ 5.9 + 7.6 = 13.5 s; saluran rasmi di laptop ≈ 81.5 + ~121 (ladder tanpa cache, 144 × 0.84 s) ≈ 200 s. Mesin berbeza (T4 2 teras lawan laptop), jadi angka ini ialah gambaran, bukan perbandingan terkawal. Tier C A4: dua panggilan GPU 38.9 s dan 47.0 s.

Kos GPU (konservatif berasaskan masa fungsi; nominal dalam kurungan): ujian asap 0.009; Tier B A2 0.158 (0.109); Tier B A3 0.082 (0.057); Tier C A3 run1 0.085, run semula 0.077; Tier B A4 pertama 0.096, kedua 0.042 (0.029); Tier C A4 0.024. **Jumlah ≈ 0.57 konservatif (≈ 0.62 dengan permulaan kontena), ≈ 0.39 nominal**, di bawah siling USD 5.


## Pusingan 8: ulangan GPU, A4 di CPU dan kos ladder terukur (2 Disember 2026)

**A4 GPU T4, lima ulangan langkah P48 dalam satu job** (`results/tier_b_batch.json`; digest pokok kod sepadan; senarai hash per fail disimpan; 116/116 identiti dan 5 × 144/144 bitwise): sampler 4.33, 4.34, 4.33, 4.31, 4.32 s; ladder dengan cache 6.11, 6.21, 6.08, 6.09, 6.09 s. Dua job sebelum ini memberi 4.51 s (`tier_b_batch_nocache.json`, 98 s ladder tanpa cache) dan 5.94 s (`tier_b_batch_run2.json`); julat sampler antara job ≈ 4.3–5.9 s (kontena berbeza, tiada pengulangan mesin yang sama), dalam job sangat sempit.

**A4 di CPU laptop** (`results/cpu_bench_a4.json`, tiga ulangan, 144 posterior sama, chunk 48, guard dan cache ladder): sampler 36.4 s (cold), 20.4 s, 16.5 s; ladder (cache) 9.6, 7.8, 6.3 s. Ladder **tanpa cache** (saluran rasmi) 141.5 s untuk 144 posterior. Anggaran hujung-ke-hujung saluran rasmi di laptop = 81.5 (sampler, `cpu_bench.json`) + 141.5 = 223 s.

| Lengan (144 posterior M3, hot) | Sampler (s) | Sampler + ladder (s) |
|---|---|---|
| Rasmi (laptop CPU, bersiri, ladder tanpa cache) | 81.5 | ≈ 223 |
| A3 (laptop CPU) | 20.45 | — |
| A4 (laptop CPU, ladder dicache) | 16.5–20.4 | ≈ 25.5 (hot, purata dua ulangan terakhir) |
| A3 GPU T4, tanpa batch | 21.46 | — |
| **A4 GPU T4 (batch, ladder dicache)** | **4.3–5.9** | **≈ 10.4** (4.3 + 6.1) |

Tafsiran: 81.5 → 20.45 s (≈ 4×) ialah kesan algoritma A3; A4 di GPU memberi ≈ 2.8–4.8× lagi berbanding A3/A4 di CPU laptop (julat penuh: GPU 4.3–5.9 s lawan CPU 16.5–20.45 s; kesan GPU + batching); batching sahaja di CPU memberi paling banyak ≈ 1.24× (16.5 s lawan 20.45 s) dan tidak konsisten merentas ulangan (20.4 s pada ulangan kedua). Mesin berbeza (laptop 12 teras lawan T4 dengan 2 vCPU), tidak diukur pada mesin yang sama, dan CPU laptop dikongsi.

Kos GPU konservatif (masa fungsi): + 0.047 untuk run lima ulangan, jadi jumlah ≈ **0.62** (≈ 0.67 dengan permulaan kontena), nominal ≈ 0.42.


## Pusingan 9: sesi ukuran CPU kedua (dengan semakan cap jari)

`bench_a4_cpu.py` kini menyemak cap jari output semua 144 posterior pada setiap ulangan terhadap rujukan CPU yang disimpan (semua sama). Larian semula pada laptop yang lebih sibuk memberi (`results/cpu_bench_a4.json`; sesi pertama disimpan sebagai `cpu_bench_a4_run1.json`):

| Sesi | Sampler A4 CPU (s, 3 ulangan) | Ladder dicache (s) | Ladder tanpa cache (s) | Hujung-ke-hujung rasmi (s) | Hujung-ke-hujung A4 CPU hot (s) |
|---|---|---|---|---|---|
| 1 | 36.4, 20.4, 16.5 | 9.6, 7.8, 6.3 | 141.5 | ≈ 223 | ≈ 25.5 |
| 2 (cap jari disemak) | 53.9, 27.9, 27.2 | 13.9, 10.7, 10.0 | 177.6 | ≈ 259 | ≈ 37.9 |

Kedua-dua sesi memberi hasil yang sama pada julat kasar: A4 di CPU laptop ≈ 16.5–27.9 s (hot) berbanding A4 di GPU ≈ 4.3–5.9 s, jadi GPU + batching memberi **≈ 2.8–6.5×** (bergantung pada pasangan yang dipilih); sesi CPU tidak dikawal (laptop dikongsi) dan tiada ulangan GPU pada mesin yang sama.

Tier A A4 dengan harness yang dibaiki (`tier_a_batch.py`): 116/116, `results/tier_a_batch.json` (401 s kerana beban laptop).
