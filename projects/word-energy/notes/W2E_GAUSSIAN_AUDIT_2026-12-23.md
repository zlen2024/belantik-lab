# Audit benchmark Word2Energy v3 (23 December 2026)

Status: **exploratory**. Sembilan benchmark ini sudah dilihat. CPU klasik, closed form, tiada THRML atau chip fizikal.

## Apa yang disahkan

- [Ukur] Skor v3 dan SGNS dalam `results.json` dihasilkan semula oleh kod parsing, log-BC dan Spearman yang berasingan (beza < 1e-13).
- [Ukur] Semua fail dalam `SHA256SUMS` v2 dan v3 lulus.
- [Ukur] Semua nilai paper (SG 50d, Gaussian terbaik 50d) sepadan dengan Figure 5 [arXiv 1412.6623](https://arxiv.org/pdf/1412.6623). Corpus paper ialah ukWaC + WaCkypedia, ~3 bilion token.
- [Ukur] `tests/test_gaussian_comparison.py`: 5 passed (log-BC lawan enumeration, symmetry, Spearman dengan ties, coverage, hash dataset). `.venv` tiada pytest, jadi dijalankan dengan Python sistem.
- Snapshot: `experiments/gaussian_benchmark/snapshots/results_2026-12-23.json`. MLflow run `250b82320b584e2b8ac17ba60fecd4c1`.

## Penemuan yang tiada dalam handover

### 1. v2-wide sudah setanding SGNS tempatan dan selalunya melepasi Gaussian

| Benchmark | v3 | v2-wide | v3 + v2-wide (jumlah log-BC, 1800 spin) | SGNS | Gaussian terbaik |
|---|---:|---:|---:|---:|---:|
| SimLex | 38.52 | 36.59 | 38.22 | 36.28 | 32.23 |
| WordSim | 38.83 | 69.75 | 69.55 | 69.35 | 65.49 |
| WordSim-S | 52.13 | 76.45 | 76.32 | 75.97 | 76.15 |
| WordSim-R | 24.94 | 63.44 | 62.99 | 62.42 | 58.96 |
| MEN | 51.97 | 71.08 | 73.16 | 70.89 | 71.31 |
| MC | 67.92 | 77.04 | 76.47 | 78.65 | 70.41 |
| RG | 61.34 | 72.34 | 74.66 | 73.53 | 77.00 |
| YP | 40.69 | 45.80 | 49.52 | 46.83 | 42.55 |
| Rel-122 | 48.19 | 60.31 | 63.66 | 59.61 | 53.74 |

- [Ukur] v2-wide melepasi Gaussian terbaik pada 7/9 (kecuali MEN dan RG). Jumlah v3 + v2-wide pada 8/9 (kecuali RG).
- [Ukur] Paired bootstrap (10k, per pair): v2-wide − SGNS, semua CI95 merangkumi 0. Jumlah − SGNS positif dengan CI95 di atas 0 pada SimLex (+1.94), MEN (+2.27) dan Rel-122 (+4.05).
- **Had:** jumlah itu dicuba selepas melihat keputusan, tanpa tuning weight; skala field (norm .50 lawan .87) menentukan weight secara tersirat. Ia memerlukan 1800 spin. v2-wide berasal daripada representasi Word2Vec pada corpus, jadi ini bukan kemenangan "Ising lawan Word2Vec". Pasangan berkongsi perkataan, jadi CI mungkin terlalu sempit. Perbandingan dengan paper tidak sepadan dari segi corpus dan kapasiti.

### 2. Readout bukan punca kelemahan relatedness

[Ukur] Cosine pada field v3 memberi skor sama seperti log-BC (beza ≤ .01). [Inferens] Kelemahan datang daripada representasi v3 (RoBERTa2Static dan objective lexical substitution), bukan readout Ising. Ablation berasingan antara kedua-dua komponen itu belum dibuat.

### 3. Exposure pasangan benchmark dalam training

Bilangan pasangan (tanpa mengira arah) yang muncul sebagai positive Qwen untuk v3: SimLex 46, MEN 47, WordSim 4, WordSim-S 4, RG 4, YP 2, MC 1, Rel-122 1, WordSim-R 0. Membuang pasangan exposed (Qwen dan Wikilex positive) menurunkan v3 sebanyak 0.9–7 mata; lihat `followup_2026-12-23.json`. Penurunan itu juga berlaku pada v2-wide yang tidak dilatih dengan senarai ini, jadi ia kebanyakannya perubahan komposisi subset, bukan bukti leakage yang menaikkan skor. Alias/lemma, famili perkataan dan pretraining luaran **belum** diaudit.

### 4. Isu dataset

- [Ukur] `MEN.txt` dan `men3000.json` berkongsi hanya 2179/3000 pasangan (gold sama pada yang berkongsi). Evaluator menggunakan JSON. Dengan `MEN.txt`: v3 52.83, v2-wide 71.34, jumlah 73.64. Edisi rasmi perlu disahkan daripada sumber asal sebelum paper.
- [Ukur] `MC.txt` hanya 27 pasangan, `mc30.json` 30.
- [Ukur] Pasangan unordered berulang: SimLex 1, WordSim 2, WordSim-R 1. WordSim-S dan WordSim-R berkongsi 103 pasangan; MC dan RG berkongsi 29.
- Lesen dataset belum disemak.

## Arahan

```
.venv/Scripts/python.exe scripts/audit_gaussian_comparison.py --out <fail baharu>
.venv/Scripts/python.exe scripts/audit_gaussian_followup.py --out <fail baharu>
python -m pytest tests/test_gaussian_comparison.py
```
