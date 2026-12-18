# Word2Energy — THRML bridge F1/F2 results

18 Disember 2026. Baseline dikunci dalam commit `8119d9b`. Checkpoint selector, J0 dan Word2Vec menggunakan Git LFS, dengan SHA-256 penuh dalam manifest. Corpus latihan dan video masih tersimpan secara tempatan.

## F1 — sampled gradient atas graf penuh

[Ukur] THRML di CPU tempatan mengira perbezaan momen antara graf pasangan dengan graf cross-coupling sifar. Kesemua tiga pasangan lulus gate yang dibekukan. Maksimum RMSE .008604, maksimum absolute error .031068 dan maksimum split R-hat 1.00255. Masa keseluruhan 13.89 s. Ketiga-tiga pasangan menggunakan center ID 0 secara kebetulan daripada pemilihan train. Oleh itu fixture mempunyai liputan center terhad. MLflow `921211844f144fb89fcaf08c4a9e2261`. [Data](../experiments/w2e/corpus103/thrml_selector_f1.json)

## F2 — empat update hibrid

[Ukur] Empat center daripada quartile frekuensi train berbeza, satu positif dan lima negatif setiap update, dimulakan daripada checkpoint yang sama dengan kawalan exact. Host mengira logits dan faktor loss secara exact. THRML mengira gradient score untuk 24 pasangan.

| Update | Relative gradient error | Relative trajectory error | Max RMSE pasangan | Max split R-hat |
|---:|---:|---:|---:|---:|
| 1 | .0817 | .0817 | .00923 | 1.00267 |
| 2 | .1030 | .0924 | .00875 | 1.00236 |
| 3 | .0773 | .0855 | .00856 | 1.00230 |
| 4 | .0711 | .0836 | .00875 | 1.00233 |

[Ukur] Semua gradient pair lulus gate, dan empat update selesai dalam 48.22 s di CPU tempatan. Ralat trajectory akhir ialah 8.36% daripada perubahan parameter kumulatif pada arm exact. Baris perkataan antara update tidak bertindih, jadi loss online sama pada kedua-dua arm dan ujian ini belum mengukur pengumpulan error apabila perkataan dilatih berulang kali. Tiada penilaian sinonim baharu. MLflow `60d1937caae54e82bbd0f9ecbb9716a0`. [Data](../experiments/w2e/corpus103/thrml_selector_pilot.json) · [Patch parameter](../experiments/w2e/corpus103/thrml_selector_pilot_delta.npz)

## Arah penyelidikan

[Inferens] F1 dan F2 menyokong terjemahan estimator gradient Word2Energy kepada THRML untuk graf penuh 298 spin per pasangan, dengan dua blok warna dan degree maksimum 6. Ini menunjukkan jalan awal kepada latihan hibrid. Latihan asal masih jauh lebih cekap kerana partition function boleh difaktorkan secara exact. Masa F2 sekitar 12 s per positif pada resipi diagnostik CPU, jadi resipi ini terlalu mahal untuk menyalin puluhan juta pasangan WT103 secara langsung.

[Inferens] Langkah terhad seterusnya ialah menguji sampel yang lebih pendek dan batch pasangan dalam satu program THRML, dengan pengulangan center yang sengaja dibina daripada train. Bandingkan gradient dan trajectory terhadap exact pada parameter semasa, serta ukur throughput per pasangan. Setelah resipi ini mempunyai ketepatan dan kos yang boleh diterima, jalankan latihan sambungan exact dan hybrid dengan pasangan, seed serta jumlah update yang sama, dan ukur MRR@10 daripada .12115 menuju .18157 pada panel development tetap. Keputusan development mesti disusuli panel baharu yang bebas sebelum membuat dakwaan semantik.

[Ukur] Kedudukan semasa masih .12115 untuk Word2Energy selector dan .18157 untuk Word2Vec 300. F1/F2 belum mengukur pergerakan skor semantik. Semua kiraan sampling ini dilakukan dengan simulator THRML CPU dan exact host scoring. Tiada ukuran cip fizikal.

Reproduksi dari root projek:

```powershell
$env:JAX_PLATFORMS = 'cpu'
.\.venv\Scripts\python.exe scripts/w2e_thrml_bridge.py
.\.venv\Scripts\python.exe scripts/w2e_thrml_pilot.py
.\.venv\Scripts\python.exe scripts/w2e_log_thrml_bridge.py
```

[Protocol](W2E_THRML_BRIDGE_PROTOCOL.md) · [Baseline manifest](../experiments/w2e/corpus103/baseline_checkpoint_manifest.json)
