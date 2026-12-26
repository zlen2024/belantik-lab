# Track H: dua baris field setiap perkataan, spin memilih baris (sesi utama)
26 Disember 2026. Semua nombor [Ukur], tepat (transfer matrix), CPU, panel DEV Track C (100 pasangan), satu seed jadual, 3 seed k-means. Bukan THRML, bukan chip. TEST tidak dibina.

**Soalan.** Track E membuktikan ladder ada satu lembah sahaja bagi setiap perkataan. Adakah dua baris field h_1, h_2 dengan satu selector z lebih baik?

**Model.** p(z=k|c) ∝ exp L(baris konteks k, c); S(v|w,c) = log Σ_k p(k|c) exp L(h_k, v); L = nisbah log Z rantai 16 hub. Landscape ialah −log jumlah dua taburan, jadi ia *boleh* ada dua lembah [Inferens; bilangan lembah belum dikira]. Baris datang daripada k-means konteks **pada host** tanpa label (Track D). Jadi host yang menemui makna; spin hanya memilih dan memberi skor.
Ingatan: 2 baris calon + 2 baris konteks = 192 nombor setiap perkataan, sama seperti lawan dua prototaip.

M = purata SENSE dan TOPIC. "occ" = vector dipelajari daripada kemunculan sahaja; "mean" = purata dua perkataan asal diberi. Kluster pca200; skala dipilih pada separuh pasangan, diskor pada separuh lagi.

| Kaedah | occ M | mean M |
|---|---|---|
| Dua baris, tanpa konteks | .655 | .702 |
| Dua baris K=1.25, konteks dikocok | .650 | .696 |
| Jadual spin + konteks | .633 | .697 |
| Ladder satu baris (fallback pelan) | .671 | .726 |
| PCA-48 + konteks | .671 | .731 |
| **Dua baris, K=1.25** | **.696** | **.751** |
| **Dua baris, K=0** | **.702** | **.756** |
| Dua vector, jadual spin (cosine) | .730 | .777 |
| Dua vector, PCA-48 | .764 | .809 |

Beza berpasangan dua baris K=1.25: lawan ladder +.025 [.018, .031] / +.025 [.019, .031]; lawan PCA + konteks +.024 [.006, .043] / +.019 [.006, .031]; lawan konteks dikocok +.046 / +.054; lawan K=0 **−.006 [−.009, −.003]** / −.005 [−.008, −.003]; lawan dua vector jadual spin −.034 / −.026; lawan dua vector PCA −.069 / −.058.

**Bacaan**
1. Memberi setiap makna baris sendiri lebih baik daripada membahagi satu baris, dan mengalahkan penambahan vector termasuk PCA.
2. Rantai **tidak membantu** semasa memilih atau membaca di sini; ia sedikit merugikan. Faedah rantai yang terbukti kekal pada latihan jadual sahaja.
3. Dua vector biasa pada ingatan yang sama masih menang.

**Had.** Skala .35-.5 dipilih selepas melihat bahawa julat pertama (≥ 1) berada di hujung; K=1.25 masih memilih .35, hujung julat baharu. Rival juga ditala pada DEV yang sama secara cross-fit. Baris tidak dilatih oleh spin.
Skrip: `.tmp/tracks4/H/two.py`, `two_wide.py`; log `pca48.log`, `pca200.log`, `wide.log`.
