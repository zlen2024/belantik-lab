# Word energy embedding (distill, V = 5,000, D = 48): PCA menang tipis, matlamat G0–G5 lulus

26 Disember 2026. Simulator THRML, bukan chip. Protokol beku `8cf0ca1`, penyelewengan mesin `8ee2eba`; hakim TEST dibuka sekali (`opened.lock`).

**Soalan:** bolehkah graf Ising bersambung, bermula daripada nombor rawak, belajar makna daripada guru melalui sampel THRML, dan memberi setiap perkataan energy landscape yang membawa makna itu?

**Jawapan:** ya, dalam simulator. Tetapi PCA terus daripada vektor guru masih lebih baik sedikit dan jauh lebih murah. Ilmu makna datang daripada guru (Google News, RoBERTa2Static, ranking Qwen), bukan ditemui oleh spin.

## Hakim utama: 1,363 perkataan carian, sinonim WordNet lawan 100 pengalih sama kekerapan
Gain = AUC − .5 (0 rawak, .5 sempurna), purata 3 seed.

| Lengan | Gain | MEN | SimLex | WordSim |
|---|---|---|---|---|
| Guru penuh (1,068D) | .417 | .800 | .429 | .789 |
| PCA-48 guru | .393 | .756 | .399 | .700 |
| Word2Vec, pasangan sama (tepat) | .389 | .767 | .424 | .740 |
| Spin, gradient tepat | .374 | .696 | .377 | .707 |
| **Spin, sampel THRML, K = 1.25** | **.369** | .692 | .365 | .697 |
| Spin, K = 0, CPU puratakan hub (tepat) | .313 | – | – | – |
| Spin, sampel THRML, K = 0 | .278 | .468 | .219 | .418 |
| Spin dari kosong (WikiText, sampel) | .192 | .508 | .176 | .405 |
| J = 0 / guru dikocok (1 seed) | −.001 / −.015 | – | – | – |

MEN, SimLex dan WordSim sudah pernah dilihat dalam projek ini: deskriptif sahaja. Kekerapan perkataan dikeluarkan (partial Spearman), jadi tidak setanding terus dengan nombor dalam paper.

## Syarat
| Syarat | Keputusan [95% CI] | |
|---|---|---|
| G0 sah | guru .417; kawalan ≤ .015 | lulus |
| G1 lawan dari kosong | +.177 [.166, .188] | lulus |
| G2 rantai | +.091 [.084, .098]; setiap seed ≥ +.089 | lulus |
| G3 sampel / tepat | .986 [.982, .991] | lulus |
| G4 bentuk landscape / vector | .970 [.965, .974] | lulus |
| G5 bahagian tenaga bukan spin tunggal | .336, .338, .334 | lulus |
| G6 setanding PCA-48 | .939 [.924, .953], perlu ≥ .95 | **gagal: PCA menang** (−.024 [−.030, −.018]) |

Lawan Word2Vec: .948 [.938, .958], kalah. Lawan CPU puratakan hub: +.057 [.051, .062], rantai menang. CI meliputi perkataan carian, bukan seed.

## Energy landscape
E_w(t) atas 48 spin konteks, ditakrif dalam `landscape_v1/landscape.py`. Skor latihan pasangan (w, v) ialah tepat purata exp(−E_w) atas corak v.
- Membandingkan dua perkataan melalui **bentuk tenaga sahaja** memberi gain .358 (vector .369).
- 33–34% varians tenaga bukan jumlah spin tunggal. K = 0 sudah 27%, jadi kebanyakannya datang daripada wheel; rantai menambah kira-kira 7 mata.
- THRML lawan formula: slope 1.002, corr .904 (noise 8,192 sweep), min hub .1656 lawan .1667 (`verify.json`, 256 perkataan, seed 0).
- Landscape **tidak lebih baik** daripada vector untuk mencari sinonim. Rajah: `landscape_words.png` (20 perkataan dipilih tangan, ilustrasi).

## Had
- Protokol menulis 4.9 juta pasangan; yang sebenar ialah 4,669,440 (19 chunk penuh), termasuk pasangan simpanan yang dilangkau.
- Simulator. Skor dan landscape dinilai oleh CPU dengan formula; CPU juga mengira cosine guru, memilih pasangan dan mengemas kini jadual.
- Guru v3 dahulu dipilih memakai panel sinonim WordNet. Perkataan carian panel itu dibuang, tetapi risiko kecil kekal. Dengan Google News sahaja (gradient tepat): .336, PCA .355.
- Hanya field dilatih; J dan K tetap. 5,000 perkataan. Satu vektor setiap perkataan: tiada makna mengikut ayat.
- PCA melihat vektor penuh guru, termasuk pasangan yang disembunyikan daripada spin.
- Kawalan 1 seed. Kos Modal dianggar USD 0.32 (bil belum disemak).
- Syarat pengedaran vektor guru belum disemak, jadi embedding belum patut diterbitkan.

## Tambahan deskriptif: MRR@10 (selepas TEST dibuka, tiada gate)
`mrr.py`, 1,363 perkataan carian, 4,997 calon, purata 3.05 sinonim setiap carian (pasangan yang berkongsi 4 huruf awal tidak dikira). Purata 3 seed; CI atas perkataan.

| Model | MRR@10 [95% CI] | Hit@10 |
|---|---|---|
| Guru 1,068D | .263 [.245, .281] | 54% |
| Word2Vec, pasangan guru | .243 [.226, .261] | 46% |
| PCA-48 guru | .226 [.207, .244] | 44% |
| **Spin, sampel THRML, dengan rantai** | **.186 [.170, .202]** | 36% |
| Spin, tanpa rantai | .046 [.039, .054] | 12% |
| Word2Vec dari kosong | .030 [.024, .036] | 8% |
| Spin dari kosong | .023 [.018, .028] | 6% |
| Rawak | .002 | 1% |

Jurang dengan PCA lebih besar di sini (82%) daripada pada gain (94%). Tidak setanding dengan panel lama 60 perkataan (v3 .286, v4 .246): vocabulary, carian dan dimensi berbeza.

## Pembetulan 27 Disember 2026: G2 rantai
Lengan "tanpa rantai" di sini memakai sasaran yang tidak boleh dicapainya: tanpa rantai, P hub paling tinggi kira-kira .52, sedangkan sasaran menghampiri 1 (Track D, `scale5_tracks/TRACK_D.md`). Jadi kelebihan +.091 dan jurang MRR@10 .186 lawan .046 **melebihkan** kesan rantai. Dengan kawalan yang ditala penuh pada 30,168 perkataan, rantai masih mendahului (+3.6 mata pada sembilan set), tetapi satu jadual carian di CPU mengatasi rantai (`W2E_SIM9_RESULT.md`). Angka asal dikekalkan.
