# Keputusan: embedding daripada sampel spin menyimpan persamaan makna

26 Disember 2026. [Protokol beku](../experiments/w2e/meaning_v1/PROTOCOL.md) (commit 8d14ab2). Nombor penuh: `experiments/w2e/meaning_v1/result.json`. Embedding daripada [W2E_CHAIN_RESULT.md](W2E_CHAIN_RESULT.md), tiada latihan semula. Simulator, bukan chip.

**Verdict: embedding yang dilatih dengan sampel THRML menyimpan persamaan penggunaan perkataan, dan rantai spin membantunya. Pada ukuran beku ia mengatasi Word2Vec, tetapi kelebihan itu hilang dengan satu cara membaca yang lain. Jadi dakwaan yang selamat ialah "setanding", bukan "lebih baik".**

Ukuran = Spearman selepas kesan kekerapan dibuang, purata 3 seed, selang bootstrap atas perkataan. **Usage** = 499,500 pasangan lawan PPMI daripada 1,550 artikel lain (persamaan penggunaan, bukan penilaian manusia; rujukan ini berkorelasi .65 dengan MEN). **MEN** = penilaian manusia, 118 pasangan sahaja.

| Lengan | Usage D = 24 | Usage D = 48 | MEN D = 48 |
|---|---|---|---|
| Word2Vec | .398 | .373 | .509 |
| Tepat, K = 1 | .463 | .484 | .536 |
| **Sampel, K = 1** | **.450** | **.470** (.449–.491) | **.518** (.309–.688) |
| Sampel, K = 0 | .390 | .396 | .424 |
| Kawalan J = 0 / dikocok | .001 / .017 | tidak dijalankan | (D = 24) .012 / .014 |

| Syarat | Keputusan |
|---|---|
| M1 ada makna, mengatasi kawalan | lulus: +.449 dan +.433 lawan J = 0 dan kocok |
| M2 sampel / Word2Vec ≥ .90 | lulus: 1.26 (1.23–1.29); verdict beku "menang" |
| M3 rantai membantu | lulus: +.074 (.064–.083), setiap seed > +.067 |
| M4 MEN > 0 | lulus |

Pada MEN, sampel tolak Word2Vec = +.010 (−.091 hingga .120): tidak dapat dibezakan. Kesan rantai pada MEN juga tidak pasti: +.095 (−.018 hingga .230).

## Adakah ia benar-benar mengalahkan Word2Vec? (diagnosis selepas skor, D = 48)
Protokol memakai lr yang dipilih untuk tugasan jiran, jadi Word2Vec diberi peluang kedua: lr .02 hingga .28, dipilih pada ukuran ini sendiri, dan enam cara membaca. Tiada selang keyakinan di sini.

| Cara membaca (lr terbaik setiap lengan bagi usage) | Word2Vec usage / MEN | Sampel K = 1 usage / MEN |
|---|---|---|
| Vektor tengah (beku) | .394 / .486 | .470 / .518 |
| Tengah + konteks | .444 / .600 | .496 / .576 |
| Tengah + konteks, purata semua perkataan ditolak | .433 / .597 | .435 / .584 |

- lr bukan puncanya: vektor tengah Word2Vec memuncak sekitar lr .1.
- Sebahagian besar kelebihan model spin datang daripada arah yang dikongsi oleh semua vektor. Apabila arah itu dibuang, usage seri; pada MEN Word2Vec sedikit lebih tinggi.

## Had
- Cosine dikira oleh CPU. Spin tidak mengira persamaan antara dua perkataan tengah.
- Usage bukan sinonim. Jiran terdekat masih kasar: `river` memberi western, area, basin, mi, missouri; `team` memberi coach, somerset, win, their, match; `king` dan `church` lemah bagi kedua-dua model.
- V = 1000, satu corpus kecil, 3 seed; selang meliputi perkataan, bukan seed.
- Kawalan hanya pada D = 24.
- Model Word2Vec lr rendah (`runs/w2v_low_*.npz`) dilatih secara lokal selepas skor, untuk diagnosis sahaja.
