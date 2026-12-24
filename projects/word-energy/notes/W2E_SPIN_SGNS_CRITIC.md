# Kritikan: SGNS dilatih oleh spin bersambung (Langkah 0 dan 1)

24 Disember 2026. Critic: Claude Opus 5.6. Disemak: [keputusan](W2E_SPIN_SGNS_RESULT.md), [protokol beku](W2E_SPIN_SGNS_PROTOCOL.md) (commit `3ea23a1`), kod dan JSON dalam `experiments/w2e/sgns_spin_v1/`, dan dua run MLflow (`2b8b1074…`, `35085fd2…`).

Label: [Ukur-C] = diukur oleh critic, DEV atau FIT sahaja. [Rekod] = angka dalam fail projek. [Inferens] = tafsiran. TEST tidak diskor semula. Tiada fail sedia ada diubah.

## Ringkasan

1. **Verdict "gagal" kekal.** R1 = .760 [.688, .826] dikira ikut protokol. Dengan lr terbaik pun, nisbah DEV hanya .85, masih bawah .90.
2. **Jurang .76 dibesarkan oleh peraturan lr.** Peraturan itu memilih lr .4 untuk Ising, sedangkan lr .8 memberi gain DEV 12% lebih tinggi. Ayat RESULT bahawa lr bukan punca utama perlu dibetulkan.
3. **Penjelasan "y tiada field untuk nisbah 1:5" disokong kuat**, termasuk oleh tiga ujian baharu yang boleh menyangkalnya. Tetapi bahagian "dimensi tepu" bukan sebab yang ditunjukkan pada run yang gagal.
4. **Hipotesis utama belum diuji.** Tiada embedding dilatih daripada sampel.

## 1. Kritikan eksperimen

### Penemuan

| # | Tahap | Penemuan | Bukti |
|---|---|---|---|
| E1 | **Tinggi** | Toleransi lr .005 ialah AUC mutlak, tetapi gain hanya kira-kira .05. Jadi ia membenarkan kehilangan kira-kira 10% gain, sama besar dengan margin lulus 10%. | `run.py:15`; `lr_choice.json`: Ising .5435 (lr .4) lawan .5480 (lr .8). Beza .0045, jadi .4 dipilih. Bagi Word2Vec, beza .1 lawan .2 ialah .0053, jadi lr terbaik kekal. Kesannya berat sebelah terhadap Ising. |
| E2 | **Tinggi** | "lr tidak menjelaskan jurang secara utama" tidak disokong oleh ujian yang dibuat. Diagnosis `scale` hanya mencuba lr .433; lr .8 tanpa offset tidak pernah diuji pada 3 seed. | `diagnose.py:40`. [Ukur-C] Jadual A: nisbah .76 → .85. |
| E3 | Sederhana | Kesan offset .76 → .95 bercampur dengan lr: baris asas guna lr .4, baris offset guna lr .8. | Pada lr .8 yang sama: .85 → .95. Pada lr .4 yang sama: gain .0448 → .0568. Offset masih membantu dalam kedua-duanya. |
| E4 | Sederhana | "Field menjadi tepu" disokong dengan angka 48% daripada run data 16×, bukan run yang gagal. | Run yang gagal: 9–11% dengan \|tanh\| > .9 [Ukur-C, checkpoint]. Pada lr .8, 30% tepu tetapi gain lebih tinggi. |
| E5 | Sederhana | J = 0 ialah kawalan yang lemah. Gradientnya sifar secara algebra, jadi lengan itu sama dengan `random` hingga digit terakhir. Ia mengesan kebocoran kod, bukan sama ada model belajar hubungan perkataan. | `step1_result.json`: `exact_J0` = `random`. RESULT mengakui gradient sifar, tetapi "kawalan lulus" tidak menambah bukti bebas. |
| E6 | Rendah | "Grid lr beku berhenti di bawah titik Word2Vec diverge" salah. Grid mengandungi .4 dan .8, dan kedua-duanya NaN. | `run.py:13`, `lr_choice.json` |
| E7 | Rendah | Selang bootstrap hanya mengambil kira artikel, bukan seed. Negatif juga diambil merentas artikel. Selang mungkin sedikit sempit. | `evaluate.py:19-22`, `data.py:58` |
| E8 | Rendah | Rekod MLflow Step 1 menulis seed `0` walaupun 3 seed digunakan, dan `params` kosong. | run `35085fd2…` |

### Jadual A: lr diperiksa semula [Ukur-C, DEV, 600k, 3 seed]

| Model | lr: gain |
|---|---|
| Word2Vec | .2: **.0592**, .25: .0590, .3: .0571 |
| Ising J = .5 | .4: .0448, .8: **.0503**, 1.6: .0485, 3.2: .0111 |
| Word2Vec + offset | .2: **.0607**, .3: .0596 |
| Ising J = .5 + offset | .4: .0568 [Rekod], .8: **.0579**, 1.6: .0553 |

Baseline Word2Vec adil: optimumnya berada di dalam grid dan NaN pada lr ≥ .4 tidak merugikannya. Skala permulaan juga bukan punca (.0448 lawan .0454) [Rekod].

### Yang diperiksa dan tiada masalah

- **Kebocoran:** tiada ditemui. FIT/DEV/TEST dibahagi ikut artikel sebelum pasangan dibina, vocabulary daripada FIT sahaja, dan `step1` menolak skor TEST kedua. Diagnosis membaca `dev`.
- **Tanda dan formula:** energy, skor, bias `y` dan gradient konsisten. Semakan Step 0 menggunakan enumeration yang tidak memanggil `score()`.
- **Metrik:** skor kekerapan sahaja memberi AUC .4998, dan token sama hanya .39% daripada negatif [Ukur-C, DEV]. Seri tidak menjelaskan jurang.
- **Estimator "split":** identitinya tepat (Lean, bawah), dan setiap nombor dalam update datang daripada spin THRML (`spin_sgns.py:146-155`). Ia unbiased terhadap taburan **chain terhingga**, bukan tepat terhadap model, kerana warm-up hanya 16. Pada embedding Ising yang sudah dilatih, slope 1.008 ± .007 tanpa offset dan 1.007 ± .007 dengan offset; bias rms ≤ .004 lawan gradient .08 [Ukur-C, pasangan FIT]. Jadi bias tidak dikesan pada ketepatan ini.

## 2. Kritikan hipotesis

**Adakah kegagalan ini menyangkal "SGNS boleh dilatih melalui spin bersambung"? Tidak. Ia belum diuji.** Ramalan yang gagal lebih sempit: "Ising J = .5, D = 8, tanpa field nisbah pada `y`, setara dengan Word2Vec dalam 10% pada 600k pasangan". Lengan itu memang belajar (gain .039 lawan .001). Gradientnya klasik dan tepat, jadi ia tidak memberi bukti tentang sampling.

### Penjelasan field `y` lawan alternatif

Teorinya kukuh: optimum SGNS ialah PMI − log k, dengan k = 5. Pada checkpoint, skor purata pasangan rawak ialah −1.67 (Ising) dan −1.73 (Word2Vec), dekat dengan −log 5 = −1.61 [Ukur-C, DEV]. **Kedua-dua** model membayar offset itu melalui dimensi. Bezanya, dot product tiada had, manakala setiap dimensi Ising terhad pada −.62.

Ujian yang boleh menyangkalnya [Ukur-C, DEV, 3 seed, 600k]:

| Ujian | Ramalan | Hasil |
|---|---|---|
| Offset tanda salah (+log 5), J = .5 | lebih teruk | .0327 lawan .0503 |
| Negatif 1:1, tanpa offset | jurang mengecil | .0468 / .0500 = **.94** |
| J = .25, tanpa → dengan offset | pulih walaupun J lemah | **.0047 → .0531** |

- **"J terlalu lemah":** benar sebahagiannya, tetapi kesannya kebanyakannya melalui offset. J = .25 dengan offset mengatasi J = .5 tanpa offset. J = 1 membantu kerana hadnya lebih longgar (−1.43 setiap dimensi) [Inferens].
- **"Kurang latihan":** menyumbang. lr .8 menaikkan nisbah ke .85, dan data 4× ke .88. Tetapi data 16× berhenti pada .90 [Rekod], jadi latihan sahaja tidak menutup jurang.

**Pembahagian jurang 24 mata yang lebih tepat [Inferens daripada DEV]:** kira-kira 9 mata daripada pilihan lr, 10 mata daripada offset, dan 5 mata masih tinggal pada 600k.

**Apa yang akan menyangkal penjelasan ini:** pada TEST baharu, dengan peraturan lr yang dibaiki, versi beroffset tidak lebih baik daripada versi tanpa offset.

### Adakah cadangan v2 sesuai?

Arahnya betul dan field tetap pada `y` ialah perubahan model yang paling kecil. Ia bukan jalan pintas: −log k diketahui daripada resipi, bukan dipelajari daripada data. Empat perkara perlu dibaiki sebelum dibekukan:

1. **Peraturan lr.** Tanpa ini v2 mewarisi E1. Guna lr dengan AUC DEV tertinggi (purata 3 seed), dan luaskan grid jika optimum berada di tepi.
2. **Lengan Ising tanpa offset** mesti dikekalkan, supaya kesan offset diuji pada TEST baharu dan bukan hanya pada DEV.
3. **Semakan Langkah 0 untuk field baharu.** Graf dan coupling sama, tetapi taburan `y` berubah. Ulang THRML lawan enumeration dengan offset.
4. **TEST.** WikiText-103 pernah digunakan untuk melatih v1. Itu bukan kebocoran bagi model yang bermula dari rawak, tetapi jangan panggil ia data yang tidak pernah dilihat projek. Tapis juga tajuk holdout dan PW-EVAL. Guna lebih banyak artikel: dengan 50 artikel, had bawah berada .07 di bawah nisbah, jadi nisbah sebenar .92 pun boleh gagal syarat ≥ .85.

Kawalan yang lebih berguna daripada J = 0 ialah pasangan yang dikocok: model dilatih dengan konteks positif yang diacak, dan gain sepatutnya hampir sifar.

## 3. Semakan Lean 4

Fail: `theory/W2ESpinSGNSCritic.lean` (SHA-256 `cdebf268…c9dc0`). Toolchain Lean 4.36.0, Mathlib `fc4f59e5…`. Command dari `theory/`: `lake env lean W2ESpinSGNSCritic.lean`. **Exit 0, tiada `sorry`**, satu amaran deprecation. Axiom bagi ketiga-tiga theorem: `propext`, `Classical.choice`, `Quot.sound` sahaja.

| Theorem | Kenyataan |
|---|---|
| `spin_dim_score_bounds` | jika 0 < τ < 1, \|u\| < 1, \|v\| < 1, maka log(1 − τ) < log(1 + τuv) < log(1 + τ) |
| `spin_score_lower` | skor D dimensi ≥ D · log(1 − τ) |
| `split_identity` | (P·E_l + (1 − P)·E_n) − E_l = (1 − P)(E_n − E_l) |

Padanan: τ = tanh J dengan J > 0, u = tanh h, v = tanh g. Padanan ini dan julat tanh ialah andaian yang dibaca daripada kod, bukan dibuktikan dalam fail itu. Bukti ini mengesahkan had −.62 dan algebra estimator. Ia **tidak** membuktikan bahawa had itu menyebabkan kegagalan, bahawa sampler sudah bercampur, atau apa-apa tentang hardware. Had itu sendiri tidak menghalang offset: 8 × −.62 = −4.97, lebih daripada cukup untuk −1.61. Kosnya ialah ruang yang tinggal untuk membezakan perkataan [Inferens].

## 4. Had kritikan ini

- Semua ujian baharu menggunakan DEV yang sudah banyak kali dilihat. Ia sesuai untuk diagnosis, bukan pengesahan.
- Ujian estimator menggunakan embedding seed 0 yang dilatih tanpa offset.
- Skrip critic berada dalam `.tmp/critic_spin/` (`c1.py` hingga `c4.py`), belum dilog ke MLflow.

## Tindakan seterusnya (satu)

**Bekukan dan jalankan semula Langkah 1 sahaja sebagai v2**, dengan field `−(log 5)/2` pada `y` dan offset yang sama untuk Word2Vec, lr dipilih ikut AUC DEV tertinggi (3 seed), lengan Ising tanpa offset dikekalkan, dan TEST baharu yang lebih besar. Langkah 2 menunggu keputusan itu. Verdict v1 tidak berubah.
