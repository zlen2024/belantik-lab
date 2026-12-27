# Ujian akhir sekali: student spin 96 dimensi (27 Disember 2026)
Simulator THRML, bukan chip. Protokol beku `6738e0e`, baseline `62d749f`, syarat masuk `ee74d63`, ujian dibuka sekali `2c4be3e`. Semakan bebas: [CRITIC_FINAL.md](scale5_tracks/CRITIC_FINAL.md) (semua skor dikira semula dan sepadan, kecuali Word2Vec 300 tempatan yang tidak diulang).

**Ringkas:** student spin mendapat 59.9 lawan Google News centred 54.2: **menang** (F1). Ia **kalah** kepada Word2Vec 96 dimensi yang diajar oleh guru yang sama, 61.7 (F2). F1 lebih menguji guru daripada spin: guru mengandungi Google News, dan PCA serta Word2Vec daripada guru itu juga melepasi Google News.

100 x Spearman, purata 3 seed, semua model pada pasangan yang sama:

| Model | SimVerb (1,810) | MTurk-771 (524) | Rare Words (384) | Purata |
|---|---|---|---|---|
| Guru (300 dimensi) | 48.0 | 73.0 | 66.8 | 62.6 |
| Word2Vec, guru dan peraturan pasangan sama | 46.9 | 72.4 | 65.8 | 61.7 |
| Spin, formula tepat | 46.5 | 71.8 | 64.6 | 60.9 |
| Rantai, formula tepat | 44.9 | 71.3 | 63.9 | 60.0 |
| **Spin, sampel THRML** | **45.2** | **70.9** | **63.6** | **59.9** |
| PCA-96 guru, p 1 / p 1.5 | 42.5 / 41.3 | 69.8 / 68.2 | 63.8 / 62.4 | 58.7 / 57.3 |
| Google News, centred / biasa | 41.1 / 39.8 | 65.2 / 63.5 | 56.4 / 55.1 | 54.2 / 52.8 |
| Word2Vec 300 tempatan, centred / biasa | 28.7 / 28.1 | 60.5 / 59.2 | 49.9 / 48.9 | 46.4 / 45.4 |

| Syarat | Beza [CI pasangan]; [CI perkataan] | |
|---|---|---|
| F0 THRML / tepat, DEV | .98 [.97, 1.00] | lulus |
| F1 − Google News centred | +5.65 [3.60, 7.78]; [2.12, 9.35] | **menang** |
| F2 − Word2Vec, guru sama | −1.79 [−2.62, −.99]; [−3.25, −.37] | **kalah** |
| − PCA-96 p 1 | +1.16 [−.15, 2.50] | tidak dapat ditentukan |
| − guru | −2.67 [−4.09, −1.29] | lebih rendah |

F1 menang pada ketiga-tiga set mengikut CI pasangan; pada Rare Words CI perkataan merangkumi 0 ([−1.22, 15.87]).

**Pecahan F2 (selepas ujian, exploratory):** −1.06 [−1.85, −.27] antara THRML dan formula tepat, −.73 [−1.44, −.02] antara formula tepat dan Word2Vec. Tafsiran: kira-kira 60% jurang mungkin daripada noise persampelan (bercampur dengan cabutan pasangan yang sedikit berbeza). Bakinya mungkin ketepuan wheel atau saiz langkah yang tidak ditala; fail sedia ada tidak dapat memisahkannya.

## Had
- Distillation: makna datang daripada guru (Google News, v3, v2-wide, Qwen2-VL). Pencemaran pralatihan tidak boleh diaudit.
- Rare Words: 384 daripada 1,822 pasangan, hampir semuanya perkataan kerap. Tiada dakwaan tentang perkataan jarang.
- v4 dikeluarkan atas permintaan pengguna selepas keputusan sembilan set diketahui; pembanding Google News lebih mudah. Tiada dakwaan menang ke atas v4.
- Had berhenti lebar CI > 3 dalam PLAN2 tidak dipatuhi untuk F1 (lebar 4.18); diisytihar sebelum skor dibuka.
- Lr Word2Vec ditala pada 56M, resipi spin tidak. Lr terbaik berada di hujung grid, jadi kekalahan F2 mungkin dipandang rendah, bukan dilebihkan.
- Pembetulan pendedahan dan istilah "pasangan sama": `PROTOCOL.md`, Pindaan 2.
- CPU menyimpan jadual, menjumlah kiraan, memakai lookup, mengemas kini field dan mengira cosine. Tiada ukuran chip, kelajuan atau tenaga.
- Tiga set ini kini ditutup untuk projek ini. Kos ~USD 1.11; jumlah fasa ~USD 5.33 (anggaran, bil belum disemak).
