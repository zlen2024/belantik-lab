# Rantai hub lawan jadual carian, kedua-duanya disampel THRML (27 Disember 2026)
Protokol beku `8d002d5` (`experiments/w2e/sim9_v3/PROTOCOL.md`), keputusan `result.json`. Simulator THRML, bukan chip. DEV sahaja; sembilan benchmark dan `final_*` tidak dibuka.

**Ringkas: rantai tidak lebih baik.** Satu jadual integer 1,025 nilai di CPU, yang diberi kiraan spin sebenar, menggantikan rantai dengan 5.5× kurang sweep, tetapi 4× lebih banyak bacaan hub.

| Lengan (3 seed, 28M pasangan) | Sweep | Bacaan setiap hub | Persetujuan guru | Skor manusia DEV |
|---|---|---|---|---|
| Rantai K 1.25, THRML | 1,408 | 8 | 81.6 | 55.7 |
| **Tanpa rantai + jadual, THRML** | 256 | 32 | **82.5** | 54.0 |
| Tanpa rantai + jadual, tepat | – | – | 83.5 | 54.7 |
| Rantai, tepat | – | – | 82.9 | 55.4 |
| Word2Vec, pasangan sama | – | – | 85.8 | 55.4 |

| Peraturan (d = rantai − jadual, persetujuan guru) | Nilai [95% CI pasangan] | Keputusan |
|---|---|---|
| Rantai lebih baik: CI d > 0 dan setiap seed > 0 | −.90 [−2.36, .50]; seed −.37, −1.74, −.59 | **tidak** |
| Jadual menggantikan rantai: had atas CI d < +1 | .50 | **ya** |
| Jadual THRML / tepat (jangkaan ≥ .95) | .99 [.97, 1.01] | seperti dijangka |

## Had
- **Skor manusia condong ke arah sebaliknya:** rantai +1.75 [−.20, 3.86]. Ini ukuran kedua dan CI merangkumi 0, jadi ia bukan dakwaan, tetapi ia juga bermaksud jadual belum terbukti setara pada skor manusia.
- Ini perbandingan dua reka bentuk (rantai, jadual, bacaan dan sweep berbeza serentak), bukan kesan coupling sahaja.
- Coupling di dalam setiap wheel dipakai oleh kedua-dua lengan. Keputusan ini tentang 62 edge rantai sahaja.
- Rantai masih menjimatkan bacaan dan satu carian jadual di CPU. Nilainya pada chip bergantung pada kos bacaan lawan sweep, yang belum diukur.
- CI tidak meliputi variasi seed.
- Kos Modal: USD .58 (anggaran). Jumlah fasa kira-kira USD 4.22 daripada had USD 5; bil belum disemak.

**Akibat:** latihan THRML akhir memakai jadual tanpa rantai: masa GPU 2.6× lebih pendek dan graf lebih mudah diletakkan (512 spin bersambung, degree maksimum 6).
