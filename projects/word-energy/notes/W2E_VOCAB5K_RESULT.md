# Keputusan: 5,000 perkataan, latihan daripada sampel THRML dengan kiraan integer

26 Disember 2026. Simulator THRML, bukan chip. Protokol dibekukan dalam `afbdf43`; TEST (300 artikel WikiText-103 yang belum pernah digunakan) diskor sekali.

**Verdict: semua syarat lulus. Rantai wheel masih belajar pada V = 5,000 dan 4.8M positif apabila host hanya menambah atau menolak kiraan spin. Word2Vec masih menang: model spin mencapai 87% daripadanya.**

| Lengan, D = 48, 3 seed | Gain (AUC − .5) |
|---|---|
| Word2Vec | .0981 |
| Tepat, K = 1.25 | .0913 |
| **Sampel THRML, K = 1.25** | **.0850** |
| Tepat, K = 0 | .0588 |
| Sampel THRML, K = 0 | .0579 |
| Kawalan J = 0 / konteks dikocok (1 seed) | .0006 / −.0001 |

| Syarat | Keputusan [95% CI artikel] | Lulus |
|---|---|---|
| V1 sampel / tepat ≥ .90 | .931 [.924, .938] | ya |
| V2 kesan rantai > 0 | +.0271 [.0252, .0289] | ya |
| V3 tepat / Word2Vec ≥ .90 | .931 [.923, .939] | ya |
| Kawalan ≤ .01 | .0006 | ya |
| Sampel / Word2Vec (dilaporkan) | .866 [.855, .877] | – |

## Apa yang berubah daripada versi 1,000 perkataan
- Host tidak lagi mendarab ralat atau learning rate. Ia membaca setiap hub 8 kali dan, bagi setiap bacaan yang salah, menambah atau menolak beza kiraan spin.
- K naik dari 1 ke 1.25; kesan rantai naik dari +.0107 ke +.0271. V, data, K dan peraturan berubah serentak, jadi puncanya tidak diasingkan.

## Kerja yang masih dibuat oleh host
Memilih pasangan, menulis field, menukar program tiga fasa, membilang spin, menambah integer, dan **mengira P(y) tepat serta purata hub semasa menilai**. Jadi ini bukan latihan tanpa CPU.

## Pilot satu bacaan (sgns_count_v1)
V = 1,000, D = 24, DEV lama, 1 seed: satu bacaan hub setiap pasangan memberi .0638 = 92% tepat, 83% Word2Vec. Model noise meramalkan .0637. Pada V = 5,000 model noise yang sama meramalkan hanya 83% daripada tepat, sebab itu 8 bacaan dipilih.

## Had
- Simulator dengan conditional sampler dan RNG sendiri; slope P(y) hub .948, jadi hub sedikit kurang panas.
- Kawalan satu seed. Gain merentas V tidak boleh dibanding terus.
- Persamaan makna diuji kemudian: [W2E_MEANING5K_RESULT.md](W2E_MEANING5K_RESULT.md).
- Sampel / tepat .931 lebih rendah daripada .970 pada D = 48 versi lama; peraturan integer lebih noisy atau K lebih perlahan, tidak diasingkan.
- `test_final.py` gagal sekali sebelum TEST dibuka kerana fail percubaan DEV berada dalam `runs/`. Fail itu dipindahkan; skrip beku tidak diubah.

Kos Modal: dianggar USD 1.5 (T4, 8 run + probe); bil sebenar tidak disemak.

## Pembetulan selepas kritikan bebas (26 Disember 2026)
Sumber: `notes/scale3_tracks/TRACK_F.md`. Nombor dan verdict beku tidak berubah.
- J = 0 dan data dikocok ialah **semakan sifar**. Ia tidak membuktikan coupling lebih baik daripada cara lain.
- K = 0 ialah pembanding yang lemah. Bila host mempuratakan P(y) antara hub semasa latihan (gradient tepat, seed 0, DEV sahaja), gain ialah .0858, lawan .0598 bagi K = 0 biasa dan .0956 bagi rantai. Jadi purata mudah oleh CPU memulihkan kira-kira 73% kesan rantai. Versi sampel belum diuji.
