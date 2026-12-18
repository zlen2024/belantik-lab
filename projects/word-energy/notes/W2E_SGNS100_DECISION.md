# Keputusan selepas SGNS 100

SGNS 100 habis 10 epoch pada ketiga-tiga seed. Semua checkpoint dinilai dengan panel WordNet dan metric yang dibekukan. Seed 43 disambung daripada checkpoint selepas Modal preempt worker.

| Seed | MRR@10 cosine | Hit@10 | CE jiran |
|---|---:|---:|---:|
| 17 | 0.00833 | 0.01667 | 7.58082 |
| 29 | 0.01667 | 0.01667 | 7.57414 |
| 43 | 0.00167 | 0.01667 | 7.60107 |

Purata MRR@10 ialah 0.00889. Baseline frekuensi ialah 0.00167. Gain +0.00722 dengan had bootstrap kluster L95 −0.00426 dan U95 +0.01786 pada 47 kluster. Ia gagal kriteria L95 > 0. Warisan Word2Vec pretrained dalam panel ini ialah MRR@10 0.2356, dan ambang pembangunan 0.118.

Kiraan terus daripada train_pairs yang dibekukan memberi median 3 kemunculan sebagai center bagi vocabulary 150,000. Antara entri itu, 26,194 tidak pernah menjadi center dan 126,164 menjadi center kurang daripada 20 kali. Ini ukuran exposure center dalam sampel 10 juta pasangan berarah.

Coverage latihan pada panel lebih tinggi. Median center bagi 60 anchor ialah 429.5 dan median bagi 434 entri gold dalam vocab ialah 68. Sebanyak 7 entri gold tidak pernah muncul sebagai center. Oleh itu, pendedahan vocab yang tidak sekata menyokong ujian resipi standard tetapi belum menetapkan punca kegagalan panel.

Audit Astra membina semula draw negatif dan 999,936 pasangan yang digunakan pada epoch terakhir. Skor tetap tanpa interaksi dengan bias −log(5) dan offset sedia ada mendapat loss sekitar 2.428. Purata loss online SGNS 100 sekitar 2.712–2.714 pada stream yang sama. Ini perbandingan dengan loss online semasa optimizer terus mengemas kini weight, bukan penilaian checkpoint tetap atau bukti bahawa offset itu sendiri rosak.

Keputusan eksperimen seterusnya ialah latih implementasi Word2Vec skip-gram dengan negative sampling standard, d=100, pada teks WT103 train yang diluluskan. Kekalkan panel WordNet, senarai calon dan evaluator. Guna resipi standard dengan subsampling dan window rawak, rekod jumlah token dan pasangan sebenar, serta tetapkan learning rate sebelum run. Kawalan ini menguji sama ada pipeline latihan standard boleh menghasilkan baseline tempatan yang berguna. Oleh sebab resipi dan exposure berubah bersama, bandingannya menguji pakej latihan secara keseluruhan. Selepas ada baseline berguna, banding 100 lawan 300 pada resipi dan exposure yang sama jika kapasiti menjadi soalan seterusnya. GoogleNews pretrained kekal sebagai rujukan kebolehan benchmark pada data luar.
