# P: pakej embedding; dua lembah hanya bagi perkataan yang layak (dibekukan 26 Disember 2026 sebelum kod menyentuh data)
Reka bentuk: critic Opus, `notes/W2E_SPIN_PICK_CRITIC.md` §7. Satu perubahan: baris akhir dilatih daripada 80% artikel latihan sahaja, jadi keputusan "layak" memakai baris yang sama yang dikeluarkan dan tiada latihan kedua.
**Baris.** Resipi beku (k = 2, 1,920 pasangan setiap baris, K = 1.25, jadual seed 0), dilatih oleh sampel THRML dalam kumpulan 300 perkataan (turutan hash). Perkataan: rank ≥ 300, ada guru, > 2 huruf, ≥ 400 konteks pada 80% artikel, ≥ 12 ayat pada 20% artikel yang ditahan (artikel berbeza, ≤ 32).
**Layak.** U perkataan itu pada artikel latihan yang ditahan (kiri memilih, kanan menilai; jangkaan tepat bacaan) − .5 > τ. Jika tidak: satu baris jadual.
**τ** dipilih sekali daripada {0, .02, .04} pada DEV-3: antara yang lulus P1 dan P2, yang memberi paling banyak perkataan layak.
**Data.** DEV-3 = 200, TEST-3 = 600 perkataan pertama (hash `pack-v1`) yang tidak pernah diskor (panel, prereg, R, S, RAW-C). DEV-3 daripada bahagian DEV, TEST-3 bahagian TEST; artikel skor sama seperti ujian lama. 1 seed.

| Gate | Lulus jika (bootstrap 95% atas perkataan; TEST-3 dibaca dari kiraan spin, 1,024 / 256 sweep) |
|---|---|
| P1 | Layak: U − .5 ≥ .04, had bawah > 0 |
| P2 | U(layak) − U(tidak layak, dua lembah juga): had bawah > 0 |
| P3 | Layak: U − U(kluster rawak) dan U − U(jauh): kedua-dua had bawah > 0 |
| P4 | Spearman dengan cosine guru: purata dua lembah / satu baris jadual ≥ .90 (perkataan layak lawan 5,000 perkataan) |
| P5 | Pakej: satu arahan memberi hash dan contoh yang sama; had ditulis dalam model card |

Dilaporkan: konteks sahaja, dua vector PCA-48, cosine biasa tanpa spin.
**Kill.** DEV-3 (baris tepat) gagal P1 atau P2 bagi semua τ → pakej satu baris, dua lembah demo berlabel, TEST-3 tidak dibuka. TEST-3 gagal → sama, tiada resipi kedua. Berhenti jika NaN, sampel/tepat < .90 (U − .5, DEV-3), atau kos > USD 3.
