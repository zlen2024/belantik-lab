# Keputusan S: spin membaca pilihan lembah dan skor, host cuma membilang (U .546 pada 300 perkataan baharu; konteks sahaja .642)

26 Disember 2026. TEST-2 dibuka sekali: 300 perkataan sebenar, 4,800 ayat (295 baharu; 5 pernah diskor dalam RAW-C, tanpa lima itu B1 = +.047), 3 seed; artikel sama seperti ujian R. Simulator THRML, bukan chip. Protokol beku `bf72843`: [PROTOCOL_S.md](../experiments/w2e/context_rows_v1/PROTOCOL_S.md).

**Cara.** Spin membaca padanan ayat dengan setiap lembah (1,024 sweep) dan padanan lembah dengan calon (256 sweep). Host membanding kiraan. Tiada selector, tiada bias kedalaman, tiada formula tenaga semasa membaca.

| Gate beku | Keputusan | |
|---|---|---|
| A1 bacaan spin / formula host, pseudo-word (panel **sudah dibuka**) | 1.034 [1.016, 1.053]; .691 lawan .685 | lulus |
| A2 betul − ayat dikocok | +.182 [.165, .199] | lulus |
| B1 U − .5 ≥ .03 | +.046 [.041, .052]; setiap seed .046–.047 | lulus |
| B2 lawan bahagian jauh artikel sama | +.023 [.017, .030] | lulus |
| B3 lawan kluster rawak | +.037 [.031, .044] | lulus |
| B4 landscape bertukar | 94% perkataan | lulus |
| Kawalan, coupling bacaan 0 (seed 0) | U .504 | lulus melalui pembinaan (semakan kod sahaja) |

**Bacaan**
1. **Skor** pilihan boleh dibaca daripada dua bacaan spin yang bebas; perbandingan akhir dan k-means kekal pada host. Ini mengelak selector G2 yang tersekat.
2. **Konteks sahaja, dibaca oleh spin juga, masih menang jauh:** +.142 lawan +.046 (beza −.096 [−.104, −.087]). Ukuran U tidak memerlukan perkataan itu.
3. A1 bukan perbandingan setara sepenuhnya: bacaan spin menamakan lembah dengan field sebenar baris itu, formula dengan tanda sahaja. Jangan kata spin lebih baik. Mutu M .708 berbanding .736 untuk formula campuran lembut yang skalanya ditala silang.
4. Separuh kesan B1 (.023 daripada .046) kekal dengan konteks jauh.

**Pembetulan selepas critic Opus** ([W2E_SPIN_PICK_CRITIC.md](W2E_SPIN_PICK_CRITIC.md); diagnostik selepas TEST dibuka)
- Bacaan ini ialah dot product tanh(h)·tanh(g) dengan noise, bukan landscape rantai. **Spin tanpa coupling yang dibanding oleh host mendapat U yang setara (.550 lawan .546)**; cosine biasa .549. Coupling di sini memindahkan perbandingan bit ke perkakasan, bukan menambah ketepatan.
- Dengan bacaan yang sama, A1: THRML .691, tepat .692, dot biasa .693. Sampel mengekalkan skor, bukan menambahnya.
- Mutu M bacaan spin .707 lawan satu baris .700: beza tidak dikesan (+.007 [−.005, .018], seed 0).
- Pada U, dua vector PCA .577 juga menang; menambah lembah kepada konteks menurunkan U.
- Lean (`Read.lean`, tiada `sorry`): bacaan lebih besar apabila s = t; dengan coupling 0 bacaan tidak bergantung pada s dan t.

**Reka bentuk yang gagal pada DEV.** Ayat menolak field terus (h + λg): M .703 lawan .729 dua lembah, beza −.026 [−.041, −.010]. Dua lembah + tolakan: .721. Konteks sahaja: .452. Tidak dibawa ke TEST (`shift_dev.py`).

**Host masih:** k-means, baris konteks, purata ayat, normalisasi, menulis program, membilang dan membanding. Rantai hub digunakan semasa latihan sahaja; bacaan menggunakan 48 kumpulan spin yang bebas. Jumlah kerja host belum tentu berkurang kecuali chip ada pembilang sendiri.
**Kos.** 6 run Modal T4, anggaran USD 0.16; bacaan di laptop.
