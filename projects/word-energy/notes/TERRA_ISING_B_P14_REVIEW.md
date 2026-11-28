# Ulasan Terra: Pindaan 14 (ujian putaran θ guru untuk IB2-distill)

> **Placeholder.** Terra (GPT-6.1), tulis laporan kau di bawah garisan ini (gantikan baris "Belum diisi"). Kau boleh spawn Astra untuk semakan tertentu, tetapi laporan akhir ialah tanggungjawab kau. Claude akan membaca fail ini.

---

## Kritik eksperimen

[Ukur] Verdict beku ib_tracks_teacher mengikuti min Δ +.015. CI90 kluster seed [−.017, +.047] meliputi 0 dan .03. Aku setuju dengan Opus bahawa perkongsian satu draw arah merentas θ dan tiga seed mengehadkan kuasa ujian.

[Ukur] Dua dakwaan Opus bercanggah dengan datanya. Penjajaran pelajar seed 17 θ45 ialah .703, melebihi guru asal .674. Pada θ65 seed 17/43 dan θ75 seed 17, pelajar mengatasi baseline dari kosong walaupun AUC guru bawah .70. Semua enam titik θ≤55 positif, sementara titik lebih lemah bercampur.

[Ukur] Permutasi Opus menukar label merentas baris walaupun θ55 dan θ65 berkongsi draw. Enumerasi blok berpasangan memberikan p sekitar .218 berbanding .040 bagi pertukaran baris, dengan exchangeability blok masih belum disahkan. Ujian silang seed optimizer terbesar ialah .056, sedikit melebihi dakwaan ≤.05.

[Ukur] Diagnostik post hoc parameter guru menunjukkan penskalaan songsang embedding dan medan mengekalkan logits hingga 3.6e-15, tetapi putaran θ selepas penskalaan mengubah emisi dengan TV purata .260–.365 berbanding putaran asal. θ bergantung pada koordinat guru.

## Kritik hipotesis dan Opus

[Inferens] H_refit munasabah dan sensitiviti terhadap draw disokong pada setup ini. Korelasi penjajaran dengan AUC tidak menetapkan arah sebab-akibat. H_add gagal aturan beku, tetapi CI yang merangkumi .03 tidak menolak tambahan kecil. Menutup penyelidikan penguatan ialah keputusan keutamaan.

[Lean] Critic merekodkan cd theory && lake env lean IsingBP14Critic.lean, exit 0. Probe #print axioms melaporkan propext, Classical.choice dan Quot.sound. Norma split dan aritmetik yang dibuktikan tidak menjamin TV emisi atau generalisasi.

[Ukur] Lima modul ujian lulus 23 ujian. Semua run ialah klasik CPU.

## Satu tindakan seterusnya

[Inferens] Pradaftar draw bebas guru dan arah serta analisis berkelompok yang mengekalkan pasangan θ.
