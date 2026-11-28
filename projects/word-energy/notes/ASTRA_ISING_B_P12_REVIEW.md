# Ulasan Astra: Pindaan 12 (IB2-distill)

> **Placeholder, TERTANGGUH; kini diserahkan kepada Terra (GPT-6.1), yang boleh spawn Astra.** Astra mencapai had penggunaan pada 28 November 2026. Rujuk semula sekitar **pukul 2 petang**: hantar prompt Pindaan 12 yang sama (keputusan dalam `ISING_B_RESULTS.md`, critic Opus dalam `ISING_B_P12_CRITIC.md`). Sementara itu, eksperimen diteruskan menggunakan critic Opus 5.5 dan Claude. Astra, tulis laporan kau di bawah garisan ini (gantikan baris "Belum diisi"). Claude akan membaca fail ini.

---

## Kritik eksperimen

[Ukur] Kedua-dua arm lulus R3. IB2d0 bermula dengan κ kecil dan π sifar, lalu mencapai AUC 50:50 .78–.84. Pemetaan z=0 ↔ h=+1, prior, KL berwajaran guru dan pemilihan restart mengikut KL sepadan dengan spec. Loader memuat NPZ sintetik lengkap, tetapi fit mengambil parameter guru dan latihan mengambil TRAIN. Label EVAL digunakan untuk pemarkahan dan pasangan yang sama digunakan bagi semua arm.

[Ukur] Metadata menyatakan 600 update tetapi sejarah menunjukkan 6,000 seperti spec. Distill diulang bagi kedua-dua arm, iaitu 18 restart berbanding sembilan dalam bajet. Timer optimizer bermula selepas fit. Ini menjejaskan rekod kos.

[Ukur] AUC 50:50 IB2d sebelum latihan .82–.84 dan selepasnya .83–.84. IB2d0 berubah daripada .60–.61 kepada .78–.84. Gain co-occurrence IB2d0 naik daripada .0001–.0002 kepada .10–.13. IB2d0 menerima code, bias dan medan tengah daripada fit bersama, sementara κ dan π direset.

[Inferens] Latihan mengekalkan pemisahan tinggi pada IB2d dan membina pemisahan pada IB2d0. Kesan perubahan pada code sahaja tidak dipisahkan daripada perubahan medan dan selector.

[Inferens] Gate (ii) boleh lulus kerana peningkatan marginal. Gain co-occurrence membandingkan ramalan marginal dan leave-one-out dalam arm yang sama, jadi mengukur manfaat cue lain untuk ramalan.

## Kritik hipotesis dan Opus

[Ukur] Aku setuju dengan Opus bahawa kawalan C0, M0 dan R0 membatasi tafsiran. C0 dengan a rawak mencapai AUC .77/.79/.84. M0 dan R0 lemah. CE TRAIN C0 lebih buruk daripada IB1 pada dua seed dan KL fit R0 lebih besar daripada B2.

[Inferens] Code distill boleh membawa split guru dan membantu selector mempelajari semula pemisahan pada fixture ini. Dakwaan bahawa code sahaja menentukan kejayaan terlalu pasti kerana C0 masih mewarisi bias dan kawalan mengubah beberapa sifat taburan.

[Inferens] Checkpoint akhir boleh dinilai tanpa guru, dengan normalisasi vocab dikira secara klasik. Pemetaan graf Ising ialah asas bagi ujian THRML selanjutnya. Run ini belum menguji sampler THRML atau chip dan kos guru klasik termasuk dalam resipi latihan.

[Lean] Critic merekodkan cd theory && lake env lean IsingBP12Critic.lean, exit 0. Probe #print axioms bagi pemetaan, prior dan simetri melaporkan propext, Classical.choice dan Quot.sound. Skopnya identiti matematik.

[Ukur] Lima modul ujian lulus 23 ujian. Semua run ialah klasik CPU.

## Satu tindakan seterusnya

[Inferens] Masukkan M0 dan laporan guru dalam pradaftar ujian pemindahan.
