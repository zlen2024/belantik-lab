# Contoh audit matematik: F3 tanpa interaksi

20 November 2026. Ini contoh kerja untuk tiga research Lean skills pada model Word Energy sedia ada. **Belum ada theorem Lean yang dibina atau dibuktikan**; keputusan numerik di bawah hanya menguji fixture yang dinyatakan.

## Soalan dan sumber

Jika tiga kemunculan perkataan mempunyai keadaan spin masing-masing, dan semua coupling antara perkataan dimatikan, adakah normalized free energy F3 menjadi sifar? Sumber kod: `word_energy/ising/model.py`, khususnya `unary_energy`, `physical_energy` dan `normalised_free_energy`; untuk coupling corrected lihat `notes/ISING_F3_CORRECTED_VALIDATION_PROTOCOL.md`.

Model ini menggunakan dua spin setiap kemunculan, encoding {-1,+1}, beta 1.3 dan tiga kemunculan. `physical_energy` sudah mengandungi beta. `normalize_spokes=True` membahagikan coupling kepada dua spoke; pada coupling sifar kedua-dua konvensyen spoke bersamaan. Perkataan yang sama boleh muncul dua kali dan berkongsi parameter jenis tetapi setiap kemunculan masih mempunyai keadaan spin sendiri.

## Pernyataan matematik

Untuk setiap kemunculan i, biarkan S_i ruang keadaan terhingga tidak kosong dan e_i(s_i) tenaga dimensionless. Dengan **tiada interaksi antara kemunculan**, jumlah tenaga ialah e_1(s_1)+e_2(s_2)+e_3(s_3). Oleh itu hukum taburan darab jumlah terhingga memberi

```text
Z_joint = Σ_(s1,s2,s3) exp(-e1(s1)-e2(s2)-e3(s3))
        = (Σ_s1 exp(-e1(s1))) (Σ_s2 exp(-e2(s2))) (Σ_s3 exp(-e3(s3)))
        = Z1 Z2 Z3.

F3 = -log Z_joint + log Z1 + log Z2 + log Z3 = 0.
```

Setiap Z positif kerana ruang keadaan terhingga tidak kosong dan setiap exponential positif. Hipotesis ini menyokong penggunaan log. Identiti terhingga boleh diformalkan dengan lebih umum; contoh yang diuji di sini ialah 4 × 4 × 4 = 64 keadaan. Cadangan Lean: mula dengan lemma pemfaktoran jumlah terhingga, kemudian lemma F3 dengan syarat kepositifan. Ini **sasaran draft**, bukan deklarasi Lean yang telah disemak.

## Ujian bebas terhadap kod

Command dari `projects/word-energy` (PowerShell):

```powershell
$env:PYTHONPATH='.'; .\.venv\Scripts\python.exe scripts/audit_zero_coupling_example.py
```

Skrip mengira jumlah daripada formula berasingan dengan `itertools` dan `math`, lalu membandingkan fungsi model. Parameter yang sama digunakan pada setiap baris. Input `[0,1,0]` menguji jenis perkataan berulang. Coupling 0.8 ialah kawalan untuk memastikan ujian tidak hanya mengeluarkan sifar; ia menggunakan dua spoke corrected.

| Token | Coupling | Z joint bebas | F3 bebas | F3 kod | Ralat mutlak |
|---|---:|---:|---:|---:|---:|
| 0, 1, 2 | 0 | 147.016469786513 | 0 | 0 | 0 |
| 0, 1, 2 | 0.8 | 197.976872043200 | -0.297605596143 | -0.297605596143 | 0 |
| 0, 1, 0 | 0 | 153.025069022683 | 0 | -0.000000000000 | 8.88e-16 |
| 0, 1, 0 | 0.8 | 232.308409236196 | -0.417464081227 | -0.417464081227 | 8.88e-16 |

Semua perbandingan lulus toleransi F3 `1e-12`. Kes bukan sifar menunjukkan identiti sifar tidak terpakai secara umum selepas interaksi dihidupkan; ia bukan bukti bahawa setiap coupling bukan sifar menghasilkan F3 bukan sifar. Hasil ialah pengiraan floating-point pada komputer biasa, bukan latihan model, ujian sampel THRML atau bukti prestasi chip.

## Handoff untuk Lean

- Claim: pemfaktoran partition dan F3 = 0 dengan tenaga berasingan, state spaces terhingga tidak kosong dan Z positif.
- Pemboleh ubah: tiga ruang keadaan, tiga fungsi tenaga dan tiga partition; ulang jenis perkataan tidak menyatukan pemboleh ubah keadaan.
- Penjajaran kod: `physical_energy` = jumlah tenaga unary apabila `coupling_scale=0`; `normalised_free_energy` = formula F3 di atas. Pembuktian pernyataan ideal tidak secara automatik membuktikan implementasi floating-point.
- Status: matematik ditulis dan fixture numerik diperiksa; **Lean declaration, elaboration, proof, axiom audit dan Lake build belum dijalankan**. Lean/Lake tidak ditemui dalam PATH pada semakan ini.
- Langkah kemudian: sediakan projek Lean dengan versi dan Mathlib yang dipin, audit pernyataan bersama definisi sebenar, buktikan lemma kecil, bina module akhir dan periksa axioms. Simpan hasil sebenar dan sebarang halangan.
