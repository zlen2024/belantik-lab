# Cadangan gabungan Opus–Terra untuk G4

Tarikh: 4 Disember 2026. Dokumen ini **bukan pindaan** kepada Pindaan 50a/50b. Tiada pengiraan data bahasa atau pengubahsuaian kepada run G4-0 dibuat untuk menghasilkan nota ini.

## Apa yang boleh digabungkan

1. **Asas Opus: ujian keseluruhan.** Kekalkan rekod, stage, control, trajectory panjang dan syarat keputusan G4-0 yang sudah beku. Bagi L2, tuntutan bound hanya di bawah andaian A1 yang tertulis; ia bukan jaminan automatik bahawa output PT+CF memenuhi model Markov itu.
2. **Tambahan Terra: lihat apa berlaku pada satu langkah.** Pada θ dan state Adam yang sama, bandingkan gradient exact dengan anggaran sampler, kemudian bandingkan dua perubahan parameter *hipotesis*. Catat beza keseluruhan dan koordinat terbesar untuk menerangkan sama ada masalah kecil pada gradient menjadi perubahan Adam yang besar. Ini cadangan **deskriptif sahaja**, tanpa ambang pass/fail.
3. **Asal state Adam mesti jelas.** Manifest G4-0 menyemak theta yang dibina semula terhadap theta checkpoint pada toleransi `1e-8`; kod menggunakan θ checkpoint asal bersama state Adam yang dibina semula. Ia tidak membuktikan state Adam sejarah identik. Alternatif Astra ialah menggunakan θ dan Adam yang sama-sama dibina semula sebagai pasangan baharu; itu memerlukan reka bentuk berasingan, bukan perubahan kepada G4-0.

## Apa yang disiapkan sekarang

`scripts/terra_opus_sidecar.py` menyediakan probe satu langkah dalam memori yang menerima parameter, state optimizer dan **dua gradient yang sudah dikira pada θ/minibatch sama**. Ia membandingkan dua update hipotesis daripada salinan state yang sama, dan memulangkan metrik deskriptif sahaja. Kod tidak membaca dataset, menulis artifact, mengubah state caller atau menghasilkan verdict G4-0. Ia bukan diimport oleh runner beku; jika mahu memasukkannya ke eksperimen sebenar, perlu reka bentuk/provenance yang sesuai terlebih dahulu, bukannya mengubah run yang sedang dibekukan secara senyap.

Ujian `tests/test_terra_opus_sidecar.py` menggunakan Optax dan input rekaan: gradient sama memberi beza update sifar, dan satu perubahan tanda koordinat dapat dikesan walaupun ada banyak koordinat lain. Dalam contoh 5,000 parameter itu, satu koordinat terbalik dan beza update maksimum ialah kira-kira `.01945`; nilai ini bukan hasil IB2 atau benchmark. Sol menemui state Adam awal yang tidak sah, output buffer yang digunakan semula, L2 terkurang julat, cosine subnormal dan limpahan dalam NumPy strict mode; guard dan ujian regresi ditambah. Sol mengulang **4/4 ujian CPU lulus** dan tidak menemui isu material baharu dalam skop input float64 serta transformasi Optax dipercayai. Ini ujian software, bukan hasil model, bukti kalibrasi, bukti PT+CF atau cip.

## Cara uji dengan adil kemudian

- Tentukan lebih awal sumber θ/Adam, batch, pasangan bacaan dan masa rakaman; sahkan hash dan label reconstruction. Jangan pilih contoh hanya kerana keputusan G4 kelihatan menarik.
- Kekalkan penilaian rasmi 50a/50b. Jika mahu probe pada trajectory sebenar, bekukan skop, identiti kod/input, peraturan rakaman, pengurusan kos dan cara mengelakkan penggunaan hasil untuk tuning. Sebarang perubahan kepada run rasmi memerlukan proses pindaan yang sesuai.
- Laporkan gradient dan update bersama trajectory Opus sebagai ukuran berbeza. **Jangan simpulkan** bahawa nilai kecil pada satu langkah membuktikan keseluruhan trajectory selamat, atau bahawa nilai besar sendirian membuktikan kualiti bahasa merosot.
- Ukur false-fail pada run IID bebas sebelum menggunakan ambang deskriptif sebagai gate. Satu contoh IID sintetis sudah menunjukkan ambang calon Terra boleh menolak draw yang sah; ia tidak menganggarkan kadar kegagalan.

## Status

Manifest G4-0 telah dilog `ok` mengikut semakan setempat. Ini bukan verdict akhir. Pada masa nota ditulis, tidak ada keputusan G4-0 akhir yang didakwa di sini. Tiada SemCor/holdout/PW-EVAL, latihan model baharu, Modal, chip, commit atau push digunakan bagi tambahan sidecar ini.
