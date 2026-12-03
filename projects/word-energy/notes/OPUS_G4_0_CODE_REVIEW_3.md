# Semakan kod G4-0, pusingan 3 (diff kecil)

Pengkritik: Opus. Tarikh: 4 Disember 2026. Diff `e8e58f5..7c3af64`. Tiada stage dijalankan, tiada Modal, tiada suntingan repo.

## Keputusan

- **Skor: 9/10.**
- **Blocker kod: tiada.**
- **Sedia untuk `manifest`: ya, selepas pengguna mengesahkan senarai di bawah.**

## Apa yang disemak [Ukur]

- **Ujian:** 46/46 lulus.
- **Harness hibrid palsu (T = 40):** semua senario masih memberi θ dan hash yang sama dengan run bersih. Senario yang diuji: jeda, klien mati, gangguan sambungan, tamat masa, ralat kod dan hash yang diusik.
- **R2-B1 (`spec_sha`): dibaiki.**
  - Hash kini bermula di tajuk 50a dan berhenti di tajuk `## ` pertama selepas 50b. Hari ini tiada tajuk sedemikian, jadi hash meliputi hingga hujung fail.
  - Pindaan baharu di bawah tajuk `## ` tidak mengubah hash.
  - Perubahan dalam 50a, 50b atau nota 50a.1 mengubah hash.
  - Hash tidak berubah oleh baris kosong di hujung, atau oleh CRLF berbanding LF.
- **Tertib verdict: dibaiki.** Semakan liputan ID kini berlaku sebelum `controls_fail`. Ada ujian untuknya.
- **`resend_over_cap`: betul.** Ia menyemak kos terkumpul ditambah kos terburuk pusingan seterusnya, terhadap USD 4.0 dan 9.50.
- **Pemotongan L4b: betul.** Hasil versi berpotong sama bitwise dengan versi tidak berpotong, bagi 196,608 baris dengan kunci ujian `[777, 8, 3]`. Matriks binomial kini kira-kira 50 MB.
- **`final`:** kini hanya melog fail pkl. Fail npz diikat melalui hash dalam `traj.json`.

## Perkara kecil (bukan blocker)

1. **Rizab `control` tidak dikira semasa hantar semula.** `resend_over_cap` tidak memasukkan rizab USD 0.05 untuk `control`, sedangkan pengawal utama memasukkannya. Akibatnya hantar semula hibrid boleh menggunakan rizab itu. Jika itu berlaku, `control` akan dijeda kerana kos dan bukan menjadi tidak sah. Pembaikan satu baris: tambah `C.CONTROL_RESERVE` pada `worst`.
2. **Bahagian Pindaan 50 asal tidak dihash.** §4 F1 bahagian itu masih berkuat kuasa. [Ukur] Mengubahnya tidak mengubah `spec_sha`.
3. **Nota 50a.1 tidak menyatakan apa berlaku selepas ralat kod menghentikan hibrid.** Kod membenarkan run disambung dengan kunci yang sama. Pilihan lain ialah `--abandon-paused`, yang memberi `g4_0_invalid`.

## Perkara yang mesti disahkan pengguna sebelum `manifest`

Nota 50a.1 ditulis tanpa pengesahan pengguna. Selepas `manifest`, teks nota menjadi beku melalui hash. Tiada butiran yang melonggarkan peraturan verdict, tetapi setiap satu ialah keputusan baharu.

1. **Sisi cermin DP.** `dp` dan `parity` juga dijalankan untuk r > .5, dan sup ialah nilai terbesar daripada kedua-dua sisi. Ini lebih ketat: ia hanya boleh menambah `g4_0_rule_fail`.
2. **Takrif L4b** (deskriptif sahaja):
   - setiap langkah: 46 r daripada oracle P48 dalam domain, ditambah 2 r daripada set tekanan;
   - satu ρ setiap langkah, dipilih daripada {0, .2, .4, .55, .7, .85};
   - 2×10⁶ langkah, kunci `[501, 8, chunk]`;
   - dijalankan dalam stage `power`;
   - "lulus penjaga" bermaksud kurang daripada 3 posterior tidak teruji dan tiada degenerat λ > 7.
3. **Smoke.** Hanya kesamaan dengan/tanpa cache menentukan status. Kos melebihi USD 0.10 hanya direkod. `timeout=450` menghadkan masa fungsi kepada kira-kira USD 0.095.
4. **Dasar hantar semula hibrid.**
   - Job yang tidak kembali, termasuk yang tamat masa, dikira sebagai gangguan infrastruktur.
   - Setiap job sedemikian dicaj 1,800 s.
   - Ia dihantar semula dengan kunci yang sama, paling banyak 5 kali.
   - Kos disemak sebelum setiap hantar semula.
   - Ralat kod menghentikan run.
   - Ini berbeza daripada `control`, yang hanya dibenarkan satu hantar semula selepas tamat masa.
5. **Selepas ralat kod menghentikan hibrid** (tiada dalam nota), pengguna perlu memilih satu:
   - (a) boleh disambung dengan kunci yang sama; atau
   - (b) mesti ditutup dengan `final --abandon-paused`, yang memberi `g4_0_invalid`.
6. **Julat hash teks beku.** Hash meliputi tajuk 50a hingga hujung 50b, termasuk nota 50a.1. Pengguna juga perlu memutuskan sama ada Pindaan 50 asal patut dimasukkan sekali.
7. **Tambahan provenance:** kod oracle/sampler, `word_energy/**`, fail rujukan dan teks beku kini dihash dalam `manifest`.
8. **Input untuk `manifest` itu sendiri:**
   - nilai `--project-prior-usd`, iaitu jumlah kos had atas Modal CPU projek setakat ini;
   - pengesahan bahawa `mc` = `not_approved`. Jika `mc` mahu dijalankan, kelulusan GPU mesti direkod **sebelum** `manifest`.

Pengesahan ini bukan kelulusan untuk menjalankan stage. `smoke`, hibrid dan `control` masing-masing masih memerlukan anggaran kos dan kelulusan sendiri.
