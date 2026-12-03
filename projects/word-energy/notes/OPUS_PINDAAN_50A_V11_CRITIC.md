# Kritik bebas DRAF v11 Pindaan 50a

Pengkritik: Opus 5.5. Tarikh: 3 Disember 2026. Draf: `notes/PINDAAN_50A_DRAF_V11.md` (commit `cb2ac1f`, tidak beku).
Tag: **[Ukur]** = dibaca atau dikira di sini. **[Inferens]** = tafsiran saya.

**Skop [Ukur]:** Saya membaca v11 seluruhnya, `diff` v10↔v11, commit `cb2ac1f` (buang ayat Lm berulang), kritik v10, Pindaan 50 (`SENSE_MECHANISM_GATE_PROTOCOL.md` baris 3932–3977) dan `g23_common.py:14`. Saya juga menyemak `git diff --stat` bagi pembetulan `null_cell`. Saya tidak membuka SemCor, holdout, PW-EVAL atau `eval_*`. Tiada Modal, GPU, extro-sim atau kerja berbayar. Tiada ujian dijalankan. Draf, kod dan protokol tidak diubah, dan tiada commit dibuat.

## Ringkasan

| | |
|---|---|
| Skor v11 | **9.4/10** (v10: 9.1) |
| B1–B5 | **Kesemuanya diterapkan kata demi kata** [Ukur]. Pembetulan kosmetik §8 ("50a mengekalkan") juga diterapkan. |
| Ayat Lm yang dibuang | **Tiada maklumat hilang** [Ukur]. Butiran di bawah. |
| Sedia dibekukan? | **Ya, teks boleh dibekukan.** Tiada penghalang baharu. Pembekuan masih perlu memenuhi prasyarat yang sudah tertulis dalam §7 (lihat "Langkah pembekuan"). |

## Semakan B1–B5 [Ukur]

- **B1** (hubungan dengan Pindaan 50): perenggan baris 5 sama dengan teks kritik v10. Rujukan seksyen betul: Pindaan 50 §1 = z\*/α\* 1.0e-7, §2 = null 10⁸, §3 = margin δ/ε, §4 = F1–F3, §5 = verdict, §6 = rekod/kos.
- **B2** (masa smoke): susun atur 4 job × 12 posterior, `time.perf_counter()`, dan formula "saat dibilkan − saat tanpa cache" ada dalam §9. Ayat "jika tidak: `g4_0_invalid`" juga ada.
- **B3** (pengawal kos): butir §7 sama dengan teks kritik v10. Unit kini USD di kedua-dua belah. `RATE_UPPER` = 3 × (1.31e-5 + 2 × 2.22e-6) = 5.262e-5 USD/s, sepadan dengan `g23_common.py:14`. Ayat 9.50 dalam §9 juga dibaiki.
- **B4** (`mc` tanpa kelulusan GPU): baris 58 sama dengan teks kritik v10.
- **B5** (gate setiap seed): baris 43 sama dengan teks kritik v10. Ia konsisten dengan kiraan (59/78)³ (tiga seed berasingan) dan dengan definisi η\* (3/3 seed).

**Ayat Lm yang dibuang (`cb2ac1f`):** ayat lama ialah "hibrid lulus jika Lm ≤ max(10⁻³, 1.25 × max Lm merentas 20 replikat **envelope**)". Setiap bahagiannya masih ada:
- Lantai 10⁻³ dan faktor 1.25 ada dalam gate B5.
- "20 replikat envelope" kini ditulis sebagai "envelope seed s". Envelope ditakrifkan sebagai 20 replikat bagi setiap seed di awal §5.
- Penekanan "envelope, bukan kalibrasi" dikekalkan oleh ayat "replikat kalibrasi tidak dinilai pada Lm".

Peraturan baharu lebih ketat daripada yang lama, kerana ia dinilai bagi setiap seed. Ini memang tujuan B5.

## Isu baki (bukan penghalang)

1. **Unjuran smoke dan unjuran §7 berbeza sedikit [Ukur].** Unjuran smoke dalam §9 ialah "masa × 300 × 3 × 1.25 × `RATE_UPPER`". Ia tidak memasukkan kos terkumpul dan rizab `control` USD 0.05. Ini tidak merosakkan apa-apa: semakan §7 sebelum (seed, t) pertama menggunakan formula penuh, dengan masa smoke sebagai input. Jadi `paused_cost` tetap berlaku sebelum `traj` jika perlu. Jika mahu teks lebih kemas, dalam §9 ganti "Jika unjuran melebihi had: `paused_cost` (§7)." dengan "Unjuran ini kemudian disemak dengan formula penuh §7 sebelum (seed, t) pertama; jika melebihi had: `paused_cost`."
2. **Ayat 9.50 dalam §9** tidak menyebut "+ unjuran", tetapi ia merujuk §7, dan §7 lebih ketat. Tiada percanggahan sebenar.
3. **Dua ayat `g4_0_invalid` berturut-turut dalam §9.** Ayat pertama ialah tentang `traj` t = 0 berbeza daripada smoke. Ayat kedua ialah tentang larian dengan cache berbeza daripada larian tanpa cache. Kedua-duanya betul tetapi mudah disangka berulang. Cadangan: tukar ayat kedua kepada "Jika kesamaan dengan/tanpa cache gagal: `g4_0_invalid`."
4. **Kosmetik v10 yang belum dibuat:**
   - §0 menyebut "14 nilai ρ", manakala §1 dan §3 menggunakan 9 nilai. Ini dua grid berbeza, tetapi teks tidak mengatakannya.
   - §9 mengulang ayat "lokal (USD 0)".
   - Ayat `mc` (GPU) berada dalam perenggan kos CPU.
5. **Risiko kos [Inferens].** Ambil anggaran v6 (≈ USD 3.1 had atas). Unjuran pertama ≈ 3.1 × 1.25 + 0.05 + smoke (≤ 0.10) ≈ 3.93–4.03. Ini sangat hampir dengan 4.0. Oleh itu, kemungkinan `paused_cost` selepas smoke adalah tinggi. Ini sah mengikut reka bentuk dan kerugiannya kecil, kerana ia berhenti sebelum `traj`. Namun pengguna patut tahu sebelum meluluskan smoke.

## Langkah pembekuan (prasyarat yang sudah tertulis, bukan penghalang teks)

- **Pembetulan `null_cell` belum dikomit [Ukur].** `git diff --stat` menunjukkan `scripts/g4_vec_jax.py` (+27/−3) dan `tests/test_g4_vec_jax.py` (+33). §7 mewajibkan langkah ini sebelum pembekuan: komit, uji (n_tests > chunk, chunk akhir separa), dan rekod SHA dalam teks beku.
- Tukar tajuk dan Status kepada "BEKU". Pindahkan sejarah v5–v11 ke nota kaki.
- Pembekuan bukan kelulusan untuk menjalankan apa-apa. Smoke memerlukan pradaftar dan kelulusan sendiri, dan `mc` memerlukan kelulusan GPU berasingan.

## Skor

| Komponen | Markah | Asas |
|---|---:|---|
| Pengukuran / FWER | 3.0/3 | B1 menyelesaikan percanggahan α\*; aritmetik tidak berubah |
| Fail-closed / provenance | 1.9/2 | B2, B4 selesai; unjuran smoke vs §7 (isu 1) |
| Fidelity / hipotesis | 1.45/1.5 | Unit gate jelas; pesaing τ ≈ 1 kekal (§10) |
| Data / skop | 1.5/1.5 | Hubungan dengan Pindaan 50 jelas |
| Operasi / rekod | 0.9/1 | Formula kos boleh dilaksanakan; kosmetik dan duplikasi kecil |
| Sampler / G4-1 | 0.9/1 | Tidak berubah |
| **Jumlah** | **9.65 → 9.4/10** | Saya bundarkan ke bawah kerana isu baki 1–4 dan risiko kos yang hampir dengan had. Skor tidak dinaikkan untuk mencapai sasaran. |

## Kritik eksperimen dan hipotesis

**Eksperimen.** Tiada perubahan pada peraturan statistik sejak v6. Semua perubahan v11 menjadikan pelaksanaan tidak samar, dan tiada satu pun mengubah peraturan. Saya tidak menemui kebocoran data atau salah guna split.

**Hipotesis.** Tiada perubahan. Pesaing terkecil kekal: hibrid lulus kerana posteriornya mudah (τ ≈ 1).

## SATU tindakan seterusnya

**Bekukan teks:** komit pembetulan `null_cell` bersama ujiannya dan rekod SHA. Kemudian bekukan v11 (isu 1 dan 3 boleh diterapkan semasa pembekuan, kerana ia hanya mengubah perkataan). Jangan jalankan smoke sebelum ia dipradaftar dan diluluskan.

Rekod: Modal USD 0; Lean tidak berkenaan (tiada tuntutan matematik baharu); tiada proses dijalankan selain `git` dan `grep`.
