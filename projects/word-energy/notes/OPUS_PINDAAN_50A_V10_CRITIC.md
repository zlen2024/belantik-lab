# Kritik bebas DRAF v10 Pindaan 50a (semakan akhir)

Pengkritik: Opus 5.5. Tarikh: 3 Disember 2026. Draf: `notes/PINDAAN_50A_DRAF_V10.md` (tidak beku).
Tag: **[Ukur]** = dibaca atau dikira di sini. **[Inferens]** = tafsiran saya.

**Skop [Ukur]:** Saya membaca v10 (seluruhnya), `diff` v9↔v10, kritik v8, Pindaan 50 (baris 3932–3977), v2–v6 (pengepala sahaja), `g23_common.py:14` dan `modal_g4_null.py:16-17`. Saya juga menyemak dua commit, `6812c81` dan `9fdb51d`, melalui `git cat-file`. Satu kiraan Python dijalankan (< 1 s). Saya tidak membuka SemCor, holdout, PW-EVAL atau `eval_*`. Tiada Modal, GPU, extro-sim atau kerja berbayar. Draf, kod dan protokol tidak diubah, dan tiada commit dibuat.

## Ringkasan

| | |
|---|---|
| Skor v10 | **9.1/10** (v8: 9.2). Skor turun sedikit kerana semakan seluruh dokumen menemui jurang lama yang belum dibaiki. |
| P1–P6 dan nota kecil | **Kesemuanya diterapkan kata demi kata** [Ukur]. Had USD 4.0 dicatat bersama petikan pengguna, dengan nota bahawa pengesahan had bukan kelulusan untuk menjalankan apa-apa stage. |
| Aritmetik | **Semua angka disemak dan konsisten** [Ukur]: m = 86,400; u_eff = 1.157e-7; margin 1.64×; dalam domain 0.0018; hibrid 1.52/1.86, 4.55/5.57, 11.14; 1 − (59/78)³ = 0.567; 207 + 3 trajektori; `RATE_UPPER` CPU = 5.262e-5. |
| Sedia dibekukan? | **Belum.** Ada lima penghalang (B1–B5). Semuanya pembetulan teks: tiada perubahan statistik dan tiada keputusan pengguna baharu diperlukan, kecuali B4 (pilihan GPU untuk `mc`, yang boleh ditetapkan secara lalai). |

## Penghalang dan teks pengganti tepat

**B1 — Hubungan dengan Pindaan 50 hilang sejak v4 [Ukur].** v2 dan v3 menyatakan bahawa 50a "menggantikan §1, §2, §3 dan §5 Pindaan 50". v10 tidak lagi menyatakannya, dan §11 hanya menyebut §6. Ini meninggalkan dua teks beku yang bercanggah:
- α\* ialah 1.0e-7 dalam Pindaan 50, tetapi 2.0e-7 dalam 50a.
- Null ialah 10⁸ simulasi ≤ 20 dalam Pindaan 50, tetapi sijil DP dalam 50a.
- Margin ialah 3 × median K = 10 dalam Pindaan 50, tetapi 1.25 × max daripada 20 replikat dalam 50a.
- Senarai verdict berbeza antara keduanya.

Pelaksana tidak dapat tahu peraturan mana yang terpakai. Tambah perenggan ini selepas baris Status:
> "**Hubungan dengan Pindaan 50 (`6812c81`, kod `9fdb51d`):** apabila dibekukan, 50a menggantikan §1 (z\*, α\* = 1.0×10⁻⁷), §2 (null 10⁸), §3 (margin δ/ε) dan §5 (verdict) Pindaan 50 secara prospektif, sebelum sebarang run, dengan §1–§7 dokumen ini. §4 F1 Pindaan 50 (hash pw2/pw4, sha256 θ_s, R1 Adam ≤ 10⁻⁸) kekal dan disemak dalam `manifest`. F2 dan F3 digantikan oleh `dp`/`parity` (§3) dan `decide_g4_0` (§7). §6 dipinda seperti §11. Jika teks bercanggah, 50a terpakai."

**B2 — Unjuran smoke mengira saat yang salah (berpunca daripada teks P2 saya sendiri) [Ukur + Inferens].** Larian tanpa cache dan larian dengan cache berjalan dalam *job yang sama*. Akibatnya, "saat fungsi yang dibilkan bagi job dengan cache" turut merangkumi bahagian tanpa cache. Dengan kadar kritik v8 (0.78 s setiap posterior dengan cache, 2.0 s tanpa cache), unjuran menjadi ≈ USD 7.9 dan bukannya ≈ 2.2. Ini akan mencetuskan `paused_cost` palsu. Teks juga tidak menyatakan verdict jika `traj` t = 0 tidak sama dengan smoke. Dalam §9, ganti "Larian tanpa cache dijalankan dahulu; … dengan cache." dengan:
> "Smoke menggunakan susun atur beku (4 job × 12 posterior). Dalam setiap job, larian tanpa cache dijalankan dahulu, kemudian larian dengan cache. Masa dalam proses bagi setiap bahagian diukur dengan `time.perf_counter()` dan direkod. Masa unjuran = Σ atas 4 job seed 17 (saat fungsi yang dibilkan − saat dalam proses bagi bahagian tanpa cache)."

Ganti juga "… mesti sama hash." dengan "… mesti sama hash; jika tidak: `g4_0_invalid`."

**B3 — Formula pengawal kos (§7) tidak boleh dilaksanakan tanpa tafsiran [Ukur].** Formula semasa menghasilkan *saat* tetapi dibandingkan dengan had dalam *USD*. Perkataan "kumulatif" tidak menyatakan sama ada kos yang sudah dibelanjakan dimasukkan. Terdapat dua `RATE_UPPER` dalam repo: `g23_common` ialah untuk CPU, manakala `modal_g4_null` termasuk komponen GPU. Tiada rizab untuk `control`. Cara menyambung run juga bercanggah: §7 menyebut "kelulusan baharu", tetapi §9 menyatakan "menaikkan had memerlukan pindaan". Angka 9.50 pula tiada unit dan tiada asas. Ganti butir "Pengawal kos" dalam §7 dengan:
> "**Pengawal kos:** sebelum setiap (seed, t) hibrid, unjuran = kos had atas Modal CPU 50a terkumpul sejak `manifest` + p90 saat dibilkan setiap (seed, t) (termasuk attempt 1; sebelum ada data, guna masa smoke) × bilangan (seed, t) berbaki × 1.25 × `g23_common.RATE_UPPER` (5.262×10⁻⁵ USD/s) + USD 0.05 rizab `control`. Jika unjuran > USD 4.0, atau jika kumulatif had atas Modal CPU projek (nilai awal direkod dalam `manifest`) + unjuran > USD 9.50, run berhenti sebelum langkah itu dengan `paused_cost` (bukan verdict). Run hanya boleh disambung dengan kunci yang sama selepas pindaan yang menaikkan had (§9) dan kelulusan pengguna; jika tidak disambung: `g4_0_invalid`."

Dalam §9, ganti "Pengawal juga berhenti jika kumulatif Modal CPU melebihi 9.50." dengan "Pengawal juga berhenti jika kumulatif had atas Modal CPU projek melebihi USD 9.50 (§7)."

**B4 — `mc` wajib tetapi memerlukan kelulusan GPU berasingan [Ukur].** §7 menyatakan semua stage wajib, dan `decide_g4_0` menolak run jika ada "stage hilang". Jadi, jika GPU tidak diluluskan, keputusannya tidak ditentukan. Tambah selepas senarai stage dalam §7:
> "`mc` wajib hanya jika kelulusan GPU berasingan direkod sebelum `manifest`. Jika tidak, `manifest` merekod `mc = not_approved`, stage itu tidak dijalankan, dan `decide_g4_0` tidak menganggapnya sebagai stage hilang (`mc` tidak menentukan verdict)."

**B5 — Unit gate L1 tidak dinyatakan [Inferens daripada teks].** Semakan kalibrasi dinyatakan "bagi setiap seed", tetapi gate D/G/Lm tidak menyatakan sama ada ia dinilai bagi setiap seed atau secara gabungan, dan tidak menyatakan berapa seed mesti lulus. Hal ini mengubah verdict. Dalam §5, ganti "**Gate:** hibrid lulus jika D dan G ≤ 1.25 × max merentas 20 replikat envelope." dengan:
> "**Gate (setiap seed secara berasingan):** bagi seed s, hibrid lulus jika D_s dan G_s ≤ 1.25 × max merentas 20 replikat envelope seed s, dan Lm_s ≤ max(10⁻³, 1.25 × max Lm envelope seed s). Gate L1 lulus hanya jika ketiga-tiga seed lulus."

## Kosmetik (bukan penghalang)

- Semasa pembekuan, tukar tajuk dan Status kepada "BEKU" dan buang sejarah v5–v9, atau pindahkan ke nota kaki.
- §9: ayat "Trajektori klasik, `dp` dan `parity` … lokal" mengulang ayat pertama. Ayat `mc` (GPU) pula terletak di dalam perenggan kos CPU.
- §0 menyebut "14 nilai ρ" (sijil yang sudah dijalankan), manakala §3 dan §1 menggunakan grid {0, .05, …, .4} (9 nilai). Nyatakan bahawa kedua-duanya adalah grid yang berbeza.
- §8: "v5 mengekalkan" ialah rujukan basi; tukar kepada "50a mengekalkan".
- Risiko [Inferens]: dengan anggaran konservatif v6 (≈ 3.1 had atas), unjuran × 1.25 ≈ 3.9, sangat hampir dengan 4.0. Kebarangkalian `paused_cost` selepas smoke tidak kecil. Ini sah mengikut reka bentuk, tetapi pengguna patut dimaklumkan.

## Skor

| Komponen | Markah | Asas |
|---|---:|---|
| Pengukuran / FWER | 2.8/3 | Aritmetik betul; α\* bercanggah dengan teks beku Pindaan 50 (B1) |
| Fail-closed / provenance | 1.8/2 | Smoke dan `mc` (B2, B4) |
| Fidelity / hipotesis | 1.4/1.5 | Unit gate (B5) |
| Data / skop | 1.4/1.5 | Hubungan dengan Pindaan 50 (B1) |
| Operasi / rekod | 0.85/1 | Formula pengawal kos (B3) |
| Sampler / G4-1 | 0.9/1 | Tidak berubah; cache sama bitwise (v8) |
| **Jumlah** | **9.15 → 9.1/10** | |

[Inferens] Jika B1–B5 diterapkan kata demi kata, saya tidak nampak penghalang lain dan menjangka skor ≈ 9.5. Skor tidak dinaikkan untuk mencapai sasaran.

## Kritik eksperimen dan hipotesis

**Eksperimen.** Logik statistik sama seperti v6 dan masih kukuh. Semua penghalang ialah masalah kejelasan pelaksanaan: peraturan mana yang terpakai, cara kos dikira, dan cara verdict diputuskan. Tiada satu pun mengubah peraturan statistik.

**Hipotesis.** Tiada perubahan. Pesaing terkecil kekal: hibrid lulus kerana posteriornya mudah (τ ≈ 1).

## SATU tindakan seterusnya

**Repair the measurement (teks):** tulis v11 dengan B1–B5, kemudian buat semakan diff yang ringkas dan bekukan. Jangan jalankan smoke atau G4-0 sebelum 50a dibekukan, dipradaftar dan diluluskan.

Rekod: Modal USD 0; Lean tidak berkenaan (tiada tuntutan matematik baharu); satu proses Python < 1 s; tiada proses yang tertinggal.
