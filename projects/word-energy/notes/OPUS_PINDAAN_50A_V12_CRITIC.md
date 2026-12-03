# Kritik Opus: Pindaan 50a draf v12 (semakan ringkas)

3 Disember 2026, Claude Opus 5.5, critic bebas. Bacaan sahaja: `git diff --no-index notes/PINDAAN_50A_DRAF_V11.md notes/PINDAAN_50A_DRAF_V12.md`, `grep` dan bacaan §7 dalam v12. Tiada Modal/GPU, tiada SemCor/holdout/PW-EVAL/eval_*. Modal USD 0. Lean tidak berkenaan, kerana tiada tuntutan matematik baharu (hanya perubahan perkataan).

## Apa yang berubah (diff v11 → v12) [Ukur]

Hanya tiga tempat berubah: Status, §0 dan §9. Tiada peraturan statistik, ambang, gate atau formula kos yang berubah.

## Isu baki daripada kritik v11

| Isu | Status | Bukti dalam v12 |
|---|---|---|
| 1. Unjuran smoke vs formula §7 | **Selesai** | §9 kini berkata: "Unjuran ini kemudian disemak dengan formula penuh §7 sebelum (seed, t) pertama; jika melebihi had: `paused_cost`." Ini sepadan dengan §7 baris 60 ("sebelum ada data, guna masa smoke") dan baris 64. |
| 3. Dua ayat `g4_0_invalid` | **Selesai** | Ayat kedua kini "Jika kesamaan dengan/tanpa cache gagal: `g4_0_invalid`." Ia jelas berbeza daripada ayat tentang `traj` t = 0. |
| 4a. 14 vs 9 nilai ρ | **Selesai** | §0 kini menyebut "[grid sijil terdahulu; grid beku stage `dp` ialah 9 nilai ρ ∈ {0, .05, …, .4} dalam §3]". Ini sepadan dengan §3 baris 24. |
| 4b. "lokal (USD 0)" berulang | **Selesai** | Kini hanya satu ayat: trajektori klasik, `dp`, `parity`, `power` dan L4b dijalankan secara lokal. |
| 4c. `mc` dalam perenggan CPU | **Selesai** | `mc` kini ada dalam perenggan sendiri, "GPU (berasingan daripada had CPU)". Ini konsisten dengan §7 baris 58 dan §11 baris 91. |

**Percanggahan baharu:** tiada yang saya temui. Senarai stage lokal dalam §9 sepadan dengan §11. Pemisahan had CPU dan GPU sepadan dengan §7 dan §11.

## Apa yang tinggal (semuanya kecil)

1. **Pengulangan kecil baharu.** Ayat terakhir §9 masih berkata "GPU (`mc`) tertakluk kepada kelulusan berasingan." Perenggan GPU baharu sudah menyatakannya. Ini tidak bercanggah, cuma berulang. Ia boleh dibuang semasa pembekuan.
2. **§7 baris 64** menyebut "unjuran smoke". Tepatnya, ia ialah unjuran §7 pertama yang menggunakan masa smoke. §9 kini menjelaskan perkara ini, jadi tiada percanggahan. Mengubah perkataan ini boleh dibuat semasa pembekuan.
3. **Risiko kos (isu 5 v11) [Inferens].** Isu ini tidak berubah. Unjuran pertama dijangka ≈ 3.9–4.0, sangat hampir dengan had USD 4.0, jadi `paused_cost` selepas smoke agak mungkin berlaku. Teks tidak boleh membaikinya. Ia sah mengikut reka bentuk, dan pengguna patut tahu sebelum meluluskan smoke.
4. **Prasyarat pembekuan.** Pembetulan `null_cell` masih belum dikomit (§7 baris 62). Ini langkah pembekuan, bukan kecacatan teks.

## Skor

| Komponen | v11 | v12 | Asas |
|---|---:|---:|---|
| Pengukuran / FWER | 3.0 | 3.0 | Tidak berubah |
| Fail-closed / provenance | 1.9 | 1.95 | Isu 1 selesai |
| Fidelity / hipotesis | 1.45 | 1.45 | Pesaing τ ≈ 1 kekal |
| Data / skop | 1.5 | 1.5 | Tidak berubah |
| Operasi / rekod | 0.9 | 0.95 | Isu 3 dan 4 selesai; satu ayat `mc` masih berulang |
| Sampler / G4-1 | 0.9 | 0.9 | Tidak berubah |
| **Jumlah** | 9.4 | **9.5/10** | |

**Mengapa 9.5.** Pada v11, saya menurunkan markah kerana isu 1–4. Isu 1, 3 dan 4 kini selesai tanpa percanggahan baharu. Isu 2 sejak awal bukan percanggahan sebenar. Saya tidak menaikkan markah lebih tinggi daripada 9.5 kerana dua sebab:

- Risiko kos hampir dengan had masih ada, dan teks tidak boleh membaikinya.
- Masih ada satu pengulangan kecil.

Skor ini mencerminkan kualiti teks. Ia bukan bukti bahawa eksperimen akan lulus.

## Kritik eksperimen dan hipotesis

- **Eksperimen:** peraturan statistik tidak berubah sejak v6. Saya tidak menemui kebocoran data atau salah guna split.
- **Hipotesis:** tidak berubah. Pesaing terkecil kekal: hibrid lulus kerana posteriornya mudah (τ ≈ 1).

## SATU tindakan seterusnya

**Bekukan teks.**

1. Komit pembetulan `null_cell` bersama ujiannya, kemudian rekod SHA.
2. Semasa pembekuan, buang ayat `mc` yang berulang di hujung §9. Ini pilihan.
3. Tukar Status kepada BEKU.

Pembekuan bukan kelulusan untuk menjalankan smoke. Smoke masih memerlukan pradaftar dan kelulusan sendiri.
