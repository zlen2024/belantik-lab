# Draf Pindaan 50c: pradaftar semula G4-0 (run 2) (5 Disember 2026)

Status: **draf, belum dibekukan.** Tiada kod ditulis, tiada stage dijalankan. Menggantikan `PINDAAN_50C_DRAF.md` (probe melalui pembalut), yang ditolak selepas `OPUS_PINDAAN_50C_CRITIC.md`; pengguna memilih pradaftar semula.

## 1. Run 1 [Ukur]

- `manifest` (`93a1b2b4…`, commit `6525bea`), `dp`, `parity`, `smoke` (48/48 sama), 207 trajektori klasik.
- Hibrid: satu (seed 17, t = 0), 82 s dibilkan; kemudian `paused_cost` (unjuran 4.91 > 4.0; projek 9.98 > 9.50).
- Punca: p90 daripada satu sampel diekstrapolasi ke 899 (seed, t). Pindaan had mustahil dilaksanakan kerana had berada dalam fail yang di-hash.
- Maklumat hasil yang sudah dilihat: satu `('update', 0)` bagi seed 17, t = 0. Tiada p, τ̂, K, label, gate atau nilai klasik dilihat.
- Kos had atas run 1 ≈ USD 0.012.

**Penutupan:** `final --abandon-paused` → `g4_0_invalid`, direkod dalam MLflow; kemudian `.g4_0a/` dinamakan semula `.g4_0a_run1/` dan dikekalkan. Kedua-duanya dilakukan **sebelum** sebarang fail yang di-hash diubah, dan memerlukan kelulusan pengguna.

## 2. Apa yang tidak berubah

Semua daripada 50a, 50b dan nota 50a.1: Rule A (α* = 2×10⁻⁷), sijil DP, gate D/G/Lm, lengan bias, kanari, tertib verdict, setting sampler M3, T = 300, tiga seed, **kunci RNG yang sama** (tiada cabutan semula; t = 0 run 2 dijangka sama hash dengan run 1, dan ini dilaporkan, bukan gate). Had: USD 4.0 (G4-0 run 2, dikira dari `manifest` baharu) dan USD 9.50 (projek). `project_prior_usd` = 5.07 + kos run 1 (≈ 5.09).

Tiada hasil run 1 digunakan semula: semua stage dijalankan semula.

## 3. Pengawal kos yang dibaiki (menggantikan 50a §7 bagi pengawal kos hibrid)

Notasi: S = kos had atas 50a terkumpul run 2; W = kes terburuk satu pusingan = 4 × 1,800 s × `RATE_UPPER` ≈ USD 0.379; R = 0.05 rizab `control`; P = `project_prior_usd`.

1. **Had keras, sebelum setiap penghantaran** (attempt 0, attempt 1 dan setiap hantar semula): jika S + W + R > 4.0 atau P + S + W + R > 9.50, berhenti.
2. **Unjuran, sebelum setiap (seed, t):** hanya selepas ≥ 20 (seed, t) direkod. Formula: S + p90 × (seed, t) berbaki × 1.25 × `RATE_UPPER` + R, terhadap had yang sama.
3. **`paused_cost` adalah muktamad bagi hibrid:** run ditutup dengan `final --abandon-paused` (`g4_0_invalid`). Tiada kenaikan had di tengah run. (Ditetapkan sekarang supaya keputusan tidak bergantung pada hasil.) Peraturan jeda `control` 50b kekal.
4. Gangguan infrastruktur dan laptop mati kekal boleh disambung (nota 50a.1); ralat kod kekal `g4_0_invalid`.
5. Rekod `traj` (atau penanda jeda) menyimpan S, `step_s` dan peraturan yang memberhentikan run, supaya `final` melognya.

## 4. Risiko yang diketahui [Inferens]

- Dengan 20 rekod, probe ≈ USD 0.05–0.09.
- Run lulus unjuran hanya jika p90 ≲ 67 s setiap (seed, t). Smoke run 1 memberi 44 s (unjuran 2.6); langkah pertama memberi 82 s (unjuran 4.9, jeda). **Masa langkah hangat belum diukur**, jadi run 2 boleh berhenti pada rekod ke-20.
- Sekurang-kurangnya dua rekod 82 s dalam 20 masih memberi p90 ≈ 48 s; tiga atau lebih rekod 82 s boleh menaikkan p90 ke 82 s.
- Menaikkan had G4-0 (maksimum ≈ 4.4 di bawah pengawal projek) ialah pilihan pengguna **sebelum pembekuan**; draf ini mencadangkan kekal 4.0.

## 5. Perubahan kod (ditulis hanya selepas pembekuan)

- `g4_0_core.cost_projection`: minimum 20 rekod; fungsi semakan had keras.
- `modal_g4_0a.py`: semakan had keras sebelum setiap penghantaran; rekod jeda; enggan menyambung selepas `paused_cost`.
- `run_g4_0a.py`: `spec_sha` meliputi bahagian 50c; `final` mengambil penanda jeda hibrid.
- Ujian negatif: < 20 rekod tidak mengekstrapolasi; had keras berhenti pada attempt 0 dan 1; jeda tidak boleh disambung; had tidak dilepasi dalam kes terburuk.

Satu semakan kod Opus sebelum `manifest` run 2.

## 6. Tertib dan kos

penutupan run 1 → pembekuan → kod + semakan → `manifest` → `dp` (lokal) → `parity` (lokal, ≈ 2 jam) → `smoke` (≈ USD 0.008) → klasik (lokal, ≈ 40 min) → hibrid (Modal, ≈ USD 2.6 jika 44 s; had 4.0) → `control` → `power` → `final`. Setiap stage memerlukan kelulusan pengguna.

## 7. Had

Run 2 direka selepas melihat masa dan satu `update` daripada run 1; laporan mesti menyebut run 1 dan `g4_0_invalid`nya. Had lain: 50a §10.
