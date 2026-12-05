# Draf Pindaan 50c: probe masa sebelum unjuran kos hibrid (5 Disember 2026)

Status: **draf, belum dibekukan.** Tiada kod ditulis dan tiada run dibenarkan oleh draf ini.

## 1. Apa yang berlaku [Ukur]

- `manifest`, `dp`, `parity`, `smoke` (48/48 sama, USD 0.008) dan 207 trajektori klasik siap.
- Hibrid menyelesaikan satu (seed, t), iaitu seed 17, t = 0: 82 s dibilkan, `smoke_equal = True`.
- Sebelum seed 29, pengawal 50a §7 memberi `paused_cost`: unjuran USD 4.91 > 4.0 dan kumulatif projek 9.98 > 9.50.
- Belanja had atas hibrid ≈ USD 0.004; bersama smoke ≈ USD 0.012.
- Tiada rekod `traj.json`, tiada verdict, `lost_s = 0`, tiada `code_error`.

**Apa yang sudah dilihat sebelum pindaan ini:** masa, kos, `smoke_equal`, dan kiraan `(action, attempt)` state, iaitu satu `('update', 0)` untuk seed 17, t = 0. Itu maklumat hasil Rule A bagi satu langkah (langkah itu tidak ditolak). p, τ̂, K, label setiap posterior, gate dan trajektori klasik tidak dilihat.

## 2. Punca

Unjuran mengambil p90 masa (seed, t). Dengan satu sampel, p90 ialah sampel itu sendiri, lalu digunakan untuk 899 langkah berbaki × 1.25. [Inferens] Sampel pertama mungkin termasuk permulaan sejuk (kompilasi JAX dalam kontena baharu). Smoke memberi 44 s, tetapi ia diukur selepas larian tanpa cache dalam kontena yang sama. Masa sebenar langkah hangat belum diketahui.

Kelemahan tambahan: 50a §7 membenarkan sambungan selepas pindaan menaikkan had, tetapi had berada dalam `scripts/g4_0_core.py` yang di-hash oleh `manifest`. Menukarnya menyekat semua stage.

## 3. Peraturan yang dicadangkan

Meminda 50a §7 untuk lengan hibrid sahaja. **Had USD 4.0 (G4-0) dan USD 9.50 (projek) tidak berubah.**

- **Probe:** selagi bilangan (seed, t) yang direkod dalam `step_s` < 10, pengawal tidak mengekstrapolasi. Ia berhenti hanya jika `S + W + 0.05 > 4.0` atau `project_prior_usd + S + W + 0.05 > 9.50`, dengan S = kos had atas 50a yang sudah dibelanjakan, W = kes terburuk satu pusingan (4 job × 1,800 s × `RATE_UPPER` ≈ USD 0.379), dan 0.05 = rizab `control`.
- **Selepas 10 rekod:** formula p90 asal (`g4_0_core.cost_projection`) digunakan semula tanpa perubahan, atas semua rekod termasuk 82 s.
- Semakan hantar semula (`resend_over_cap`) tidak berubah.
- Pindaan ini digunakan **sekali** sahaja. Jika formula asal memberi `paused_cost` selepas probe, pilihannya ialah pindaan baharu atau `final --abandon-paused` (`g4_0_invalid`). Tiada probe kedua.

**Aritmetik [Inferens]:**
- 9 rekod lagi pada 82 s ≈ USD 0.039.
- Selepas 10 rekod, run diteruskan hanya jika p90 ≲ 66 s setiap (seed, t).
- Contoh: satu 82 s dan sembilan 44 s memberi p90 = 47.8 s, jadi diteruskan.
- Jika langkah hangat ≈ 82 s, run berhenti lagi.

## 4. Pelaksanaan

- Fail baharu `scripts/g4_0a_resume_50c.py`. Fail yang di-hash **tidak disentuh**.
- Ia berjalan dalam proses tempatan: tambah akar projek pada `sys.path`, import `scripts.g4_0_core`, gantikan `cost_projection` dengan pembalut §3, kemudian panggil CLI Modal untuk `scripts/modal_g4_0a.py::hybrid`. Kod jauh (`step_job`) tidak berubah.
- Pembalut enggan berjalan jika: `hybrid_state.pkl` tiada, `traj.json` wujud, `code_error` ditetapkan, atau `manifest_sha` state tidak sepadan.
- Pembalut mencetak sama ada ia dalam mod probe atau mod asal pada setiap semakan, supaya log membuktikan tampalan berkuat kuasa.
- **Ujian sebelum run (lokal, tanpa Modal):** (a) < 10 rekod tidak mengekstrapolasi; (b) had masih menghentikan; (c) ≥ 10 rekod sama dengan fungsi asal; (d) `modal_g4_0a` melihat fungsi yang ditampal apabila diimport melalui laluan fail yang digunakan CLI.
- SHA-256 pembalut dan ujiannya direkod dalam protokol dan dikomit sebelum run. `manifest` tidak meliputinya; `final` tidak menyemaknya. Ini had provenance yang mesti dinyatakan dalam laporan.
- Teks dimasukkan di bawah tajuk `## ` baharu, jadi `spec_sha` tidak berubah.

## 5. Sambungan

Seed 17, t = 0 belum dikomit (ketiga-tiga seed belum selesai), jadi ia dibaca semula dengan **kunci yang sama** dan mesti sama hash, seperti kod sedia ada. Kos bacaan semula dikira.

## 6. Had

- Peraturan kos diubah selepas run bermula, dengan satu hasil `update` sudah dilihat. Perubahan hanya pada bila pengawal mengekstrapolasi; tiada gate, ambang Rule A, kunci atau verdict berubah.
- Semasa probe, perlindungan ialah belanja sebenar + kes terburuk satu pusingan, bukan unjuran run penuh. Run mungkin membelanjakan ≈ USD 0.04 lalu berhenti tanpa boleh disiapkan.
- Kos ialah anggaran had atas daripada masa dalam fungsi, bukan invois.
