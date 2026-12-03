# DRAF Pindaan 50b: kriteria stage `control` (G4-0)

Status: **DRAF, belum dibekukan, belum disemak**. Tiada stage G4-0 telah dijalankan. Pindaan ini hanya menjelaskan §6 (a), (b) dan butir "flagged" dalam §8 Pindaan 50a. Semua yang lain tidak berubah.

## Mengapa

1. §6(a) meminta "0/80 CF ditolak secara statistik" pada N = 32,000, tetapi Rule A dan sijil DP hanya ditakrifkan untuk N = 3,200 (§2). Tiada ujian yang dibekukan boleh dipakai. [Ukur: teks spec]
2. §8 mentakrifkan "flagged" dengan ralat ≥ 0.02 antara min dan oracle. §6(b) pula meminta bilangan "ditandakan oleh penolakan statistik" diasingkan daripada "oleh OOD/unresolved/degenerat". Takrif §8 tidak mengandungi penolakan statistik. [Ukur: teks spec]

## 1. (a) Artifak post-hoc menjadi deskriptif

- Artifak: `.p41_results.json` (SHA-256 `5dd3b4729fc70cd7d5aaf89e32cbef35fdffc53c6d7c0837e65b46f0b1930a7f`, 40 baris) dan `.p43_results.json` (SHA-256 `299d461a17cb1a24c5c9fd0536340c6603a07166df8881db4579efb0c423b830`, 160 baris).
- Laporkan bagi setiap (fail, target, lengan): bilangan dengan |min − oracle| ≥ 0.02, degenerat, τ̂ > 4, R-hat tidak finit. Minoriti < 5 dikira daripada min × 32,000.
- Tiada p-value dan **tiada kesan pada verdict**.
- Fail hilang atau hash berbeza: `g4_0_invalid` (provenance).
- Ini **melonggarkan** 50a: syarat "≥ 18/20 OLD" dan "0/80 CF" pada artifak tidak lagi menentukan verdict. Sebab: artifak itu sudah dilihat sebelum spec ditulis, jadi lulus padanya bukan bukti bebas.

## 2. (b) Kanari baharu menentukan verdict, dengan label Rule A

- θ daripada `run_p41.reconstruct` (syarat F1: beza oracle ≤ 1×10⁻¹² pada t5/t6, hanya `pw4_center` dan `pw4_cues` dibaca). Sasaran daripada `run_p41.targets`. Oracle yang sudah direkod: T1 0.409, T2 0.0263, T3 0.184, C0 0.691 (semua jauh di atas r_lo).
- Sampler `fast_pt.pt_cf_cached`, setting M3 (warm 50, 100 segmen, 32 rantai; N = 3,200).
- Kunci `[501, 6, target, arm, key]`: target C0 = 0, T1 = 1, T2 = 2, T3 = 3; arm tanpa CF = 0, dengan CF = 1; key = 0…19. Kunci JAX: `key(501)` dilipat dengan (6, target, arm, key); `rng` = `SeedSequence` senarai sama; `cf_rng` = senarai itu + [7] (tanpa CF: `None`).
- **Ditandakan** = `read_posterior` tidak memberi "tested tanpa penolakan": p < α\* (2.0×10⁻⁷), unresolved, unresolved-by-design, OOD, atau degenerat λ > 7.
- **Lulus** jika tanpa CF ditandakan ≥ 18/20 pada T1 **dan** ≥ 18/20 pada T2, **dan** dengan CF ditandakan ≤ 4/80 (T1, T2, T3, C0). Tanpa CF pada T3 dan C0 dilaporkan sahaja.
- Rekod berasingan bagi setiap sel: (i) penolakan statistik; (ii) ditandakan tanpa penolakan; (iii) bilangan |min − oracle| ≥ 0.02 (deskriptif, takrif §8).
- Denominator tetap 20 setiap sel. Baris hilang, NaN atau kunci berganda: `g4_0_invalid`. Gagal kriteria: `g4_0_controls_fail`; nombor tidak diubah dan tiada run semula.

**Tafsiran yang dibenarkan.** Lulus bermaksud gate G4 tidak meluluskan sampler tanpa CF pada dua sasaran ini. Ia **tidak** bermaksud Rule A mengesan bias secara statistik, melainkan angka (i) sendiri menunjukkannya. Ia juga bukan anggaran kuasa.

## 3. Pelaksanaan

- Modal CPU, `cpu=1.0, memory=2048`, 160 bacaan dalam had USD 4.0 50a. Anggaran [Inferens]: 160 × 2.0–2.45 CPU-s ≈ USD 0.02 had atas, tidak termasuk masa mula bekas. Ia termasuk dalam rizab USD 0.05 `control`.
- Stage berjalan selepas `traj`, sekali sahaja, dan tetap dijalankan walaupun `traj` berhenti (§7). Tidak diluluskan oleh pindaan ini; ia perlu kelulusan sendiri.
- Rekod: `passed` (bool), tiga kiraan setiap sel, hash trace, hash artifak (a).
- Kod: fungsi `control` ditambah ke `scripts/modal_g4_0a.py` dengan ujian negatif, dikomit **sebelum** `manifest`.

## Had

- Dua sasaran tanpa CF dipilih post-hoc (P40/P41) kerana sukar. Kawalan ini tidak mewakili posterior lain.
- Tidak diketahui sama ada ≥ 18/20 akan dicapai pada N = 3,200 dengan α\* yang ketat: kanari belum pernah dijalankan pada rejim ini. `g4_0_controls_fail` ialah hasil yang mungkin.
- Kritik hipotesis: jika tanpa CF ditandakan hanya melalui OOD/unresolved, gate itu konservatif tetapi bukan pengesan bias. Pesaing itu kekal terbuka.

## Alternatif yang tidak dipilih

Menggunakan takrif §8 (ralat ≥ 0.02) untuk verdict. Ia mengukur sama ada sampler tanpa CF rosak, bukan sama ada **gate** menangkapnya, sedangkan kawalan ini bertujuan menguji gate.
