# Adakah student mewarisi guru baharu? (beku sebelum latihan, 27 Disember 2026)
Momen tepat di laptop, simulator, USD 0. Resipi sama dengan `sim9_v2` (s 1.2, lr .8, 28M pasangan, 30,168 × 96, pasangan sembilan set dan DEV dilarang). Hanya guru berubah: `teacher_default.npz` → `runs/teacher_v3.npz` (`notes/scale5_tracks/TRACK_P2.md`).
**Lengan:** jadual carian (`lut`) dan rantai (`spin`), seed 1, 2, 3, lawan student guru lama yang sedia ada pada seed yang sama. Graf dan susunan Z1: `sim9_v1/graph.json` (rantai) dan `graph.json` (tanpa rantai).
**Ukuran:** skor **manusia** DEV (purata MTurk-287 dan SimVerb-dev), purata 3 seed, bootstrap pasangan 4,000. Persetujuan guru tidak boleh dipakai kerana gurunya berbeza.
| Syarat | Peraturan |
|---|---|
| T1 | student guru baharu − student guru lama: CI > 0 bagi `lut` **dan** `spin` |
| T2 | tiada satu pun MTurk atau SimVerb turun > 1 mata (purata seed) |

T1 dan T2 lulus: guru baharu dipakai untuk latihan akhir. Gagal: guru lama kekal.
**Amaran:** guru dipilih pada DEV yang sama, jadi kenaikan student berat sebelah ke atas. Ini saringan, bukan bukti akhir. Sembilan set dan `final_*` tidak dibuka.
