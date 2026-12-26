# Keputusan P: pakej 5,000 perkataan, 3,892 dengan dua lembah yang dipilih oleh ayat. Lulus, tetapi vector biasa lebih tepat

26 Disember 2026. TEST-3 dibuka sekali: 591 perkataan yang belum pernah diskor (artikel skor sama), 9,456 ayat, 1 seed. Simulator THRML, bukan chip. Protokol beku `85079a6`: [PROTOCOL_P.md](../experiments/w2e/context_rows_v1/PROTOCOL_P.md). Pakej dan model card: [package/README.md](../experiments/w2e/context_rows_v1/package/README.md).

| Gate beku | Keputusan | |
|---|---|---|
| P1 layak: U − .5 ≥ .04 | +.053 [.048, .059], 501 perkataan (85%) | lulus |
| P2 layak − tidak layak | +.019 [.005, .034] | lulus |
| P3 lawan kluster rawak / konteks jauh | +.048 [.040, .055] / +.025 [.019, .032] | lulus |
| P4 makna statik, purata dua lembah / satu baris | .947 (.640 / .676) | lulus |
| P5 pakej berjalan dari folder lain, hash dan tenaga sama | ya | lulus |
| Sampel / tepat (DEV-3) | .974 | – |

Lawan, perkataan layak (U): konteks sahaja **.644**, dua vector PCA **.583**, cosine tanpa spin .554, bacaan spin .553, konteks jauh .528, kluster rawak .505.

**Bacaan.** Pemilihan perkataan berguna tetapi lemah: korelasi antara skor artikel yang ditahan dengan TEST hanya .24. Bacaan spin setara dengan cosine biasa. Garisan "ayat + dua lembah" ditutup di sini, ikut cadangan critic; ia hanya dibuka semula jika ada tugas yang memerlukan perkataan dan ayat, dan dua lembah mengalahkan satu baris serta konteks pada DEV.
**Had.** 1 seed; host memilih; pakej memakai jangkaan tepat, bukan sampel; lesen guru belum disemak, jadi jangan terbitkan.
**Kos.** 18 run Modal T4, anggaran USD 0.47. Jumlah fasa konteks kira-kira USD 1.18; bil belum disemak.
