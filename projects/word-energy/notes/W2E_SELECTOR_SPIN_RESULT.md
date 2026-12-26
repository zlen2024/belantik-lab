# G2: selector spin betul pada kertas, tetapi sampler tersekat. Host masih memilih lembah

26 Disember 2026. Feasibility pada DEV: 64 perkataan sebenar, 1 seed, sisi konteks sahaja. THRML `IsingSamplingProgram` standard di laptop, USD 0. Graf logik 302 spin, 492 edge, degree maksimum 8, dua warna; **belum disusun pada Z1**. Skrip `g2.py`, data `result_g2.json`.

**Reka bentuk.** 16 salinan selector z (satu setiap wheel) dihubungkan melalui relay; z memilih baris 1 atau 2 melalui coupling (m₁−m₂)/2. Syarat berhenti ditetapkan oleh critic sebelum run: beza purata p lawan host ≤ .02, salinan tidak bersetuju ≤ 5%.

| Coupling relay | Tepat lawan host | Sampel lawan host | Beza antara dua permulaan | Spin salinan minoriti | Flip majoriti / 1,000 sweep |
|---|---|---|---|---|---|
| 1.0 | .185 | .191 | .027 | 29% | 25 |
| 1.5 | .112 | .112 | .067 | 17% | 9 |
| 2.0 | .053 | **.090** | .139 | 9% | 3 |
| 2.5 | .022 | .146 | .234 | 4% | 1.6 |
| 3.0 | .008 | .163 | .477 | 1.5% | .5 |
| 5.0 | .0002 | .274 | .974 | .05% | .02 |

**GAGAL.** Coupling lemah: salinan berpecah, jadi jawapan salah walaupun dikira tepat. Coupling kuat: jawapan tepat betul, tetapi rantai jarang bertukar dalam 9,216 sweep. Tiada nilai yang diuji memenuhi kedua-dua syarat. Sisi calon belum ditambah; ia menambah coupling kepada z, jadi dijangka tidak lebih mudah (tafsiran).
Semasa membina, rujukan tepat pertama salah (`lse` menjumlah dua sebutan sahaja); dibetulkan, dan had tegar kini sepadan dengan host.

**Dakwaan yang dibenarkan:** host memilih baris; spin menyediakan landscape.
**Idea belum diuji:** annealing coupling relay, rantai lebih pendek (kurang wheel), atau parallel tempering. Setiap satu memerlukan syarat baharu yang dibekukan.
