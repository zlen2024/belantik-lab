# Keputusan pengguna sebelum G2/G3 (30 November 2026)

Rujukan: `notes/TERRA_TRAINING_APPROACH_REVIEW.md` §5–§6 dan perenggan "Keputusan pengguna yang diperlukan". G1 lulus (`g1_pass`, commit `733f840`, MLflow `78466bad5a364bb1b94a39816af1ec12`).

| # | Perkara | Keputusan pengguna |
|---|---|---|
| 1 | Dataset pilot latihan | **WikiText-2 FIT, split train sahaja.** Baseline B2/B2-d6 dijalankan pada split, konteks, vocabulary, seed dan evaluator yang sama. Holdout, PW-EVAL, GATE dan EVAL tidak disentuh. G2/G3 pula dijalankan atas data sintetik. |
| 2 | Artifact Hugging Face | **Private dulu.** Artifact hanya dijadikan public selepas semakan hak (kod, checkpoint, dataset) dan model card. Model card itu mesti memuatkan keputusan negatif S1b serta label "simulator sahaja, bukan deploy Z1". |
| 3 | Bajet | **Modal CPU, siling USD 5** untuk G2, G3 dan pilot secara keseluruhan. Kerja dihentikan jika anggaran melepasi siling. **extro-sim belum dibenarkan**: ia memerlukan kelulusan berasingan selepas kadar akaun disemak. |

## Kesan pada gate

- [Inferens] G2 asalnya ditakrif sebagai "lokal lawan extro-sim". Oleh sebab extro-sim belum dibenarkan, G2 perlu dipradaftar semula sebagai **parity lokal lawan Modal (THRML simulator)** atas data sintetik. Parity extro-sim kekal sebagai gate kemudian yang memerlukan kelulusan berasingan.
- [Inferens] G3, iaitu gradien exact lawan oracle IID lawan gadget PT pada minibatch yang sama, tidak bergantung pada extro-sim. Ia boleh dijalankan di Modal.
- Setiap run masih memerlukan pradaftar, kelulusan dan anggaran kos sendiri. Keputusan ini menetapkan siling bajet sahaja; ia tidak meluluskan sebarang run.

## Larangan yang kekal

SemCor tidak dibuka, termasuk 70 fail outer-reserved. WiC tidak digunakan tanpa semakan provenance dan lesen (CC BY-NC 4.0). Tiada run perkakasan atau run berbayar di luar siling ini. Tiada push.
