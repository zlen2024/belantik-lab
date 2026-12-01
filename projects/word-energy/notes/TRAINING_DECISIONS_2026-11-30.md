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

## Tambahan: format artifact Hugging Face (30 November 2026)

Keputusan ini disampaikan daripada sesi fork pengguna ("aku rasa just upload model kita dalam format eqx jugak"; "ya"). **Ia bukan kelulusan untuk upload.** Upload masih memerlukan "ya" eksplisit daripada pengguna, dengan repo private dahulu, dan selepas G4.

Format yang dipilih ialah Equinox `.eqx`, mengikut Extropic-AI/Z1T-0 (`model.eqx`, dimuat melalui `eqx.tree_deserialise_leaves`).

Perkara yang perlu dilaksanakan:
- Balut parameter IB2 sebagai `eqx.Module` (h, J, emission), dan simpan dengan `eqx.tree_serialise_leaves`.
- Sertakan loader yang **lengkap**: kelas model, `config.json`, dan requirements yang dipin (jax/equinox/thrml). Loader Z1T-0 mengimport pakej `z1t` yang tiada dalam repo mereka, jadi ia tidak boleh dijalankan daripada HF sahaja. Elakkan masalah itu.
- Ujian round-trip: simpan, muat semula dalam folder bersih, dan pastikan output bitwise sama.
- Simpan `gadget_graph.json` (senarai tepi dan koordinat Z1) bersama model. `.safetensors` adalah pilihan.
- `.eqx` terikat pada struktur Module, jadi pin versi pakej.

## Siling bajet Modal dinaikkan (1 Disember 2026)

Keputusan pengguna: "Naikkan siling dulu", "USD 10".
- Siling Modal kini **USD 10** (kumulatif, kadar atas 3×), menggantikan USD 5. Ia meliputi semua run G2/G3/pilot/P-series.
- Pengawal kos: **USD 9.50** (95%). Skrip baharu memakai `COST_CAP = 9.5`; skrip lama yang beku (P40, P44) kekal dengan 4.75.
- Kumulatif setakat P44: USD 4.43 pada 3×, jadi baki sebelum pengawal ≈ 5.07.
- Setiap run masih memerlukan pradaftar, kelulusan, dan anggaran kos. extro-sim masih TIDAK dibenarkan.

## extro-sim dibenarkan untuk probe (1 Disember 2026)

Keputusan pengguna: "kita try extro sim L4 for 0.7 dollar cap...try for 0.2 dolar dulu,,,tengok berapa step siap".
- extro-sim (Extropic cloud simulator, bukan cip) kini dibenarkan dengan siling **USD 0.7**; cubaan pertama ≤ **USD 0.2** (P49).
- Siling Modal USD 10 berasingan dan tidak berubah.
- Setiap job extro-sim masih memerlukan pradaftar dan anggaran kos.
