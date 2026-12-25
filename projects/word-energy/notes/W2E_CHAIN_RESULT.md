# Keputusan: wheel berkongsi bukti melalui rantai spin, tanpa CPU mempurata hub semasa latihan

26 Disember 2026. [Protokol beku](../experiments/w2e/sgns_chain_v1/PROTOCOL.md) (commit 1832379). Nombor penuh: `experiments/w2e/sgns_chain_v1/test_result.json`. Pendahulu: [W2E_SCALE_RESULT.md](W2E_SCALE_RESULT.md). Kritikan: [W2E_CHAIN_CRITIC.md](W2E_CHAIN_CRITIC.md); ayat dibetulkan selepasnya, nombor dan syarat tidak berubah. Simulator, bukan chip.

**Verdict: apabila gradient latihan datang daripada sampel THRML sahaja (pemilihan lr dan skor memakai formula tepat) dan setiap wheel memakai ralat hubnya sendiri, rantai spin K = 1 menaikkan gain 17% (D = 24) dan 22% (D = 48) berbanding rantai yang diputuskan. Model mencapai 97% gain gradient tepat, tetapi hanya 90–93% gain Word2Vec.**

TEST-2: 200 artikel WikiText-103 yang belum pernah digunakan dalam kajian SGNS ini, diskor sekali, 3 seed. Gain = AUC − .5.

| Syarat | D = 24 (135 spin) | D = 48 (271 spin) | Keputusan |
|---|---|---|---|
| H1 sampel / tepat ≥ .90 | .967 (.960–.973) | .970 (.963–.976) | lulus |
| **H2 rantai, sampel, > 0** | **+.0082** (.0068–.0096) | **+.0107** (.0095–.0120) | **lulus**, setiap seed ≥ +.0072 |
| H3 tepat / Word2Vec ≥ .90 | .935 (.921–.948) | .957 (.943–.971) | lulus |
| Sampel / Word2Vec (bukan syarat) | .903 (.888–.918) | .928 (.911–.945) | |
| Kawalan J = 0; kocok | .0006; .0000 | tidak dijalankan | lulus |

| Gain | D = 24 | D = 48 |
|---|---|---|
| Word2Vec | .0629 | .0642 |
| Tepat, K = 1 / K = 0 | .0587 / .0488 | .0614 / .0489 |
| Sampel, K = 1 / K = 0 | .0568 / .0486 | .0596 / .0489 |

Tanpa rantai, menggandakan D hampir tidak menaikkan gain sampel (.0486 ke .0489). Dengan rantai ia naik (.0568 ke .0596). Beza antara D ini tidak diberi selang keyakinan.

## Adakah rantai itu puncanya? (critic, DEV lama)
- Kesannya datang daripada latihan, bukan cara membaca skor: model D = 48 yang dilatih dengan K = 1 mendapat .0597 / .0598 apabila dibaca dengan K = 1 / K = 0; yang dilatih dengan K = 0 mendapat .0484 / .0484.
- Jika bukti wheel jiran dikocok semasa latihan tepat K = 1 (D = 24), gain jatuh dari .0589 ke .0465, serendah K = 0 (.0486).
- Dengan gradient tepat pada D = 24: rantai sahaja .0589, purata CPU sahaja (K = 0) .0570, kedua-duanya .0622. Dengan **sampel**, purata CPU pada K = 0 belum dilatih bagi graf ini, jadi "rantai menggantikan CPU" belum ditunjukkan untuk latihan sampel.
- Lean: bagi dua hub, bukti satu hub tidak mempengaruhi hub lain pada K = 0, dan pengaruhnya meningkat dengan ketat bagi K > 0 (tiada `sorry`). Ini membuktikan model matematik itu, bukan kod atau sampler.

## Graf
Wheel 3 dimensi, satu relay setiap pautan. D = 24: 135 spin, 206 edge. D = 48: 271, 414. D = 258: 1,461, 2,234. Degree maksimum 8, dua warna, sijil Z1 ideal lulus pada ketiga-tiganya.

## Had
- CPU masih: menulis field, menolak label, mendarab ralat dengan beza momen, mengemas kini embedding, dan **mempurata hub semasa menilai**. Skor gate memakai P(y) yang dikira tepat.
- Fasa terkunci ialah program lain atas placement yang sama; suis dan rantai hanya menentukan ralat hub.
- Tau hub (critic): 72 pada D = 24, 82 / 79 pada D = 48 (dua seed), 88 pada D = 96. Warm-up 256 cukup pada D = 48: bias P(y) −.0002 / +.0003, slope P(y) .989 ± .010 / 1.023 ± .022. D yang lebih besar belum disemak.
- **Slope gradient ialah semakan yang lemah.** Ia 1.006 (D = 24) dan 1.004 (D = 48), tetapi kekal .999 walaupun P(y) diganti pemalar 1/6. Bukti bahawa hub disampel dengan betul ialah bias dan slope P(y) di atas.
- Latihan sampel hanya sampai D = 48. Bagi D = 258, yang disemak ialah placement sahaja.
- lr sampel dipilih daripada dua titik sahaja, dan semua lr terpilih berada di hujung. Ini boleh merendahkan sampel K = 1 dalam H1. Bagi H2 ia juga boleh merendahkan K = 0, jadi membesarkan kesan rantai; risikonya kecil, kerana gain tepat K = 0 hampir rata antara .4 dan .56.
- Bentuk graf dan K dipilih pada DEV lama. V = 1000; gain mutlak kecil bagi semua model; persamaan makna tidak diuji.
- Dua versi ini tidak dibandingkan pada TEST yang sama. Pada DEV lama, versi dengan purata CPU (K = .5, D = 32) memberi .0617.

## Kos
Kira-kira USD 1.8 di Modal T4 (anggaran masa berjalan). Jumlah kedua-dua kajian kira-kira USD 4.2 daripada had USD 5.
