# Keputusan: rantai spin kuat menggantikan perkongsian hub oleh CPU

26 Disember 2026. [Protokol beku](../experiments/w2e/sgns_chain_v1/PROTOCOL.md) (commit 1832379). Nombor penuh: `experiments/w2e/sgns_chain_v1/test_result.json`. Pendahulu: [W2E_SCALE_RESULT.md](W2E_SCALE_RESULT.md). Simulator, bukan chip.

**Verdict: apabila dilatih dengan sampel THRML sahaja dan setiap wheel memakai ralat hubnya sendiri, rantai spin K = 1 menaikkan gain 17% (D = 24) dan 22% (D = 48) berbanding rantai yang diputuskan. Model mencapai 97% gain gradient tepat, tetapi hanya 90–93% gain Word2Vec.**

TEST-2: 200 artikel WikiText-103 yang belum pernah digunakan, diskor sekali, 3 seed. Gain = AUC − .5.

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

Tanpa rantai, menggandakan D hampir tidak menaikkan gain sampel (.0486 ke .0489). Dengan rantai ia naik (.0568 ke .0596).

## Graf
Wheel 3 dimensi, satu relay setiap pautan. D = 24: 135 spin, 206 edge. D = 48: 271, 414. D = 258: 1,461, 2,234. Degree maksimum 8, dua warna, sijil Z1 ideal lulus pada ketiga-tiganya.

## Had
- CPU masih: menulis field, menolak label, mendarab ralat dengan beza momen, mengemas kini embedding, dan **mempurata hub semasa menilai**. Skor gate memakai P(y) yang dikira tepat.
- Fasa terkunci ialah program lain atas placement yang sama; suis dan rantai hanya menentukan ralat hub.
- Hub bercampur perlahan: tau 58 pada D = 24 (sampler sendiri Track C, satu seed), dan tau belum diukur pada D = 48 atau lebih besar untuk graf ini. Warm-up 256 mungkin tidak cukup bagi D yang jauh lebih besar.
- Slope gradient hanya disemak pada D = 24 (1.006 ± .004).
- lr sampel dipilih daripada dua titik sahaja; pada D = 24 yang terbaik (.4) berada di hujung atas, dan pada D = 48 (.28) di hujung bawah. Ini boleh merendahkan lengan sampel, bukan menaikkannya.
- Bentuk graf dan K dipilih pada DEV lama. V = 1000; gain mutlak kecil bagi semua model; persamaan makna tidak diuji.
- Dua versi ini tidak dibandingkan pada TEST yang sama. Pada DEV lama, versi dengan purata CPU (K = .5, D = 32) memberi .0617.

## Kos
Kira-kira USD 1.8 di Modal T4 (anggaran masa berjalan). Jumlah kedua-dua kajian kira-kira USD 4.2 daripada had USD 5.
