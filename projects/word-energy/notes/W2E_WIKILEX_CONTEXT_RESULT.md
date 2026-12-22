# Wikilex Context32 — keputusan eksperimen usage-context

**Keputusan: gate gagal, V1 .200787 kekal model utama.** Enam training jobs Modal selesai. Tiada ranking historical baharu mengikut gate pradaftar; sasaran .50 belum disahkan/dicapai. Protokol sebelum hasil `W2E_WIKILEX_CONTEXT_PROTOCOL.md` SHA256 2e34bcc35bdd8e9b957d12171547c98bfa18868b2ad59b5f7b156afef1a33e47.

## Data dan kawalan

[Inferens, Astra GPT-6.3 HIGH] Jika input medan E1-R kurang maklumat tentang substitusi sebenar, tambahkan usage-context daripada korpus. Gunakan attention pooling berpandu field token untuk 32 konteks, latih shared residual, kekalkan loss multi-positive V1. Banding dengan model sama yang contextual bags ditukar secara frequency-matched serta V1 tanpa branch konteks. Ini menguji maklumat konteks dalam resipi khusus, sambil mengekalkan inferens 900 p-bit.

[Ukur] Modal prep guna sumber WikiText normalisasi SHA 47846968d0b6633b3605933e42b646f6da544f441b8dcb7788eae04dc9a1175d. FIT 64,276,184 token, 666,393 line; proxy validation 16,038,870 token, 165,942 line dihitung dan dihash tetapi tidak dimasukkan ke context features. FIT bincount tepat sepadan fail terdahulu. Fixed seed memilih sehingga 32 posisi per perkataan; hanya ±4 jiran dalam line yang sama. OOV, setiap keluarga target dan fit_allowed=False dimask. 149,459 vocabulary, 149,291 perkataan dengan ≥1 konteks, 13,940 dengan 32 konteks usable, purata 17.665 view, FIT 17.018 dan validation anchor 21.475. Sifar forbidden dan same-family context feature. Context donors dipadankan fit/eval eligibility dan valid-view count, frekuensi berdekatan; derangement meliputi semua FIT rows, 1 singleton keseluruhan. Recipient family's tokens turut dikeluarkan, mengubah jumlah valid views pada 21 rows. Hash bag dan raw masked neighbor IDs dalam manifest. Masa prep 87.06s.

[Ukur] Hash fixed FIT list e28a0498753ec4bcdb3db7ae4064f4f6b1a64d9d5f43aa57676c023d8fc4f602; label hash 6ebce65f7e6fcb1913caf9501b7f364f418b8e0796729131102ed180bb1ccc4c. Semua jobs check positive membership, distinct negatives, family veto dan FIT/validation family separation. Optimizer diberi hanya compact FIT tensors; snapshot validation dilakukan selepas semua gradient updates, dengan historical identities dikecualikan daripada ranking candidate evaluation. Tiada historical gold digunakan semasa prep, latihan, selection atau pengiraan gate. Tiada SemCor, holdout, PW-EVAL. Unlabeled corpus exposure dan reused development validation masih wujud; exclusion ini tidak membuktikan ketiadaan semua hubungan semantik atau sumber bersama.

## Formula dan verification

[Ukur] 64-d PCA frozen field average setiap sisi, 128-d bagi satu konteks, simpan float16. Query x/rms(x) Wq, key c/rms(c), dot/√128 lalu masked softmax. Zero weight/pooled value untuk empty bags. Pool normalized dan scale dengan target rms sebelum Wc, tambah kepada V1 linear/GELU residual, project semula ke 900 fields, radius .28 dan clip ±.5. B, W2, Wc mula zero. Wq RNG berasingan, W1 dan batch permutation sepadan V1. Exact log-Bhattacharyya compatibility dan V1 multi-positive contrastive loss, optimizer AdamW .001 clip1 batch256, 6 epoch, seeds 17/29/43.

[Lean] `cd theory; lake env lean W2EWikilexContext.lean`, pinned Lean4.36.0, exit 0 selepas menggantikan import LinearAlgebra.Basic yang tidak dibina dengan import module khusus. `project_side` membuktikan fixed linear projection P commutes dengan finite centered side average P((|s|)⁻¹ • Σ(h_i−μ))=(|s|)⁻¹ • ΣP(h_i−μ), empty zero convention. `#print axioms` [propext, Classical.choice, Quot.sound], tanpa sorryAx. Ini menyokong precomputation projection sebelum averaging, tidak menyemak rounding float16 atau training generalization. Existing W2EWikilex.lean loss derivative dan W2EIsingEnsemble.lean stride_no_neighbor terpakai. Fixture exact identity, empty bag zero, nonzero attention query grad norm .0278148 dan directional gradient error 5.42e-10. Toy masking same-line, target family, excluded rows dan donor permutation lulus.

## Result dan verdict

[Ukur] Enam L4 run lengkap, 110–115s setiap worker (billed cost tidak diukur). App ap-HeDMcauVyNOE3zH9RGyDyE. Mean fixed epoch6 MRR@10 pada 512 lexical validation anchors, 461 family clusters dan 20k bootstrap draws:

| Model | Seed17 | Seed29 | Seed43 | Mean |
|---|---:|---:|---:|---:|
| Wikilex V1 tanpa konteks | .061582 | .057566 | .058248 | .059132 |
| Context32 sebenar | .050289 | .053653 | .053416 | .052453 |
| Shuffled context | .055425 | .053271 | .053661 | .054119 |

[Ukur] Context−V1 −.006680, CI95 [−.013987,−.000152]. Context−shuffle −.001667 [−.008263,+.004730]. Kedua-dua lower bounds perlu >0, maka `passed=false`. Historical ranking tidak dijalankan. Selection SHA 120e7959f0c8316282323d4e433397317ae625b1d6d2ac46ddd8e4953b870ded. Best context seed43 epoch1 validation .055837; best shuffle seed43 epoch3 .058216. Best V1 historical MRR .200787 (22/60) kekal. Tidak boleh menyatakan MRR Context32 pada historical panel tanpa membatalkan gate.

[Ukur] True context FIT loss akhir 5.861–5.886, shuffle 5.900–5.912, V1 6.264–6.277. Mean drift epoch6 true .277480–.277736. Max candidate hub appearances 12–14 across true validation top10 lists. Training improvement kecil sebahagian besar juga muncul pada shuffle.

[Inferens, Astra] Extra residual branch membantu optimize labeled FIT examples tetapi tidak membawa isyarat makna transferable yang jelas. Perlu bezakan existing contextual E1-R overlap, purata sisi yang terlalu kasar, dan fixed-negative objective. Keputusan ini menolak resipi context pooling ini sebagai improvement pada gate, bukan semua contextual methods atau 900-field model.

[Inferens, Astra] Next bounded hypothesis yang boleh diuji: kembali ke V1, refresh 8 daripada 32 negatives pada epoch1 dan3 dengan highest-ranked eligible FIT errors menggunakan exact affinity. Kekalkan family/synonym veto, label, seeds, V1 loss, .28 cap dan export 900 fields. Banding V1 fixed negatives dan matched random refresh; lower95 paired family bootstrap >0 pada kedua-dua perbandingan diperlukan sebelum historical ranking. Hipotesis bahawa fixed negatives gagal mewakili persaingan full-vocabulary belum diuji. Target .50 masih jauh. Tiada run baharu dimulakan dalam eksperimen ini.

## Standalone dan hardware

[Ukur] Checkpoint Context32 seed43 epoch1 disimpan `experiments/w2e/wikilex_context_v1/exact_selected.npz`, SHA 9e92fface857ae0d57ebcf6742a3ffa2ff182795dc3f1b7a085b3cc92c957287, hanya ids,fields = 149459×900; max drift .28000006, max abs field .14408785, finite. Model V1 tidak diganti. 900 isolated spin ideal stride-five Z1 graph degree0 span146×146; tiada encoder/bag diperlukan pada runtime. Bias programming precision, isolation of unused sites, addressing dan host readout sebenar belum disahkan. THRML CPU fixed bank–money: exact −.09863790, sampled −.09621710, chain SE .00364613, eight chains, 1024 samples per integration point, eight quadrature points; one-pair fixture sahaja, tanpa hardware fizikal.

[Ukur] Training MLflow 92ac6ecab4494788b43e04c77b0b3f4e; THRML fixture 1a4ac20a3f554546aa0e1e7bfe8b52a3. Artifacts local `experiments/w2e/wikilex_context_v1/`; prep features, raw masked neighbors, maps, last/selected checkpoints semua di remote `/wikilex_context_v1/`. No commit/push/HF upload.
