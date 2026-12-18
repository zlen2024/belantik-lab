# Word2Energy THRML scale S1 — continuation

18 Disember 2026. Checkpoint v1 selector .12115 (seed 17, SHA 1a2572a94c0c46dcfbf5b4ec260298e0ffe0d467f4d87457ee3b7c65110fefb5). Sasaran pembangunan Word2Vec 300 .18157.

## Method

[Inferens] F1/F2 mengetes momen mentah. Untuk throughput GPU, THRML menyampel kedua-dua selector dalam setiap blok Ising penuh, kemudian host mengira jangkaan conditional leaf moments dengan Rao-Blackwell. Kedua-dua graf (pair dan cross-zero) disampel. Logit contrastive masih exact, optimizer SGD klasik. Ini mengekalkan gradient population yang sama apabila sampler stationary, sambil mengurangkan variance dan readout. Dua spin bebas dikira secara conditional exact.

[Ukur] CPU fixture pada parameter sintetik mengesahkan conditional momen dengan frekuensi selector exact lawan autodiff pada ralat maksimum 1.84e-15. Batched THRML smoke dua pasangan mendapatkan RMS .04046 berbanding exact dengan 4 chain, 32 warm-up dan 128 bacaan. Ini smoke; audit graduate berikutnya menggunakan checkpoint sebenar.

## Freeze sebelum GPU

- GPU tunggal L4, fungsi timeout 2400 s, tiada retry. WT103 train-only SHA 295ca5d31b739e9c780ef356deef21c478ed50faf8817c17cf8051ee0c3cfee3. WordNet kekal tempatan.
- Gate pemilihan sampler menggunakan tiga minibatch train, empat kunci setiap satu. Cuba (chain,warmup,samples) = (2,8,16), (4,16,32), (8,32,64). Pilih jadual pertama dengan maksimum mean relative gradient error ≤ .60 dan relative error bagi purata empat gradient ≤ .32 pada semua minibatch. Gate ini ialah petunjuk praktikal exploratory, tidak menjamin unbiasedness atau mixing.
- Matched exact dan hybrid sambung checkpoint v1 dengan stream data, seed 1803, SGD .02, lima negatif, batch 64. 2048 updates = 131,072 positif dan 655,360 negatif. Checkpoint setiap 512 update. Audit, progress dan checkpoint disimpan pada volume.
- Eval kedua arm selepas run menggunakan panel development tetap WordNet, metrik MRR@10, Hit@10, Recall@10, paired bootstrap lawan v1 dan Word2Vec. Tidak memilih berdasarkan panel sebagai holdout bebas. Jika gate gagal, jangan mula training. Jika terputus, rekod progress dan tiada dakwaan full run.
- Run tunggal ini ialah bukti kos dan fidelity tambahan, dan boleh memberikan isyarat awal perubahan retrieval. Tuntutan multi-seed atau kemenangan semantik memerlukan penilaian lanjutan.

## Keputusan

[Ukur] Modal app ap-JZqFxWXweptITyjnuGe9G0, call fc-01MA3H68990X7NMDVTWYXTH6JK. Jadual (2,8,16) gagal audit (relative error .802–.836), manakala (4,16,32) lulus (.406–.415; error purata empat gradient .202–.207). 131,072 pasangan positif selesai dalam 53.14 s termasuk checkpoint dan compilation. Loss akhir online THRML 2.343194, exact 2.343129. CPU eval tempatan mendapati MRR@10 kedua-duanya .1255754, Hit@10 14/60, Recall@10 .0746025. Beza hybrid lawan v1 +.0044246, CI [.0001253,+.0106647], beza lawan Word2Vec −.0559921, CI [−.1155043,+.0110619]. Paired MRR hybrid minus exact ialah tepat 0 untuk setiap anchor. Single seed, panel pembangunan yang pernah digunakan.

MLflow hybrid d57f67543cfe4944bffb0f9792217f67, exact 6ca9a969c4984079a948290be483fa3c. [Artifak](../experiments/w2e/corpus103/thrml_rb_s1803_u2048/evaluation.json). S1 dilancar sebelum perubahan interval checkpoint dalam S2. MLflow config eval direkod selepas perubahan tersebut; lihat nota S2 untuk dua hash sumber yang dibezakan.
