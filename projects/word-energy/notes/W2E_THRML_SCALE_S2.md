# S2 — extend matched continuation

[Ukur] S1, Modal app ap-JZqFxWXweptITyjnuGe9G0, call fc-01MA3H68990X7NMDVTWYXTH6JK. Audit selected 4 chains, 16 warm-up, 32 samples. 131,072 positives completed in 53.14 s including compilation and checkpoint I/O. Steady batches of 8,192 positives took around .75 s between checkpoints. Exact and hybrid online training CE were 2.343129 and 2.343194. S1 development retrieval is being evaluated locally.

[Inferens] Throughput supports scaling into millions of pairs on one GPU. Freeze S2 before any S1 ranking is viewed. Start original v1 checkpoint, same paired training stream and control, same predeclared audit rule and rate, but 65,536 updates, 4,194,304 positives and 20,971,520 negatives. The initial 2,048 updates are intentionally replicated within the longer run. Checkpoint four times to limit storage commit overhead. Same 40-minute Modal function timeout. The result is another single-seed development comparison. It may fail to improve synonym retrieval even if loss and fidelity agree. The Word2Vec score remains a target, and model selection requires a future independent panel.

[Ukur] S2 Modal app ap-G6SqYyKWgnCaylfMxzdFNH, call fc-01MA3HCK9A0XYKDD554TBWQGVP. Trainer SHA-256 fc4ecf9f0e4a5b2d4dbf209eaf58a6476c17fa6a193882c9f57913b2843e05a6. S1 trainer SHA reconstructed by reverting only the reporting/checkpoint interval lines is 431a838db02720f1ee17803fc0078f9d8bc6e164c345643406efcf9af0d3adfe. For S1's 2048 updates, the old interval and the S2 interval rule both give 128 for reporting and 512 for checkpointing.

## Keputusan

[Ukur] Jadual (4,16,32) lulus semula. 65,536 updates dan 4,194,304 pasangan positif selesai dalam 425.67 s (9,853 positif/s secara purata, termasuk compilation dan checkpoint). Loss online kumulatif hybrid 2.342601, exact 2.341896. Kesemua parameter final finite. MRR@10 hybrid .100926, exact .100787. Hit@10 kedua-dua 14/60, Recall@10 kedua-dua .086269. Baseline v1 MRR .121151, Recall .072751. Perbandingan hybrid−v1 −.020225, CI [−.058743,+.006535]. Hybrid−Word2Vec −.080642, CI [−.135710,−.025092]. Hybrid−exact +.000139, CI [−.000473,+.000569].

[Ukur] Diagnostik post hoc parameter menunjukkan relative trajectory error 40.0% untuk S1, 45.9% untuk S2 (norm perbezaan medan hybrid/exact berbanding norm perubahan exact daripada v1). RMSE absolute setiap parameter S2 .005262. Kedua-dua arm memberi retrieval yang sangat hampir pada panel ini, walaupun trajektori parameter berbeza. [Diagnostik](../experiments/w2e/corpus103/thrml_rb_trajectory_posthoc.json).

[Ukur] Pengiraan semula stream train-only menunjukkan S1 mendedahkan 18,357 center unik (median kiraan center 0 bagi seluruh vocab) dan S2 94,007 center unik (median 1, 55,993 tidak muncul sebagai center). Positive target unik masing-masing 18,445 dan 94,585. Ini ialah diagnostik pendedahan post hoc, menggunakan generator dan seed yang sama.

[Inferens] Arah S2 tidak memenuhi sasaran MRR .18157. Penurunan nominal berlaku pada kedua-dua arm. Selang lawan v1 merangkumi sifar, jadi data belum menunjukkan kemerosotan yang konklusif, tetapi jurang lawan Word2Vec jelas. Bukti ini tidak mengasingkan sampler sebagai punca. Recall meningkat dengan MRR menurun menunjukkan bahawa bilangan gold yang ditemui dan kedudukan gold pertama berubah secara berbeza. Perlu kritik resipi dan objective sebelum scaling lanjut.

MLflow hybrid 2bca1e3fd9544386a4df03c50f34873f, exact 926354f6421e4e4882fb15b7e4431402. [Keputusan](../experiments/w2e/corpus103/thrml_rb_s1803_u65536/evaluation.json).
