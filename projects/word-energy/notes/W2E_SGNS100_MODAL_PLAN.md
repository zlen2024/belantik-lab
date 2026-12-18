# Kawalan SGNS 100 pada Modal

SGNS untied d=100, seed 17/29/43, 10 epoch, 1 juta pasangan berarah segar per epoch, batch 512, 5 negatif, Adam lr .01 dan clip 5. Sampel latihan, vocabulary 150k, susunan batch dan resipi penilaian kekal daripada eksperimen WT103. Modal menerima array latihan sahaja. Panel WordNet dan penilaian kekal tempatan. CPU SGNS 50 dan Modal GPU SGNS 100 berbeza pada dimensi dan backend, jadi laporkan beza ini dalam tafsiran.

Gunakan GPU T4, 2 CPU dan 8 GiB setiap seed, satu cubaan dengan timeout 30 minit. Checkpoint disimpan setiap epoch dalam Volume. Pada kadar compute diterbitkan, tiga invocation yang menggunakan seluruh timeout berjumlah kira-kira USD 1.05 untuk GPU, CPU dan RAM, dengan build, storan atau pindahan data bergantung pada bil sebenar. Tiada retry automatik.

Endpoint utama cosine U, MRR@10 sinonim pada panel beku. Rekod Hit@10, Recall@10, CE jiran dan CI bootstrap kluster untuk beza dengan unigram dan SGNS 50 apabila lengkap. Status di atas lantai jika L95 gain lawan frekuensi > 0. Kekalkan ambang dev MRR@10 ≥ 0.118 untuk skop “dekat Word2Vec”.

App Modal: ap-Wl7NeJivVIiyBgPKefO9lu. Hanya array train_pairs, f_pair dan nu dihantar. Evaluasi dan keputusan akhir berada dalam workspace tempatan.

~~~
modal app logs ap-Wl7NeJivVIiyBgPKefO9lu
modal volume get word2energy-sgns-u100 sgns_u100_s17_lr0.01/params.npz experiments/w2e/corpus103/runs/sgns_u100_s17_lr0.01/params.npz
.venv/Scripts/python.exe scripts/w2e_run103.py sgns_u100 17
.venv/Scripts/python.exe scripts/w2e_analyze103.py --include-u100
~~~

Buat direktori tujuan dahulu dan ulang pengambilan serta evaluasi untuk seed 29 dan 43. Jalankan agregat selepas ketiga-tiga SGNS 50 dan SGNS 100 mempunyai keputusan akhir.
