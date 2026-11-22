# Literatur: polisemi, code berkongsi, dan model yang mengabaikan konteks

22 November 2026. Nota ini menjawab soalan pengguna: adakah word2vec dan kerja lain pernah menghadapi masalah yang sama dengan Stage 2 (C, D dan Du gagal G2 pada WikiText)?

**Status bukti.** Setiap rujukan disahkan pada peringkat metadata dan abstrak sahaja (ACL Anthology, arXiv, PMLR), melalui carian web pada tarikh ini. Teks penuh **belum** dibaca. Dakwaan di bawah ialah dakwaan pengarang seperti dalam abstrak. Tafsiran kita untuk projek ini ditanda **[Tafsiran]**. Sebelum mana-mana rujukan dipakai untuk menyokong keputusan reka bentuk, baca bahagian berkaitan dalam teks penuh menggunakan `paper-reader`.

## 1. Ya, masalah ini terkenal

Sejak 2010, literatur word embedding sudah mengenal pasti satu masalah: **satu perwakilan bagi setiap perkataan mencampurkan semua sense**. Ada tiga pelajaran yang terus berkait dengan kita.

### 1.1 Vector perkataan dan vector konteks diasingkan (sama dengan Du)

- **Mikolov et al. 2013 (word2vec).** Skip-gram memakai dua matriks: vector perkataan dan vector konteks.
- **Goldberg & Levy 2014**, *word2vec Explained* ([arXiv:1402.3722](https://arxiv.org/abs/1402.3722)).
  - Mereka menyatakan bahawa pemisahan ini diwarisi daripada literatur tanpa justifikasi formal.
  - Motivasi heuristik mereka: jika "dog" sebagai perkataan dan "dog" sebagai konteks berkongsi satu vector, model boleh memberi skor tinggi kepada pasangan perkataan dengan dirinya sendiri.
  - Mereka juga menekankan bahawa negative sampling diperlukan supaya semua vector tidak runtuh ke nilai yang sama.
- **Press & Wolf 2017**, *Using the Output Embedding to Improve Language Models* ([EACL, E17-2025](https://aclanthology.org/E17-2025/)). Ini kes bertentangan: dalam language model berjujukan, **mengikat** embedding input dan output memperbaiki perplexity.
- **[Tafsiran]**
  - Arm Du sebenarnya ialah langkah word2vec, iaitu memisahkan dua peranan. Kita memerhatikan kesan yang konsisten dengan literatur: `S` naik daripada .002–.05 (C/D) ke .06–.10 (Du), dan loss turun.
  - Press & Wolf menunjukkan bahawa sama ada pengikatan berguna bergantung pada objective. Jadi pemisahan sahaja tidak menjamin anjakan sense.

### 1.2 Model multi-sense yang berjaya mempunyai pemboleh ubah sense yang eksplisit dan mekanisme penugasan

| Kerja | Mekanisme utama (menurut abstrak) |
|---|---|
| Huang, Socher, Manning & Ng 2012 ([ACL, P12-1092](https://aclanthology.org/P12-1092/)) | Konteks global dokumen; **beberapa embedding per perkataan** untuk homonimi dan polisemi |
| Neelakantan et al. 2014, MSSG / NP-MSSG ([EMNLP, D14-1113](https://aclanthology.org/D14-1113/)) | Skip-gram dengan **beberapa vector per perkataan**. Diskriminasi sense dan pembelajaran embedding dibuat serentak. Versi non-parametric menganggar bilangan sense |
| Bartunov et al. 2016, AdaGram ([AISTATS, PMLR 51](https://proceedings.mlr.press/v51/bartunov16.html)) | Skip-gram **Bayesian non-parametric** (prior proses Dirichlet). Bilangan prototaip dikawal oleh parameter resolusi α (cadangan .1–.2) |
| Athiwaratkun & Wilson 2017, Word2GM ([ACL, P17-1151](https://aclanthology.org/P17-1151)) | Setiap perkataan ialah **campuran Gaussian dengan K komponen**. Objective ranking max-margin berasaskan tenaga. Contoh: "rock" mempunyai komponen dekat "jazz" dan komponen dekat "stone" |
| Arora et al. 2018 ([TACL, Q18-1034](https://aclanthology.org/Q18-1034/)) | Sense ditindih secara **linear** dalam satu vector biasa, dan boleh dipulihkan dengan sparse coding ("discourse atoms") |

**[Tafsiran]** Perbandingan dengan kita:

- **Penugasan konteks yang eksplisit.** Model yang berjaya mempunyai mekanisme yang memaksa setiap kemunculan perkataan diberikan kepada satu sense mengikut konteksnya: clustering konteks (MSSG), inferens variational (AdaGram), atau komponen campuran (Word2GM). Model kita hanya ada sebaran 64 state `q_w` dan berharap latihan sendiri memecahkannya kepada beberapa mod.
- **Pencegah runtuh ke satu sense.** Model yang berjaya mempunyai sesuatu yang menghalang runtuh, contohnya prior DP AdaGram dengan α, atau K komponen tetap dalam Word2GM. Kita tiada. Critic Stage 2 mendapati `q_w` menjadi hampir point mass (jisim teratas C .995), iaitu satu sense sahaja.
- **Tujuan kita lebih sempit.** Arora et al. menunjukkan maklumat sense boleh wujud dalam satu vector tanpa pemboleh ubah sense. Ini sebab mengapa baseline vector (V1, V1u) mencapai loss lebih rendah: ia tidak perlu memilih mod. Soalan kita ialah sama ada *posterior Ising* beralih, iaitu mekanisme yang lebih sempit daripada "maklumat sense wujud".

### 1.3 "Pilih sense paling biasa dan abaikan konteks" ialah penyelesaian yang kuat dan diketahui

- **McCarthy et al. 2004**, *Finding Predominant Word Senses in Untagged Text* ([ACL, P04-1036](https://aclanthology.org/P04-1036/)).
  - Heuristik sense pertama, atau sense paling biasa, ialah baseline WSD yang kuat kerana sebaran sense sangat tidak seimbang.
  - Mereka memperoleh sense dominan tanpa label dengan precision 64% bagi kata nama SENSEVAL-2.
- **Bowman et al. 2016**, *Generating Sentences from a Continuous Space* ([CoNLL, K16-1002](https://aclanthology.org/K16-1002/); [arXiv:1511.06349](https://arxiv.org/abs/1511.06349)).
  - Dalam VAE teks, decoder yang kuat belajar **mengabaikan pemboleh ubah laten**. Ini titik keseimbangan yang stabil dengan kos KL sifar ("posterior collapse").
  - Rawatan mereka ialah KL annealing dan word dropout.
- **[Tafsiran]**
  - Pola Stage 2 sangat mirip. Prior center yang tajam, iaitu sense dominan, sudah cukup untuk meramal center. Jadi model tidak mendapat ganjaran untuk menggunakan konteks.
  - Dalam Du, model malah **menurunkan λ** (6 ke sekitar 3.7). Ia mengecilkan saluran konteks, sama seperti VAE yang mengabaikan latennya.
  - Ini **analogi**, bukan identiti matematik. Perlu dibuktikan atau diuji secara berasingan (lihat §3).

## 2. Amaran penilaian daripada literatur (relevan dengan G2)

- **Li & Jurafsky 2015**, *Do Multi-Sense Embeddings Improve Natural Language Understanding?* ([EMNLP, D15-1200](https://aclanthology.org/D15-1200)). Apabila dimensi dikawal, keuntungan embedding multi-sense adalah kecil dan bergantung pada tugas. Sebahagian keuntungan hilang dengan model LSTM.
- **Dubossarsky, Grossman & Weinshall 2018**, *Coming to Your Senses* ([EMNLP, D18-1200](https://aclanthology.org/D18-1200/)). **Penugasan sense secara rawak** juga memperbaiki skor pada tugas word similarity. Jadi keuntungan yang dilaporkan mungkin artifak, kerana penugasan rawak setara dengan sub-sampling. Mereka mencadangkan kawalan rawak dan set penilaian khusus untuk perkataan polisemi.
- **[Tafsiran]**
  - Ini selari dengan penemuan critic: parameter init yang belum dilatih sudah lulus G2 (`S` ≈ .15). G2 ialah ukuran "posterior bergerak", bukan ukuran "bergerak mengikut sense".
  - Rancangan seterusnya mesti mempunyai kawalan jenis Dubossarsky, iaitu penugasan rawak atau konteks dikocok, dan perbandingan dimensi/parameter yang setara (Li & Jurafsky). V1u ialah langkah pertama ke arah itu.

## 3. Apa yang belum diketahui, dan boleh diuji atau dibuktikan

| Soalan | Jenis claim | Cara |
|---|---|---|
| Jika satu state `s*` diutamakan oleh medan konteks dalam **setiap** window bagi perkataan w, adakah point mass pada `s*` mengoptimumkan sumbangan w kepada log-likelihood (dengan medan tetap)? | identiti/ketaksamaan tepat | Lean 4 (bukti ringkas melalui monotonicity log) |
| Sebaliknya, adakah optimum multimodal memerlukan window yang "bersilang", iaitu window berlainan mengutamakan state berlainan? | ketaksamaan tepat | Lean 4 atau terbitan dengan tangan |
| Adakah λ menurun kerana kecerunan loss terhadap λ positif apabila cue tidak membezakan sense? | gradient tepat pada fixture kecil | Enumerasi tepat dan semakan dengan tangan |
| Adakah pemboleh ubah sense eksplisit (K komponen + penugasan EM/variational, seperti MSSG/AdaGram) membolehkan anjakan pada WikiText? | empirik | Eksperimen baharu yang dipradaftar, dengan kawalan rawak |

Bukti Lean hanya menyemak claim yang dikodkan. Ia tidak membuktikan tingkah laku latihan, data, atau hardware.

## 4. Tambahan selepas critic punca Du: kekerapan perkataan (frequency hijack)

Critic `stage2-du-critic` (`b6ac455adb4a47c98966002b750a6fe0`, [SENSE_GATE_DU_ROOT_CAUSE_CRITIC.md](SENSE_GATE_DU_ROOT_CAUSE_CRITIC.md)) mendapati saluran konteks Du kebanyakannya dipakai untuk mempelajari **kekerapan** perkataan. Sebabnya, prior kita ditetapkan lemah (0.25·log count). word2vec mengendalikan kekerapan secara eksplisit:

- **Mikolov et al. 2013**, *Distributed Representations of Words and Phrases and their Compositionality* ([arXiv:1310.4546](https://arxiv.org/abs/1310.4546)).
  - Negative diambil daripada taburan unigram^(3/4), yang dipilih secara empirik.
  - Perkataan kerap di-subsample, dan menurut pengarang ini memperbaiki vector perkataan jarang.
- **Levy & Goldberg 2014**, *Neural Word Embedding as Implicit Matrix Factorization* ([NeurIPS 27](https://papers.nips.cc/paper/5477-neural-word-embedding-as-implicit-matrix-factorization)).
  - SGNS secara implisit memfaktorkan matriks PMI yang dianjak, `log p(w,c)/(p(w)p(c)) − log k`.
  - Dengan kata lain, kekerapan marginal diserap oleh taburan negative, dan vector menyimpan **asosiasi**, bukan kekerapan.
- **[Tafsiran]**
  - Dalam objective O1 kita, kekerapan tidak diserap oleh mana-mana komponen tetap kerana prior sengaja dilemahkan. Jadi kapasiti code Ising dipakai untuk kekerapan.
  - Ini menjelaskan mengapa kebanyakan gain konteks ialah medan purata yang sama untuk setiap window (96%). Ia juga menjelaskan mengapa Du hanya lebih baik .01–.03 nats daripada unigram ideal (5.827 pada TRAIN, disahkan semula).
  - Penyelesaian gaya word2vec ialah meletakkan kekerapan dalam komponen yang tidak bersaing dengan konteks: prior penuh, bias per perkataan, atau objective berbentuk PMI.

## Sumber

- Goldberg & Levy 2014: https://arxiv.org/abs/1402.3722
- Press & Wolf 2017: https://aclanthology.org/E17-2025/
- Huang et al. 2012: https://aclanthology.org/P12-1092/
- Neelakantan et al. 2014: https://aclanthology.org/D14-1113/
- Bartunov et al. 2016: https://proceedings.mlr.press/v51/bartunov16.html
- Athiwaratkun & Wilson 2017: https://aclanthology.org/P17-1151
- Arora et al. 2018: https://aclanthology.org/Q18-1034/
- McCarthy et al. 2004: https://aclanthology.org/P04-1036/
- Bowman et al. 2016: https://arxiv.org/abs/1511.06349
- Li & Jurafsky 2015: https://aclanthology.org/D15-1200
- Dubossarsky et al. 2018: https://aclanthology.org/D18-1200/
- Mikolov et al. 2013: https://arxiv.org/abs/1310.4546
- Levy & Goldberg 2014: https://papers.nips.cc/paper/5477-neural-word-embedding-as-implicit-matrix-factorization
