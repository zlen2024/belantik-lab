# Nota bacaan penuh: 13 rujukan polisemi, pengikatan code dan kekerapan

22 November 2026. Setiap paper dibaca **penuh**, daripada teks yang diekstrak dengan `pdftotext` daripada PDF di `literature/pdf/` (tidak di-commit atas sebab hak cipta). Nota ini parafrasa, bukan salinan.

**Label:**
- **[P]** dakwaan pengarang, dengan lokasi dalam paper;
- **[T]** tafsiran kita untuk projek ini;
- **[?]** tidak pasti.

**Failure mode kita:**
- **F1:** role tying, iaitu satu code untuk dua peranan.
- **F2:** frequency hijack, iaitu saluran konteks mempelajari kekerapan.
- **F3:** runtuh ke satu sense.
- **F4:** gate yang lulus dengan parameter rawak atau hingar.

---

## 1. Goldberg & Levy 2014, *word2vec Explained* (arXiv:1402.3722v1, 5 halaman)

**Masalah [P].** Nota tidak formal yang menerbitkan objective negative sampling Mikolov et al. (2013b, Eq. 4), kerana pengarang mendapati penerangan asal sukar difahami (§0).

**Objective [P].**
- Skip-gram softmax memodelkan `p(c|w) = exp(v_c·v_w) / Σ_c' exp(v_c'·v_w)` (Eq. 3).
- Negative sampling ialah objective **lain**: klasifikasi sama ada pasangan (w,c) datang daripada korpus, iaitu `Σ_D log σ(v_c·v_w) + Σ_D' log σ(−v_c·v_w)` (§2).
- Ia tidak memodelkan `p(c|w)`, tetapi kuantiti yang berkait dengan taburan bersama w dan c (§2.1).

**Code berasingan [P].** Nota kaki 2:
- Andaian bahawa perkataan dan konteks mempunyai vector berbeza diwarisi daripada literatur tanpa justifikasi.
- Satu motivasi: perkataan jarang muncul dalam konteks dirinya sendiri, jadi `p(dog|dog)` patut rendah. Tetapi jika vector dikongsi, `v·v` tidak boleh rendah.

**Pencegah runtuh [P].** Tanpa negative, objective ada penyelesaian remeh: semua vector sama dan `v_c·v_w` besar (≥ sekitar 40) memberi kebarangkalian 1 untuk setiap pasangan. Negative rawak menghalang ini (§2).

**Kekerapan [P].**
- Negative diambil daripada unigram^(3/4) (§2).
- Subsampling perkataan kerap dibuat **sebelum** konteks dijana. Ini membesarkan tetingkap efektif dan menjadikan persamaan lebih "topikal" (§3).
- Perkataan jarang di bawah min-count dibuang.

**Teori [P].**
- Jika satu sisi ditetapkan, model menjadi logistic regression yang convex. Latihan bersama pula non-convex (§2.1).
- Mengapa embedding menjadi baik? Pengarang mengaku mereka tidak tahu, dan intuisi distributional hanya "hand-wavy" (§4).

**Penilaian.** Tiada eksperimen.

**Kaitan [T].**
- **F1, menyokong.** Hujah nota kaki 2 sepadan dengan masalah kita. Dalam model kita center dikecualikan daripada cue window, tetapi konflik peranan tetap wujud melalui prior dan mesej (critic 1).
- **F2, menyokong secara tidak langsung.** Dalam SGNS, kekerapan dibawa oleh taburan negative, bukan oleh vector.
- **F3/F4:** tidak dibincang.

**Ramalan untuk A [T].** Kekerapan patut dibawa oleh komponen tetap (prior penuh atau taburan negative), bukan oleh code. Ini menyokong A.

**Perangkap [T].** Objective yang kita optimumkan (ramalan center, O1) **bukan** objective SGNS. Kesimpulan tentang word2vec tidak boleh dipindahkan terus. SGNS memodelkan asosiasi (w,c), manakala O1 memodelkan `p(w|ctx)` yang mengandungi kekerapan marginal.

---

## 2. Press & Wolf 2017, *Using the Output Embedding to Improve Language Models* (EACL; arXiv:1608.05859v3)

**Masalah [P].** Menilai embedding output (matriks V, sebelum softmax) sebagai word embedding, dan menguji pengikatan U = V (§1).

**Analisis update [P] (§3).**
- Dalam model tidak terikat, hanya baris input bagi perkataan semasa dikemas kini. Perkataan jarang jarang dikemas kini.
- Embedding output pula dikemas kini **pada setiap baris, setiap langkah**, melalui softmax.
- Dalam model terikat, update bagi setiap baris kecuali perkataan semasa menyerupai update embedding output. Jadi embedding terikat berkelakuan seperti embedding output.

**Bila pengikatan gagal dan bila ia berjaya [P].**
- Dalam word2vec, pengikatan **tidak sesuai**. Hujahnya, mengikut Goldberg & Levy: jika `p(i_t|i_t)` hampir sifar, norma embedding juga mesti kecil (§3).
- Tab. 2, text8, Spearman input/output/terikat: Simlex .30/.29/.17; MEN .66/.61/.50. Embedding terikat "tidak kompetitif".
- Dalam NNLM (LSTM), pengikatan **memperbaiki** perplexity. Contoh: PTB large, test 78.4 → 74.3 (Tab. 5), dengan parameter 66M → 51M.
- Sebab yang dinyatakan: lapisan LSTM **menyahgandingkan** embedding input dan output (§3).
- Dalam NMT, pengikatan tiga hala mengurangkan parameter sekitar 52% tanpa merosakkan BLEU (Tab. 8).

**Pencegah runtuh / kekerapan / sense.** Tiada sense eksplisit. Untuk model kecil tanpa dropout, regularisasi projeksi `h3 = V P h2` dengan penalti `λ‖P‖²` (λ = 0.15) dipakai (§3).

**Penilaian.** Lima benchmark similarity (Tab. 2–4), perplexity PTB/text8/BBC/IMDB (Tab. 5–7), dan BLEU (Tab. 8). Tiada kawalan rawak dan tiada baseline unigram.

**Kaitan [T].**
- **F1, menyokong kuat dan menjelaskan.** Pengikatan hanya berjaya bila ada **lapisan penyahganding** antara dua peranan (LSTM). Star Ising kita tiada lapisan sedemikian: code cue masuk terus ke mesej `m_c`. Jadi kegagalan C/D (terikat) boleh dijangka daripada §3 paper ini. Du (tidak terikat) ialah tindakan yang betul.
- **F2:** tidak dibincang secara langsung. Tetapi pemerhatian bahawa softmax mengemas kini **semua** baris output pada setiap langkah selari dengan dapatan critic 2: penyebut O1 yang menentukan kedudukan code center.
- **F3/F4:** tidak dibincang.

**Ramalan untuk A/B [T].**
- A: tiada ramalan langsung.
- B: jika B mengikat parameter sense merentas peranan, ia memerlukan transformasi penyahganding, contohnya projeksi atau matriks gandingan berasingan bagi setiap peranan.

**Perangkap [T].** "Tying membantu" ialah hasil yang bergantung pada seni bina. Jangan memindahkan hasil NNLM ke model co-occurrence cetek.

---

## 3. Huang, Socher, Manning & Ng 2012, *Improving Word Representations via Global Context and Multiple Word Prototypes* (ACL, ms. 873–882)

**Masalah [P].** Satu vector per perkataan gagal menangkap homonimi dan polisemi. Konteks global (dokumen) membantu disambiguasi (§1).

**Model dan objective [P] (§2).**
- Objective ialah ranking loss `max(0, 1 − g(s,d) + g(s^w,d))`, dengan perkataan terakhir diganti perkataan rawak (Eq. 1, mengikut Collobert & Weston).
- Skor = skor tempatan (MLP atas 10 perkataan) + skor global (MLP atas purata idf-weighted embedding dokumen, digabung dengan perkataan terakhir) (Eq. 2–7).
- Latihan dengan mini-batch L-BFGS.

**Sense eksplisit dan penugasan [P] (§3).** Prosesnya **dua peringkat, bukan bersama**:
1. Latih embedding satu-prototaip dahulu.
2. Untuk setiap perkataan, wakili setiap kemunculan dengan purata idf-weighted vector perkataan konteks (±5).
3. Cluster konteks dengan spherical k-means, dengan **K = 10 tetap**.
4. Labelkan semula setiap kemunculan mengikut cluster, kemudian latih vector bagi setiap cluster.

Similarity dalam konteks diukur dengan AvgSimC (Eq. 8), iaitu pemberat kebarangkalian cluster.

**Pencegah runtuh [P].** Runtuh dielakkan kerana penugasan **keras** dibuat oleh clustering luaran, bukan oleh likelihood. K tetap.

**Kekerapan [P].**
- Pemberat idf dalam purata konteks.
- Membuang stop words menaikkan WordSim-353 daripada 64.2 ke 71.3 (Tab. 3).
- Vocabulary ialah 30k perkataan paling kerap.

**Penilaian [P].**
- WordSim-353 (Tab. 3): tempatan sahaja (C&W) 55.3; global sahaja 22.8; gabungan 64.2.
- Dataset baharu SCWS, 2,003 pasangan dalam konteks ayat (§4.3). Tab. 5: satu-prototaip 58.6; multi AvgSim 62.8; multi AvgSimC 65.7.
- **Tiada kawalan penugasan rawak.** Dubossarsky 2018 kemudian mengkritik jenis keputusan ini (lihat #11).

**Had yang dilaporkan [P].**
- Clustering atas representasi tf-idf memberi keputusan **lebih rendah** daripada satu-prototaip (55.4).
- movMF hanya 31.5 (nota kaki 3).
- Pengarang mencadangkan kualiti clustering bergantung pada representasi konteks yang baik.

**Kaitan [T].**
- **F3, menyokong.** Kerja yang berjaya **tidak** bergantung pada likelihood untuk memecahkan sense. Penugasan dibuat secara keras dan berasingan.
- **F2:** separa. Stop words dan idf mengurangkan pengaruh kekerapan dalam representasi konteks.
- **F4, amaran.** Tiada kawalan rawak, jadi keuntungan 58.6 → 65.7 belum tentu kerana polisemi.
- **F1:** tidak dibincang.

**Ramalan untuk A/B [T].**
- B boleh dibina mengikut resipi dua peringkat:
  1. code satu-prototaip (kita sudah ada Du/V1u);
  2. cluster ciri konteks bagi setiap perkataan;
  3. code bagi setiap sense.
- Resipi ini juga **kawalan positif** yang murah untuk gate teks sebenar (pelan §3).
- Clustering yang buruk boleh lebih teruk daripada satu-prototaip, jadi kawalan wajib.

**Perangkap [T].** Keuntungan multi-prototaip boleh datang daripada "lebih banyak parameter / sub-sampling", bukan sense. Lihat Dubossarsky.

---

## 4. Neelakantan, Shankar, Passos & McCallum 2014, MSSG / NP-MSSG (EMNLP; arXiv:1504.06654)

**Masalah [P] (§1).**
- Satu vector bagi perkataan polisemi kira-kira sama dengan purata semua sense.
- Ketaksamaan segi tiga menarik perkataan yang tidak bersinonim tetapi masing-masing bersinonim dengan sense berbeza, contohnya pollen dan refinery melalui "plant".
- Kerja sebelumnya (Reisinger & Mooney; Huang et al.) membuat **pre-clustering**. Kelemahannya: K tetap, perwakilan sense tidak dipelajari bersama, dan mahal (Huang sekitar 168 jam).

**Model [P] (§3–4, Algoritma 1).**
- Asasnya skip-gram SGNS: `P(D=1 | v(w), v(c)) = σ(v(w)ᵀ v(c))`, dengan negative unigram^(3/4) (Eq. 1–2).
- Setiap perkataan ada:
  - satu vector **global** `v_g(w)`, dipakai bila perkataan itu menjadi **konteks**;
  - K vector sense `v_s(w,k)`;
  - K pusat cluster konteks `μ(w,k)`.
- Konteks diwakili oleh `v_context(c_t) = purata v_g(c)` atas tetingkap.
- **Penugasan keras:** `s_t = argmax_k cos(μ(w_t,k), v_context)` (Eq. 3).
- Pusat cluster dikemas kini sebagai purata konteks yang ditugaskan kepadanya, seperti k-means dalam talian.
- Kemudian satu langkah gradient SGNS dibuat hanya pada `v_s(w_t, s_t)`, bersama vector global konteks dan negative.
- Arah ramalan ialah **sense center → perkataan konteks** (skip-gram), bukan konteks → center.
- Vector global dipakai untuk konteks supaya tidak perlu meneka sense perkataan konteks.

**NP-MSSG [P] (§5).**
- Sense baharu dicipta jika `max_k cos(μ(w,k), v_context) < λ`, dengan λ = −0.5 (Eq. 4). Ini berasaskan facility location (Meyerson 2001).
- Perkataan bermula dengan satu sense pada kemunculan pertamanya.

**Pencegah runtuh [P/T].**
- [P] Penugasan argmax keras, ditambah pusat cluster. Setiap sense hanya menerima kemas kini daripada konteks yang ditugaskan kepadanya.
- [T] Tidak ada likelihood yang boleh "memilih" untuk mengabaikan konteks. Sense **dipaksa** oleh geometri konteks.
- [P] Dalam NP-MSSG, ambang λ mengawal bilangan sense.

**Kekerapan [P].** Negative unigram^(3/4), satu negative bagi setiap konteks (S = 1), perkataan dengan kurang daripada 20 kemunculan dibuang, tetingkap maksimum 5. Sense dipelajari untuk sekitar 6,000 perkataan (set Huang) atau 30k perkataan teratas (Tab. 6).

**Tetapan [P] (§6).** Wikipedia 2010 (990M token, sama dengan Huang), K = 3, AdaGrad dengan lr 0.025, tanpa regularisasi. Hiperparameter dipilih "dengan sedikit eksplorasi manual pada set validation".

**Keputusan [P].**
- SCWS avgSimC (Tab. 4): Huang 65.7; MSSG-50d 66.9; **MSSG-300d 69.3**; NP-MSSG-300d 69.1.
- localSim (satu sense bagi setiap perkataan) jauh lebih rendah: 49.2–59.8.
- WordSim-353 (Tab. 5): Skip-gram-300d 70.4; MSSG-300d-M 70.9.
- Analogi: MSSG 64% berbanding Skip-gram 67% (§6.2).
- Masa latihan (Tab. 1): MSSG-300d 6 jam berbanding Skip-gram 1.5 jam.

**Had [P/T].**
- [P] Tugas analogi tidak sesuai untuk sense.
- [T] Tiada kawalan penugasan rawak dan tiada perbandingan pada bilangan parameter yang sama. MSSG-300d dengan K = 3 mempunyai lebih banyak parameter daripada Skip-gram-300d. Ini persis kritikan Dubossarsky (#11) dan Li & Jurafsky (#10).
- [T] localSim yang rendah bermaksud penugasan keras sense tunggal tidak tepat. Keuntungan datang daripada avgSimC, iaitu purata berpemberat.

**Kaitan [T].**
- **F1, menyokong.** Peranan konteks (`v_g`) dan peranan center (`v_s`) diasingkan sepenuhnya. Inilah yang Du lakukan.
- **F3, menyokong kuat.** Sense dipaksa oleh penugasan keras berasaskan geometri konteks, bukan dibiarkan muncul daripada likelihood marginal seperti dalam star kita (`log Σ_s q_w(s) Π m_c(s)`).
- **F2, menyokong.** Kekerapan dibawa oleh negative unigram^(3/4).
- **F4:** paper ini sendiri lemah dari segi kawalan.

**Ramalan untuk B [T].** Resipi yang paling dekat untuk B:
1. Pemboleh ubah sense diskret `k ∈ {1..K}` bagi setiap kemunculan center.
2. Penugasan `k = argmax` keserasian dengan purata code konteks global, atau E-step lembut.
3. Code sense dikemas kini hanya dengan konteks yang ditugaskan.
4. Code konteks global yang berasingan.

Dalam bentuk Ising/Boltzmann, k boleh menjadi p-dit atau one-hot dengan tenaga `−μ_k·v_context`. Penugasan argmax ialah had suhu rendah. Cadangan ini **tafsiran kita** dan belum diuji.

**Perangkap [T].** Hiperparameter MSSG dipilih secara manual, dan keuntungan SCWS kecil (65.7 → 69.3) tanpa kawalan. Jangan anggap MSSG "terbukti memisahkan sense" tanpa kawalan rawak.

---

## 5. Bartunov, Kondrashkin, Osokin & Vetrov 2016, AdaGram (AISTATS; arXiv:1502.07257v2)

**Masalah [P] (§1).** Model satu-prototaip menghasilkan sama ada **sense paling kerap mendominasi** atau sense bercampur. Kaedah multi-prototaip terdahulu memerlukan K diketahui, atau memakai heuristik tamak (NP-MSSG).

**Model [P] (§3).**
- Asasnya skip-gram dengan hierarchical softmax (Eq. 1–3).
- Ada pemboleh ubah laten **eksplisit** `z_i` bagi setiap kemunculan input. `p(v | z=k, w)` memakai prototaip input `in_{wk}`.
- Representasi **output/konteks dikongsi** dan tidak bergantung pada sense. Pengarang menyebut ini menambah asimetri input/output, dan cukup untuk menangkap ketaksaan.
- Prior sense menggunakan **proses Dirichlet stick-breaking**: `p(z=k|w,β) = β_wk Π_{r<k}(1−β_wr)`, dengan `β_wk ~ Beta(1, α)`.
- Jangkaan bilangan prototaip berkadar dengan `α · log n_w`.
- Ramalan berarah **sense input → C perkataan konteks** (C = 10), dengan C sebutan likelihood bebas bagi setiap kemunculan (Eq. 2).

**Latihan [P] (§3.1).**
- Bound variational dengan q terfaktor penuh, dipotong pada T = 30 (Blei & Jordan).
- E-step lembut (Eq. 5): `log q(z_i=k) = E[log prior_k] + Σ_j log p(y_ij | k, x_i) + const`.
- Stochastic variational inference (Hoffman et al. 2013); kemas kini kiraan `n_wk` sebagai sufficient statistic.
- **Init konservatif:** setiap perkataan bermula dengan **satu** sense, dan sense baharu tumbuh dengan data.
- Kos latihan sekitar T kali lebih perlahan daripada skip-gram.

**Pencegah runtuh / kawalan bilangan sense [P].**
- α mengawal resolusi.
- α < 0.1: kebanyakan perkataan hanya mendapat satu prototaip, iaitu runtuh.
- α > 0.1: prototaip terlalu khusus dan bertindan.
- Nilai yang dicadangkan α = 0.1–0.2 (§5.1, §6).

**Kekerapan [P] (§5.2, Rajah 1).**
- Bilangan sense bergantung logaritma pada kekerapan. Mengikut hukum Zipf, kebanyakan perkataan jarang dan hanya mendapat sedikit sense.
- Perkataan dengan kurang daripada 20 kemunculan dibuang.

**Penilaian dan kawalan [P].**
- Log-likelihood test pada Wikipedia (Tab. 2): Skip-gram-300D −7.403; **Skip-gram-600D −7.387** (kawalan parameter, kerana AdaGram α=.15 mempunyai sekitar 2 prototaip bagi setiap perkataan); AdaGram α=.15 −7.382; α=.25 −7.375.
- Bezanya kecil, sekitar .02 nats, tetapi ada **kawalan parameter yang setara**.
- WSI ARI (Tab. 3), SE-2007 / SE-2010 / SE-2013 / WWSI-test:
  - AdaGram: .069 / .097 / .061 / .286
  - MSSG-300D: .048 / .085 / .033 / .194
  - NP-MSSG lebih teruk daripada MSSG dengan K tetap.
- Pengarang memilih ARI kerana V-Measure memihak kepada cluster yang banyak, dan F-Score memihak kepada satu cluster (§5.4).

**Lampiran (selepas rujukan; tertinggal dalam bacaan pertama, ditambah selepas semakan silang Astra) [P].**
- Tab. 8, SCWS AvgSimC: MSSG-300D 69.3; NP-MSSG-300D-6K 69.1; MPSG 65.4; Skip-gram-300D 65.2; **Skip-gram-900D (tanpa konteks) 68.4**; AdaGram 61.2.
- Pengarang sendiri menyimpulkan SCWS terhad kegunaannya, kerana model tanpa keupayaan membezakan sense hampir menang. Mereka menganggap WSI lebih wajar.
- §7.2: metrik fuzzy SemEval-2013 juga dimenangi baseline remeh, iaitu satu sense setiap konteks atau satu sense setiap perkataan.

**Had [P/T].**
- [P] Skor SemEval jauh lebih rendah daripada WWSI, kerana domain dan inventori sense berbeza.
- [T] ARI pada SemEval yang mutlaknya kecil (.06–.10) menunjukkan penjajaran dengan sense manusia masih lemah walaupun dengan model yang "berjaya".
- [T] WWSI dibina secara automatik daripada halaman disambiguasi Wikipedia, iaitu domain yang sama dengan data latihan.

**Kaitan [T].**
- **F3, menyokong kuat.** Runtuh ke satu sense ialah keadaan **lalai** apabila α kecil. AdaGram mencegahnya dengan prior DP dan pertumbuhan sense yang dikawal.
- **Perbezaan struktur yang penting.** Dalam AdaGram, sense laten ialah **punca** C perkataan konteks, jadi pecahan sense memberi likelihood secara langsung (prototaip berbeza meramal konteks berbeza). Dalam star O1 kita, keadaan center hanya mempengaruhi ramalan **identiti center** (satu hasil kategori), dan konteks hanyalah pembolehubah bersyarat. Ini mungkin sebab struktur mengapa likelihood kita tidak memberi ganjaran untuk pecahan sense. Ia selari dengan dapatan critic 2: penyebut O1 yang menentukan code.
- **F1, menyokong.** Konteks berkongsi output dan sense hanya di sisi input. Ini pengasingan peranan.
- **F2, separa.** Kekerapan mengawal bilangan sense, bukan code.
- **F4:** paper ini menggunakan ARI dengan inventori luaran dan kawalan parameter 600D. Ini piawaian yang lebih baik daripada MSSG.

**Ramalan untuk A/B [T].**
- A mungkin tidak mencukupi jika masalahnya ialah arah objective.
- B patut menggunakan arah **sense → konteks** (gaya skip-gram), atau objective bersama yang membuat sense menjelaskan perkataan konteks, dengan:
  - E-step lembut `q(z|ctx)`;
  - prior yang mengawal bilangan sense (DP atau Dirichlet simetri dengan α);
  - init satu sense yang tumbuh.

**Perangkap [T].** Mengukur kejayaan hanya dengan log-likelihood memberi beza yang sangat kecil (.02 nats). Penilaian sense memerlukan ARI dengan inventori luaran dan kawalan parameter.

---

## 6. Athiwaratkun & Wilson 2017, *Multimodal Word Distributions* / Word2GM (ACL; arXiv:1704.08424v2)

**Masalah [P] (§1).**
- Embedding Gaussian satu mod (Vilnis & McCallum 2014) memberi varians yang terlalu besar bagi perkataan polisemi.
- Min pula ditarik ke arah bertentangan, jadi jisim tertumpu pada **satu** makna dan makna lain kurang diwakili.

**Model [P] (§3.1).**
- Setiap perkataan ialah campuran K Gaussian: `f_w(x) = Σ_i p_{w,i} N(x; μ_{w,i}, Σ_{w,i})` (Eq. 1).
- Lalai: K = 2, kovarians sfera, D = 50 (§4.1).

**Objective dan tenaga [P] (§3.3–3.4).**
- Max-margin ranking `max(0, m − log E(w,c) + log E(w,c'))`, dengan satu negative bagi setiap konteks positif.
- Tenaga ialah expected likelihood kernel: `log E(f,g) = log Σ_{i,j} p_i q_j e^{ξ_ij}`, dengan `ξ_ij = log N(0; μ_{f,i} − μ_{g,j}, Σ_{f,i} + Σ_{g,j})` (Eq. 2–3).
- Sebutan `−log det` bertindak sebagai regulariser yang menghalang kovarians membesar.
- **Dinamik yang dinyatakan [P] (§3.4.1):** pada awal latihan semua `ξ_ij` sama skala, jadi semua komponen belajar. Kemudian satu pasangan menjadi dominan, iaitu pasangan makna yang paling berkait.

**Kekerapan [P] (§3.3).**
- Subsampling word2vec: buang `w_i` dengan kebarangkalian `1 − √(t/f(w_i))`.
- Negative daripada `U(w)^(3/4)`.
- Perkataan dengan kurang daripada 100 kemunculan dibuang (vocabulary 314k).
- Korpus UKWAC + Wackypedia, sekitar 3.5B token.

**Lampiran A.2 [P].** Taburan **input dan output berasingan** (`q_I`, `q_O`), iaitu peranan diasingkan seperti Du. Skor campuran bermula 0, jadi pemberat sama rata. Varians awal 0.05. Adagrad (Adam sekitar 10 kali lebih perlahan), margin m = 1, batch 128.

**Pencegah runtuh [P/T].**
- [P] Tiada mekanisme eksplisit selain K tetap dan init rawak.
- [T] Runtuh dielakkan kerana kedua-dua komponen menerima isyarat awal, dan pasangan (w,c) simetri memberi ganjaran apabila komponen berbeza padan dengan perkataan konteks yang berbeza.
- [P] Perkataan monosemi mendapat komponen yang hampir sama, contohnya "stone" (§4.3).

**Keputusan [P].**
- WordSim-353 (Tab. 2–3): w2gm/mc 73.5; w2g 71.5; MSSG-300D 71.2; Huang 64.2.
- SCWS (Tab. 4), **dibetulkan selepas semakan silang Astra**: w2gm MaxSim 62.7 (50d) dan 65.5 (200d), berbanding w2g 64.7 (50d) dan 66.2 (200d). Multimodaliti **lebih rendah** pada SCWS. Nilai 63.6 ialah Tian-M, bukan w2gm.
- **Pengarang mengakui** bahawa pada SCWS, keuntungan daripada perwakilan ketumpatan mendominasi kesan multi-prototaip (§4.5).
- Entailment AP (Tab. 5): w2gm 75.7 berbanding w2g 73.7.
- Contoh kualitatif (Tab. 1): rock (batuan / muzik), bank (sungai / kewangan), cell (telefon / biologi).

**Had [T].**
- Tiada kawalan rawak dan tiada perbandingan parameter yang setara (w2gm dengan K = 2 mempunyai sekitar dua kali parameter w2g).
- Pada SCWS, iaitu tugas polisemi dalam konteks, multimodaliti **tidak** menang.

**Kaitan [T].**
- **Paling hampir dari segi struktur dengan star kita.** `log Σ_{ij} p_i q_j e^{ξ_ij}` ialah log-sum-exp atas pasangan komponen, analog terus dengan mesej kita `m_c(s) = Σ_u q_c(u) exp(Σ_i h_i s_i u_i)`, iaitu campuran atas state di kedua-dua sisi.
- Perbezaannya: Word2GM menggunakan pasangan (w,c) simetri gaya skip-gram, kekerapan dikendalikan oleh subsampling dan negative, dan min berterusan 50 dimensi.
- **F2, menyokong** cara kendali kekerapan.
- **F3, separa.** K tetap tanpa pencegah eksplisit berjaya secara kualitatif, tetapi tidak terbukti secara kuantitatif pada SCWS.
- **F4, amaran.** Keuntungan benchmark tidak membuktikan polisemi.

**Ramalan untuk A/B [T].**
- Satu varian B yang dekat dengan kod sedia ada: tukar objective kepada **pasangan (center, cue) gaya skip-gram** dengan tenaga star tepat `log Σ_{s,u} q_w(s) q_c(u) exp(g·s∘u)`.
- Tambah negative unigram^(3/4) dan subsampling.
- Ini mengekalkan bentuk Ising tetapi memindahkan kekerapan keluar daripada code.

**Perangkap [T].** Contoh kualitatif tetangga terdekat ("rock") meyakinkan tetapi bukan bukti. Ukuran polisemi dalam konteks (SCWS) tidak menunjukkan kelebihan.

---

## 7. Arora, Li, Liang, Ma & Risteski 2018, *Linear Algebraic Structure of Word Senses* (TACL 6; arXiv:1601.03764v6)

**Dakwaan utama [P] (§1, Eq. 1).** Embedding biasa (word2vec, GloVe) memenuhi **Linearity Assertion**: `v_tie ≈ α1 v_tie1 + α2 v_tie2 + …`, dengan pekali bukan negatif.

**Teori [P] (§2).**
- Model jalan rawak Gaussian:
  - wacana `c ~ N(0, Σ)`;
  - `Pr[w|c] = exp(c·v_w) / Z_c`;
  - `Z_c` diandaikan tertumpu (Eq. 2–3).
- **Teorem 1:** wujud transformasi linear A (tidak bergantung pada w) dengan `v_w ≈ A · E[purata vector tetingkap | w ∈ tetingkap]`. A **mengecutkan arah wacana biasa**, iaitu perkataan kerap. Vector singular terakhir A berjiran dengan "with", "as", "the".
- **Teorem 2:** jika dua sense dilabel dengan tangan, `v_w → (f1 v_s1 + f2 v_s2) / (f1 + f2)`. Pekali berkadar dengan **kekerapan setiap sense**.
- **SIF** (§2.1, Arora et al. 2017): `p(w|c) = α p(w) + (1−α) exp(v_w·c) / Z_c`. Sebutan `α p(w)` ialah komponen unigram yang **menyerap kekerapan**. SIF memberi purata berpemberat dengan pemberat kecil untuk perkataan kerap, dan memberi keputusan WSI yang lebih baik (§2.1, §6).

**Kaedah WSI [P] (§3, §6.1).**
- Sparse coding `v_w = Σ_j α_{w,j} A_j + η_w`, dengan k ≤ 5 atom bagi setiap perkataan dan m ≈ 2,000 "discourse atoms" (Eq. 7–8, k-SVD).
- Penyahkodan lembut `p(a|c,w) ∝ p(a|w) p(a|c) / p(a)`, dengan `p(a|c) ≈ exp(⟨v_a, v_c⟩)` (Eq. 10).
- Sekitar 100 atom tidak bermakna kerana tatabahasa dan stop words, jadi ia dibuang. Pengarang menyebut model ringkas memerlukan sebutan smoothing (nota kaki 4).

**Ujian [P].**
- **Pseudoword (§4.2, Ujian 1, Tab. 3).** m pasangan perkataan sebenar digabung menjadi satu token. Sense benar diketahui kerana vector asal disimpan.
  - m = 10: kosinus .90–.91.
  - m = 3×10⁴: .75–.77.
- Rentang sense WordNet (Tab. 4): kosinus .72–.76.
- SemEval-2010 WSI (Tab. 7): V-Measure dan F-Score bergantung kuat pada k. Contohnya k = 2 memberi VM 6.1 dan F 58.55, manakala k = 5 memberi VM 11.5 dan F 46.38. Ini sepadan dengan amaran AdaGram tentang bias metrik.
- SCWS (Tab. 8): skip-gram .622; Huang .657; kaedah ini .652; MSSG .567 (angka MSSG di sini berbeza daripada laporan MSSG sendiri).

**Kaitan [T].**
- **F2, menyokong kuat.**
  - Teorem 1 menunjukkan arah wacana biasa (perkataan kerap) perlu dikecutkan.
  - SIF memerlukan sebutan `α p(w)` yang eksplisit.
  - Ini ialah "pembaikan" kekerapan yang sama dengan pilihan A, iaitu prior unigram penuh, tetapi dalam bentuk campuran (`α p(w) + (1−α)·model`), bukan sekadar bias tambahan.
- **F3, menjelaskan.** Teorem 2 menunjukkan satu perwakilan ialah purata **berpemberat kekerapan sense**. Sense minoriti tertimbus, jadi "sense dominan menang" ialah jangkaan teori bagi model satu-perwakilan.
- **F4: kawalan positif yang kita perlukan.** **Ujian pseudoword** ialah polisemi dengan jawapan yang diketahui **pada teks sebenar**. Gabungkan dua perkataan WikiText yang tidak berkaitan menjadi satu token, dan label asal menjadi kebenaran dasar tanpa SemCor. Ini mengisi jurang antara synthetic (R3) dan SemCor (R5) dalam pelan.

**Ramalan untuk A/B [T].**
- A: komponen unigram yang berasingan patut membuang arah kekerapan.
- B: penyahkodan `p(a|c,w) ∝ p(a|w) p(a|c) / p(a)` ialah bentuk Bayes yang hampir sama dengan posterior star kita, iaitu `q_t(s) × mesej / normaliser`. Perbezaannya ialah pembahagian dengan `p(a)`, yang membuang kekerapan atom/state secara global. Ini satu idea konkrit untuk readout: **bahagikan dengan marginal state**.

**Perangkap [T].** V-Measure dan F-Score boleh dimanipulasi melalui bilangan cluster k. Laporkan kedua-duanya, atau gunakan ARI.

---

## 8. McCarthy, Koeling, Weeds & Carroll 2004, *Finding Predominant Word Senses in Untagged Text* (ACL, ms. 279–286)

**Masalah [P] (§1).**
- Heuristik sense pertama (sense paling kerap) sangat kuat kerana taburan sense **condong**.
- Ia mengatasi banyak sistem WSD yang menggunakan konteks dalam SENSEVAL-2 English all-words (Rajah 1).
- Sistem yang mengatasinya pun sering bergantung pada heuristik ini apabila bukti konteks tidak mencukupi.
- Tetapi heuristik ini memerlukan data berlabel (SemCor), dan sense dominan bergantung pada genre dan domain.

**Kaedah [P] (§2).**
- Bina tesaurus distributional (Lin 1998) daripada relasi tatabahasa yang dihurai, menggunakan 90M perkataan BNC. Ambil k = 50 jiran terdekat.
- Setiap sense diberi skor `Σ_jiran dss(w, n_j) × wnss(sense, n_j) / Σ_sense' wnss(sense', n_j)` (Eq. 1). wnss ialah persamaan WordNet, sama ada jcn atau lesk.

**Keputusan [P].**
- SemCor (Tab. 1, 2,595 kata nama polisemi):
  - ketepatan mencari sense dominan: 54% (jcn/lesk), berbanding rawak 32%;
  - ketepatan WSD jika sense itu dipakai dalam semua konteks: 46–48%, berbanding rawak 24%;
  - had atas (sense pertama SemCor): 67%.
- SENSEVAL-2 kata nama (Tab. 2): automatik P 64 / R 63; sense pertama SemCor 69 / 68; sense pertama data test 92 / 72 (had atas).
- Domain Reuters SPORTS dan FINANCE (Tab. 3): sense dominan berubah mengikut domain. Contoh: "tie" ialah neckwear dalam BNC, tetapi draw dalam SPORTS.

**Had [P].**
- SemCor (Brown 1961, banyak fiksyen) berbeza daripada BNC (1975–93), jadi sebahagian "ralat" munasabah (§3.2, contoh pipe dan soil).
- Hanya kata nama.

**Kaitan [T].**
- **F3, menjelaskan.** Mengabaikan konteks dan memilih sense dominan ialah penyelesaian yang **kuat dan wajar** apabila taburan sense condong. Model yang dioptimumkan untuk likelihood akan tertarik ke situ.
- **F4 / jurang baharu yang ditemui semasa membaca: G2 median berat sebelah terhadap sense yang condong.**
  - Andaikan perkataan dua sense dengan nisbah p : (1−p). Kebarangkalian dua window rawak bersense sama ialah `p² + (1−p)² = 1 − 2p(1−p)`. Nilai ini **≥ ½ bagi setiap p**, dengan kesamaan hanya pada p = ½.
  - Jadi median pasangan sentiasa, secara lemah, pasangan sense-sama. G2 median mengukur variasi **dalam** sense, bukan pemisahan **antara** sense.
  - Simulasi, untuk model sempurna dengan TV 1 antara sense dan 0 dalam sense, 60 window, 200 pasangan, 400 ulangan:

    | p | Purata median TV | Peratus median = 1 |
    |---|---:|---:|
    | .5 | .49 | 47% |
    | .6 | .30 | — |
    | .7 | .12 | — |
    | .9 | .000 | — |

  - Pada teks sebenar, kebanyakan perkataan condong (McCarthy). Jadi G2 boleh menolak model yang **betul**.
  - Stage 1 synthetic lulus mungkin kerana variasi dalam sense, atau kerana sense yang seimbang. Ini perlu disemak dalam generator v2.
  - Ini **kecacatan reka bentuk gate** yang belum dikesan oleh critic. Ia perlu dibuktikan (R1, Lean) dan dipertimbangkan untuk statistik alternatif seperti kuantil tinggi, ukuran campuran, atau pengesahan pada pseudoword dengan nisbah diketahui.
- **SemCor nanti.** Metrik balanced accuracy kita (2 sense) sudah meneutralkan baseline sense dominan (MFS = .5). Ini perlu dicatat dalam pelan.
- **Domain.** WikiText berbeza daripada SemCor/Brown, jadi sense dominan mungkin berbeza.

**Ramalan untuk A/B [T].** Kedua-dua A dan B perlu dinilai dengan statistik yang tidak dihukum oleh kecondongan sense.

**Perangkap [T].** Gate berasaskan median boleh menolak model yang betul apabila taburan sense condong.

---

## 9. Bowman, Vilnis, Vinyals, Dai, Jozefowicz & Bengio 2016, *Generating Sentences from a Continuous Space* (CoNLL; arXiv:1511.06349v4)

**Masalah [P].** VAE untuk ayat: encoder LSTM → laten Gaussian z → decoder LSTM (§3, Rajah 1). Objective ialah ELBO `−KL(q(z|x) ‖ p(z)) + E_q[log p(x|z)]` (Eq. 1).

**Posterior collapse [P] (§3.1).**
- Implementasi terus gagal. Hampir semua run, merentas kebanyakan hiperparameter, menetapkan `q(z|x) = p(z)`, jadi KL = 0 dan model berkelakuan seperti RNNLM biasa.
- Sebabnya, decoder yang kuat boleh mencapai likelihood hampir optimum tanpa z.
- Model mula-mula belajar mengabaikan z dan mengejar "buah yang rendah" melalui decoder yang lebih mudah dioptimumkan.
- Selepas itu hampir tiada gradient mengalir antara encoder dan decoder, dan ini titik keseimbangan yang **stabil**.

**Rawatan [P].**
- **KL annealing:** pemberat KL bermula 0 dan naik secara sigmoid ke 1 (Rajah 2). KL melonjak awal, jatuh, kemudian naik perlahan.
- **Word dropout:** sebahagian token input decoder diganti `<unk>` dengan kadar keep k, untuk melemahkan decoder supaya ia terpaksa bergantung pada z.
- Tanpa kedua-dua teknik ini, model "boleh dipercayai" sama dengan RNNLM dengan KL sifar (§4).
- Rajah 3: apabila keep rate turun daripada 100% ke 0%, KL naik daripada .01 ke 20.9, dan jumlah likelihood merosot sedikit.

**Keputusan [P] (Tab. 2, PTB).**
- Standard: RNNLM test NLL 100 (ppl 116); VAE 101 (KL 2, ppl 119). VAE sedikit lebih teruk.
- Decoder tanpa input: RNNLM 135 (ppl > 600), yang menurut pengarang pada dasarnya terhad kepada **statistik unigram**; VAE 125 (KL 15, ppl 380).
- Walaupun dengan kedua-dua teknik, KL tidak pernah mendominasi kos rekonstruksi.
- Kesimpulan pengarang: jauh lebih mudah memfaktorkan data menggunakan statistik tempatan yang ringkas. Encoder hanya mengekod maklumat dalam z apabila maklumat itu tidak dapat diterangkan oleh statistik tempatan (§4).
- Carian hiperparameter VAE dihadkan kepada model dengan KL tidak remeh (§4).

**Kaitan [T].**
- **F2/F3, analogi kuat tetapi bukan identiti.**
  - Saluran "mudah" kita ialah statistik unigram/prior, iaitu frequency hijack: saluran konteks dipakai untuk kekerapan.
  - Bowman menunjukkan mekanisme umumnya: laten hanya digunakan untuk maklumat yang tidak boleh diperoleh secara murah.
  - Dalam kes kita, saluran konteks tidak runtuh (λ ditentukur, critic 2). Ia **dirampas** untuk tugas yang murah, iaitu kekerapan.
- **Ramalan penting untuk A (Du-f) [T].**
  - Jika prior penuh menyerap kekerapan, saluran konteks kehilangan "kerja murah"nya. Ia mungkin mula memodelkan konteks, atau ia mungkin **runtuh betul-betul** dengan λ → kecil, gaya Bowman, jika ramalan center tidak memerlukan sense.
  - Kedua-dua hasil ini perlu ditafsir lebih awal dalam pradaftar A. Penurunan λ dalam A bermaksud mekanisme tidak berguna untuk objective, **bukan** bug.
- **Ramalan untuk B [T].**
  - Analog word dropout: lemahkan prior/decoder dengan menyembunyikan identiti atau kekerapan.
  - Analog KL annealing: jadualkan pemberat prior center, atau penalti entropi `q_w`, supaya sense bertapak dahulu.
  - Model tanpa input yang "terhad kepada unigram" ialah baseline unigram yang kita terlepas.

**Lampiran [P].** Hiperparameter ditala dengan pengoptimuman Bayesian: 200 run × 10 jam pada set dev (Tab. 11). Keep rate word dropout yang dipilih ialah .62–.66.

**Perangkap [T].**
- Memilih hiperparameter yang "menggunakan laten" (KL tidak remeh) ialah pemilihan **bersyarat pada hasil yang dikehendaki**. Jika kita meniru ini, ia mesti dilakukan pada validation sahaja dan dilaporkan dengan jelas.
- Model dengan laten boleh sedikit lebih teruk dari segi likelihood (101 berbanding 100) walaupun lebih berguna. Likelihood sahaja bukan kriteria.

---

## 10. Li & Jurafsky 2015, *Do Multi-Sense Embeddings Improve Natural Language Understanding?* (EMNLP D15-1200; dibaca: arXiv:1506.01070v3)

**Nota versi [P/?].** Abstrak berubah antara v1 dan v3. Versi yang dibaca ialah v3 (24 Nov 2015). Belum disemak sama ada v3 sama tepat dengan versi Anthology D15-1200 [?].

**Model [P] (§3).**
- Embedding sense berasaskan **Chinese Restaurant Process**: `Pr(z = z_k) ∝ N_z · P(e_w | context)` untuk sense sedia ada, dan `∝ γ · P(w | z_new)` untuk sense baharu (Eq. 1, 4).
- Pengarang menyebut sifat **"rich get richer"** melalui `N_z`, iaitu populariti sense.
- Latihan bersama: ramal token dengan vector global, sampel label sense daripada CRP, kemudian kemas kini vector sense (Rajah 1).
- Inferens: **Greedy** (label optimum tempatan) atau **Expectation** (purata vector sense berpemberat `p(z | context)`) (§4).

**Keputusan [P].**
- SCWS (Tab. 1, 300d):
  - 1.1B token: SG 64.6; SG+Greedy 66.4; SG+Expect 67.0.
  - 120B token: 66.4; 69.1; 69.7.
- Tugas NLU dengan kawalan dimensi (Tab. 3–9). Standard 50/100/300 berbanding multi-sense 50 dan Global+E 100. p-value bootstrap disebut dalam teks; contoh di bawah ialah Standard(100) / Global+E(100) / Standard(300):
  - POS: .940 / .952 / .954 (p = .031)
  - Relasi semantik: .770 / .778 / .798 (p = .020)
  - Keterkaitan (rekuren): .835 / .845 / .850 (p = .042)
  - Keterkaitan dengan **LSTM**: .850 / .854 / .850 (p = .170, tidak signifikan)
  - NER (p = .31) dan sentimen (p = .38–.40): tidak signifikan.
- **Kesimpulan pengarang [P] (§6.2, §7):**
  - Menggandakan dimensi sudah cukup untuk menyamai keuntungan multi-sense.
  - Model komposisi seperti LSTM menapis maklumat dengan sendirinya.
  - Inferens Expectation pun pada dasarnya "satu vector berpemberat".

**Kaitan [T].**
- **F4, menyokong kuat.** Mana-mana dakwaan "sense membantu" mesti dibandingkan dengan baseline yang **dimensi atau parameternya sama** (kita: V1u 42-d berbanding Du 42 param/perkataan), dan diuji dengan bootstrap.
- **F3.** CRP mempunyai bias populariti eksplisit (`N_z`), jadi sense dominan semakin dominan. Ini sejajar dengan McCarthy.
- **Soft > hard** (Expectation > Greedy): readout lembut lebih baik. Posterior star kita memang lembut.

**Ramalan untuk A/B [T].**
- Jika B berjaya pada gate tetapi V1u yang setara parameter tidak kalah pada tugas hiliran, kelebihan sense tidak terbukti.
- Pelan perlu mempunyai "baseline dimensi berganda" sebagai kawalan wajib, bukan pilihan.

**Perangkap [T].** Membandingkan model multi-sense dengan baseline yang lebih kecil memberi ilusi keuntungan. Ini sama dengan sebab kita mesti melaporkan V1u bersama Du.

---

## 11. Dubossarsky, Grossman & Weinshall 2018, *Coming to Your Senses* (EMNLP, ms. 1732–1740)

**Dakwaan [P] (Abstrak, §1).** Dakwaan bahawa vector khusus sense membantu **kerana** polisemi tidak berasas, sekurang-kurangnya dalam bentuk kerja terdahulu. Dua bukti:
1. Polisemi kebenaran-dasar **merosot** prestasi word similarity.
2. Penugasan sense **rawak** memperbaiki prestasi dengan magnitud yang sama seperti yang dilaporkan.

**Metodologi pengesahan tugas [P] (§3).**
- Kenal pasti korpus yang polisemi diketahui.
- Bina A1 (satu perwakilan bagi setiap perkataan) dan A2 (perwakilan bagi setiap sense yang diketahui).
- Tugas itu sah untuk menilai polisemi **hanya jika** A2 mengatasi A1 dengan signifikan.

**Induksi polisemi dengan pseudoword [P] (§3.1–3.2).**
- Pasangkan perkataan dan gabungkan setiap pasangan menjadi satu bentuk, dengan identiti asal disimpan sebagai anotasi sense (Gale et al. 1992; Pilehvar & Navigli 2014).
- Dua kaedah pasangan: pasangan **rawak** daripada 6,000 perkataan paling kerap, dan pasangan **sedar-semantik** (Pilehvar & Navigli 2013).
- Korpus: Wikipedia 04/2017. Juga OntoNotes, 1.5M token berlabel sense.
- skip-gram 300d, tetingkap 5, 5 negative.

**Keputusan [P] (Tab. 1).** Format: GLOBAL berbanding AVERAGE sense-vector.
- WS-353:
  - OntoNotes 44.7 berbanding 41.3;
  - aruhan-rawak 68.7 berbanding 66.4;
  - aruhan-SA 70.2 berbanding 67.1;
  - OPTIMAL (korpus asal) 70.
- SCWS: 64.0 / 62.6; 64.3 / 55.2; 65.9 / 65.7; OPTIMAL 66.
- **Global menang dalam semua kes.** Word similarity tidak sah sebagai ujian polisemi.

**Kawalan penugasan rawak [P] (§6, Tab. 3).**
- Sense ditugaskan secara rawak, sama ada seragam atau berat sebelah, dengan pelbagai K. Keputusannya hanya berbeza sedikit antara keadaan.
- Model Li & Jurafsky dan Mancini dijalankan dengan label sense yang dikocok.
- Keuntungan "sense" muncul dengan magnitud yang sama dalam keadaan rawak. Kesan Neelakantan 2014 hampir direplikasi dengan sense rawak.
- Tab. 3, dibaca semula selepas semakan silang Astra. Susun atur ekstrak konsisten dengan bacaan Astra. Format GLOBAL / AVERAGE:
  - SCWS replika Li: asal 58.9 / 66.2, rawak 57.4 / **66.2**;
  - Mancini: 57.2 / 62.1 berbanding 62.4 / 65.2;
  - WS-353 embedding biasa dengan sense rawak: 70.0 / 69.8.
  - Kesan sense **sama besar** dengan sense rawak dalam replika Li.

**Teori [P] (§5).**
- `E[X_i·X_j] = E[X_i]·E[X_j] + cov(X_i, X_j)` (Eq. 1). Kosinus antara vector purata ialah penganggar berat sebelah bagi persamaan purata.
- Sub-sampling melalui penugasan sense, sama ada betul atau rawak, mengurangkan bias ini.
- **"Polysemic signature"** (§4) ialah jarak purata antara vector sense bagi satu perkataan. Model yang "berjaya" dalam kerja terdahulu mempunyai signature **lebih kecil**, iaitu sense mereka lebih serupa, berbanding pseudoword sebenar.

**Kesimpulan [P] (§7).**
- Tiada asas empirik kukuh bahawa maklumat polisemi memperbaiki ujian penilaian.
- Mana-mana kesan mesti ditunjukkan dengan tugas yang sudah disahkan, **dan** mesti hilang atau berkurang kuat dalam kawalan artifak pensampelan.
- Hasil positif dan negatif terdahulu perlu dinilai semula.

**Kaitan [T].**
- **F4, menyokong paling kuat, dan menentukan reka bentuk gate.**
  - **Sahkan G2 dahulu.** Sebelum G2 (atau penggantinya) dipakai sebagai bukti mekanisme, tunjukkan bahawa ia membezakan perkataan polisemi kebenaran-dasar daripada perkataan monosemi. Gunakan pseudoword WikiText dengan pasangan rawak **dan** sedar-semantik.
  - Penemuan kita bahawa `S_init` ≈ .15 sudah lulus G2 ialah contoh tepat amaran ini.
  - **Kawalan rawak.** Kocok penugasan window antara target, atau kocok konteks. Kesan sebenar mesti hilang dalam kawalan.
  - **Polysemic signature** boleh dijadikan diagnostik bagi B, iaitu jarak antara code sense.
- **R4 dalam pelan** perlu menjadi "pengesahan tugas" gaya Dubossarsky, bukan sekadar "tambah kawalan".

**Ramalan untuk A/B [T].** Tanpa pseudoword dan kawalan rawak, sebarang G2 yang lulus dalam A atau B **tidak boleh ditafsir** sebagai anjakan sense.

**Perangkap [T].**
- Ukuran yang bertambah baik dengan pelbagai anggaran atau sub-sampling akan kelihatan seperti kejayaan sense.
- Pasangan pseudoword rawak lebih mudah (gaya homonimi) daripada polisemi sebenar. Jadi kejayaan pada pasangan rawak ialah syarat **perlu**, bukan cukup.

---

## 12. Mikolov, Sutskever, Chen, Corrado & Dean 2013, *Distributed Representations of Words and Phrases and their Compositionality* (NeurIPS 26; arXiv:1310.4546)

**Model [P] (§2).**
- Skip-gram memaksimumkan `(1/T) Σ_t Σ_{−c≤j≤c, j≠0} log p(w_{t+j} | w_t)` (Eq. 1).
- Softmax memakai vector **input `v_w` dan output `v'_w` yang berasingan** (Eq. 2).
- Hierarchical softmax menggunakan pokok Huffman berasaskan kekerapan (Eq. 3, §2.1).

**Negative sampling [P] (§2.2, Eq. 4).**
- Objective: `log σ(v'_{wO}·v_{wI}) + Σ_{i=1}^{k} E_{wi~Pn}[log σ(−v'_{wi}·v_{wI})]`.
- Nilai k yang berguna: 5–20 untuk data kecil, 2–5 untuk data besar.
- Pengarang menyebut NCE menghampiri log-probability softmax, tetapi sifat itu tidak penting bagi tujuan mereka.
- Pilihan `Pn`: **U(w)^(3/4) mengatasi unigram dan seragam** dengan signifikan, untuk NCE dan NEG, dalam semua tugas yang dicuba.

**Subsampling [P] (§2.3, Eq. 5).**
- Buang `w_i` dengan kebarangkalian `1 − √(t / f(w_i))`, dengan t sekitar 10⁻⁵. Formula ini dipilih secara heuristik.
- Sebabnya, perkataan kerap ("the", "a") membawa sedikit maklumat, dan vector perkataan kerap tidak banyak berubah selepas beberapa juta contoh.
- Kesan: latihan 2–10 kali lebih pantas, dan vector perkataan jarang lebih tepat.

**Keputusan [P] (Tab. 1, analogi, 300d, 1B token berita, vocabulary 692K).**

| Kaedah | Tanpa subsampling (jumlah) | Subsampling 10⁻⁵ (jumlah) |
|---|---:|---:|
| NEG-5 | 59% | 60% |
| NEG-15 | 61% | 61% |
| HS-Huffman | 47% | 55% |
| NCE-5 | 53% | — |

Frasa (Tab. 3): HS dengan subsampling 47% berbanding 19% tanpa subsampling. Model terbaik 72% dengan 33B token, 1000d dan HS. **Saiz data sangat penting**: 6B token memberi 66%.

**Teori ringkas [P] (§5).** Vector input berkait secara logaritma dengan taburan konteks. Jadi jumlah dua vector ≈ hasil darab taburan konteks, iaitu fungsi "AND".

**Pengarang mengakui [P] (§7).** Pilihan seni bina, saiz vector, kadar subsampling dan saiz tetingkap ialah keputusan yang paling kritikal, dan ia khusus kepada tugas.

**Kaitan [T].**
- **F2, menyokong kuat dan memberi resipi.** Kekerapan dikendalikan oleh **tiga** mekanisme berasingan:
  1. taburan negative unigram^(3/4);
  2. subsampling `1 − √(t/f)`;
  3. pokok Huffman, untuk HS.

  Kita tidak memakai satu pun. O0 kita memakai negative **seragam**, iaitu pilihan yang paling teruk menurut paper ini. O1 memakai prior 0.25·log count.
- **F1, menyokong.** Vector input/output berasingan dipakai secara lalai.
- **Skala data [T].** Mikolov memakai 1–33B token. Kita memakai 200k window daripada 540 artikel. Kelebihan model besar mungkin tidak muncul dalam skala kecil, jadi had ini perlu dinyatakan dalam setiap kesimpulan.

**Ramalan untuk A/B [T].**
- A boleh diperluas dengan U^(3/4) bagi O0 dan subsampling. Tetapi ini **lebih daripada satu pemboleh ubah**, jadi ia perlu dijadikan arm berasingan atau dipradaftar sebagai satu pakej "kendali kekerapan".
- Untuk B, gunakan pakej kekerapan word2vec yang standard sebagai lalai.

**Perangkap [T].** Hiperparameter yang "bekerja" untuk analogi (tugas paper ini) tidak semestinya sesuai untuk sense. Paper ini tidak menilai polisemi.

---

## 13. Levy & Goldberg 2014, *Neural Word Embedding as Implicit Matrix Factorization* (NeurIPS 27, ms. 2177–2185)

**Dakwaan utama [P] (§3.1, Eq. 5–7).**
- Dengan dimensi yang cukup untuk rekonstruksi sempurna, optimum SGNS ialah `w·c = log(#(w,c)·|D| / (#(w)·#(c))) − log k = PMI(w,c) − log k`.
- Andaian: negative diambil daripada unigram empirik. Nota kaki 1: dengan `p^(3/4)`, sebutan `p(c)` dalam PMI diganti dengan sewajarnya.
- **NCE** pula memfaktorkan `w·c = log(#(w,c)/#(c)) − log k = log P(w|c) − log k` (Eq. 8). Ini ialah **kebarangkalian bersyarat**, dan ia **mengandungi kekerapan marginal w**.

**Faktoran berpemberat [P] (§3.2, §5.1).**
- Jika dimensi terhad, SGNS ialah faktoran berpemberat: sisihan pada pasangan (w,c) yang kerap dihukum lebih berat.
- Tab. 1: walaupun d = 1000, SGNS menyimpang 6–7% daripada objective optimum, manakala SPPMI hampir tepat.

**Alternatif dan keputusan [P] (§4–5).**
- SPPMI: `max(PMI − log k, 0)`.
- SVD simetri: `W = U_d Σ_d^(1/2)`.
- Wikipedia 1.5B token, tetingkap 2, vocabulary 189k.
- Tab. 2:
  - Word similarity: SVD/SPPMI setanding atau lebih baik daripada SGNS. Contoh WS353: SVD(k=5) .691; SGNS(k=15) .666.
  - Analogi sintaksis: SGNS jauh lebih baik (.627 berbanding SPPMI .466 dan SVD .448). Pengarang menduga sebabnya pemberat pasangan kerap.
- Kesimpulan (§6): SGNS menurunkan pemberat perkataan jarang, yang biasanya dibesar-besarkan oleh kaedah PMI.

**Kaitan [T]. Ini rujukan paling penting untuk F2, dan ia memberi penjelasan teori yang tepat.**
- Objective O1 kita ialah softmax tepat atas center bersyarat pada konteks, iaitu bentuk `p(w | ctx)`. Ia sekeluarga dengan NCE (Eq. 8), bukan SGNS (Eq. 7).
- Optimum softmax dengan skor bebas ialah `score(w, ctx) = log p(w | ctx) + b(ctx)`.
- Oleh sebab `log p(w | ctx) = PMI(w, ctx) + log p(w)`, sebahagian skor **mesti** mewakili `log p(w)`.
- Skor kita ialah `0.25·log count_w + f_Ising(w, ctx)`. Jadi bahagian Ising mesti menyerap baki kekerapan, kira-kira `(1 − 0.25)·log p(w)`.
- **Ramalan kuantitatif:** cerun medan purata terhadap log count ialah sekitar **0.75**. Critic 2 mengukur **.68–.76** (Pearson .88–.92). Padanan teori dan ukuran ini sangat dekat.
- [T, belum diaudit] Frequency hijack ialah akibat yang dijangka secara matematik daripada objective `p(w|ctx)` dengan prior yang terlalu lemah, bukan keanehan latihan.
- Penyelesaian gaya SGNS ialah objective **berbentuk PMI**, iaitu pasangan (w, c) dengan negative ∝ unigram, supaya kekerapan dibuang oleh objective itu sendiri.
- Penyelesaian gaya A ialah prior penuh `1.0·log p(w)`, supaya `f_Ising` hanya perlu mewakili PMI.
- **F1:** W dan C berasingan secara lalai.

**Claim boleh diformalkan [T] (calon Lean, R1).**
- Bagi cross-entropy softmax atas taburan bersama empirik terhingga dengan skor bebas sepenuhnya, optimum memenuhi `s(w,c) = log p(w|c) + b(c)`.
- Jika `s = a·log p(w) + f(w,c)`, maka `E_c[f(w,c)] = (1 − a)·log p(w) + E_c[PMI(w,c)] + const`.
- Ini identiti tepat. Ia **tidak** meliputi kapasiti terhad, iaitu parameterisasi Ising6.

**Perangkap [T].** Memilih objective "ramal center daripada konteks" tanpa mengendalikan marginal center memaksa kapasiti model menyimpan kekerapan. Ini terbukti dalam teori sejak 2014, tetapi kita tidak merujuknya sebelum Stage 2.

---

# Sintesis merentas 13 paper

## A. Perangkap berulang dalam literatur, dan yang kita terjatuh

| # | Perangkap | Sumber | Adakah kita terjatuh? |
|---|---|---|---|
| T1 | Objective `p(w given ctx)` mengandungi kekerapan marginal. Tanpa komponen kekerapan yang tersendiri, kapasiti model diguna untuk kekerapan | Levy & Goldberg #13; Mikolov #12; Arora #7 (SIF) | **Ya.** Stage 2, frequency hijack. Cerun yang diukur (.68–.76) sepadan dengan ramalan teori (.75) |
| T2 | Satu code untuk dua peranan tanpa penyahganding | Goldberg & Levy #1; Press & Wolf #2; MSSG #4; AdaGram #5 | **Ya.** C/D. Sudah dibaiki dalam Du |
| T3 | Sense dominan mendominasi; runtuh ke satu sense ialah keadaan lalai | McCarthy #8; Arora #7 Teorem 2; AdaGram #5 (α kecil); Li & Jurafsky #10 (CRP rich-get-richer) | Ya, separa (`q_w` tajam) |
| T4 | Saluran "mudah" diutamakan, dan laten hanya mengekod apa yang tidak boleh diterangkan secara murah | Bowman #9 | Ya. Konteks dirampas untuk kekerapan |
| T5 | Ukuran yang lulus dengan parameter rawak, sub-sampling atau lebih parameter | Dubossarsky #11; Li & Jurafsky #10 | **Ya.** `S_init` ≈ .15 lulus G2 |
| T6 | Statistik median/pasangan dihukum oleh kecondongan sense | Diterbitkan daripada McCarthy #8 (tafsiran kita) | **Ya, secara struktur.** Bagi dua sense, P(pasangan sense-sama) = 1 − 2p(1−p) ≥ ½ untuk setiap p. Simulasi model sempurna: median TV ≈ .12 pada p = .7 dan 0 pada p = .9 |
| T7 | Tiada baseline paling ringkas (unigram) | Bowman #9 (decoder tanpa input ≈ unigram) | **Ya.** Ditemui lewat oleh critic 2 |
| T8 | Perbandingan tanpa parameter/dimensi setara | Li & Jurafsky #10; AdaGram #5 (SG-600D) | Separa. V1u ditambah dalam Pindaan 7 |
| T9 | Metrik clustering berat sebelah terhadap bilangan cluster | AdaGram #5; Arora #7 | Belum berkaitan (tiada WSI) |
| T10 | Skala data | Mikolov #12 (6B berbanding 33B token memberi 66% berbanding 72%) | Had kita (200k window). Mesti dinyatakan |

## B. Set minimum kawalan untuk eksperimen anjakan sense pada teks sebenar

1. **Baseline unigram** dan pecahan gain (kekerapan / medan purata / khusus-window).
2. **Kawalan positif dengan jawapan diketahui pada teks sebenar:** pseudoword (Arora #7; Dubossarsky #11). Gunakan pasangan rawak **dan** sedar-semantik. Pengesahan tugas: metrik mesti membezakan pseudoword daripada perkataan biasa.
3. **Kawalan negatif:** konteks dikocok atau penugasan window rawak (Dubossarsky #11). Kesan sebenar mesti hilang.
4. **Baseline setara parameter** dengan bootstrap (Li & Jurafsky #10).
5. **Statistik yang tahan kecondongan sense.** Gantikan atau tambah median TV dengan, contohnya, kuantil tinggi atau TV antara kumpulan. Ia mesti disahkan pada pseudoword dengan nisbah yang diketahui.

## C. Cadangan reka bentuk

- **A (Du-f), versi yang dikemas kini.** Prior penuh `1.0·log p(w)`. Lapor juga baseline unigram, pecahan gain dan null konteks dikocok. **Tambah** kawalan pseudoword sebelum mentafsir G2.
  - **Ramalan beku:** jika T1 ialah satu-satunya masalah, gain khusus-window naik jauh melebihi .04 nats. Jika ia kekal sekitar .04 berbanding vector sekitar .7, punca ialah kapasiti atau struktur star.
  - Mengikut Bowman, A juga boleh menyebabkan λ benar-benar runtuh. Tafsiran ini perlu dibekukan lebih awal.
- **B (pemboleh ubah sense eksplisit).** Gabungkan pelajaran AdaGram, MSSG dan Word2GM:
  - arah **sense → konteks** (skip-gram), supaya sense diberi ganjaran secara langsung;
  - laten sense diskret K bagi setiap kemunculan, dengan E-step lembut `q(z | ctx) ∝ prior(z | w)·Π_c p(c | z, w)`;
  - prior Dirichlet/DP dengan α untuk mengawal bilangan sense;
  - init satu sense yang tumbuh;
  - code konteks global yang berasingan;
  - pakej kekerapan word2vec (negative U^(3/4) dan subsampling).
  - Dalam bentuk Ising/Boltzmann, z ialah p-dit atau one-hot K. Ini mesti melalui R0–R3 sebelum teks sebenar.
- **Varian Word2GM bagi star sedia ada.** Objective pasangan (w, c) dengan tenaga star tepat dan negative ∝ unigram^(3/4) memberi optimum berbentuk PMI, iaitu membuang T1 melalui objective, bukan prior.

## D. Claim matematik yang layak untuk Lean (R1)

1. **Optimum softmax ialah kebarangkalian bersyarat.** Ia membawa kepada identiti cerun `(1 − a)` (#13). Ini menjelaskan T1 secara tepat.
2. **G2 median tidak mengukur pemisahan antara sense.** Bagi dua sense, `p² + (1−p)² ≥ 1/2`. Oleh itu, jika lebih separuh pasangan mempunyai TV ≤ ε, median ≤ ε (T6). Ini ketaksamaan ringkas yang boleh dibuktikan.
3. **Teorem 2 Arora versi diskret.** Dalam campuran dua sense dengan code tunggal, optimum code ialah purata berpemberat kekerapan. Ini memerlukan rumusan yang teliti [?].

## E. Bila kita patut menolak arah star Ising

- Jika A memberi gain khusus-window sekitar .04 nats walaupun kekerapan sudah diserap, dan pseudoword pun **tidak** menghasilkan anjakan, maka star Ising6 dengan objective ini tidak mampu memodelkan sense.
- Jika B (sense eksplisit) pada bentuk Ising juga gagal pada pseudoword, sedangkan baseline MSSG/AdaGram pada window yang sama berjaya, maka kekangan Ising itulah halangannya.


---

# Semakan silang dengan Astra (GPT-6.2), 22 November 2026

Sumber: [ASTRA_FULL_TEXT_REVIEW.md](ASTRA_FULL_TEXT_REVIEW.md). Setiap dakwaan Astra yang mengubah keputusan disemak semula pada teks atau kod.

**Disahkan dan diterima:**
- **Lampiran AdaGram Tab. 8** (SG-900D 68.4 berbanding MSSG 69.3). Bacaan pertama Claude terlepas lampiran ini.
- **Pembetulan SCWS Word2GM.**
- **Tab. 3 Dubossarsky** (66.2 asal = 66.2 rawak).
- **Kebocoran prior.** Disahkan dalam kod: `build_sense_gate_windows.py:64` mengira `pool_center_counts` atas **semua** window pool sebelum pembahagian TRAIN/GATE, dan `train_sense_gate_stage2.py:105` memakainya sebagai prior. Jadi prior mengandungi kiraan marginal GATE.
- **Invarians G2 di bawah pengocokan dalam satu target.** Pengocokan turutan posterior bagi satu target tidak mengubah multiset jarak pasangan. Jadi `S_real / S_shuffle` tidak sah sebagai null.
- **Contoh balas Lean.** Ranking yang bersilang tidak mencukupi untuk menolak point mass (purata nisbah .95). Syarat iff ialah purata nisbah ≤ 1.

**Tambahan Claude yang tiada dalam Astra:**
- T6, G2 median bagi dua sense (`1 − 2p(1−p) ≥ ½`, dengan simulasi). Ini alasan **kedua**, bebas daripada alasan invarians Astra, untuk tidak memakai G2 sebagai gate.
- Ramalan cerun `(1 − α)` daripada optimum softmax O1 (Levy & Goldberg Eq. 8, kes `p(w|c)`). Ia sepadan dengan ukuran .68–.76 pada α = .25.
- Amaran skala data (Mikolov).
- Lampiran Word2GM: input dan output berasingan.
- Lampiran Bowman: penalaan 200 run.

**Percanggahan kecil yang belum selesai [?].**
- Bowman Tab. 4. Bacaan Claude terhadap susun atur ekstrak, dengan lajur unigram / LSTM:
  - RNNLM 28.32 / 38.92;
  - VAE 22.39 / 35.59.
- Astra menulis "LSTM 35.59 untuk RNNLM dan 22.39 untuk VAE". Ini mungkin campuran lajur. Ia tidak menjejaskan keputusan, tetapi perlu disemak pada PDF asal sebelum dipetik.
