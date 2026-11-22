# Bacaan penuh Astra untuk eksperimen Word Energy

22 November 2026 · Semakan bebas bagi sesi Claude Code `e10ef8fd-21f3-4ebc-8f76-b0d511baf489`, branch `sense-mechanism-gate`. Tiga pembaca menyemak kumpulan paper 01/02/12/13, 03–06 dan 07/08/10/11. Bacaan 09 dan sintesis disemak bersama keputusan serta kod Stage 2. Ketiga belas teks penuh tersedia secara tempatan. Bagi 10, angka akhir diambil daripada versi prosiding ACL. [PDF tempatan 01–13](../literature/pdf) · [Soalan asal](ASTRA_LITERATURE_PROMPT.md) · [Pelan keputusan](RESEARCH_SUPPORT_PLAN.md)

**[Tafsiran]** Soalan utama ialah sama ada cue ayat membantu *bank* memilih keadaan dalaman yang sesuai. Paper yang meramal pasangan perkataan, mengesan kejadian makna tertentu dan menganggar taburan makna per perkataan menjawab tiga soalan berbeza. Perbezaan itu menentukan pembanding yang sesuai.

**Cara baca.** [Pengarang] melaporkan kaedah, angka atau batasan daripada sumber. [Tafsiran] menandai pemindahan ke projek ini. [Tidak pasti] menandai penjelasan yang masih terbuka. Matriks selepas kad memberi verdict berasingan bagi setiap F. Skor korelasi yang ditulis seperti 65.7 ialah 100 × korelasi Spearman. CE dan perplexity hanya dibandingkan dalam setup asal.

## 01 · Goldberg & Levy (2014) — word2vec Explained

**[Pengarang]** §1–2, pers. 1–4. Skip-gram meramal cue `c` daripada center `w` dengan `p(c|w)=softmax_c(v′_c·v_w)`. Negative sampling (SGNS) mengoptimumkan `log σ(x_pos) + Σ_i log σ(−x_neg,i)`, dengan `x=v′_c·v_w` dan noise berkadar unigram kuasa ¾. Dua jadual vector memberi skor berlainan mengikut peranan. Jika diikat, dot product `v_w·v_w` sentiasa tidak negatif. Negative pairs menghukum strategi memberi semua pasangan skor tinggi. Tiada selector occurrence. §3 menerangkan bagaimana radius window rawak dan pembuangan perkataan kerap mengubah pasangan latihan. Artikel ini derivasi, tanpa eksperimen baharu atau angka benchmark. [Teks penuh, §§1–4](https://arxiv.org/abs/1402.3722v1)

**[Tafsiran]** A sudah mempunyai dua peranan dalam Du. Bezakan O0 (margin dengan lima negative), O1 (softmax semua center) dan SGNS (klasifikasi pasangan data/noise). B boleh mengambil pemisahan peranan, tetapi perlukan mekanisme memilih komponen daripada satu window.

## 02 · Press & Wolf (2017) — Using the Output Embedding to Improve Language Models

**[Pengarang]** §§1,3–4. Input menggunakan baris `U_w`. Output `p(w|h)=softmax(Vh)_w` mengemas kini semua baris output pada setiap langkah. Mengikat `U=V` menggabungkan gradient dua peranan. Dalam skip-gram text8, skor SimLex input/output/tied ialah .30/.29/.17 (Jadual 2). Dalam language model LSTM besar PTB, tying mengurangkan parameter daripada 66M kepada 51M dan test perplexity daripada 78.4 kepada 74.3 (Jadual 5). Baris input perkataan jarang dikemas kini kurang kerap. Kajian ini tiada sense token, pembanding unigram CE atau random assignment. [Teks penuh, Jadual 2, 4–6](https://arxiv.org/abs/1608.05859v3)

**[Tafsiran]** D→Du mengubah perkongsian peranan serta bilangan parameter. A mengekalkan peranan Du. Untuk B, nyatakan transformasi antara cue, selector dan output serta kos parameter. Kesan tying boleh bertukar arah mengikut seni bina.

## 03 · Huang, Socher, Manning & Ng (2012) — Global Context and Multiple Word Prototypes

**[Pengarang]** §§2–3, pers. 1–8. Skor ialah jumlah skor setempat dan skor dokumen berwajaran IDF. Margin `[1−g(s,d)+g(s_v,d)]₊` membandingkan window asal dengan penggantian perkataan. Spherical k-means pada purata cue ±5 memberi assignment keras per occurrence. Teks dilabel semula sebelum embedding dilatih semula. Mereka menetapkan K=10. SCWS melibatkan 2,003 pasangan, termasuk 241 pasangan perkataan sama. Jadual 5 memberikan single 58.6, multi AvgSim 62.8, multi AvgSimC 65.7. Bagi pruned TF–IDF, single 62.5 mengatasi multi AvgSimC 60.5. Sampling SCWS mengambil kira frequency, POS dan bilangan synset. Ia tiada kawalan assignment rawak. [Teks penuh, §§3–4 dan Jadual 5](https://aclanthology.org/P12-1092/)

**[Tafsiran]** A tiada ramalan terus tentang pekali prior. B boleh menggunakan dua centroid konteks sebagai comparator murah, di-fit pada TRAIN. Mendapat K centroid tidak menjamin K makna. Asingkan kes yang boleh diselesaikan melalui topik dokumen daripada kes bagi topik serupa.

## 04 · Neelakantan, Shankar, Passos & McCallum (2014) — MSSG / NP-MSSG

**[Pengarang]** §§3–5, pers. 1–4, Algoritma 1. `v_C=mean_c v_global(c)`. Pilih `z=argmax_k cos(v_C,μ_wk)` dan latih sense vector terpilih terhadap cue dengan SGNS. MSSG menggunakan K=3. NP-MSSG membuka cluster apabila similarity maksimum kurang daripada threshold (−.5 dalam eksperimen). Minimum count 20, satu negative per positive dengan noise unigram kuasa ¾. Jadual 4 memberi SCWS MSSG 300d AvgSimC 69.3, AvgSim 67.2, hard localSim 57.26 dan Skip-gram 300d 65.2. Kedua-dua model multi mendapat 64% pada analogi berbanding Skip-gram 67%. Tiada unigram CE atau random assignment. [Teks penuh, Algoritma 1 dan Jadual 4–5](https://arxiv.org/abs/1504.06654v1)

**[Tafsiran]** A gunakan vector dengan peranan sepadan. B gunakan hard routing sebagai calon kawalan positif yang perlu dibuktikan berfungsi pada window kita. Bezakan parameter terlatih daripada memori centroid. Skor terbaik paper menggunakan purata berwajaran, jadi kejayaan pada skor itu tidak terus mengesahkan keputusan keras bagi setiap token.

## 05 · Bartunov, Kondrashkin, Osokin & Vetrov (2016) — AdaGram

**[Pengarang]** §§2–3, pers. 3–9. Satu `z` dikongsi semua cue bagi satu occurrence. Prior stick-breaking menggunakan `ν_wk∼Beta(1,α)` dan `π_wk=ν_wk ∏_{j<k}(1−ν_wj)`. Dengan hierarchical softmax, `L_k=∏_c p(c|w,k)`. Ketika latihan `q(z=k)∝exp(E log π_wk + log L_k)`. Semasa ujian, pemberatnya `E[π_wk]L_k`. Had komponen T=30, mulanya satu aktif, kata dengan count <20 digugurkan. Kekerapan mempengaruhi bilangan sense yang dianggarkan. α besar juga boleh memberi komponen serupa. [Teks penuh yang dibaca](https://arxiv.org/abs/1502.07257v2)

**[Pengarang]** Jadual 2–3. Wiki test log-likelihood −7.382 pada α=.15 dan −7.375 pada α=.25. WWSI-train ARI terbaik .268 pada α=.15. WWSI-test ARI AdaGram .286, MSSG .194. Pemilihan saiz konteks SemEval menggunakan gabungan split dalam perbandingan mereka. Jadual 8 memberi SCWS bagi MSSG 300d 69.3, Skip-gram 900d tanpa konteks 68.4, dan AdaGram 61.2. [Prosiding AISTATS dan paper](https://proceedings.mlr.press/v51/bartunov16.html)

**[Tafsiran]** A laporkan mengikut bin frekuensi. B ambil idea prior per sense + likelihood cue, mulakan K=2 dan uji dengan cue tersembunyi. Nilai occupancy dan minority recall. ARI pemisahan token dan likelihood ramalan boleh memilih konfigurasi berlainan.

## 06 · Athiwaratkun & Wilson (2017) — Multimodal Word Distributions / Word2GM

**[Pengarang]** §§3–4, pers. 1–3 dan Lampiran A. `f_w=Σ_i π_wi N(μ_wi,Σ_wi)`. Overlap `E(w,c)=Σ_ij π_wi π_cj N(0;μ_wi−μ_cj,Σ_wi+Σ_cj)` tinggi untuk pasangan serasi. Loss margin `[1−log E(w,c)+log E(w,c⁻)]₊`. Ada campuran input/output berasingan dan penjumlahan ke atas pasangan komponen. Tiada satu pemboleh ubah occurrence yang diwajibkan konsisten merentasi semua cue satu window. K=2, mean awal rawak, pemberat awal sama, negative kuasa ¾ dan subsampling frequent words. Jadual 3–4 memberi WordSim-353 73.5 bagi K=2 lawan 70.9 bagi K=1, tetapi SCWS pada 200d ialah 65.5 lawan 66.2. K=3 umumnya mengubah sedikit. Tiada random-assignment/unigram control. [Prosiding ACL](https://aclanthology.org/P17-1151/) · [Teks penuh versi yang disemak](https://arxiv.org/abs/1704.08424v2)

**[Tafsiran]** Untuk projek, tanda skor perlu diterbalikkan jika dipanggil tenaga rendah bagi keserasian tinggi. A tidak menguji negative sampling. B boleh berkongsi satu lembah dengan *river* dan satu lagi dengan *money*, tetapi mesti menetapkan cara memilih satu komponen dengan keseluruhan konteks. Uji K=1 pada tugas sama.

## 07 · Arora, Li, Liang, Ma & Risteski (2018) — Linear Algebraic Structure of Word Senses

**[Pengarang]** §§2–3. Di bawah model discourse dan andaian partition function, Thm. 2 memberi anggaran `v_w≈Σ_s p(s|w)v_s`. Mereka mencari atom dikongsi dengan meminimumkan `Σ_w ‖v_w−Σ_j α_wj A_j‖²` dengan sokongan jarang (contohnya ≤5 atom bagi satu word). §6.1 memberi skor atom occurrence berkadar `p(a|w)p(a|c)/p(a)` dan menggunakan konteks berwajaran SIF. Atom generik/noisy wujud dan resolusi atom boleh berbeza daripada WordNet. Dalam word-sense induction, Jadual 7 memberi V-measure/F-score 6.1/58.55 bagi kaedah mereka pada k=2 dan 7.30/57.14 bagi comparator Mu. Dua metrik memilih pemenang berlainan. [Teks penuh, Thm. 2, §§5–6 dan Jadual 7](https://arxiv.org/abs/1601.03764v6)

**[Tafsiran]** Satu vector jenis perkataan boleh menyimpan struktur beberapa makna. Untuk A, tukar pemberat cue hanya dalam eksperimen yang mengasingkan perubahan itu. B boleh berkongsi komponen antara perkataan untuk menjimatkan parameter. Pecahan percampuran dan fitting semula vector tidak menentukan sendiri makna setiap occurrence.

## 08 · McCarthy, Koeling, Weeds & Carroll (2004) — Finding Predominant Word Senses

**[Pengarang]** §2, pers. 1. Bagi sense `s` sesuatu kata nama, jumlahkan persamaan distributional dengan 50 jiran, didarab persamaan WordNet setiap jiran dengan `s` yang dinormalisasi atas semua sense calon. Statistik dependency daripada BNC dan antara ukurannya Jiang–Conrath/Lesk. Ia memilih satu sense lazim per type dalam domain. Tiada latent selector per occurrence. Jadual 1 pada 2,595 kata nama polisemi memberi hit sense dominan 54% lawan rawak 32%, dan token-level WSD 48% atau 46% lawan rawak 24%. Rujukan majoriti daripada SemCor yang sama 67%. Penulis mengecualikan sumber information-content berasaskan SemCor (§3 nota kaki 3). Contoh domain §5 dipilih untuk ilustrasi. [Teks penuh, §§2–5 dan Jadual 1–3](https://aclanthology.org/P04-1036/)

**[Tafsiran]** Kekerapan perkataan `p(w)` dalam A dan bahagian makna paling biasa `p(s|w)` dalam B ialah dua baseline berlainan. B perlu melapor prestasi makna minoriti. Gunakan label asal pseudo-word sebagai jawapan fixture dan elakkan first-sense ordering berasaskan SemCor ketika memilih contoh.

## 09 · Bowman, Vilnis, Vinyals, Dai, Jozefowicz & Bengio (2016) — Generating Sentences from a Continuous Space

**[Pengarang]** §§2.2–3.1, pers. 1. Latent Gaussian `z` mewakili satu ayat. VAE memaksimumkan `E_q log p(x|z) − KL(q(z|x) ‖ p(z))`. Decoder LSTM yang boleh meramal daripada sejarah token kerap mencapai KL hampir sifar. Mereka menaikkan pemberat KL secara beransur dan menggugurkan sebahagian perkataan input decoder. Jadual 2, PTB, standard test perplexity RNNLM 116 dan VAE 119 (VAE melalui bound). Dengan decoder tanpa input perkataan, nilainya >600 dan 380. Jadual 4, imputation, ralat adversarial menggunakan classifier LSTM 35.59 untuk RNNLM dan 22.39 untuk VAE. §6 dan lampiran menunjukkan dropout berat boleh merosakkan kelancaran, dan TREC VAE 87.0 vs CBOW 87.3. Model itu tiada sense token, pembetulan prior kekerapan center atau null assignment. [Teks penuh, Jadual 2, 4, 5 dan 10](https://arxiv.org/abs/1511.06349v4)

**[Tafsiran]** Prinsip yang boleh dibawa ialah mengukur kegunaan latent pada tugasan yang memerlukannya. A ada parameter λ aktif tetapi hanya kira-kira .04 nats gain khusus-window pada TRAIN. O1 tiada penalti KL jenis VAE. B patut melapor beza prestasi ketika selector dimatikan dan menguji cue yang tidak diberi kepada selector. Penambahan KL annealing memerlukan hipotesis sendiri.

## 10 · Li & Jurafsky (2015) — Do Multi-Sense Embeddings Improve NLU?

**[Pengarang]** Versi kanonik EMNLP, §§3–4. Global embedding serta sense-specific embedding dilatih dengan skip-gram. Assignment sense sedia ada menggunakan kiraan penggunaan × keserasian dengan konteks, dan ada pilihan membuka sense baharu. Untuk penggunaan downstream, pilih sense terbaik atau jangkaan embedding atas sense. Tiada ablation yang mengasingkan prior unigram center atau random assignment. Jadual 1 kanonik memberi SCWS SkipGram 66.4, Greedy 69.1, Expectation 69.7. POS 50d meningkat .925→.938 (p=.033, Jadual 4). SICK Pearson untuk RNN .824→.836 (p=.028, Jadual 8), LSTM .843→.846 (p=.145, Jadual 9). Tiada peningkatan signifikan pada beberapa tugas lain termasuk NER/sentimen. [Versi kanonik dan jadual](https://aclanthology.org/D15-1200/)

**[Pengarang]** §1 arXiv v1 membuat rumusan lebih negatif bagi perbandingan pada dimensi sama. V3 turut memaparkan baris korpus tambahan yang tiada di Jadual 1 prosiding. [Versi awal](https://arxiv.org/abs/1506.01070v1) · [Versi tempatan v3](https://arxiv.org/abs/1506.01070v3)

**[Tafsiran]** A perlukan V1u dengan prior, data dan usaha latihan yang sama. B laporkan kedua-dua dimensi output dan jumlah parameter terlatih, serta pembanding K=1. Lebih banyak sense boleh memperbaiki satu tugas tanpa memperbaiki tugas lain.

## 11 · Dubossarsky, Grossman & Weinshall (2018) — Coming to Your Senses

**[Pengarang]** §§2–3,6. Banding SGNS 300d pada token global atau token dengan assignment daripada OntoNotes, identiti asal pseudo-word Wiki, atau assignment rawak. Dengan `z` sedia diberikan, perkataan dilatih sebagai `(w,z)`. Shuffle dalam lemma boleh mengekalkan bilangan token per sense. Jadual 3 memberi SCWS AvgSim **66.2 bagi assignment asal dan 66.2 selepas shuffle** dalam replika kaedah Li, sedangkan global 58.9 dan 57.4. Jumlah ini bukan skor kanonik paper 10. Pada WordSim untuk satu keadaan random yang lain, global 70.0 dan AvgSim 69.8. Kesan bergantung pada set dan kaedah perbandingan. §5 menganalisis geometri purata similarity. Tiada baseline ramalan unigram atau ujian TV. [Teks penuh, §§4–6 dan Jadual 1–3](https://aclanthology.org/D18-1200/)

**[Tafsiran]** Ini alasan terkuat untuk menguji apa yang boleh melepasi gate secara kebetulan. Untuk A, putuskan padanan cue–center ketika mengukur kos ramalan. Untuk B, uji persamaan posterior pada pasangan asal-sama dan asal-berbeza. Simpan bilangan token setiap sense dalam randomized-assignment comparator. Skor TV selepas mengocok urutan window bagi target yang sama mempunyai masalah invarians tersendiri.

## 12 · Mikolov, Sutskever, Chen, Corrado & Dean (2013) — Distributed Representations of Words and Phrases

**[Pengarang]** §§2–4, pers. 1–6. Skip-gram menggunakan center/output berlainan, meramal konteks, dan membanding hierarchical softmax dengan NEG. NEG melatih `log σ(v′_c·v_w)+k E_n log σ(−v′_n·v_w)` dengan noise `U^.75`. Subsampling pada frekuensi tinggi menggunakan kadar buang `1−√(t/f)`. Pengecaman frasa menggunakan kiraan perkataan dan bigram untuk membentuk token. Tiada penugasan satu sense setiap occurrence. Pada 1B token news, 300d, NEG-5 dengan subsampling mendapat 60% analogi dalam 14 minit berbanding 59% dalam 38 minit tanpa subsampling (Jadual 1). Pada analogi frasa, hierarchical softmax dengan subsampling mencapai 47%, NEG-15 42% (Jadual 3). Tiada ujian unigram CE atau random sense. [Teks penuh, §§2–4 dan Jadual 1–3](https://arxiv.org/abs/1310.4546v1)

**[Tafsiran]** A ubah prior sahaja. Subsampling mengubah data dan kekerapan cue yang sampai kepada model. B boleh mengambil tugas meramal cue sebagai tugasan bersama. Penambahan corpus atau prestasi analogi tidak memberitahu kita sama ada model memilih makna bagi *bank* dalam ayat tertentu.

## 13 · Levy & Goldberg (2014) — Neural Word Embedding as Implicit Matrix Factorization

**[Pengarang]** §§2–3, pers. 5–10 dan nota kaki 1. Dalam SGNS, jika setiap skor pasangan bebas, pasangan wujud dan noise ialah marginal empirikal `p(c)`, optimum `x*=PMI(w,c)−log k`. Kiraan positif dan jangkaan kiraan negative menentukan pemberat. Bagi pasangan yang tidak dilihat optimum bebas menuju −∞. SPPMI `max(PMI−log k,0)` dan truncated SVD di §4 mempunyai pemberatan berbeza. Wikipedia 1.5B token, window ±2, minimum count 100. Pada WS353, skor terbaik dalam Jadual 2 ialah SVD .691 dan SGNS .666. Pada analogi sintaks SGNS .627 mengatasi SPPMI .466. Tiada selector token atau kawalan random sense. [Teks penuh, §§2–5 dan Jadual 1–2](https://papers.nips.cc/paper/5477-neural-word-embedding-as-implicit-matrix-factorization)

**[Tafsiran]** Untuk noise umum `q(c)>0`, derivasi pasangan yang sama memberi `x*=log(p(c|w)/(k q(c)))`. Noise kuasa ¾ meninggalkan sebutan bergantung pada frequency. A tidak memperoleh jaminan pembetulan unigram daripada identiti PMI. B boleh membandingkan model lebih mudah yang mempelajari asosiasi pasangan dan K=1 di bawah objektif sama. Objective yang baik pada kiraan pasangan tidak menjamin pemilihan sense.

## Peta F1–F4 bagi 13 paper

**[Tafsiran]** **S** = menyokong mekanisme atau amaran analog dalam skop dinyatakan. **C** = bercanggah dengan versi umum dakwaan. **–** = tidak diuji atau tidak ditangani secara langsung. **F1** perkongsian peranan memudaratkan. **F2** frequency mengambil alih isyarat konteks. **F3** satu keadaan boleh menguasai atau latent tidak digunakan. **F4** gate boleh memberi skor baik tanpa assignment bermakna. Semua keputusan Ising khusus projek datang daripada run projek.

| Paper | F1 | F2 | F3 | F4 |
|---|---|---|---|---|
| 01 Goldberg & Levy | S, kekangan dot product terikat | – pemilihan noise diterangkan | – | – |
| 02 Press & Wolf | S dalam SG, C pada larangan tying umum | – | – | – |
| 03 Huang | – | – IDF mengubah pemberat cue | S, clustering sebagai jalan pemisahan | – |
| 04 MSSG | – peranan dipisah tanpa ablation | – | S, routing keras memberi alternatif | – |
| 05 AdaGram | – | – kaitan frequency–bilangan komponen berbeza daripada prior center | S, prior boleh mengaktifkan satu atau lebih sense | S, baseline tanpa konteks hampir menyamai SCWS terbaik |
| 06 Word2GM | – dua peranan digunakan | – | S, komponen boleh bertindih | – |
| 07 Arora | – | – | C pada dakwaan satu type vector semestinya membuang struktur sense | – |
| 08 McCarthy | – | S secara analogi, kekerapan **sense** memberi baseline kuat | – dominan sebenar berbeza daripada collapse latihan | S, ramalan malar boleh menjawab banyak occurrence |
| 09 Bowman | – | – mekanisme pintasan berbeza | S, latent ayat boleh diabaikan | – |
| 10 Li & Jurafsky | – | – | S, assignment adaptif menangani pencampuran | – perbandingan downstream memberi amaran metrik |
| 11 Dubossarsky | – | – | – assignment dibekalkan | S, diuji langsung dengan assignment rawak pada benchmark mereka |
| 12 Mikolov | – peranan dipisah | S, kekerapan mempengaruhi pasangan latihan | – | – |
| 13 Levy & Goldberg | – | S, marginal/noise menentukan optimum dan pemberat SGNS | – | – |

## Keputusan untuk mekanisme kita

1. **[Tafsiran]** Uji A sebelum melabur dalam B. Du↔Du-f mengenal pasti kesan mengubah prior di bawah satu resipi. Kira `L_uni−L_real`, `L_avg−L_real` dan kos pertukaran konteks pada window penilaian sama. Pastikan purata medan datang daripada TRAIN. [Audit Du, `2](SENSE_GATE_DU_ROOT_CAUSE_CRITIC.md)
2. **[Tafsiran]** Untuk mendakwa pemisahan sense, perlukan tugasan yang boleh lulus atau gagal walaupun posterior banyak bergerak. Gunakan pseudo-word, kawalan cluster yang dipelajari, assignment rawak sepadan dan comparator satu komponen. Pelan menetapkan bagaimana perbezaan seed, POS, frekuensi, topik, dokumen dan denominasi diurus. [Pelan §§3–5](RESEARCH_SUPPORT_PLAN.md)
3. **[Tafsiran]** B menggabungkan satu prior sense mengikut word, satu selector bagi semua petunjuk occurrence, dan ramalan cue tersembunyi. Bekukan tugasan sama untuk K=1 dan K=2. Pantau duplicate/dormant components, makna minoriti, dan kesan mematikan selector. Untuk implementasi pairwise Ising, selector boleh mengubah medan melalui satu coupling dua-spin. Selector yang mengubah coupling lain memerlukan analisis terma tiga-spin. [Pelan `5](RESEARCH_SUPPORT_PLAN.md)
4. **[Tafsiran]** Kritik pelan terdahulu tertumpu pada tiga keputusan. S_init dan kocokan G2 tidak memberi null semantik yang sah. Prior skala penuh menggunakan kiraan pool, bukannya MLE center TRAIN. Latihan semula Du-f menggunakan bajet eksperimen. R0–R5 dikekalkan dengan bukti positif, null, kos dan keputusan henti yang jelas. [Pindaan pelan](RESEARCH_SUPPORT_PLAN.md)
5. **[Tidak pasti]** Jika Du-f masih lemah, data satu resipi tidak memisahkan kapasiti Ising6, kecukupan pengoptimuman dan kesesuaian objektif meramal center. Tolak **resipi yang diuji** selepas kawalan berjaya dan kesan kecil mempunyai had atas yang munasabah. Untuk menguji kapasiti seterusnya, gunakan fixture dengan optimum diketahui atau banding relaksasi `Q`/mesej di bawah data sama sebelum menambah spin.

### Matematik yang patut atau sudah disemak

- **[Tafsiran] Disemak semula.** Enam deklarasi numerator dalam `SenseGateRootCause.lean` lulus semakan baca-sahaja dengan Lean 4.36.0 dan Mathlib pin `fc4f59e`. `lake env lean --stdin` dengan enam `#print axioms` memberi exit 0 dan hanya `propext`, `Classical.choice`, `Quot.sound`. Contoh dua window turut diperiksa dalam probe sementara. Jika mesej bagi state 0 ialah (1,1) dan state 1 ialah (1.2,.7), kedua-dua ranking bersilang, tetapi purata nisbah .95. Maka point mass pada state 0 masih optimum numerator pada simpleks. Ini membezakan syarat mencukupi daripada syarat perlu. [Sumber bukti](../theory/SenseGateRootCause.lean)
- **[Tafsiran] Calon claim O1.** Pegang score semua center lain dan semua mesej positif tetap. Pada simpleks bebas, gerakkan `q_w` dari `δ₀` ke arah `δ₁`. Terbitan log-likelihood penuh di sifar ialah `Σ_j (1[t_j=w]−p₀(w|x_j))·(M_j(1)/M_j(0)−1)`, termasuk window yang centernya lain. Tanda positif menolak optimum setempat di sempadan itu. Semak finite differences sebelum memformalkan. Kesimpulan ini tidak menentukan laluan Adam atau representasi tepat point mass dengan parameter Ising terbatas.
- **[Tafsiran] Calon claim kapasiti.** Bagi window diskret `j`, `P(w|x_j) = [diag(exp π) Q M diag(1/Z)]_wj` dengan `Q_ws=q_w(s)` dan `M_sj>0`. Maka matriks **kebarangkalian** itu mempunyai nonnegative rank ≤ bilangan state, iaitu 64 untuk Ising6. Ia tidak memberi nilai rank data, ralat minimum di WikiText atau had serupa pada matriks logit.
- **[Tafsiran] Calon paling murah.** Permutasi dalam satu target mengekalkan multiset semua jarak pasangan TV. Bagi B, menukar nama dua komponen bersama prior dan parameter decoder menukar label posterior sambil mengekalkan taburan ramalan. Kedua-dua identiti sesuai diuji pada fixture dan dipisahkan daripada claim semantik.

## Dua bacaan susulan selepas 2018

**[Tafsiran]** Dua sumber ini disemak sebagai cadangan bacaan tambahan. Kedua-duanya di luar set 13 bacaan penuh.

- **Pilehvar & Camacho-Collados (2019), WiC.** Format dua penggunaan perkataan sama dengan jawapan “makna sama atau berbeza” memberi contoh bagaimana menilai penggunaan konteks pada token sebenar selepas gate label-free. [Artikel NAACL](https://aclanthology.org/N19-1128/)
- **Lucas et al. (2019), Don’t Blame the ELBO!** Analisis VAE linear membezakan sifat objektif daripada optimum yang dicapai. Berguna untuk mereka ujian kapasiti vs pengoptimuman jika A gagal. [Prosiding NeurIPS](https://papers.nips.cc/paper_files/paper/2019/hash/7e3315fe390974fcf25e44a9445bd821-Abstract.html)
