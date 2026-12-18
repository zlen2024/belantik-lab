# Word2Energy | Handoff SGNS 100 hingga selector ala IB2

**17 Disember 2026 · Untuk Claude Sonnet atau Opus**

[Ukur] Word2Vec standard dimensi 300 mencapai **MRR@10 .1816** dalam audit sinonim yang sama. Word2Energy 128 spin asas mencapai **.1208**, dan versi selector ala IB2 mencapai **.1212**. Selector mempunyai susunan graf yang sepadan dengan topologi Z1 dalam semakan matematik dan kod. Carian exact top-10 selector pada CPU tempatan mengambil median **77.4 ms** dengan cache, berbanding **12.8 ms** untuk Word2Vec. [Keputusan Word2Vec](W2E_WORD2VEC300_SCALE.md) · [Keputusan selector](W2E_IB2_SELECTOR_RUN.md) · [Data masa carian](../experiments/w2e/corpus103/runs/selector_128_s17_295ca5d31b73/retrieval_latency.json)

## 1. Apa yang kita ukur

[Ukur] Matlamat jalur ini ialah melatih satu **energy embedding per perkataan** daripada pasangan jiran teks, kemudian mencari sinonim melalui persamaan antara embedding. Ini jalur Word2Energy berskala WT103. Ia berasingan daripada eksperimen pemisahan makna IB2/G4. Perbandingan di bawah menggunakan panel WordNet pembangunan yang sama dengan 60 perkataan carian, 476 sinonim gold asal, 434 dalam vocab penilaian 150k, dan 47 kelompok untuk bootstrap. MRR@10 memberikan 1 jika sinonim pertama muncul di tempat pertama, ½ jika di tempat kedua, dan 0 jika tiada dalam sepuluh teratas. Hit@10 ialah bilangan carian yang menjumpai sekurang-kurangnya satu sinonim. [Rekod panel dan penilaian](W2E_WORD2VEC300_SCALE.md)

## 2. Urutan kerja dan keputusan

### SGNS 100 tersuai di Modal

[Ukur] Tiga seed (17, 29, 43) selesai pada Modal T4, termasuk seed 43 yang disambung selepas preemption. Resipi menggunakan 10 juta pasangan berarah, 10 epoch, 19,530 update per seed, Adam .01, batch 512, lima negatif dan frequency offset. MRR@10 setiap seed ialah .00833, .01667 dan .00167. Purata **.00889**, dengan beza purata **+.00722** berbanding baseline frekuensi dan CI 95% **[−.00426, +.01786]**. Baseline frekuensi ialah .00167. [Keputusan dan audit SGNS100](W2E_SGNS100_DECISION.md) · [Setup Modal](W2E_SGNS100_MODAL_PLAN.md)

[Ukur] Audit terhadap aliran epoch terakhir mendapati skor tetap berasaskan frekuensi mendapat loss kira-kira 2.428 pada 999,936 contoh, manakala loss online latihan ialah kira-kira 2.712–2.714. Median pendedahan sebagai center hanya tiga kali sepanjang aliran 10 juta pasangan. Sebanyak 26,194 jenis vocab langsung tiada sebagai center. Perbandingan loss ini menggunakan skor tetap dan loss online daripada latihan, jadi keduanya perlu ditafsir mengikut cara ia dikira. [Audit sampling dan objective](W2E_SGNS100_DECISION.md)

[Lean] Untuk offset asas dengan p, q dan k positif, Lean menyemak bahawa sigmoid bagi log(p/q) − log(k) bersamaan p/(p + kq). Arahan `lake env lean W2ESGNSOffset.lean` dari `theory/` keluar dengan kod 0. Aksiom yang dilaporkan ialah `propext`, `Classical.choice` dan `Quot.sound`. [Bukti Lean](../theory/W2ESGNSOffset.lean) · [Rekod semakan](W2E_SGNS100_DECISION.md)

[Inferens] Hasil SGNS 100 membantu mengenal pasti had resipi dan pendedahan data. Untuk mendapatkan rujukan yang lebih bermakna, kita beralih kepada Word2Vec standard dengan lebih banyak teks. Perubahan dimensi, sampler, optimizer dan pendedahan data berlaku serentak. [Keputusan peralihan](W2E_SGNS100_DECISION.md) · [Resipi standard](W2E_WORD2VEC300_SCALE.md)

### Word2Vec standard 300 sebagai sasaran

[Ukur] Gensim 4.4.0, seed 17, dilatih pada CPU tempatan selama **1,323 s (~22 min)** dengan enam worker. Resipi menggunakan **80.3 juta token** daripada 27,548 artikel latihan WikiText-103, lima epoch, dynamic window maksimum lima, lima negatif, subsampling .001 dan kadar SGD .025 → .0001. Vocab latihan ialah 158,796. Penilaian masih menggunakan vocab dan panel tetap. MRR@10 ialah **.18157**, Hit@10 **20/60**, dan Recall@10 **.10555**. GoogleNews Word2Vec 300 memperoleh .23564 sebagai rujukan luar yang dilatih pada corpus lain. [Resipi dan keputusan](W2E_WORD2VEC300_SCALE.md) · [Log run](../experiments/w2e/corpus103/word2vec300_standard/done.json) · [Kod](../scripts/w2e_word2vec300.py)

### Word2Energy J0 128 spin pada teks yang sama

[Ukur] Model J0 menggunakan **128 spin per perkataan**, dengan bias yang dipelajari dan coupling silang bertanda antara posisi sepadan. Model boleh mengira skor pasangan secara exact dengan memfaktorkan partition function kepada pasangan spin. Ia menggunakan split artikel yang sama seperti Word2Vec. Input yang dipetakan kepada vocab tetap mengandungi 79,770,058 token. Run Modal L4 seed 17 menggunakan lima pass dan **69,644,288** pasangan positif berarah, dengan lima negatif setiap pasangan. Jumlah masa epoch kira-kira **167 s**, di luar provisioning. Skor **.12076**, Hit@10 **14/60**, Recall@10 **.07432**. Beza MRR berbanding Word2Vec ialah **−.06081**, CI 95% **[−.11917, +.00486]**. Run MLflow `91e0877b9e804f878620679ed73f7d03`. [Resipi WT103](W2E_WT103_SCALE_RUN.md) · [Keputusan mentah](../experiments/w2e/corpus103/j0_128_s17_295ca5d31b73/result.json) · [Kod model](../word_energy/w2e/scale_independent.py)

### Word2Energy 128 spin + selector ala IB2

[Ukur] Setiap perkataan mempunyai **21 kumpulan enam spin yang kelihatan**, dua spin bebas dan **21 selector tersembunyi**. Jumlahnya 128 spin yang kelihatan + 21 selector = **149 spin setiap perkataan**, atau **298 spin untuk sepasang perkataan**. Dalam satu kumpulan, selector hanya terhubung kepada enam spin sendiri. Skor pasangan mengira empat kombinasi selector bagi setiap kumpulan secara exact. Carian sinonim menggunakan Hellinger pada marginal spin yang kelihatan, dengan 64 keadaan bagi setiap kumpulan enam spin. [Reka bentuk dan keputusan](W2E_IB2_SELECTOR_RUN.md) · [Kod model](../word_energy/w2e/scale_selector.py)

[Ukur] Run selector memadankan J0 pada vocab, split, seed 17, medan awal spin yang kelihatan, RNG sampler, pasangan latihan, optimizer dan bilangan pass. Semakan awal pada GPU sepadan dengan J0 apabila coupling selector disifarkan (ralat maksimum 1.11 × 10⁻¹⁵). Enumerasi penuh satu modul 14 spin dengan coupling aktif sepadan dalam 6.44 × 10⁻¹⁵. Run Modal L4 mengambil **191.85 s** masa komputasi dilapor. Run MLflow `0b067030b4bf4f469b51bb06818677c7`. [Rekod run dan fixture](W2E_IB2_SELECTOR_RUN.md) · [Keputusan mentah](../experiments/w2e/corpus103/runs/selector_128_s17_295ca5d31b73/result.json) · [Kod latihan dan penilaian](../scripts/w2e_scale103.py)

[Ukur] Selector mendapat **MRR@10 .12115**, Hit@10 **13/60** dan Recall@10 **.07275**. Beza daripada J0 ialah **+.00039**, CI 95% **[−.00850, +.00721]**. Beza daripada Word2Vec ialah **−.06042**, CI 95% **[−.12143, +.00703]**. Contoh carian menggunakan checkpoint yang sama ialah **shut → closed (#1)**, **teaching → instruction (#1)** dan **nevertheless → nonetheless (#1), however (#3)**. Contoh kegagalan ialah **happy → scared (#1)**, walaupun **thrilled** muncul di #2 dan **delighted** di #4. Contoh ini berfungsi sebagai demo checkpoint. [Keputusan dan skop audit](W2E_IB2_SELECTOR_RUN.md) · [Checkpoint run](../experiments/w2e/corpus103/runs/selector_128_s17_295ca5d31b73/)

[Inferens] Selector mengekalkan MRR hampir sama dengan J0 dalam perbandingan satu seed. Bukti semasa belum menunjukkan faedah tambahan selector, kesetaraan dengan Word2Vec, atau kebolehan memisahkan pelbagai makna mengikut ayat. Data latihan sepadan pada peringkat corpus. Resipi latihan Word2Vec dan Word2Energy menggunakan bilangan dan cara pemilihan pasangan yang berbeza. [Audit selector](W2E_IB2_SELECTOR_RUN.md) · [Resipi Word2Vec](W2E_WORD2VEC300_SCALE.md)

## 3. Susunan Z1 dan Manim

[Lean] Astra 6.3 membantu menyemak topologi. Lean memeriksa peletakan 128 pasangan bebas (256 p-bit) dan satu modul selector untuk dua perkataan (14 p-bit, 18 edge, degree maksimum 6) pada graf offset Z1 yang dimodelkan. Arahan `lake env lean W2EZ1Layout.lean` dari `theory/` keluar dengan kod 0. [Bukti Lean](../theory/W2EZ1Layout.lean) · [Nota andaian grid](W2E_Z1_LAYOUT.md) · [Paper Z1, §II.2.1](https://arxiv.org/html/2608.01615v2#S2.SS2.SSS1)

[Ukur] Skrip peletakan memeriksa susunan penuh selector dua perkataan yang terdiri daripada 21 modul dan dua pasangan bebas, berjumlah **298 nod, 380 edge dan degree maksimum 6** dalam grid ideal 80 × 36. Susunan penuh ini diperiksa melalui kod. Video Manim kira-kira **52 saat** menunjukkan kumpulan enam spin, selector dan pasangan antara dua perkataan. [Skrip grid](../scripts/w2e_z1_layout.py) · [Video Manim](../results/word2energy_selector_480p.mp4) · [Rajah statik](../results/word2energy_selector_z1.png) · [Kod animasi](../scripts/w2e_selector_video.py)

[Inferens] Peletakan menyokong kebolehlaksanaan topologi atas grid ideal. Pemetaan backend sebenar masih memerlukan pengesahan tapak cip yang boleh digunakan, pengasingan tapak yang tidak digunakan, pengaturcaraan bias dan coupling, dan kos readout serta ranking hos. Semua keputusan latihan dan carian jalur ini datang daripada pengiraan exact secara klasik pada CPU atau GPU. Latihan, inference dan prestasi pada THRML atau Z1 fizikal masih belum diukur untuk varian ini. [Skop pemetaan Z1](W2E_Z1_LAYOUT.md) · [Butiran peranti Z1](https://extropic.ai/writing/z1t)

## 4. Berapa lama cari sinonim?

[Ukur] Benchmark tempatan pada Intel Core i5-1335U CPU mengukur satu carian **top-10 exact** pada **149,459 calon bersama**, dengan lapan perkataan carian. Word2Vec menggunakan cosine. Selector menggunakan susunan Hellinger yang setara melalui log-Bhattacharyya. Masa warm di bawah merangkumi scoring dan ranking. Persediaan cache diukur berasingan. [Benchmark mentah](../experiments/w2e/corpus103/runs/selector_128_s17_295ca5d31b73/retrieval_latency.json) · [Kod benchmark](../scripts/w2e_selector_latency.py)

| Laluan CPU | Bilangan bacaan masa | Median | P90 |
|---|---:|---:|---:|
| Word2Vec 300, cache | 32 | 12.8 ms | 16.0 ms |
| Word2Energy selector, cache | 24 | 77.4 ms | 91.3 ms |
| Word2Energy selector, bina semula jadual setiap carian | 8 | 7.88 s | 10.12 s |

[Ukur] Dalam proses warm, selector dengan cache mengambil kira-kira **6.0×** masa Word2Vec. Saiz array cache yang direkod ialah **808 MB** untuk selector dan **179 MB** untuk Word2Vec. Persediaan yang diukur mengambil kira-kira **9.04 s** dan **0.46 s** masing-masing. Ini ialah ukuran pipeline carian CPU bagi satu perkataan pada satu masa. [Masa dan saiz cache](../experiments/w2e/corpus103/runs/selector_128_s17_295ca5d31b73/retrieval_latency.json)

## 5. Titik mula untuk sesi seterusnya

[Inferens] Gunakan Word2Vec 300 **.18157** sebagai rujukan semantik, J0 128 **.12076** sebagai kawalan ablation dan selector **.12115** sebagai calon bertopologi Z1. Soalan yang masih terbuka ialah sama ada selector memberi manfaat retrieval yang stabil merentas seed apabila dibandingkan dengan J0 pada pendedahan pasangan yang sama. Kekalkan panel pembangunan ini sebagai rekod sejarah jika resipi seterusnya dipilih menggunakan keputusannya. [Run selector](W2E_IB2_SELECTOR_RUN.md) · [Run Word2Vec](W2E_WORD2VEC300_SCALE.md)
