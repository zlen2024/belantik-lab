# Pelan sokongan penyelidikan Word Energy

**Keputusan yang dicadangkan pada 22 November 2026.** Uji dahulu sama ada Ising6 belajar lebih banyak daripada perkataan sekeliling apabila kita beri model maklumat kekerapan penuh. Gunakan model Du sedia ada untuk menyemak alat ukur sebelum membayar kos latihan Du-f. Selepas itu baru putuskan sama ada patut melatih model yang memilih antara dua makna secara eksplisit. Status dokumen ini ialah cadangan untuk prapendaftaran. Keputusan Du mengikut Pindaan 7 kekal **ambiguous**.

Bayangkan dua ayat, satu tentang *river bank* dan satu tentang *bank loan*. Meneka perkataan tengah dengan lebih tepat ialah satu kejayaan. Menunjukkan bahawa keadaan dalaman *bank* berubah secara konsisten mengikut maksud ayat ialah kejayaan kedua yang memerlukan ujian sendiri. Matlamat jangka panjang ialah menjalankan mekanisme yang berguna itu pada perkakasan termodinamik.

Asas keputusan datang daripada sesi Claude Code `e10ef8fd-21f3-4ebc-8f76-b0d511baf489`, audit tiga checkpoint dan bacaan penuh 13 paper. [Protokol beku](SENSE_MECHANISM_GATE_PROTOCOL.md) · [Audit Du dan ID run](SENSE_GATE_DU_ROOT_CAUSE_CRITIC.md) · [Bacaan Astra, 13 paper dan bukti setiap keputusan](ASTRA_FULL_TEXT_REVIEW.md)

## 1. Apa yang sebenarnya telah diukur

| Bukti | Apa yang boleh kita simpulkan |
|---|---|
| Pada data sintetik dengan makna ditanam, C dan D lulus 6/6 penilaian yang dilaporkan pada validation dan 6/6 pada test sekali guna. Pada WikiText, C dan D yang berkongsi parameter center/cue gagal 0/3. | Kod dan objektif boleh menghasilkan anjakan dalam keadaan terkawal. Jurang pada teks semula jadi masih perlu dijelaskan. |
| Du memisahkan parameter bagi center dan cue. Pada GATE, G2 bagi seed 17/29/43 ialah .06439/.09996/.08848, G1 sekitar .159/.174/.121 dan G3 lulus. | Tiada seed melepasi semua gate lama. Membundarkan .09996 kepada .10 akan mengubah bacaan ambang secara salah. |
| Pada **TRAIN**, unigram empirikal mencapai CE 5.827 nats. Pada checkpoint Du, CE sebenar 5.810/5.816/5.801. Mengganti medan setiap window dengan medan purata memberi 5.851/5.858/5.850. | Gain khusus-window cuma .041/.042/.049 nats. Kira-kira 96% gain berbanding prior lemah kekal dengan satu medan tetap. Korelasi bias medan itu dengan log-kekerapan ialah .88–.92. Ini sebab utama untuk menguji prior. |
| Pada audit TRAIN yang sama, V1u mendapat gain khusus-window .709/.694/.675 nats. Parameter Ising rawak sudah boleh mencapai G2 sekitar .15. | Data mengandungi isyarat untuk meramal center. Jarak antara dua posterior sahaja belum memberitahu kita makna yang dipilih. Angka .70 merujuk kepada **gain nats** bagi vector. Ia bukan AUC, skor sense atau sasaran yang diperoleh oleh Du. |

Skop semasa ialah enumerasi CPU bagi 64 keadaan Ising6. Gaussian joint mempunyai keputusan sintetiknya sendiri. Sebarang perbandingan semantik Ising–Gaussian pada WikiText memerlukan window, tugasan dan metrik yang sama. [Keputusan Stage 1](SENSE_GATE_STAGE1_RESULTS.md) · [Kritik Stage 2](SENSE_GATE_STAGE2_CRITIC.md) · [Jadual checkpoint dan definisi medan purata, §2 audit Du](SENSE_GATE_DU_ROOT_CAUSE_CRITIC.md) · [Kedudukan kedua-dua projek](../README.md)

## 2. Urutan kerja dan bajet

1. **R0, literatur.** Gunakan kad 01/02/12/13 untuk objektif dan kekerapan, 03–07 untuk pemilihan sense, 08–11 untuk kawalan serta interpretasi. Catat satu ramalan yang boleh gagal bagi setiap intervensi. [Kad bukti](ASTRA_FULL_TEXT_REVIEW.md)
2. **R1–R2, mekanisme dan fixture.** Bekukan definisi skor. Pada fixture kecil yang boleh dienumerasi, semak `g=0`, identiti penguraian CE dan kawalan permutasi. Bagi B, tambah kes dua cue bertentangan, dua komponen serupa dan pertukaran nama komponen. Guna semula fixture yang sepadan dengan perubahan.
3. **R3, sintetik.** Kekalkan test lama sebagai rekod. Uji perubahan yang menyentuh mekanisme pada validation sintetik atau generator baharu berseed beku. Campurkan perkataan satu makna, dua makna seimbang dan makna minoriti. Simpan prevalens, liputan dan matriks kekeliruan bagi setiap kumpulan.
4. **R4a, pengukuran tanpa latihan semula.** Gunakan checkpoint Du/V1u sedia ada untuk mengesahkan loss, pengocokan dan denominasi pada GATE. Praumum ambang dan seed null sebelum melihat skor baharu. Jika kawalan atau padanan data gagal, betulkan alat ukur dan rekod versinya sebelum menilai model.
5. **R4b, intervensi A.** Jalankan Du-f dan V1u dengan prior yang sama selepas pindaan dibekukan. Tentukan berasingan sama ada konteks membantu ramalan dan sama ada tugasan pemisahan makna boleh diukur. §3–5 menetapkan bacaan keputusan.
6. **R5, makna semula jadi berlabel.** Hanya dengan R4 yang memadai mengikut §5 dan keputusan eksplisit pengguna, gunakan evaluator SemCor pada bahagian dalaman yang dibenarkan sekali mengikut protokol. Rekod mana-mana penggunaan terdahulu bagi dev. **70 fail outer reserved kekal ditutup.** GATE WikiText ialah data pembangunan yang sudah digunakan berulang kali.

Had sejarah ialah tiga arm Ising per hipotesis. Jika C/D/Du dianggap satu soalan umum, bajet itu telah digunakan. Du-f memerlukan soalan sempit dan pindaan baharu yang diluluskan **sebelum** latihan. Du ialah pembanding sedia ada dan Du-f ialah satu arm latihan baharu. Senaraikan juga semua fit V1u, MSSG, kawalan rawak dan kosnya, walaupun ia pembanding. Bekukan bilangan run, had masa/kemas kini dan syarat henti. Tiada pemilihan seed selepas melihat hasil.

## 3. A — uji prior penuh dengan perbandingan berpasangan

**Hipotesis.** Jika banyak keupayaan Du sedang digunakan untuk membetulkan prior lemah, menguatkan prior sepatutnya meningkatkan nilai maklumat **khusus window** pada checkpoint terlatih. Penurunan CE keseluruhan sahaja juga boleh berlaku apabila tebakan kekerapan bertambah tepat.

- Ubah hanya pekali prior daripada 0.25 kepada 1.0 dalam `score(w,x) = α log(pool_center_counts[w]+1) + log Σ_s q_w(s) exp f_x(s)`. Parameter center dan cue masih berasingan. Bekukan artifak data `3ee7af80e7734913a622d451a349a6c0`, 2,000 calon center, 200k TRAIN, 20k GATE, seed 17/29/43, urutan minibatch, init, O1 exact softmax, 6,000 update, batch 128, Adam .01, clip 5, λ awal 5.5 dan λ maksimum 6. Kekalkan G1/G2/G3 asal untuk kesinambungan. [Trainer Stage 2](../scripts/train_sense_gate_stage2.py)
- **Audit prior.** `pool_center_counts` mengira semua window yang layak dalam 540 artikel fit **sebelum** pembahagian TRAIN/GATE. Maka prior sejarah mengandungi maklumat marginal daripada GATE. Kekalkan sumber itu untuk kontras satu pemboleh ubah Du↔Du-f, nyatakan had tersebut pada kedua-duanya, dan lapor baseline bebas yang dianggarkan daripada `train_center` sahaja. Untuk tuntutan generalisasi baharu, bekukan perbandingan baharu dengan semua prior dianggarkan pada TRAIN dan artikel penilaian yang berasingan. [Pembinaan data dan ID artikel](../scripts/build_sense_gate_windows.py)
- **Padanan.** Banding checkpoint Du dan Du-f pada window GATE sama, berpasangan mengikut seed. V1u ialah 21 parameter center + 21 parameter cue per perkataan. Kira parameter global dan jumlah keseluruhan untuk kedua-dua model, serta bajet kemas kini. Rekod V1u pada kedua-dua α. Laporkan CE dalam nats per center (rendah lebih baik) dan gain (tinggi lebih baik). Asingkan audit checkpoint daripada purata 100 loss latihan terakhir.

**Skor bagi checkpoint yang sama.** Anggar medan tetap `f̄ = mean_TRAIN(f_x)` dengan mengambil purata **log mesej gabungan pada setiap state**, sebelum `logsumexp`. Untuk vector, gunakan purata representasi konteks TRAIN. Bekukan kedua-duanya sebelum skor GATE. Kira semua CE dengan normalisasi 2,000 calon dan pemberat window yang sama.

| Kuantiti | Cara membaca |
|---|---|
| `L_uni` | Prior unigram daripada center TRAIN dengan add-one, dinormalkan atas calon penuh dan dinilai pada split berkenaan. Simpan formula, smoothing dan coverage. 5.827 ialah rujukan empirikal TRAIN dalam audit lama. |
| `L_prior, L_avg, L_real` | CE dengan `g=0` (bagi vector, matikan dot product), dengan medan tetap, dan dengan cue asal. `L_prior − L_real = (L_prior − L_avg) + (L_avg − L_real)`. Bahagian pertama ialah gain bias tetap. Uji kaitannya dengan kekerapan. |
| `W = L_avg − L_real` | Gain khusus-window. Kontras utama ialah `ΔW = W(Du-f) − W(Du)` pada seed/window sama. |
| `P = L_swap − L_real` | Kos memutuskan padanan center dengan konteks. Gantikan seluruh set cue dengan set daripada **center lain** dalam strata saiz window dan bin frekuensi center mengikut TRAIN. Kekalkan struktur dalaman cue. Padankan artikel jika sokongan mengizinkan, bekukan aturan strata jarang, larang padanan diri dan guna subset layak yang sama untuk kedua-dua CE. Simpan liputan dan indeks pertukaran. |

Laporkan setiap seed, bilangan artikel/window/target yang layak, pecahan mengikut bin frekuensi, serta beza berpasangan. Cadangan inferens ialah 1,000 bootstrap artikel GATE dengan seed tetap, puratakan tiga seed terpadan dalam setiap replikasi, dan lapor julat 95%. Selang ini menggambarkan variasi artikel dalam pool fit dengan tiga seed yang ditetapkan. Ia tidak menganggarkan prestasi pada artikel baharu. Pengocokan yang memusnahkan topik juga boleh menjejaskan ramalan. `P` mengukur kebergantungan pada padanan cue.

## 4. Cara menyemak sama ada perkataan memilih makna

**Kenapa G2 boleh mengelirukan.** Katakan *bank* muncul dalam 20 window. Mengocok turutan 20 posterior itu meninggalkan set semua jarak berpasangan yang sama. Jika pasangan hanya disampel secara seragam, skor jangkaannya juga sama. Sebab itu nisbah `S_real / S_shuffle` dan syarat mengalahkan `S_init` digugurkan daripada **gate baharu**. Kekalkan `S_init`, G2 asal, entropy dan kadar pertukaran MAP sebagai diagnostik.

**Ujian dengan jawapan diketahui, tanpa SemCor.** Bina salinan WikiText fit untuk ujian *pseudo-word*. Gabungkan dua perkataan sekelas tatabahasa menjadi satu token rekaan dalam teks, seperti menamakan dua benda dengan nama sama. Asal token disimpan hanya untuk pengukuran. Ganti kedua-dua bentuk di semua posisi sebelum window dibina supaya ejaannya tidak membocorkan jawapan. Pilih pasangan, bin frekuensi dan nisbah campuran berdasarkan TRAIN sahaja. Pisahkan artikel latihan dan penilaian untuk fixture ini. Masukkan pasangan sukar bertopik serupa, campuran tidak seimbang dan kawalan satu perkataan yang labelnya dipecah secara rawak. Bekukan corpus, jumlah pasangan yang disokong dan pengendalian strata nipis sebelum fit. Fit pada salinan ini mempunyai run dan bajet tersendiri. Ia tidak mengubah data intervensi A.

| Fungsi | Kawalan dan ukuran bersama |
|---|---|
| Kawalan positif | Model gaya MSSG dengan dua prototaip belajar tanpa label asal pada TRAIN yang sama. Bekukan prototaip sebelum penilaian. Laporkan prestasi setiap pseudo-word dan makna minoriti. |
| Kawalan negatif | Untuk statistik null, kocok label asal dalam pseudo-word dan strata artikel jika berbilang label wujud, dengan bilangan setiap label dikekalkan. Untuk kawalan ala Dubossarsky jika menguji manfaat melatih embedding berasingan, rawakkan **assignment latihan** mengikut lemma dengan okupansi sama dan latih pembanding identik. Log kedua-duanya berasingan. |
| Ukuran utama | Bagi dua occurrence pseudo-word sama, ramal “asal sama” dengan skor persamaan posterior (`1−TV`), atau persamaan assignment prototaip. Kira AUC per pseudo-word dan purata makro. Padankan/setarakan pasangan sama/berbeza asal merentas artikel, saiz window dan frekuensi. Bekukan tie=½, jadual pasangan, bilangan null dan sokongan minimum. AUC rawak jangkaan .50. Dengan label assignment keras, laporkan juga ARI sebagai diagnostik. |
| Keputusan kawalan | Kawalan positif mesti melampaui null pada pasangan sama, dengan had bawah selang bootstrap berkelompok mengikut pseudo-word melebihi sifar bagi beza AUC. Kawalan rawak mesti serasi dengan taburan permutasinya. Jika gagal, keputusan pemisahan sense belum boleh ditafsir. Banding Ising, MSSG dan model satu komponen pada tugasan sama. |
| Semakan tambahan | Lapor liputan, okupansi, entropy posterior dan entropy penggunaan agregat, keputusan makna majoriti/minoriti, dan kestabilan merentas seed. Bilangan synset WordNet yang dipadankan POS/frekuensi boleh menjadi analisis tambahan. Ia tidak menentukan makna sebenar bagi sesuatu occurrence. |

Kejayaan pseudo-word menunjukkan kebolehan membezakan dua sumber konteks yang diketahui. Bukti bahawa *bank* sebenar memilih makna sungai/kewangan masih memerlukan penilaian occurrence semula jadi. [Huang, MSSG, AdaGram, McCarthy dan Dubossarsky](ASTRA_FULL_TEXT_REVIEW.md)

## 5. Keputusan selepas A dan reka bentuk B

Ambang .20 dan .10 nats ialah nilai praktikal yang dicadangkan oleh critic. Ia memerlukan persetujuan dalam pindaan sebelum run. Bekukan analisis utama pada GATE, peraturan berikut dan penanganan hasil bercampur.

| Pemerhatian selepas kawalan sah | Keputusan |
|---|---|
| `W(Du-f) ≥ .20` dan `P > 0` dalam sekurang-kurangnya 2/3 seed, dengan had bawah selang 95% bagi purata `ΔW` dan `P` kedua-duanya positif | Prior penuh membantu menggunakan konteks untuk ramalan. Teruskan penilaian sense §4. |
| `W(Du-f) ≤ .10` dalam sekurang-kurangnya 2/3 seed, had atas selang purata W ≤ .10, dan V1u berprior sama menunjukkan W dan P positif dengan had bawah > 0 | Hentikan tuning Du-f bagi resipi ini. Pertimbang B jika kawalan §4 berjaya atau pilih C. Ini mengehadkan kesimpulan kepada Ising6, objektif dan bajet yang diuji. |
| Konteks membantu ramalan tetapi model gagal ujian sense yang kawalannya sah | Rekod kejayaan ramalan dan kegagalan pemisahan makna secara berasingan. B menjawab soalan pemisahan. |
| Ising melepasi ujian ramalan serta AUC pseudo-word melebihi null dan baseline satu komponen (had bawah beza > 0, arah sama ≥2/3 seed), dengan kawalan sah | Bawa hasil kepada pengguna untuk keputusan R5. Semak juga syarat protokol asal. Sebarang perubahan laluan kelayakan SemCor memerlukan kelulusan pindaan terlebih dahulu. |
| Seed berselisih, selang melintasi sempadan, slice tiada sokongan, atau kawalan gagal | Rekod **ambiguous** bersama saiz kesan dan liputan. Selesaikan isu pengukuran yang dikenal pasti. Bekukan hipotesis baharu sebelum menggunakan data tambahan. |

**B — satu fungsi tenaga per perkataan dengan dua kawasan makna.** Sebagai rujukan tepat, beri token `w` komponen `z∈{1,2}` dengan prior `ρ_w(z)` dan taburan cue ternormal `p(c|w,z)`. Untuk subset cue yang dilihat `X`, kira `r_z ∝ ρ_w(z) ∏_{c∈X} p(c|w,z)` dan normalkan atas dua komponen. Latih untuk meramal cue lain `y` dengan `−log Σ_z r_z p(y|w,z)`. Asingkan posisi petunjuk dan sasaran, dan lapor kes berulang leksikal secara berasingan. Ini objektif baharu. Banding **K=1 vs K=2 dalam objektif B yang sama** dan score kedua-duanya pada ujian sense bersama. CE meramal cue mempunyai denominator dan tugasan berbeza daripada CE meramal center dalam A. [MSSG, AdaGram dan Word2GM](ASTRA_FULL_TEXT_REVIEW.md)

- Mulakan dengan campuran kecil terpiawai. Satu prior per komponen mengizinkan makna dominan. Bekukan kaedah init, rekod penggunaan komponen, persamaan antara komponen dan kesan mematikan selector. Pemisahan 50:50 yang tetap juga boleh muncul untuk perkataan satu makna. Banding vector/Gaussian pada data, bajet parameter dan label yang setara sebelum mendakwa kelebihan Ising.
- Bagi Ising, satu spin dapat memilih dua komponen. Satu calon pairwise yang mudah diuji ialah medan spin konteks `s_i` yang berubah dengan selector `h∈{−1,+1}` melalui `h·s_i`. Memilih nilai coupling `J_ij` dengan `h` memperkenalkan sebutan tiga-spin `h·s_i·s_j`. Tunjukkan penurunan kepada interaksi yang disokong atau pilih parameterisasi pairwise. Uji marginal, tanda tenaga, normalisasi dan kos spin tambahan melalui enumerasi. Selepas itu barulah banding THRML/Torx dengan rujukan tepat, termasuk ralat pensampelan. Bukti chip memerlukan program dan ukuran daripada peranti fizikal.
- **C — hasil negatif yang boleh diterbitkan.** Jika kos B tidak berbaloi atau kawalan sah terus mengatasi konfigurasi yang dipradaftar, arkibkan resipi, data, anggaran kesan, ketidakpastian dan kegagalan. Tambahan spin, corpus dan coupling terlatih ialah eksperimen lain. A tidak menganggarkan kesan menambah spin atau membuktikan had semua model Ising.

## 6. Skop bukti, bila berhenti dan apa mesti direkodkan

Bukti Lean sedia ada menganggap mesej positif yang dibekukan, satu target dan taburan keadaan bebas pada simpleks. Bagi numerator `Σ_j log⟨q,M_j⟩`, point mass pada `s₀` optimum jika dan hanya jika purata `M_j(s)/M_j(s₀) ≤ 1` bagi **setiap** state. Dominasi dalam semua window ialah syarat mencukupi. Audit Du menemui 0% dominasi penuh tetapi syarat nisbah dipenuhi bagi .79/.41/.69 target yang diaudit pada state point-mass numerator terbaik. Penyebut softmax O1, keluarga Ising terhad dan dinamik Adam mengubah soalannya. [Teorem dan andaian](../theory/SenseGateRootCause.lean) · [Data per seed, §2.4](SENSE_GATE_DU_ROOT_CAUSE_CRITIC.md)

Calon claim card seterusnya ialah invarians semua jarak TV di bawah permutasi occurrence, dan invarians posterior two-component kepada pertukaran nama kedua-dua komponen bersama parameternya (posterior ikut bertukar label, ramalan marginal kekal). Bagi setiap claim rekod andaian dan bezakan status algebra, fixture dan Lean kernel. Gunakan ujian empirikal untuk hubungan frekuensi–prestasi.

Aktifkan critic apabila dua arm berturut gagal bagi soalan sama, satu intervensi memberi keputusan ambiguous, atau baseline/kawalan mematahkan tafsiran. Critic menyemak protokol, kod, run dan claim matematik yang berkenaan. Guna sekurang-kurangnya tiga paper analog yang telah dibaca penuh jika relevan, dan dokumentasi baharu hanya apabila ada jurang bukti. Bentangkan pilihan dan had kos dalam bahasa mudah sebelum membekukan pindaan seterusnya.

Dalam MLflow setempat, pautkan run data, parent hypothesis, checkpoint, konfigurasi, hash kod/data/window, prior dan sumber kiraan, eval split, pairing/seed null, bilangan pengecualian, CE/gain/sense dengan denominator, jadual semua seed, keputusan gate dan nota sebab berhenti. Simpan ramalan sebelum run dan satu kesimpulan selepas run. Langkah terdekat selepas persetujuan ialah pradaftar R4a, uji alat ukur pada checkpoint lama, kemudian nilai keperluan melatih Du-f. [Keputusan tracking](../TRACKING_DECISION.md)


## 7. Gabungan Claude + Astra (22 November 2026, belum dibekukan)

Pelan ini (§1–6) ditulis oleh Astra. Pelan v2 Claude (commit `edc1bbe`) kini digantikan. Dapatan v2 yang tidak ada di atas digabungkan di sini. Semua dakwaan Astra yang menentukan keputusan telah disemak semula pada teks atau kod ([semakan silang](LITERATURE_READING_NOTES.md)):
- kebocoran `pool_center_counts`;
- lampiran AdaGram Tab. 8;
- SCWS Word2GM;
- Tab. 3 Dubossarsky;
- invarians G2 di bawah pengocokan.

### 7.1 Dua alasan bebas untuk menggugurkan G2 sebagai gate

1. **Invarians (Astra §4).** Mengocok turutan posterior satu target tidak mengubah multiset jarak pasangan, jadi null kocokan itu tidak bermakna.
2. **Kecondongan sense (Claude).** Bagi perkataan dua sense dengan nisbah p, kebarangkalian pasangan sense-sama ialah `1 − 2p(1−p) ≥ ½` untuk **setiap** p. Median pasangan diukur dalam sense, bukan antara sense.
   - Simulasi model sempurna (TV 1 antara sense, 0 dalam sense): purata median TV .49 pada p = .5; .30 pada p = .6; .12 pada p = .7; .000 pada p = .9.
   - Model yang betul pun boleh gagal ambang .10.

**Implikasi untuk §4.**
- AUC pseudoword mesti menggunakan pasangan sama/berbeza asal yang **disetarakan**, iaitu bilangan pasangan yang sama bagi setiap kelas.
- AUC mesti dilaporkan **mengikut nisbah campuran**, iaitu 50:50, 70:30 dan 90:10, serta recall sense minoriti.

### 7.2 Ramalan tambahan yang boleh gagal untuk A (Du-f)

- **Asas (Levy & Goldberg #13, Eq. 8, kes `p(w|c)`).** Optimum softmax O1 dengan skor bebas ialah `score(w,x) = log p(w|x) + b(x)`, dan `log p(w|x) = PMI(w,x) + log p(w)`.
  - Dengan `score = α log count_w + f(w,x)`, komponen bebas-konteks `f` mesti menyerap kira-kira `(1 − α)·log p(w)`.
  - Pada α = .25 ramalannya .75, dan audit Du mengukur cerun .68–.76.
- **Ramalan beku.** Pada Du-f (α = 1), cerun bias medan purata terhadap log kekerapan TRAIN turun ke **≈ 0**. Laporkan cerun dan Pearson relatif kepada kiraan pool dan kiraan TRAIN-sahaja.
- **Bacaan:**

  | Cerun | W | Tafsiran |
  |---|---|---|
  | ≈ 0 | naik ≥ .20 | Frequency hijack ialah penghalang utama |
  | ≈ 0 | kekal ≈ .04 | Kekerapan sudah diserap, tetapi star Ising6 + O1 tidak memanfaatkan konteks. Ini menyokong B atau C (baris kedua jadual §5) |
  | kekal ≈ .7 | — | Ramalan teori gagal. Semak pengoptimuman atau penyebut sebelum mentafsir W |

- **Hasil "runtuh" (Bowman #9).** Jika λ jatuh tajam pada α = 1, rekod "saluran konteks tidak berguna untuk objective ini apabila kekerapan dibekalkan". Ini bukan bug. Ia mengikut baris W ≤ .10 dalam §5.

### 7.3 Claim matematik penentu untuk Lean (R1, tanpa latihan)

| ID | Claim | Keputusan yang bergantung padanya |
|---|---|---|
| L1 | Optimum cross-entropy softmax atas taburan diskret terhingga dengan skor bebas memenuhi `s(w,x) = log p(w|x) + b(x)`. Jika `s = α a_w + f`, purata-x bagi `f(w,·)` = `(1−α) log p(w) + E_x PMI + c` | Ramalan cerun §7.2 |
| L2 | Bagi dua sense, `p² + (1−p)² ≥ ½`. Jika lebih separuh pasangan mempunyai TV ≤ ε, median ≤ ε | Penggantian G2 |
| L3 | Invarians multiset TV di bawah permutasi occurrence (Astra) | Penolakan null kocokan |
| L4 | Pertukaran nama komponen B bersama parameter mengekalkan ramalan marginal (Astra) | Diagnostik B |

Lean hanya menyemak claim yang dikodkan. Kapasiti Ising6, dinamik Adam dan data tidak diliputi.

### 7.4 Urutan kerja gabungan

1. **R1:** formalkan L1 dan L2, kemudian L3; semak dengan fixture enumerasi. **Tiada latihan.**
2. **R4a, audit checkpoint sedia ada (Du, V1u):**
   - `L_uni` dengan prior TRAIN-sahaja;
   - `L_prior`, `L_avg`, `L_real`, `W` dan `P` (pertukaran cue antara center dalam strata, Astra §3);
   - cerun bias medan.

   **Tiada latihan.**
3. **Set data pseudoword:**
   - artikel fit sahaja, dengan pemisahan artikel latihan/penilaian sendiri;
   - pasangan rawak dan sedar-semantik, dengan nisbah 50:50, 70:30 dan 90:10;
   - pengesahan AUC dengan posterior oracle, kawalan positif gaya MSSG, dan null label dikocok.
4. **Pindaan baharu dibekukan,** kemudian Du-f dan V1u(α = 1) dijalankan.
5. **B** melalui R0–R3 dahulu (Astra §5, dengan arah sense → cue tersembunyi, K = 1 berbanding K = 2).

### 7.5 Had tambahan

- **Skala.** 200k window daripada 540 artikel. Mikolov #12 menunjukkan saiz data sangat mempengaruhi kualiti, jadi setiap kesimpulan dihadkan kepada skala ini.
- **Rujukan SCWS dalam literatur bukan bukti sense.** AdaGram Tab. 8: Skip-gram-900D tanpa konteks mendapat 68.4 berbanding MSSG 69.3. Dubossarsky Tab. 3: sense rawak sama dengan sense asal.

### 7.6 Status langkah 1–2 (22 November 2026)

Langkah 1 dan 2 telah siap. Butiran ada dalam [R4A_MEASUREMENT_AUDIT.md](R4A_MEASUREMENT_AUDIT.md); run MLflow `7c19a1a92eba4efe9502d8e63fa39c26`.

- **R1.** L1 dan L2 kernel-checked: 8 teorem, tiada `sorry`, axiom standard sahaja.
- **R4a.** Alat ukur mereproduksi nilai critic 2.
- **Cerun bias Du** ialah .68–.77, sepadan dengan ramalan `1 − α` = .75.
- **Pada GATE:**
  - W Du = .015 [.010, .020], berbanding V1u = .349 [.325, .377].
  - Du **tidak** mengatasi unigram TRAIN-sahaja: `L_real − L_uni` = +.010 [.005, .015].
  - W Du negatif bagi perkataan jarang (kuintil Q1–Q3).
- **Seterusnya:** langkah 3 (set data pseudoword dan pengesahan AUC) atau pradaftar Du-f, mengikut keputusan pengguna.

### 7.7 Status langkah 3 (22 November 2026)

Langkah 3 kini siap, dengan had. Butiran penuh dalam [PSEUDOWORD_AUC_VALIDATION.md](PSEUDOWORD_AUC_VALIDATION.md).

**Sejarah keputusan:**

| Pengesahan | Run | Keputusan |
|---|---|---|
| V3 | `12450c5e…` | GAGAL. Punca: kawalan k-means lemah |
| V3b | `de1e0710…` | V1 dan primary lulus. V2 gagal kerana kriterianya cacat (critic `84eeb2e7…`) |
| V2b | `1bfefd21…` | Lulus. Gabungan V3b + V2b disahkan |

**Skop pakai:**
- 50:50: penuh.
- 70:30: `bal` dan `bb`.
- 90:10: `bb` sahaja.

**Seterusnya: langkah 4.** Pradaftar pindaan Du-f, kemudian jalankan Du-f bersama V1u(α=1). Ramalan yang dipradaftar:
- cerun bias ≈ 0;
- W pada GATE, termasuk mengikut kuintil kekerapan;
- AUC pseudoword pada fixture V3b, dalam skop di atas, berbanding kawalan k-means.

### 7.8 Status langkah 4 (22 November 2026)

Langkah 4 siap. Butiran ada dalam [DUF_RESULTS.md](DUF_RESULTS.md) dan [DUF_CRITIC.md](DUF_CRITIC.md).

- **A1 lulus:** frequency hijack disahkan dan dibaiki pada skor center.
- **A2 lulus secara mekanikal sahaja:** isyarat sense kecil (≈⅙ kawalan K=2), dan tiada peningkatan berbanding Du.
- **Critic:** bukan artifak RNG, exposure atau readout. Posterior Du-f hampir sama dengan code center (hipotesis center-code bottleneck).
- **Seterusnya:** langkah 5, iaitu B (pemboleh ubah sense eksplisit) melalui R0–R3 pada fixture V3b yang sama. Kawalan K=2 guna RNG bebas label serta varian exposure-matched. Pradaftar B menunggu keputusan pengguna. SemCor kekal tertutup.

### 7.9 Langkah 5: B dipradaftar (22 November 2026)

Pindaan 9 dalam [SENSE_MECHANISM_GATE_PROTOCOL.md](SENSE_MECHANISM_GATE_PROTOCOL.md) dibekukan. B ialah campuran sense → cue klasik, dengan arm K=2 berbanding K=1 dan K=1 parameter-matched. Ia dijalankan mengikut urutan: R1 (Lean), R2 (fixture), R3 (sintetik dengan jawapan diketahui), kemudian R4 (pseudoword V3b). Pemetaan Ising memerlukan pindaan baharu selepas rujukan klasik lulus.

### 7.10 Status langkah 5 (23 November 2026)

B siap melalui R1–R4 ([SENSE_B_RESULTS.md](SENSE_B_RESULTS.md)). Verdict beku ialah `b_separates_senses` (run `85338be6…`).

- **Pemisahan asal pseudoword:** B2 mendapat .580 pada 50:50, berbanding Du-f .515 (+.065 [.030, .104]). Ia juga mengesan asal minoriti pada 70:30 dan 90:10.
- **Ramalan cue:** B2 lebih baik daripada K=1 parameter-matched (+.059 nats).
- **Berbanding k-means K=2:** setara, tetapi tidak lebih baik.
- **Seterusnya:** pindaan baharu untuk pemetaan Ising (selector spin) bagi B. SemCor menunggu keputusan pengguna.

### 7.11 Langkah 6: Ising B dipradaftar (23 November 2026)

Pindaan 10 dibekukan. IB ialah selector spin dengan code cue Ising6 (pairwise), dibanding dengan B2, Du-f dan K=1 parameter-matched. Urutannya R1 (Lean), R2 (fixture), R3 (sintetik), R4 (pseudoword), kemudian R5 (persetujuan simulator THRML). Tiada hardware.
