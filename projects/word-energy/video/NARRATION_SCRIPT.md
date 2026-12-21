# Skrip narasi: Word Energy

Dijana daripada `src/b01.py`–`b12.py`. Tempoh video 54:38. Nombor ditulis seperti pada skrin; `script.py` menukarnya kepada sebutan Melayu untuk TTS.

## Bab 1: Daripada spring ke perkataan

### S0101 · Idea asal (00:04)

Cuba fikir perkataan Inggeris bank. Ia boleh bermaksud tebing sungai. Ia juga boleh bermaksud tempat simpan duit.

Soalan kami mudah disebut, tapi susah dijawab. Bolehkah komputer menjumpai makna melalui tenaga?

Dokumentari ini menceritakan perjalanan projek Word Energy: idea, eksperimen, kegagalan, pembaikan, dan keputusan terkini.

Di hujung cerita ada beberapa nombor. Word2Vec yang kami latih sendiri mendapat 0.182.

Model tenaga kami mendapat 0.191, dan run paling baharu 0.201. Nampak macam menang, tetapi cerita sebenarnya lebih berhati-hati.

Semua nombor ini diukur pada panel pembangunan yang sama, yang sudah dipakai berulang kali. Kami akan terangkan kenapa itu penting.

### S0102 · Motivasi (01:07)

Komputer AI hari ini banyak bekerja dengan senarai nombor. Dalam Word2Vec, setiap perkataan diwakili oleh satu vector, iaitu satu senarai nombor.

Model kami guna 300 dimensi. Maksudnya 300 nombor dalam satu vector. Bukan 300 vector untuk satu perkataan.

Untuk membandingkan dua perkataan, kita darab nombor yang sepadan, kemudian jumlahkan. Itu dipanggil dot product.

Bila dibuat serentak untuk ribuan perkataan, ia menjadi matrix multiplication. CPU dan GPU memang bagus buat kerja ini.

Tetapi ada jenis komputer lain yang sedang dibina: komputer probabilistic, atau thermodynamic. Unit asasnya ialah p-bit, satu bit yang berubah-ubah secara rawak.

Setiap p-bit hanya bersambung dengan beberapa jiran. Graf yang sambungannya sedikit dipanggil sparse. Matrix yang semuanya bersambung dipanggil dense.

Kalau kita paksa model dense masuk ke graf sparse, mungkin perlu sambungan tambahan, ruang tambahan dan komunikasi tambahan. Berapa kosnya pada chip sebenar, kami belum ukur.

Jadi timbul soalan penyelidikan. Daripada memaksa vector masuk ke chip, bolehkah perkataan itu sendiri diwakili sebagai tenaga?

### S0103 · Energy landscape (02:35)

Mula dengan spring. Tenaga spring paling rendah pada kedudukan rehat. Makin jauh ditarik, makin tinggi tenaganya.

k ialah kekakuan. Bila k naik, lembah jadi lebih curam. Tapi ia tetap satu mangkuk dengan satu dasar.

Perkataan bank perlukan sekurang-kurangnya dua dasar. Untuk itu, bentuk fungsi dan interaksi antara bahagian mesti lebih kaya.

Ini contoh mainan yang kami lukis sendiri. Bank ada dua lembah. River ada satu lembah di kiri, money satu lembah di kanan.

Bila kita tambah tenaga dua perkataan dan cari titik paling rendah, bank dengan river memberi sifar. Bank dengan money juga sifar. Tetapi river dengan money memberi 8.

Tenaga rendah bermaksud serasi. Satu perkataan boleh serasi dengan dua jiran yang sebenarnya tidak serasi antara satu sama lain.

Lembah dalam contoh ini dipilih dengan tangan. Hipotesis kami ialah model boleh belajar lembah sendiri daripada teks. Itulah Energy-Based Model, atau EBM.

Sepanjang video, warna memberi petunjuk. Biru ialah pengiraan klasik. Ungu ialah simulator THRML. Jingga berkaitan chip Z1. Kelabu bermaksud belum diuji.

Kami juga pisahkan tiga jenis kenyataan. Ukur ialah angka daripada rekod. Lean ialah bukti matematik. Inferens ialah tafsiran kami.

## Bab 2: Daripada landscape ke IB2

### S0201 · Dari landscape ke Ising (04:25)

Untuk membina lembah yang boleh dikira, kami guna model Ising. Bahan asasnya spin, iaitu suis yang hanya ada dua keadaan: tambah satu atau tolak satu.

Bias menarik satu spin ke satu arah. Coupling menghubungkan dua spin. Coupling positif suka kedua-duanya sama. Coupling negatif suka mereka berlawanan.

Daripada tenaga, kita dapat kebarangkalian. Ini hukum Boltzmann. Tenaga rendah lebih kerap dilawati, tetapi tenaga tinggi masih boleh berlaku.

Z dipanggil partition function. Ia jumlah semua kemungkinan, supaya kebarangkalian berjumlah satu. Ingat Z ini, sebab ia akan muncul sampai hujung cerita.

Enam spin memberi 2 kuasa 6, iaitu 64 keadaan. Itu 64 konfigurasi untuk satu perkataan. Bukan 64 perkataan, dan bukan 64 makna.

Sebelum jalur utama, ada beberapa eksperimen awal. Text8 mengajar kami yang model vector biasa masih lebih kuat.

THRML ialah simulator daripada Extropic untuk spin seperti ini. Ujian empat spin menunjukkan kejadian yang jarang memang susah diukur melalui sampel.

Dan bila kekuatan coupling dibenarkan belajar, optimizer sendiri menaikkannya. Petunjuk itu akan kembali sebentar lagi.

### S0202 · Pintu awal P1–P9 (05:54)

Kami letak satu peraturan. Sebelum menyentuh teks sebenar, model mesti membuktikan ia boleh memisahkan makna pada data synthetic, iaitu data buatan yang jawapannya kami tahu.

Setiap percubaan dinamakan P, singkatan kepada pindaan protokol. Kriteria lulus dibekukan sebelum run. Kami ulang dengan tiga seed, iaitu tiga titik mula rawak, supaya nasib tidak menipu.

Run pertama, P1 hingga P3, gagal sepenuhnya. Critic, iaitu pengkritik bebas, mendapati objective kami sendiri memberi ganjaran kepada jawapan yang tidak nampak makna.

Topik diubah, latihan dipanjangkan sepuluh kali ganda dalam P4. Masih tidak stabil. Ada model yang loss-nya lebih baik daripada jawapan yang betul, walaupun ia hampir tidak memisahkan makna.

P5 mengubah satu perkara sahaja: kekuatan coupling bermula tinggi. Keputusannya enam daripada enam lulus, termasuk pada ujian synthetic yang dibuka sekali sahaja.

Pengajarannya, laluan latihan penting. Kalau coupling lemah pada awal, model terkunci dalam lembah yang salah.

Kemudian teks sebenar. Semuanya jadi lebih susah.

P6 gagal pada WikiText. P7 mengasingkan peranan perkataan di tengah dan perkataan konteks. P8 pula membetulkan kesan perkataan yang terlalu kerap muncul.

P9 membina B2, model klasik dengan dua komponen makna bagi setiap perkataan. Ia lulus ujian synthetic, jadi kami guna B2 sebagai rujukan. Sekarang soalannya: bolehkah versi Ising buat perkara yang sama?

### S0203 · Anatomi IB2 (07:40)

Model itu kami panggil IB2. Di tengahnya ada satu spin tersembunyi bernama selector. Anggap ia suis makna.

Setiap perkataan konteks, atau cue, diwakili oleh enam spin kecil yang kami panggil daun. Enam daun itu saling bersambung, dan suis menyentuh semuanya.

Dua cue memberi satu tambah dua belas, iaitu 13 spin. Daripada tenaga graf ini, kita boleh kira peluang suis berada di atas atau di bawah.

Contohnya perkataan bank. Kalau konteks ada river, suis condong ke satu arah. Kalau konteks ada money, suis condong ke arah lain.

Tiga parameter mengawal kelakuan ini. a ialah tarikan biasa cue. Kappa ialah kekuatan pengaruh suis. Pi ialah kecenderungan suis sebelum melihat konteks.

Cara menilai suis ini ialah AUC. 0.5 bermaksud meneka rawak. 1.0 bermaksud dua makna dipisahkan dengan sempurna. Label jawapan hanya dibuka semasa penilaian.

Di sini juga Lean masuk. Lean ialah program komputer yang menyemak bukti matematik. Ia mengesahkan formula suis kami betul. Tetapi formula betul belum bermaksud model boleh belajar.

## Bab 3: Ujian makna IB2

### S0301 · Bolehkah Ising belajar makna sendiri? (09:13)

P10 ialah ujian sebenar pertama IB2. Hipotesisnya, suis Ising boleh belajar dua makna sendiri, tanpa diberitahu jawapan.

Semakan matematik lulus. Semakan kod lulus. Tetapi AUC hanya sekitar 0.62 hingga 0.66. Ambang kami 0.747. Gagal pada ketiga-tiga seed.

P11 menguji sama ada masalahnya pada optimizer, iaitu algoritma yang mengubah weight. Kami mula daripada model yang sudah separuh terlatih.

Loss latihan turun, tetapi AUC jatuh ke sekitar 0.54. Jadi model menjadi lebih baik pada tugas latihannya, sambil menjadi lebih teruk pada tugas yang kami mahu.

P12 menukar strategi. Kami ambil code cue daripada guru, iaitu model klasik B2, kemudian latih semula. Kali ini lulus tiga daripada tiga.

Dalam versi kawalan, suisnya bermula hampir kosong, dan ia menemui makna semasa latihan. Jadi suis Ising mampu. Yang lemah ialah cara code perkataan terbentuk dari awal.

Tetapi sekarang timbul soalan baru. Adakah IB2 benar-benar menambah sesuatu, atau hanya menyalin guru?

### S0302 · Menyalin guru? (10:42)

Tiga run menguji soalan itu. P13 melemahkan guru secara berperingkat. P14 memutar pembahagian makna guru supaya sengaja salah.

Verdict P13 pada mulanya kelihatan positif. Tetapi critic menunjukkan kebanyakan guru lemah itu setara tekaan rawak, jadi mengatasi mereka tidak bermakna banyak.

P14 menunjukkan murid memang cenderung mengikut guru. Dan tiga seed tidak sepakat.

P15 berpindah ke teks. Kami guna pseudoword, iaitu perkataan buatan. Dua perkataan sebenar, contohnya church dan wrote, digabung jadi satu token. Kita tahu asal setiap satu, jadi boleh uji sama ada model memisahkannya.

Keputusannya mengejutkan. IB2 yang belajar dari kosong mendapat 0.583, setara guru dengan 0.580. Malah kawalan yang tidak diberi pembahagian guru pun lulus.

Jadi pemindahan daripada guru tidak terbukti perlu. Dan satu teka-teki tertinggal: IB2 dari kosong gagal pada data synthetic, tetapi setara guru pada teks. Kenapa?

Nombor synthetic dan nombor teks bukan ujian yang sama, jadi jangan dibandingkan terus. Yang menarik ialah perbezaan coraknya.

## Bab 4: Anchor dan prior

### S0401 · Anchor (12:20)

Untuk menjawab teka-teki tadi, kami lihat perkataan di sekeliling. Sesetengah perkataan sangat memberi petunjuk. Contohnya river hampir selalu menunjuk kepada satu makna. Kami panggil ia anchor.

Tetapi bila teks bercampur, anchor muncul bersama kedua-dua makna. Petunjuknya kabur, dan suis susah memilih.

P16 mengubah cara data buatan dijana, supaya anchor dikongsi antara perkataan. AUC IB2 melonjak dari kira-kira 0.56 ke 0.96, pada kelima-lima generator data.

Critic menemui satu kelemahan: P16 turut mengubah nisbah dua makna, jadi puncanya belum terasing. P17 membaikinya dengan mengubah ketulenan anchor sahaja.

Anchor tulen memberi 0.99. Tulen 75 peratus memberi 0.89. Bercampur memberi 0.575. Model klasik B2 pula kekal 0.991 dalam semua keadaan.

Jadi maklumat itu memang ada dalam data. B2 nampak, tetapi IB2 tersangkut. Ada sesuatu dalam latihan IB2 yang menghalangnya.

### S0402 · Prior yang mengunci (13:47)

Perhatian beralih kepada pi, iaitu prior. Prior ialah kecenderungan suis sebelum melihat sebarang konteks. Kalau pi terlalu besar, suis sudah memilih sebelum membaca.

P20 menguji perkara ini secara langsung. Semua pi dibekukan pada sifar, jadi suis mesti membaca konteks.

AUC untuk keadaan bercampur naik dari 0.575 ke 0.856. Lulus pada kelima-lima generator. Jurang dengan keadaan tulen mengecil dari 0.41 ke 0.13.

Tapi pi sifar ada kos. Bila satu makna memang lebih kerap, prior itu berguna. Jadi P21 membekukan pi hanya untuk 3000 update pertama, kemudian melepaskannya.

Dengan generator data baharu, AUC naik dari 0.567 ke 0.841. Pengajarannya: beri model masa membaca konteks sebelum ia membina tabiat.

Kemudian ujian penting. Adakah pembaikan ini membantu teks sebenar? P22 menjawab: hampir tiada beza.

Confidence interval, atau CI, ialah julat nilai yang munasabah untuk kesan sebenar. Kalau julat itu merentas sifar, kita belum boleh kata ada kesan.

### S0403 · Alat ukur pun perlu diuji (15:21)

Di antara run besar itu, ada ujian kecil untuk menyingkirkan penjelasan lain. D bermaksud diagnostik. Ia memeriksa data atau alat ukur, dan tidak melatih model baharu.

P18 membekukan komponen lain, dan jurang itu kekal. P19 membantu menemui prior yang terlalu liar.

D17a dan D19 cuba mengukur ketulenan anchor pada teks sebenar. Alatnya tidak cukup jelas, jadi kami tidak membuat dakwaan daripadanya.

D23 paling penting. Model yang sangat berbeza memberi susunan skor yang hampir sama. Maksudnya panel ujian itu sendiri kurang mampu membezakan model.

Jadi dua perkara boleh benar serentak. Pembaikan kami sah pada data buatan. Dan ujian teks kami belum cukup tajam untuk melihatnya.

## Bab 5: THRML dan masalah mixing

### S0501 · THRML dan sampling (16:25)

Sampai sini, semua dikira tepat dengan menjumlah setiap keadaan. Chip probabilistic bekerja dengan cara lain. Ia mengambil sampel: spin berubah, kita perhatikan, dan kita kira purata.

Cara biasa ialah Gibbs sampling. Satu kumpulan spin yang tidak bersentuhan dikemas kini serentak, kemudian kumpulan seterusnya. THRML mensimulasikan proses ini pada komputer biasa.

Kita perlu bezakan empat nama. TORX ialah perisian Extropic untuk litar stochastic. Modal ialah komputer sewa. Z1 ialah chip sebenar. Kami belum pernah menjalankan apa-apa pada Z1.

Kini masalah baru. Bayangkan bola dalam dua lembah yang dipisahkan bukit tinggi. Kalau bukit itu terlalu tinggi, bola tidak pernah menyeberang.

Itulah masalah mixing. P23 mengesahkan pemetaan ke THRML tepat hingga 16 tempat perpuluhan. Tetapi pada coupling kuat, suis langsung tidak bertukar.

Nilai yang dilihat kelihatan stabil, tetapi salah. Ia cuma stabil sebab kita terperangkap.

### S0502 · Parallel tempering (17:39)

Penyelesaiannya bernama Parallel Tempering, atau PT. Kita jalankan beberapa salinan serentak. Salinan sejuk ialah sasaran. Salinan panas mempunyai bukit yang lebih rendah.

Salinan panas mudah melintas. Kemudian kita tukar kedudukan antara salinan, dengan peraturan yang mengekalkan kebarangkalian betul. Dengan itu, salinan sejuk melawat kedua-dua lembah.

Hasilnya, 21 daripada 21 posterior sepadan dengan jawapan tepat. Kaedah biasa dengan bajet yang sama gagal.

Tiga ukuran muncul di sini. R-hat bertanya adakah salinan bebas bersetuju. Nilai hampir satu bermaksud ya. ESS menganggar berapa banyak bacaan yang benar-benar bebas. z mengukur jarak dari jawapan tepat, dalam unit ketidakpastian.

P25 hingga P29 membawa PT ke model terlatih. Pada kebanyakan window mudah, kaedah biasa pun cukup. PT berbaloi pada window yang sukar.

P27 gagal kalibrasi dengan beza yang sangat kecil. Kami tetap membatalkannya, kerana had sudah dibekukan terlebih dahulu.

Window paling sukar kami namakan W bintang. P28 menunjukkan PT mendapat 0.0253, hampir sama dengan jawapan tepat 0.0257.

Semua ini masih simulator. Ia menunjukkan cara sampling yang betul. Ia tidak memberitahu kelajuan chip.

## Bab 6: Topology Z1

### S0601 · Semantik dan topology Z1 (19:26)

Sebelum pergi lebih jauh ke hardware, kami tanya soalan semantik yang jujur. Pada 35 pseudoword daripada teks, adakah IB2 lebih baik daripada B2?

IB2 mendapat 0.559. B2 mendapat 0.574. Bezanya kecil, dan verdict rasminya inconclusive, iaitu belum dapat diputuskan.

Kami juga tidak menemui kelebihan IB2 pada perkataan yang sukar. P31 menguji versi B2 yang lebih besar, dan ia hampir sama. Jadi saiz model bukan penjelasan mudah.

Kejujuran ini penting. Kejuruteraan sampler kami semakin baik. Tetapi kelebihan makna belum ditunjukkan.

### S0602 · Gadget untuk Z1 (20:19)

Sekarang bentuk chip. Menurut kertas Z1, setiap p-bit bersambung dengan paling banyak 16 jiran. Grafnya seperti papan dam: dua warna, dan jiran sentiasa berlainan warna.

Dua warna penting kerana semua p-bit sewarna boleh dikemas kini serentak. Satu pusingan hanya perlu dua fasa.

IB2 tidak muat terus. Enam daun dan satu suis saling bersambung membentuk segi tiga. Segi tiga tidak boleh diwarnakan dengan dua warna.

P32 menggunakan helah bernama gadget. Setiap sambungan antara dua daun digantikan oleh satu spin pembantu di tengah.

Bila pembantu itu dijumlah atas kedua-dua arahnya, kesannya sama tepat dengan sambungan asal. Formula kekuatannya boleh dikira terus.

Harganya ialah lebih banyak spin. Untuk satu cue, 7 spin menjadi 22. Untuk dua cue, 13 menjadi 43. Kesamaan ini tepat pada ujian yang dikira penuh.

### S0603 · Syarat sebelum chip (21:26)

P33 menjalankan graf gadget dengan Parallel Tempering. Lima daripada enam ujian converge. Graf asal mendapat enam daripada enam.

P34 memanjangkan run untuk window sukar, dan tiga daripada tiga lulus. Tetapi bacaan menjadi lebih berkait. Kita perlu lebih banyak langkah untuk maklumat yang sama.

Graf gadget hanya perlu dua fasa setiap pusingan, berbanding tujuh fasa untuk graf asal. Sama ada ini lebih laju pada chip bergantung pada masa sebenar setiap fasa, yang belum diukur.

Banyak syarat masih terbuka. Kami perlu tahu julat dan ketepatan coupling, cara memadam sambungan lebihan, cara membaca dan menulis spin, dan masa untuk memprogram chip.

Tiada satu pun jawapan ini datang daripada chip. Jadi kami menulis dakwaan dengan ayat terhad: graf ini kelihatan serasi atas kertas, dan ia perlu diuji pada backend.

## Bab 7: Training hibrid G1 hingga G4-0

### S0701 · Training hibrid (22:28)

Seterusnya, bolehkah kita melatih model menggunakan sampel, dan bukan kiraan tepat? Kami bina dua kembar yang bermula dari checkpoint yang sama.

Gradient ialah arah untuk mengubah weight supaya loss turun. Kembar pertama mengiranya tepat. Kembar kedua menganggarnya daripada sampel spin. Kedua-duanya mengubah weight dengan optimizer klasik bernama Adam.

Jadi walaupun sampelnya datang daripada THRML, sebahagian kerja kekal pada komputer biasa. Itu sebabnya kami panggil hybrid.

Tiga ujian kecil, G1 hingga G3, semuanya lulus. Pemetaan betul, hasil di laptop dan cloud sepadan, dan lima langkah Adam kekal dekat dengan jawapan tepat.

Kemudian P38, sambungan latihan pada teks. Sebelum sempat menguji hybrid, kembar exact sendiri menjadi lebih teruk selepas 16 langkah.

P39 mencari puncanya. Adam dimulakan dari kosong, dan minibatch terlalu kecil. Kedua-duanya membuat langkah awal terlalu liar. Puncanya resipi latihan, dan sampler tidak terlibat.

### S0702 · P40 hingga P45 (23:51)

P40 menjalankan 1,728 posterior. 1,726 converge. Dua sahaja tidak. Dan ada satu window dengan skor z sebanyak 9.4. Itu jauh daripada kebetulan.

P41 membetulkan titik permulaan. Puncanya semakin jelas: ada lembah kecil yang sangat jarang dikunjungi.

P42 memeriksa peraturan sampler sendiri. 184 ujian, semuanya munasabah. Jadi peraturannya betul, cuma pergerakannya terlalu perlahan.

Kenapa perlahan? Untuk menukar satu cue, enam daun mesti berubah bersama. Jika spin berubah satu demi satu, ia terpaksa mendaki bukit tenaga.

P43 menambah langkah baharu: cluster flip. Enam daun dan spin pembantunya dibalikkan serentak, kemudian diterima atau ditolak mengikut peraturan Metropolis.

Purata z turun daripada 6.3, 5.2 dan 3.4 kepada paling besar 0.25. Lean mengesahkan langkah balik itu memulangkan keadaan asal bila dibuat dua kali, satu syarat penting untuk kaedah ini.

P44 kemudian menguji 1,152 posterior sepanjang lapan update. Semuanya converge, dan verdictnya lulus.

### S0703 · G4-0 (25:21)

Untuk latihan yang lebih panjang, kami perlukan kelajuan dan peraturan yang lebih ketat.

P47 menjadikan run 9.9 kali lebih laju tanpa mengubah satu bit pun. Tetapi P48 gagal. Bila satu keadaan langsung tidak muncul dalam sampel, anggaran ralatnya menjadi sifar, dan pembahagian rosak.

Satu pengajaran statistik datang daripada sini. Tidak nampak bukan bermaksud mustahil. Kalau peluang satu kejadian sangat kecil, sampel kosong memang dijangka.

P50 menulis semula peraturan. Setiap bacaan mesti lulus, atau ditanda unresolved secara terbuka. Kalau ada yang rosak, keseluruhan run gagal.

Run pertama G4-0 dibatalkan kerana isu operasi. Run kedua selesai pada 6 Disember 2026: 300 update bagi setiap tiga seed, jumlahnya 900.

Daripada 43,200 bacaan, 43,151 diuji. 36 tidak dapat dirungkai mengikut reka bentuk, dan 13 lagi turut unresolved. Verdict: lulus.

Maksudnya, dalam simulator, latihan berasaskan sampel mengikuti kembar yang tepat. Ujian ini lemah untuk kesan yang sangat kecil. Dan ia tidak mengatakan apa-apa tentang makna perkataan atau chip sebenar.

## Bab 8: Kenapa Word2Energy?

### S0801 · Simpang ke Word2Energy (27:00)

Di sini kami berhenti seketika. Sampler IB2 sudah betul dalam simulator. Tetapi model itu belum menunjukkan kelebihan makna yang jelas.

Jadi pemilik projek memilih soalan yang lebih asas. Bolehkah kita bina model seperti Word2Vec, tetapi representasi setiap perkataan ialah energy landscape? Itulah Word2Energy.

Cara mengajarnya dipinjam daripada Word2Vec. Ambil satu ayat: ular itu ada bisa yang kuat. Perkataan di tengah ialah bisa. Jirannya, seperti ular dan kuat, ialah contoh positif.

Perkataan rawak seperti kereta dan nasi ialah contoh negatif. Latihan menaikkan skor positif dan menurunkan skor negatif. Ulang berjuta kali, dan perkataan yang digunakan secara serupa akan berdekatan.

### S0802 · Cara membaca markah (27:58)

Sekarang kita perlukan ujian. Beri model satu perkataan, dan minta sepuluh perkataan paling serasi. Kemudian semak: adakah sinonim daripada kamus WordNet ada dalam senarai itu?

Setiap perkataan mendapat satu dibahagi kedudukan sinonim pertama. Di tempat pertama, markahnya 1. Di tempat keempat, markahnya satu per empat, iaitu 0.25. Tiada dalam sepuluh, markahnya sifar.

MRR@10 ialah purata markah itu. Contoh tiga perkataan ini memberi 0.417. Hit@10 pula hanya mengira berapa perkataan yang mempunyai sekurang-kurangnya satu sinonim. Di sini, dua daripada tiga.

Panel kami mengandungi 60 perkataan, yang kami panggil anchor. Jangan keliru dengan anchor konteks dalam Bab 4. Sasaran pemilik projek ialah MRR 0.5.

Enam puluh itu sedikit. Dan panel ini sudah dilihat berkali-kali semasa pembangunan, jadi ia bukan ujian bebas. Kita perlukan selang keyakinan.

Caranya, bootstrap. Kita pilih semula perkataan dalam panel secara rawak, beribu kali, dan lihat berapa banyak bezanya berubah. Julat tengah 95 peratus itulah CI. Kalau ia merentas sifar, kemenangan itu belum pasti.

### S0803 · Corpus terlalu kecil (29:29)

Versi pertama Word2Energy menggunakan enam spin setiap perkataan, dan corpus kecil WikiText-2. Corpus bermaksud kumpulan teks untuk latihan.

Markah sinonimnya hampir sifar untuk semua model, termasuk SGNS, iaitu kaedah Word2Vec dalam saiz yang dipadankan.

Ujian kami juga tidak menemui alasan untuk menambah coupling dalaman pada skala itu. Keputusan H2 ialah berhenti.

Kemudian kami periksa perkara paling asas: adakah sinonim itu wujud dalam vocabulary model? Dengan 2,000 perkataan, hanya 17.6 peratus ada. Model mustahil menjawab perkataan yang ia tidak pernah tahu.

Jadi kami berpindah ke WikiText-103, dengan lebih 80 juta token. Token ialah satu unit teks, biasanya satu perkataan. Liputannya naik ke 91.2 peratus.

Kami juga menguji panel itu dengan model Google News yang sedia ada. Markahnya 0.236, 29 hit. Jadi panel ini memang boleh membezakan model yang baik daripada tekaan kekerapan, yang hanya 0.0017.

Percubaan seterusnya masih lemah. Markah SGNS 50 dimensi berubah dari 0 hingga 0.051, hanya kerana learning rate, iaitu saiz setiap langkah belajar. Versi yang dipilih mengikut peraturan mendapat 0.018. Versi 100 dimensi hanya 0.009. Baseline kami sendiri belum cukup baik untuk dibandingkan.

## Bab 9: Baseline yang adil dan 128 spin

### S0901 · Teknikal 1: Word2Vec 300 (31:21)

Kita masuk bahagian teknikal, perlahan-lahan. Langkah pertama ialah membina lawan yang adil: Word2Vec 300 dimensi, dilatih dari kosong pada corpus kami sendiri.

Rajah lima langkah ini akan kita ulang untuk setiap model. Teks menjadi pasangan. Pasangan diberi skor. Skor menjadi kebarangkalian. Akhirnya kita susun perkataan mengikut skor.

Setiap perkataan mempunyai dua vector semasa latihan: satu sebagai pusat, u, satu sebagai konteks, v. Skornya dot product. Katakan u ialah 1 dan 2, v ialah 0.5 dan 1. Skornya 0.5 tambah 2, iaitu 2.5.

Fungsi sigmoid menukar skor itu menjadi kebarangkalian. 2.5 menjadi kira-kira 0.92. Maksudnya model cukup yakin pasangan ini benar-benar berjiran.

Objektifnya bernama skip-gram dengan negative sampling. Bagi satu pasangan benar, kita tambah lima pasangan rawak sebagai negatif. Loss turun bila pasangan benar mendapat skor tinggi dan pasangan rawak mendapat skor rendah.

Run sebenar menggunakan 80,315,054 token daripada 27,548 artikel. Lima pusingan penuh. Tetingkap konteks sehingga lima perkataan. Ia siap dalam kira-kira 22 minit pada CPU.

Selepas latihan, kita hanya guna vector pusat. Untuk mencari perkataan serasi, kita kira cosine, iaitu dot product selepas panjang kedua-dua vector dijadikan satu. Ia mengukur arah, bukan panjang.

Hasilnya MRR@10 0.181567, dan 20 daripada 60 anchor mendapat sekurang-kurangnya satu sinonim. Ini rujukan yang mesti dikejar, pada corpus dan panel yang sama.

### S0902 · Teknikal 2: 128 spin (33:22)

Sekarang tukar vector kepada tenaga. Setiap perkataan mendapat 128 spin. Setiap spin ada bias, iaitu h, yang dipelajari daripada teks.

Bila dua perkataan dibandingkan semasa latihan, spin pada kedudukan yang sama disambung dengan coupling lambda. Ada coupling positif, ada coupling negatif.

Skornya membandingkan partition function. Z bersama, bila dua perkataan berinteraksi, dibahagi Z masing-masing, bila mereka bersendirian. Nisbah besar bermaksud pasangan itu serasi.

Dua kuasa 128 keadaan terlalu banyak untuk disenarai. Tetapi setiap pasangan spin bebas daripada pasangan lain, jadi jumlah besar itu pecah kepada 128 kiraan kecil. Skornya tepat, tanpa sampling.

Selepas latihan, kita perlu cara membaca keserasian. Kita bandingkan dua taburan kebarangkalian, dan ukur pertindihannya. Ukuran ini bernama Bhattacharyya coefficient, atau BC. Nilai satu bermaksud dua taburan itu sama.

Selepas kira-kira 69.6 juta pasangan positif, model ini mendapat 0.12076, dengan 14 hit. Buat pertama kali, model tenaga kami menjumpai sinonim dengan jelas. Tetapi ia masih di bawah 0.1816.

### S0903 · Teknikal 2: selector v1 (34:53)

Kemudian suis IB2 dibawa masuk. 128 spin dibahagi kepada 21 kumpulan enam, dan setiap kumpulan mendapat satu selector. Dua spin selebihnya bebas. Jumlahnya 149 spin setiap perkataan.

Berbeza daripada IB2 asal, daun di sini tidak disambung sesama sendiri. Jadi tiada segi tiga. Graf ini dua warna, dengan paling banyak enam jiran. Atas kertas, ia muat dalam topology Z1.

Skornya masih boleh dikira tepat. Untuk setiap kumpulan, kita hanya perlu mencuba empat gabungan dua selector, kemudian jumlahkan.

Hasilnya 0.12115 dengan 13 hit. Hampir sama dengan model tanpa selector. Selang keyakinannya merentas sifar, jadi kami tidak boleh mengatakan selector membantu.

Ini contoh sebenar daripada checkpoint itu. Shut memberi closed di tempat pertama. Teaching memberi instruction. Nevertheless memberi nonetheless.

Dan ini kegagalannya. Happy memberi scared. Kedua-duanya emosi, dan muncul dalam ayat yang serupa. Model yang belajar daripada jiran memang mudah keliru antara berkaitan dan sama makna.

Di laptop, satu carian mengambil 12.8 milisaat untuk Word2Vec, dan 77.4 milisaat untuk selector dengan cache. Jadi pada komputer biasa, model tenaga ini kira-kira enam kali lebih perlahan. Kelajuan pada chip belum diukur.

## Bab 10: Recipe dan readout

### S1001 · Latihan lebih lama (36:37)

Soalan seterusnya: bolehkah Word2Energy dilatih dengan sampel daripada THRML? Fixture kecil menunjukkan gradient daripada sampel sepadan dengan gradient tepat. Jadi kami teruskan.

Run pendek, 131,072 pasangan, mendapat 0.12558. Sedikit lebih tinggi daripada v1. Kemudian kami latih jauh lebih lama, 4.19 juta pasangan. Markahnya jatuh ke 0.10093.

Adakah sampling yang rosak? Tidak. Versi exact dengan data yang sama turut jatuh, ke 0.10079. Jadi sampler mengikut jawapan tepat dengan baik. Arah latihannya yang tidak membantu ranking.

W2E-S4 mengubah cara data disusun. Bila latihan mengambil sampel dari seluruh corpus, dan bukan bahagian awalnya sahaja, markah kekal 0.12046. Susunan data turut memberi kesan.

Ini intuisi pentingnya, dilukis sebagai ilustrasi. Loss latihan bertanya: adakah dua perkataan berjiran? Ujian kami bertanya: adakah dua perkataan sinonim? Model boleh semakin mahir pada soalan pertama, tetapi merosot pada soalan kedua.

Contohnya kopi dan cawan. Mereka sering berjiran, tetapi bukan sinonim. Lebih banyak latihan jiran boleh merapatkan pasangan seperti itu juga.

### S1002 · Plan A dan readout (38:13)

Plan A mencuba tiga reka bentuk, setiap satu dengan 65.5 juta pasangan. Model berkongsi parameter mendapat 0.1269. Model tidak berkongsi mendapat 0.060. Model 256 spin mendapat 0.1164. Tiada yang lulus gate.

Kemudian satu penemuan mudah. Weight dikekalkan sama. Kami hanya mengubah cara membaca model, daripada taburan spin yang kelihatan kepada taburan bersama, termasuk selector.

Dengan joint readout, A0 naik dari 0.127 ke 0.160, dengan 16 hit. Model lama v1 turut naik ke 0.1525. Maklumat itu sudah ada dalam weight. Kami cuma membacanya dengan cara yang kurang sesuai sebelum ini.

Selepas itu kami cuba lima kaedah lagi untuk menaikkan A0.

Menyelaraskan objektif latihan dengan cara bacaan kedengaran logik, tetapi markahnya turun. Data tambahan pun tidak membantu.

D1 menyuruh model kami meniru guru yang dicampur daripada Word2Vec dan model tenaga. Guru mendapat 0.174. Murid hanya 0.155. Murid semakin menyerupai guru mengikut ukuran KL, tetapi ranking teratasnya tidak bertambah baik.

Jadi Word2Energy 128 spin berhenti pada 0.160. Untuk mendekati Word2Vec, kami perlukan idea yang berbeza.

## Bab 11: E1: medan tenaga

### S1101 · Teknikal 3: membina E1 (40:02)

Idea baharu bernama E1. Daripada melatih tenaga dari kosong, bolehkah kita menukar Word2Vec kepada model Ising secara terus, tanpa menghilangkan maklumat rankingnya?

Langkah satu. Kami latih tiga Word2Vec 300 dengan tiga seed. Markahnya 0.1816, 0.1641 dan 0.1672. Setiap satu dinormalkan, kemudian disambung menjadi 900 nombor.

Langkah dua. Setiap nombor x ditukar kepada satu medan h. Medan ialah nama lain bagi bias spin. Formulanya dipilih supaya kebarangkalian spin berubah dengan licin mengikut x.

Contoh kecil. Kalau x ialah 0.4, h menjadi kira-kira 0.201, dan spin itu menghala ke atas dengan peluang 0.599. Kalau x sifar, peluangnya tepat separuh.

Tiada coupling antara spin dalam E1. Setiap spin bebas. Jadi ini model Ising yang paling ringkas, dan 900 spin itu boleh dikira tepat satu demi satu.

### S1102 · Teknikal 3: skor E1 (41:17)

Langkah tiga, membandingkan dua perkataan. Untuk setiap spin, kita ukur pertindihan dua taburan, kemudian ambil log. Skor akhir ialah jumlah log itu bagi 900 spin.

Jika dua medan sama, skornya sifar, iaitu nilai terbaik. Semakin berbeza, skornya semakin negatif. Dengan formula h tadi, setiap sumbangan menjadi log kosinus bagi beza x.

Mari lihat data sebenar daripada checkpoint E1, untuk bank dan money. Tiga spin pertama memberi sumbangan yang sangat kecil, semuanya negatif.

Satu spin hampir tidak bermakna sendirian. Tetapi bila semua 900 dijumlah, skor menjadi negatif 0.119. Carta ini menunjukkan jumlah terkumpul dari spin pertama hingga spin ke-900.

Sekarang kiraan konfigurasi. 900 spin mempunyai dua kuasa 900 keadaan. Nombor itu bukan bilangan perkataan, dan bukan bilangan makna. Model ini menyimpan 149,459 perkataan. Setiap satu diwakili oleh 900 nombor h.

Kerana spinnya bebas, taburan E1 ringkas. Idea dua lembah untuk bank, dengan coupling yang kaya, belum ada dalam E1. Itu masih kekuatan yang ingin kita capai melalui IB2.

Untuk mencari jawapan, guru Word2Vec tidak diperlukan lagi. Kita simpan medan h sahaja, kemudian kira skor terus daripadanya. Guru digunakan semasa membina, dan tidak digunakan semasa inferens.

### S1103 · E1 dan E1-D Wide (43:05)

E1 mendapat 0.18106 dengan 21 hit. Sepuluh jawapan teratas sama tepat dengan gabungan guru untuk semua 60 anchor. Penukaran ini mengekalkan ranking.

Kami juga menyemak satu pasangan melalui THRML. Nilai tepat untuk bank dan money ialah negatif 0.119. Anggaran daripada sampel ialah negatif 0.117, dalam lingkungan ralatnya.

Jadi pada tahap ini, E1 ialah Word2Vec dalam bahasa tenaga. Ia belum belajar apa-apa yang baharu. Langkah seterusnya mengubah medan itu secara langsung.

E1-D menggunakan satu petunjuk daripada teks. Perkataan yang boleh saling menggantikan biasanya muncul dalam konteks yang serupa. Wide bermaksud kami melihat dua perkataan di kiri dan dua di kanan.

Persamaan konteks itu membentuk taburan sasaran q. Model pula menghasilkan taburan p daripada skor S. Objektifnya mengecilkan KL, iaitu jarak antara q dan p.

Gradientnya ringkas. Tanh h ialah purata spin. Gradient membandingkan purata spin bagi titik tengah dua perkataan, dengan purata spin perkataan itu sendiri.

Contoh: h ialah 0.2, g ialah 0.6. Gradientnya kira-kira tambah 0.091. Positif, jadi menaikkan h akan merapatkan dua perkataan itu. Lean mengesahkan formula terbitan ini.

### S1104 · E1-D: hasil (44:46)

Hasilnya. Versi utama yang dibekukan mendapat 0.1746, dan gagal. Versi Wide, yang didaftarkan sebagai exploratory, mendapat 0.182725 dengan 22 hit. Secara nominal, itu sedikit di atas Word2Vec.

Bezanya hanya 0.0012. Selang keyakinannya dari negatif 0.009 hingga positif 0.010. Sifar berada hampir di tengah. Jadi ini tidak membuktikan Wide lebih baik.

Ada satu lagi kawalan. Versi yang menggunakan jarak kuasa dua biasa, tanpa formula Ising, mendapat markah yang sama. Jadi tiada bukti bahawa formula Ising sendiri memberi kelebihan ranking.

Kami juga cuba melatih lebih lama dan menambah calon.

Kedua-duanya menurunkan markah. Tetapi satu diagnostik berguna muncul. Dalam senarai 128 calon yang pelbagai, 42 daripada 60 anchor sebenarnya mempunyai sinonim.

Maksudnya jawapan sudah ada dalam tangan model. Masalahnya ialah susunan. Itu membawa kepada E1-R, dengan R untuk rank.

### S1105 · Teknikal 5: E1-R (46:08)

E1-R perlukan contoh sinonim, tetapi tanpa melihat kamus ujian. Jadi ia membina contoh sendiri daripada teks. Kami panggil ia pseudo-positive.

Caranya, cari bingkai: perkataan di kiri dan di kanan, dengan tempat kosong di tengah. Dua perkataan yang mengisi sekurang-kurangnya dua bingkai yang sama mungkin boleh saling menggantikan.

Kaedah ini memberi 35,356 contoh latihan. Tetapi ia tidak sempurna. Bila diulang pada bahagian teks lain, hanya 34.9 peratus contoh positif yang sama. Antonym dan nama khas pun boleh masuk.

Objektifnya listwise. Untuk setiap perkataan, ambil satu senarai calon. Skor jawapan positif mesti mengatasi semua calon lain, dengan sedikit jarak keselamatan yang dipanggil margin.

Hasilnya 0.191243, naik daripada 0.182725. Itu point estimate yang lebih tinggi. Tetapi bilangan hit turun dari 22 kepada 20. Jawapan betul secara purata naik ke atas, tetapi dua anchor kurang mendapat jawapan.

Selang keyakinan untuk kenaikan itu sangat lebar, dari negatif 0.041 hingga positif 0.070. Dengan hanya 60 anchor, beberapa perkataan sahaja boleh mengubah cerita.

Jadi ayat yang betul ialah begini. Pada panel pembangunan yang digunakan semula, E1-R mendapat 0.191 berbanding 0.182 untuk Word2Vec. Kelebihan itu belum disahkan pada ujian bebas.

### S1106 · Teknikal 5: label lexical (47:58)

E1-L mencuba label sebenar, daripada data penggantian perkataan oleh manusia: 1,896 anchor dan 5,219 pasangan positif. Semua perkataan panel ujian dikecualikan terlebih dahulu.

Kami tambah satu kawalan penting: shuffled labels. Labelnya dikocok supaya pasangan menjadi salah. Kalau model dengan label rosak pun naik, kenaikan itu bukan datang daripada makna.

Pada panel lama, label betul mendapat 0.1907. Label rosak mendapat 0.1938. Label rosak lebih tinggi! Ini tanda jelas yang perbezaan sekecil itu pada panel 60 anchor boleh berlaku secara kebetulan.

Ujian susulan melonggarkan had perubahan. Label betul sedikit lebih baik pada validation baharu, tetapi selang keyakinannya masih merentas sifar. Run itu tidak dimajukan.

Run paling baharu menggunakan jauh lebih banyak label: 104,066 pasangan daripada Wiktionary, kira-kira 20 kali ganda. WordNet kekal untuk ujian sahaja.

Seed terpilih mendapat 0.2008 dengan 22 hit, dan ketiga-tiga seed berada di atas E1-R. Kali ini label rosak tidak membantu langsung. Validation baharu pula naik dari 0.054 ke 0.062.

Tetapi selang keyakinan terhadap E1-R masih merentas sifar, dan kawalan quadratic memberi markah yang sama. Arahnya menggalakkan. Buktinya belum muktamad.

### S1107 · Contoh sebenar (49:43)

Mari lihat jawapan sebenar daripada fail ranking yang direkodkan, dan bukan contoh rekaan.

Shut dan nevertheless dijawab dengan baik oleh ketiga-tiga model. Untuk survive, Word2Vec memberi surviving, bentuk lain bagi perkataan yang sama. E1-R dan Wikilex memberi exist.

Mean pula berubah daripada counterintuitively kepada average. Teaching menunjukkan hadnya. Word2Vec memberi xaverius, satu nama khas. E1-R memberi studying. Itu berkaitan dengan sekolah, tetapi maksudnya berbeza.

Kita juga boleh melihat tenaga berubah untuk satu pasangan. Skor shut dan closed semakin dekat dengan sifar, iaitu semakin serasi, daripada E1 hingga Wikilex.

## Bab 12: Laluan ke chip dan kesimpulan

### S1201 · Teknikal 6: laluan ke chip (50:37)

Sejauh mana semua ini daripada chip? Bayangkan tiga tangga. Tangga pertama, pengiraan klasik. Formula, gradient dan ranking penuh sudah dikira tepat di sini.

Tangga kedua, simulator THRML. Untuk IB2, kami melatih 900 update dengan sampel. Untuk E1, kami hanya menyemak satu pasangan perkataan, dan belum menjalankan ranking penuh melalui sampel.

Tangga ketiga, chip sebenar. Kotaknya kelabu kerana tiada apa-apa pernah dijalankan di situ.

Apa yang sudah disemak ialah susun atur. 900 spin E1 boleh diletakkan dalam grid 30 kali 30, dengan jarak lima langkah, supaya tiada dua spin yang bersentuhan. Lean mengesahkan jarak itu untuk topology ideal.

Satu perkara yang perlu diakui. E1 tidak menggunakan coupling langsung, jadi ia belum memanfaatkan interaksi yang menjadi kekuatan chip. Dan spin yang tidak digunakan mesti benar-benar dapat didiamkan.

Banyak kerja juga masih pada host, iaitu komputer biasa di sebelah chip: menyimpan vocabulary, mengubah weight, mengira normalizer, dan menyusun ranking.

Jadi sebelum mendakwa apa-apa tentang Z1, kami perlukan jawapan backend untuk enam perkara ini. Kos tenaga dan kelajuan mesti diukur, bukan dianggar daripada simulator.

### S1202 · Tiga jenis bukti (52:08)

Sepanjang projek, kami menggunakan tiga jenis bukti, dan setiap satu menjawab soalan yang berbeza.

Lean membuktikan satu pernyataan matematik sentiasa benar. Ujian program menyemak kod kami mengira pernyataan itu dengan betul.

Hanya eksperimen boleh memberitahu sama ada model belajar makna. P10 contoh terbaik: lima teorem Lean lulus, tujuh fixture lulus, dan modelnya tetap gagal belajar.

Sebab itu setiap angka dalam video ini membawa label tempat ia dikira, saiz panelnya, dan fail asalnya.

### S1203 · Penutup (52:47)

Jadi, di mana kita sekarang? Ini perjalanan Word2Energy pada satu panel yang sama. Bermula hampir sifar, kemudian 0.121, 0.160, 0.181, 0.191, dan 0.201.

Ini kemajuan point estimate. Kelebihan terhadap Word2Vec belum terbukti, kerana selang keyakinan merentas sifar dan panelnya digunakan semula. Sasaran 0.5 masih jauh.

IB2 pula memberi kami cara mewakili suis makna, dan sampler yang boleh dipercayai dalam simulator. Ia belum menunjukkan kelebihan semantik.

Empat langkah seterusnya jelas. Satu ujian bebas. Latihan yang membezakan sinonim daripada perkataan yang hanya berkaitan. Mengembalikan coupling dan suis makna. Kemudian satu program kecil pada chip sebenar.

Mari kembali ke soalan asal. Komputer hari ini mendarab senarai nombor, dan ia melakukannya dengan sangat baik. Komputer probabilistic bekerja dengan spin, bias dan sambungan yang terhad.

Kami bertanya, bolehkah makna perkataan hidup dalam tenaga, supaya satu hari nanti ia boleh berjalan secara semula jadi pada mesin seperti itu, tanpa memaksa matrix yang padat masuk ke graf yang jarang?

Jawapan setakat ini: representasi tenaga boleh menyimpan maklumat Word2Vec, dan boleh dilatih secara terus. Sama ada ia lebih baik, atau lebih jimat pada chip, masih soalan terbuka.

Setiap kegagalan, pembetulan dan angka dalam cerita ini ada rekodnya, supaya orang lain boleh menyemaknya. Terima kasih kerana menonton.
