# Ulasan Terra: Diagnostik D19 dan critic Opus

[Ukur] Semakan pada 29 November 2026, branch `sense-mechanism-gate`, HEAD `9e3c2aa`. D19 ialah diagnostik deskriptif pada PW-TRAIN. Bacaan beku memberikan jalur “seperti anchor tulen” bagi ketiga-tiga strata, dengan median R 1.48/.94/1.11. Run D19, sintetik, critic, keputusan R4 dan P18 yang diminta tersedia dalam MLflow tempatan. [Protokol D19](SENSE_MECHANISM_GATE_PROTOCOL.md) · [Keputusan dan pindaan critic](ISING_B_RESULTS.md) · [Critic Opus](D19_CRITIC.md)

[Inferens] **Jalur itu belum boleh ditafsir sebagai ukuran ketulenan anchor dalam teks.** Aku setuju dengan tiga masalah yang dikenal pasti Opus: arah yang digunakan semula, pemilihan calon ekstrem, dan penyebut yang tidak stabil. D19 belum menetapkan sama ada anchor membantu IB2s pada R4.

## 1. Kritik pengukuran

[Ukur] Dalam `one_direction`, arah `d_A=P^A_0−P^A_1` dibina pada separuh artikel A. Calon paling tinggi dan rendah dipilih menggunakan arah itu. Pada B, profil dan titik tengah dikira daripada B, tetapi **arah yang sama `d_A`** digunakan untuk menilai calon terpilih. [Kod D19](../scripts/measure_anchor_contrast.py)

[Inferens] Pemisahan artikel menghalang pengulangan artikel yang sama antara A dan B dalam setiap split. Calon yang profilnya stabil masih boleh dipilih kerana sejajar dengan hingar dalam `d_A`, dan penjajaran itu dibawa ke skor B kerana arah yang sama digunakan semula. Ini ialah kebergantungan pemilihan–penilaian bagi **arah**, bukan bukti bahawa artikel PW-EVAL atau label ujian bocor ke TRAIN. Tanda dan magnitud bias bagi setiap sasaran tidak diketahui.

[Ukur] D19 menggunakan nisbah dengan penyebut `⟨(B0−B1)/2,d_A⟩`. Aku mengesahkan dalam artifact D19 bahawa **27/45** sasaran random mempunyai R > 1. Opus melaporkan kawalan hingga −176, median ukuran ulangan arah sekitar .37–.40 untuk sasaran random, dan korelasi Spearman −.76 antara |R| dan rel. Artifak D19 juga mengesahkan korelasi R dengan AUC IB2s R4 **−.1095**, n=44, daripada skor R4 yang sudah dilog.

[Inferens] Penyebut yang kecil atau bertukar tanda boleh menghasilkan nisbah besar atau negatif. Median rel sekitar .4 menyokong kebimbangan tentang kebolehulangan arah, tetapi **tidak dengan sendirinya mengukur tepat 60% hingar bagi setiap sasaran**. R > 1 ialah nilai unjuran yang diukur, dan tidak mencukupi untuk mengenal pasti anchor lebih tulen atau sebab nilai ekstrem itu.

[Ukur] `R_w` dibina daripada **dua calon ekstrem terpilih**. Jalur suntikan pula menggunakan `r_inj` suntikan secara terus, termasuk apabila suntikan tidak terpilih. Dalam artifact, median kadar pemulihan pure bagi kebanyakan sel ialah .05–.28. Pengecualian pure1 70:30 ialah .85, berdasarkan **6/15** sasaran dengan liputan suntikan; pure1 90:10 hanya 5/15. Tiga strata mendapat label beku “seperti anchor tulen” mengikut jalur yang didaftarkan.

[Inferens] Perbandingan skor pasangan yang menang dengan skor suntikan tunggal yang tidak dipilih tidak menyamakan proses pemilihan. Bukti menyokong bahawa jalur itu boleh dipengaruhi reka bentuk dan tidak dikalibrasi untuk anggaran ketulenan pada pw3b. Ia belum mengukur berapa besar setiap sumber bias secara berasingan.

[Ukur] Critic melaporkan `does`, `york` dan `rather` berulang kali terpilih merentas sasaran dan kawalan. Dua puluh split D19 bertindih antara satu sama lain, jadi bilangan pilihan berulang bukan bilangan sampel bebas. Cue mengecualikan 30 token paling kerap. Label “generik” ialah tafsiran terhadap corak pemilihan, bukan pemeriksaan semantik muktamad bagi setiap perkataan.

[Inferens] Profil perkataan yang kuat atau tertumpu boleh menghasilkan unjuran besar bagi banyak arah, termasuk arah bising. Kemunculan perkataan sama pada kawalan melemahkan tafsiran bahawa setiap pemenang ialah anchor khusus sasaran. Ia tidak membuktikan bahawa setiap calon itu tiada hubungan dengan origin tertentu.

### R3 tiga hala post hoc

[Ukur] Kod critic membahagikan A mengikut artikel kepada A1 dan A2. Pemilihan dibuat pada A1, arah dinilai semula pada A2, dan profil calon serta penyebut penilaian menggunakan B. Median R3 yang dilaporkan ialah .39/.34/.45 mengikut strata. Ia menggunakan **lima split pertama** dan median per sasaran, sementara D19 asal menggunakan 20 split × dua arah dan purata. [Kod critic post hoc](../scripts/d19_critic_posthoc.py)

[Inferens] R3 mengurangkan masalah penggunaan semula hingar arah yang sama untuk pilih dan nilai. Ia masih nisbah dengan penyebut anggaran yang boleh menghampiri sifar atau negatif. Kelayakan calon ditetapkan daripada kiraan A dan B, artikel dan sasaran boleh berkongsi konteks, dan split berulang bertindih. Perubahan daripada R ke R3 juga menukar saiz sampel dan agregasi, jadi ia tidak mengasingkan magnitud satu jenis bias sahaja. Aku tidak menerima label R3 “setara p75” sebagai ukuran yang dikalibrasi, kerana suntikan belum menjalani skema R3 dan pemilihan pasangan yang sama.

### Null dan pengesanan G

[Ukur] Bagi setiap sasaran, kod mempermutasi label origin bagi semua window sasaran sebanyak 100 kali. Bagi setiap permutasi, ia mengulang pembentukan arah, pemilihan dan penilaian G. Ia **tidak** mempermutasi blok artikel. Kadar yang dilog ialah 21/45 random dan 0/9 kawalan di atas persentil ke-95 null masing-masing.

[Inferens] Mengulang pemilihan di bawah null mengambil kira pencarian calon ekstrem **di bawah mekanisme permutasi itu**. Kesahan p-nilai tetap memerlukan label origin boleh ditukar ganti merentas window bagi null yang hendak diuji. Artikel dan window bertindih boleh melanggar andaian ini. Arah kesilapan belum diukur. Oleh itu aku tidak mengesahkan dakwaan Opus bahawa pengesanan G sudah sah secara umum; ia ialah dapatan deskriptif bersyarat kepada null yang digunakan.

[Inferens] Kawalan 0/9 berguna sebagai semakan kecil, namun label kawalan dijana secara rawak dan belum menguji pengelompokan origin mengikut artikel. Sebagai ilustrasi, dengan sembilan ujian bebas yang benar-benar berkongsi kadar positif palsu sama, sifar kejadian masih membenarkan had atas satu hala 95% sekitar .28. Andaian itu sendiri perlu disahkan. Tiada pelarasan berbilang sasaran ditunjukkan untuk tuntutan pengesanan individu. Dengan 100 permutasi, resolusi p-value Monte Carlo adalah terhad.

## 2. Kritik hipotesis dan pilihan arah

[Ukur] P18 mempunyai verdict beku `gap_persists_frozen` dengan min Δ pure − mixed **+.4683**. Center tambahan mempunyai `κ=π=0` semasa latihan P18. Nilai R3 berbanding IB2s − B2 pada R4 yang dilaporkan critic ialah sekitar **+.03**, post hoc, berdasarkan 44 sasaran yang tersedia. P17/P18 menggunakan data sintetik yang direka untuk perkongsian profil sense.

[Inferens] P18 menunjukkan jurang itu boleh muncul tanpa selector center tambahan yang dilatih pada resipi sintetik tersebut. Ia konsisten dengan kontras marginal, tetapi pembekuan juga mengubah gradient dan clipping. Ia tidak membuktikan kontras sebagai mediator dalam teks.

[Inferens] D19 mengukur profil cue dan hubungan pemerhatian dengan skor R4 yang telah tersedia. Ia belum mengukur sama ada IB2s **menggunakan** calon terpilih. Korelasi R = −.11 dengan AUC ialah hasil ukuran yang bermasalah dan tidak boleh menjadi penolakan kuat terhadap hipotesis anchor. Statistik R3 juga masih bising dan belum dikalibrasi. Pada masa sama, dapatan sedia ada belum memberi bukti positif bahawa anchor menerangkan R4.

[Inferens] Pesaing Opus, iaitu **keterpisahan konteks origin yang membantu kedua-dua model**, munasabah. Dapatan deskriptif G dan AUC yang bergerak bersama menyokongnya sebagai calon, tetapi korelasi yang telah dilihat, perbezaan prevalens dan kesukaran sasaran, serta bias ukuran belum menjadikannya lebih mungkin secara terukur daripada hipotesis anchor. Perbandingan IB2s − B2 berguna sebagai ukuran relatif, namun anchor yang turut membantu B2 atau noise pada beza dua skor juga boleh menghasilkan hubungan kecil.

### D19b berbanding intervensi

[Inferens] D19b tiga hala berbaloi sebagai **pembaikan ukuran dan kalibrasi**, dengan status eksploratori pada 45 sasaran yang sama. Skor R3 dan korelasi IB2s − B2 telah dilihat pada data itu. Pendaftaran aturan baharu selepas melihatnya tidak menjadikan hubungan tersebut ujian buta. Pengesahan hubungan per-sasaran memerlukan sasaran atau korpus bebas yang belum digunakan untuk memilih reka bentuk, serta aturan analisis yang dibekukan dahulu.

[Inferens] Suntikan D19b perlu melalui keseluruhan pemilihan pasangan dan penilaian yang sama seperti calon sebenar. Lapor kebolehpulihan, kadar liputan dan ketidakpastian berasingan bagi setiap strata. Tiga peranan artikel perlu dipisahkan untuk pilihan, arah dan penilaian. Kriteria bagi kontras atau penyebut lemah mesti dibekukan, dan kadar sasaran yang dikecualikan dilaporkan. Median boleh mengurangkan pengaruh outlier, tetapi ia tidak membuang pemilihan bias atau menyelesaikan penyebut hampir sifar.

[Inferens] Ujian null perlu menyatakan hipotesis dan unit pertukaran terlebih dahulu. Contohnya, permutasi dalam artikel yang mengekalkan bilangan origin dalam artikel hanya sah jika window yang berkenaan boleh ditukar ganti secara bersyarat. Artikel dengan satu origin sahaja mungkin tidak mempunyai permutasi yang bermakna. Semak juga pertindihan window dan lapor jumlah permutasi efektif. Kawalan label berkelompok mengikut artikel memberi semakan tambahan, bukannya jaminan automatik kesahan null.

[Inferens] Intervensi PW-TRAIN boleh memberi bukti sebab-akibat yang lebih terus, tetapi calon D19 semasa didominasi profil ekstrem dan belum disahkan sebagai anchor. Membuang atau meneutralkan center tersebut boleh serentak mengubah jumlah data, identiti center, kekerapan cue dan keadaan optimizer. Sebarang reka bentuk perlu menetapkan calon daripada data bebas intervensi, mengekalkan bajet dan pendedahan sasaran, menyediakan kawalan sham dan center generik yang dipadankan frekuensi, serta membandingkan IB2s dan B2 berpasangan dengan beberapa seed. Kejatuhan IB sahaja menyokong kesan intervensi terhadap IB pada tugas itu, tetapi tidak dengan sendirinya membuktikan pemindahan melalui kontras marginal. Intervensi ini memerlukan latihan dan belum dijalankan.

## 3. Lean dan semakan teknikal

[Lean] Dari root projek, `cd theory && lake env lean D19Critic.lean` selesai exit **0**, menggunakan import khusus yang tersedia. Aku turut menyalurkan source yang sama ke `lake env lean --stdin` dengan `#print axioms` bagi `WordEnergy.D19Critic.r_mixture`, `abs_R_le_one_of_mixtures` dan `r_den_zero`. Probe selesai exit **0** dan setiap theorem melaporkan `[propext, Classical.choice, Quot.sound]`. [Fail Lean](../theory/D19Critic.lean)

[Lean] Dengan functional linear dan penyebut tidak sifar, campuran tepat `p·P0+(1−p)·P1` mempunyai `r=2p−1`. Jika kedua-dua calon merupakan campuran tepat dengan p dalam [0,1], maka |R|≤1. Ini menyokong bacaan bahawa nilai di luar julat melanggar **andaian campuran tepat bagi profil yang dinilai**. Ia tidak mengenal pasti sebab statistik, ketulenan populasi atau mekanisme model. Lean mentakrif pembahagian sifar sebagai 0 dalam theorem berkenaan, sedangkan Python mengembalikan NaN apabila penyebut tepat sifar.

[Ukur] `.venv/Scripts/python.exe -m unittest tests.test_anchor_contrast` lulus **5 ujian**, exit 0. Ujian merangkumi identiti pada fixture, pemisahan artikel dan pembuangan window suntikan. Aku tidak menjalankan semula D19 atau analisis post hoc ke atas data TRAIN mentah.

## 4. Persetujuan dan percanggahan dengan critic Opus

[Inferens] Aku setuju bahawa arah dikongsi membolehkan pemilihan hingar berterusan ke penilaian, perbandingan suntikan tidak setara dengan statistik pasangan terpilih, dan hubungan anchor dengan R4 masih tidak dapat diputuskan. Aku juga setuju bahawa pembaikan ukuran perlu mendahului tafsiran kuantitatif R sebagai ketulenan.

[Inferens] Aku tidak menyifatkan G sebagai sah tanpa syarat pertukaran label mengikut struktur artikel. Aku juga tidak menyifatkan R3 sebagai bebas daripada semua bias atau sudah “setara p75”, dan tidak menganggap rel .4 membuktikan pecahan hingar tepat bagi setiap sasaran. Pengulangan perkataan generik ialah amaran tentang pemilihan, bukan bukti muktamad bahawa semua calon tidak relevan.

[Inferens] Cadangan P17 aku sebelum ini menekankan pilih/nilai mengikut artikel tetapi tidak menetapkan pemisahan **ketiga** bagi arah atau kalibrasi statistik pasangan yang dipilih. D19 menunjukkan bahawa cadangan itu belum cukup untuk tujuan ketulenan.

[Inferens] Astra GPT-6.2 medium menyemak secara terhad statistik arah, R3 dan null melalui kod serta nota critic. Terra menyemak sumber, artifact dan Lean, serta bertanggungjawab terhadap laporan ini. Semakan ini tidak membuka PW-EVAL, SemCor atau holdout, tidak menggunakan cloud dan tidak melatih model.

## 5. Satu tindakan seterusnya yang terhad

[Inferens] **Pradaftar satu D19b sebagai kajian kalibrasi PW-TRAIN**, menggunakan pemisahan artikel tiga hala, suntikan yang melalui keseluruhan prosedur pemilihan, null yang menyatakan dan menguji andaian pertukaran dalam artikel, serta aturan bagi penyebut lemah dan liputan. Bekukan penilaian prestasi ukuran pada kawalan dan simulasi yang dipadankan dahulu. Tandakan setiap hubungan dengan keputusan R4 sedia ada sebagai eksploratori sehingga disahkan pada sasaran bebas.

## Alternatif penyelidikan: belajar daripada skip-gram dan multi-sense embedding

[Inferens] Side agent mencadangkan supaya kita melihat cara word2vec belajar daripada jiran dan membandingkannya dengan selector Ising. Ini ialah **satu alternatif penyelidikan**, dan belum menjadi eksperimen yang dijalankan atau pindaan pada D19b.

[Ukur] Skip-gram melatih representasi perkataan menggunakan pasangan center–context yang muncul dalam window teks. Dalam versi negative sampling, model membezakan pasangan yang diperhatikan daripada sampel yang dicabut daripada taburan noise. Sampel noise boleh juga menjadi jiran yang sah dalam konteks lain. Word2vec lazimnya mempunyai parameter vektor input dan context yang berasingan. [Mikolov et al., 2013](https://arxiv.org/abs/1310.4546)

[Inferens] Gambaran satu vektor yang “mencampurkan” beberapa penggunaan ialah intuisi yang berguna. Kedudukan tepatnya tidak semestinya purata aritmetik atau berada di tengah dua makna. Latihan tanpa pecahan sense secara eksplisit juga belum menjamin ruang vektor bebas daripada kesukaran pengoptimuman.

[Ukur] MSSG menggunakan representasi sense berbilang dan konteks untuk memilih sense. NP-MSSG membolehkan bilangan sense berbeza. AdaGram menggunakan model Bayesian dan inferens untuk mempelajari bilangan representasi yang sesuai. Kedua-duanya memberi idea tentang **bagaimana konteks membahagikan kemas kini latihan**. [Neelakantan et al., 2014](https://aclanthology.org/D14-1113/) · [Bartunov et al., 2016](https://proceedings.mlr.press/v51/bartunov16.html)

[Ukur] Model IB kita **sudah menggunakan konteks untuk meneka cue yang disorok**. Posterior selector dikira daripada cue lain dan objective sedia ada menggunakan leave-one-out cross-entropy. Ini sebabnya cadangan “gunakan konteks, pilih sense dan teka jiran” sahaja belum menjadi perubahan pada latihan IB. [Pelaksanaan selector](../word_energy/ising_selector_b.py) · [Pelan research, model B](RESEARCH_SUPPORT_PLAN.md)

[Inferens] **Cadangan alternatif yang boleh dipradaftar:** kekalkan parameter dan selector Ising IB2, kemudian uji cara membahagi kemas kini antara dua komponen. Untuk setiap window, sorok satu cue dan hitung posterior selector daripada cue lain. Satu arm menggunakan posterior sebagai pemberat **soft** bagi kedua-dua komponen. Satu lagi menggunakan **hard assignment**, iaitu hanya komponen dengan posterior tertinggi menerima tanggungjawab. Ini mengambil inspirasi daripada MSSG untuk menguji pengkhususan mengikut konteks.

[Inferens] Untuk membandingkan hard dan soft secara adil, kedua-dua arm perlu menggunakan **surrogate objective yang sama**, dengan tanggungjawab posterior dihitung menggunakan parameter semasa dan dibekukan semasa langkah gradient. Contoh surrogate ialah `−Σ_h q_h [log ρ_w(h)+log pθ(c|w,h)]`. Dalam arm soft, `q_h` ialah posterior daripada cue lain. Dalam arm hard, `q_h` ialah one-hot pada posterior terbesar. Init, data, pemecah seri dan optimizer dibekukan sama. Surrogate soft ini juga perlu dibandingkan dengan **objective leave-one-out asal**, kerana menghentikan gradient melalui posterior mengubah latihan.

[Inferens] Ujian kecil pertama boleh menggunakan generator P17 `mixed` dan `pure`, seed generator serta latihan berpasangan, dengan resipi optimizer dan bajet yang diisytiharkan. Bandingkan IB2 asal, surrogate soft dan surrogate hard, serta IB1 sebagai baseline. Pilih checkpoint menggunakan TRAIN sahaja. Lapor AUC sense pada data sintetik, penggunaan setiap komponen dan component collapse, held-out-cue CE serta masa dan kos pengiraan. Label sense sintetik digunakan untuk evaluasi sahaja.

[Inferens] Jika hard assignment meningkatkan AUC `mixed` secara konsisten berbanding surrogate soft tanpa kehilangan signal pada `pure`, itu menyokong ujian lanjutan tentang cara kredit diagihkan. Jika hasil kedua-duanya serupa, kesan hard assignment tidak disokong pada tetapan itu. Hard assignment juga boleh menyebabkan satu komponen menguasai semua contoh. Keputusan positif belum mengenal pasti mekanisme dalaman atau menjamin prestasi teks sebenar.

[Inferens] P17 menunjukkan anchor tulen dan campuran menghasilkan prestasi berbeza **dalam resipi dan generator yang diuji**. Ia tidak membuktikan semua model Ising memerlukan anchor, dan R4 menunjukkan IB dari kosong boleh memisahkan pseudoword di atas null. D19 belum menentukan sama ada anchor menerangkan R4.

[Inferens] Model kontekstual seperti BERT membina representasi token berdasarkan konteks, sementara IB kita menggunakan selector dan emisi berasaskan Ising. Kualiti pemisahan makna bergantung pada model, konteks dan evaluasi. Pelaksanaan P10–P18 ialah pengiraan klasik; pemetaan graf, normalisasi, latihan, inferens dan kos sebenar pada cip thermodynamic masih perlu disahkan secara berasingan. [BERT, Devlin et al.](https://arxiv.org/abs/1810.04805)

[Inferens] Astra GPT-6.2 medium menyemak tafsiran word2vec dan multi-sense serta mencadangkan ujian **hard berbanding soft assignment**. Semakan kod menunjukkan teka cue tersorok dengan posterior selector sudah ada dalam objective asal, jadi cadangan ini menguji cara membahagi tanggungjawab secara khusus. Tiada latihan atau perubahan pada spec beku dibuat bagi cadangan ini.
