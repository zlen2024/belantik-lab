# Ulasan Terra: Pindaan 16 H_shared

[Ukur] Semakan 29 November 2026 pada branch `sense-mechanism-gate`, HEAD `1cccba6`. Verdict beku MLflow `2e4812f06884497bbcd07c72eec0d74d` ialah **`h_shared_supported`**. Independent gagal gate 5/5 generator dan shared lulus 5/5. Min perbezaan shared − independent ialah **+.40473 AUC**. Critic Opus disimpan sebagai run `d5ecac5da2d9420fa60707f3d510bb9c`. Eksperimen ialah rujukan klasik, dengan satu latihan CPU tempatan dan 59 latihan CPU Modal. [Protokol §16](SENSE_MECHANISM_GATE_PROTOCOL.md) · [Keputusan dan erratum](ISING_B_RESULTS.md) · [Critic Opus](ISING_B_P16_CRITIC.md)

## 1. Kritik eksperimen

[Ukur] **Percanggahan spec.** Formula beku `(10 + j//2, j%2)` bagi `j=0..39` dan kod kedua-duanya berkongsi setiap sense center 10–29 sekali. Ini termasuk center 20–29 dengan prevalens 90:10. Prosa §16.1 pula menyatakan hanya center 50:50 dikongsi, dua salinan setiap sense, dan 90:10 dijadikan kawalan. Ujian fixture mengikut formula. [Generator](../scripts/run_ising_b_shared.py) · [Ujian](../tests/test_ising_b_shared.py)

[Inferens] Semakan aturan keputusan pada 50:50 menyokong verdict berdaftar **untuk reka bentuk yang dilaksanakan**. Ia bukan pelaksanaan tanpa ambiguiti bagi keseluruhan spec kerana prosa dan formula sama-sama dibekukan. Kumpulan 90:10 telah menerima intervensi dan tidak boleh menjadi kawalan tidak dikongsi. Memandangkan reka bentuk prosa memberi dua anchor bagi setiap sense 50:50 dan reka bentuk run memberi satu, angka run asal juga tidak mengukur secara langsung reka bentuk prosa. Anggaran post hoc `shared50` membantu mengisi jurang itu, dengan status eksploratori.

[Ukur] Pendedahan yang **dijangka**, bukan jumlah sense yang sentiasa tepat dalam setiap sampel rawak, ialah 300 + 600 = 900 window TRAIN bagi sense 50:50, sekitar 3× keadaan independent. Bagi minoriti 90:10 ialah 60 + 600 = 660, sekitar 11×. Center asal 0–29 dan window penilaiannya dipadankan antara keadaan. Kod tidak menyalin window EVAL ke TRAIN. Run keputusan merekodkan 60 nama latihan unik. Aku semak 60 SHA-256 checkpoint yang dilog selepas pengambilan, dan kesemuanya sepadan.

[Ukur] **Modal Volume dan detached.** Kod memuat naik hanya array synthetic TRAIN `center` dan `cues`, mengira SHA-256 pada byte int64, dan container menyemak semula selepas bacaan int16 yang ditukar kembali ke int64. Fungsi detached menulis checkpoint NPZ dan metadata JSON bernama mengikut job, kemudian memanggil `vol.commit()`. Collector membaca kedua-duanya dan mencatat hasil ke MLflow tempatan. Kesetaraan laptop–Modal pada satu job merekodkan beza loss **3.22e−12**, AUC **0** dan maksimum beza parameter **5.83e−10**. Laluan kesetaraan itu menggunakan argumen terus, sementara latihan detached menggunakan Volume. Kedua-duanya memanggil `train_core` yang sama. [Kod pengangkutan](../scripts/modal_p16.py) · [Teras latihan](../word_energy/shared_topics_training.py)

[Inferens] Bukti tempatan menyokong integriti input dan konsistensi hasil yang diterima. Hash checkpoint hanya dikira semasa ia disimpan semula di laptop, jadi ia tidak mengesahkan bit checkpoint hujung ke hujung dari container. Kesetaraan satu job juga tidak menguji secara langsung semua job, kedua-dua arm atau laluan Volume. Nama fail output tidak memasukkan hash input atau ID cubaan. Collector menerima fail NPZ dan JSON yang sudah ada, tanpa manifest hash daripada worker. Oleh itu output lama, pasangan fail tidak sepadan selepas retry, atau gangguan separa ialah risiko untuk penggunaan semula Volume. Tidak ada bukti bahawa itu telah berlaku dalam run ini. Critic turut melaporkan semakan CE semua checkpoint mengikut keadaan dan konsisten dengan log, yang mengurangkan kebimbangan salah label tetapi bukan bukti identiti byte pengangkutan.

[Ukur] **Post hoc.** Critic menggunakan tiga generator segar × tiga seed latihan. `shared50` mendapat .988, `relabel50` .620, dan `base30` .650. Kod diagnostik menggunakan window cue TRAIN sama bagi `shared50` dan `relabel50`, tetapi mengubah center bagi window tambahan. `base30` menggunakan hanya window 30 center asal. Ringkasan dan kod diagnostik tersedia dalam artifact critic MLflow, sementara semakan ini tidak menjalankan semula latihan tersebut.

[Inferens] Perbandingan `shared50`–`relabel50` melemahkan penjelasan bahawa **menambah bilangan window bagi setiap sense sahaja sudah cukup** pada setup ini. Namun relabel juga mengosongkan 40 center tambahan dan menumpukan kemas kini pada center sasaran. Bilangan center aktif, kekerapan setiap medan center menerima gradient dan pengelompokan bercampur serentak dengan kehadiran anchor. `base30` mempunyai bilangan topik sama tetapi lebih sedikit window, sedangkan kedua-duanya menggunakan bilangan update tetap. Oleh itu dua kawalan ini belum mengasingkan sumbangan bilangan topik, kekerapan parameter dan pengoptimuman secara lengkap. Kesimpulan yang selamat ialah **jumlah pendedahan sahaja dan bilangan topik sahaja, dalam kawalan yang diuji, tidak cukup menerangkan jurang**.

[Inferens] Penurunan AUC 90:10 dalam `shared50` berbanding independent melemahkan idea bahawa bantuan shared semestinya memperbaiki semua center. Perubahan code cue global masih boleh khusus kepada cue yang dikongsi. CE yang hampir sama antara `shared50` dan `relabel50` tidak membuktikan geometri code sama.

## 2. Kritik hipotesis dan implikasi R4

[Inferens] **Anchor satu-sense ialah hipotesis mekanisme yang munasabah**, kerana data berlabel center satu-sense berkaitan rapat dengan sense sasaran dan kontras post hoc besar. Bukti itu belum menunjukkan mekanisme dalaman tertentu atau keperluan ketulenan penuh. Calon pesaing termasuk jumlah center aktif, kekerapan update parameter center, perubahan geometri cue global, dan pengelompokan window mengikut center.

[Ukur] Model IB2 memperuntukkan `a`, `κ` dan `π` bagi **setiap** center, termasuk center yang satu-sense dalam generator. Medan komponennya ialah `a±κ`. Tiada sekatan dalam model yang memaksa center itu diterangkan oleh `a` sahaja atau yang menetapkan κ=0. [Parameter selector](../word_energy/ising_selector_b.py)

[Inferens] Untuk membezakan hipotesis ketulenan, bandingkan anchor tulen dengan center tambahan yang mempunyai campuran seimbang dua sense, sambil mengekalkan jumlah center aktif, jumlah window dan ukuran setiap center, multiset cue, pendedahan setiap sense, init dan jadual batch. Jika jurang berterusan, ketulenan **atau pengelompokan** center menyumbang pada pendedahan itu. Jika jurang hilang, anchor tulen tidak diperlukan pada tetapan itu. Kedua-dua hasil masih memerlukan ukuran lanjut untuk menetapkan sama ada pemindahan melalui geometri cue global menjadi mediator. Trend monoton apabila ketulenan berubah ialah ramalan untuk diuji, bukannya jaminan.

[Ukur] **R4 pw3b.** Pembina V3b menetapkan pemetaan token `b → a`, kemudian `merged_windows` melakukan penggantian pada setiap token sebelum memilih center dan cue. Semua kejadian b yang dipetakan menjadi a. Center a menggabungkan kedua-dua origin, dan b tidak kekal sebagai center aktif berasingan dalam korpus yang digabungkan. Subsampling PW-TRAIN berlaku selepas pembinaan window tersebut. Semakan ini dibuat daripada kod sahaja, tanpa membuka PW-EVAL. [Pilihan V3b](../scripts/validate_pseudoword_v3b.py) · [Penggabungan token](../scripts/build_pseudoword_fixture.py) · [Pembinaan PW-TRAIN](../scripts/build_pseudoword_training_windows.py)

[Inferens] Oleh itu, penjelasan Opus bahawa kedua-dua perkataan komponen pseudoword itu sendiri kekal sebagai anchor satu-sense berasingan tidak mengikuti pembinaan pw3b. Center lain mungkin mempunyai profil cue yang bertindih dengan satu origin, tetapi kewujudan, kekerapan dan ketulenannya belum diukur. P16 belum membuktikan mekanisme R4.

[Inferens] P16 menguatkan bukti bahawa resipi Ising dari kosong boleh memisahkan sense dalam satu keluarga sintetik apabila struktur perkongsian diberikan. Ia mengehadkan kesimpulan negatif P10–P14 kepada generator dan resipi yang diuji. Ia tidak membuktikan generator ialah satu-satunya punca kegagalan dahulu, atau bahawa perkongsian diperlukan secara umum. R4 menggunakan tugas dan gate berbeza.

## 3. Lean dan semakan teknikal

[Lean] Dari root projek, `cd theory && lake env lean IsingBP16Critic.lean` memberikan exit 0. Aku menjalankan probe source yang sama dengan `#print axioms`, juga exit 0. `run_map_one_copy_per_sense` dan `run_map_hits_9010` melaporkan `[propext, Classical.choice, Quot.sound]`. `observed_verdict` melaporkan `[propext]`. Yang pertama memformalkan pemetaan bagi indeks 0–39, dan yang terakhir menyemak aturan yang ditranskripsikan dengan nilai AUC yang dibundarkan. [Bukti Lean](../theory/IsingBP16Critic.lean)

[Inferens] Proof menyemak pernyataan dan angka yang dienkodkan. Hubungannya dengan Python disemak melalui bacaan kod dan fixture, sementara AUC, pengangkutan serta mekanisme tidak dibuktikan oleh Lean.

[Ukur] `.venv/Scripts/python.exe -m unittest tests.test_ising_b_shared` lulus **7 ujian**, exit 0, dengan satu deprecation warning Optax. Skill Modal tempatan dan CLI masing-masing versi 1.6.4. Tiada sambungan cloud atau latihan baharu dibuat dalam semakan ini.

## 4. Persetujuan dan percanggahan dengan Opus

[Inferens] Aku setuju dengan pembetulan pemetaan 90:10, pembetulan pendedahan dan pembahagian 1 tempatan/59 Modal. Aku setuju verdict menurut aturan beku kekal, dan penjelasan berasaskan penambahan data semata-mata dilemahkan oleh `relabel50`.

[Inferens] Aku tidak setuju bahawa center satu-sense **mesti** diterangkan oleh `a` sahaja, bahawa kualiti code global telah ditolak sebagai mekanisme, atau bahawa pengacau bilangan topik telah ditolak secara umum. Kiraan lima generator dan jurang yang besar memberikan bukti kuat dalam keluarga yang diuji, tetapi tidak membuktikan tiada isu kuasa untuk kesan kecil atau generalisasi ke data lain. Aku juga membetulkan tafsiran literal bahawa kedua-dua perkataan komponen R4 kekal sebagai anchor.

## 5. Sub-semakan Astra

[Inferens] Astra GPT-6.2 medium menyemak secara terhad mekanisme anchor dan kod penggabungan pseudoword. Penemuan tentang κ/π pada center satu-sense, center aktif dalam `relabel50`, serta pemetaan b → a telah disemak pada kod dan disepadukan dalam laporan ini. Astra tidak menjalankan latihan atau membuka data penilaian. Tafsiran akhir ialah tanggungjawab Terra.

## 6. Satu tindakan seterusnya yang terhad

[Inferens] **Pradaftar satu perbandingan sintetik berpasangan anchor tulen versus anchor campuran seimbang**, dengan window TRAIN yang sama diagihkan semula antara pasangan center tambahan, setiap center kekal aktif dengan bilangan window sama, dan jumlah pendedahan setiap sense, generator, init serta bajet dipadankan. Bekukan perbezaan AUC 50:50 sebagai ukuran utama dan generator bebas sebagai unit analisis. Ini menguji peranan ketulenan pengelompokan tanpa mengubah verdict P16.
