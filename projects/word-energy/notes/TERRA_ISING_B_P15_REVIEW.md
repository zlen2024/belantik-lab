# Ulasan Terra: Pindaan 15 R4 pseudoword

[Ukur] Semakan pada 28 November 2026. Branch `sense-mechanism-gate`, HEAD `7e5c50e`. Verdict beku MLflow `480712b031e54215bdc4f35ef5ac3bce` ialah **`transfer_not_specific`**. G, T1 dan T2 lulus mengikut aturan yang didaftarkan. T3 gagal kerana M0 juga lulus primary. Keputusan ini menggunakan rujukan klasik CPU pada PW-EVAL pembangunan. [Protokol §15](SENSE_MECHANISM_GATE_PROTOCOL.md) · [Keputusan dan pindaan selepas critic](ISING_B_RESULTS.md) · [Critic Opus](ISING_B_P15_CRITIC.md)

## 1. Kritik eksperimen

[Ukur] Aku membaca `results.json` run keputusan melalui MLflow tempatan. Bagi 15 sasaran 50:50, AUC makro B2/IB2d0/M0/R0/IB2s masing-masing .580/.569/.562/.556/.583. Kontras berpasangan IB2d0 − B2 = −.01085 dengan CI95 [−.02517, +.00563], IB2d0 − M0 = +.00729 [−.00879, +.02321], dan IB2d0 − IB2s = −.01349 [−.02248, −.00490]. Bootstrap mengambil semula **sasaran**, selepas meratakan tiga seed. T2 ialah had bawah bagi kontras pertama dan melepasi margin −.03.

[Inferens] T2 menyokong pernyataan noninferiority mengikut aturan beku dan bootstrap sasaran yang digunakan. Had bawahnya hanya .00483 di atas margin. Ketidakpastian ini tidak mencakupi variasi seed baharu, draw pseudoword baharu atau pertukaran korpus. Selang yang merangkumi sifar bagi IB2d0 − M0 tidak membuktikan kedua-dua kaedah setara.

[Ukur] **M0 dan split guru.** `teacher_targets` membina emisi dan prior dua komponen, kemudian `marginal_targets` membentuk satu sasaran setiap center: `m_w(c)=Σ_z ρ_B(z|w) p_B(c|w,z)`. Fit M0 menerima hanya marginal ini, bersama seed fit. Bagi marginal dan seed yang sama, dua dekomposisi guru memberi input fit yang sama sehingga ketepatan numerik. Init memindahkan `biases`, `internal`, `b` dan medan `a`, serta menggunakan draw κ rawak kecil dan π=0. [Kod sasaran dan init](../scripts/run_ising_b_r4.py)

[Inferens] M0 tidak menerima label komponen atau emisi setiap komponen sebagai sasaran berasingan. Namun marginal ialah campuran yang dibina daripada komponen dan prior guru. Ia masih boleh mengandungi struktur cue yang berkait dengan sense dan menyampaikan pengetahuan guru tentang korpus. M0 lulus menunjukkan **fit kepada emisi komponen secara eksplisit tidak diperlukan untuk melepasi primary dalam resipi ini**. Ia tidak mengasingkan semua pengaruh guru atau membuktikan IB2d0 mendapat manfaat khusus daripada split.

[Ukur] T3 menilai M0 terhadap null. Ia tidak menggunakan beza berpasangan IB2d0 − M0. Maklumat dalam `results.json` menyokong verdict beku dan juga menunjukkan kontras khusus itu mempunyai CI yang merentasi sifar. Terdapat 200 permutasi null dan 1,000 bootstrap sasaran menurut evaluator. Guru dan arm menggunakan set pasangan yang sama dalam kod. Semakan identiti evaluator membandingkan AUC makro B2 dan purata null dengan P9, ia bukan bukti bebas bahawa setiap pasangan atau seluruh aliran bootstrap adalah sama. [Evaluator R4](../scripts/run_ising_b_r4.py)

[Ukur] Ketiga-tiga kumpulan diminta dalam §15.4 **memang dikira dan disimpan** dalam artifact asal. Jadual awal nota keputusan tertinggal sel tersebut, dan pembetulan selepas critic telah merekodkannya. Untuk 70:30, terdapat 14 sasaran. IB2d0 − B2 ialah −.0222 [−.0504, −.00075] bagi bal dan −.0418 [−.0776, −.00792] bagi bb. Untuk 90:10 bb, terdapat 15 sasaran dan bezanya −.0165 [−.0337, −.00026]. Ini perbandingan deskriptif yang dipradaftar, bukan sebahagian gate 50:50.

[Inferens] Sel minoriti penting untuk melihat sama ada prestasi yang hampir dengan guru pada 50:50 bertahan apabila maksud tidak seimbang. Julatnya menunjukkan kehilangan yang mungkin lebih besar pada 70:30. Ia tidak mengubah verdict beku. Tafsiran arah dan ketepatan sel perlu mengambil kira bilangan sasaran kecil, beberapa kontras dan satu korpus pembangunan.

[Inferens] **Kuasa statistik.** Lima belas sasaran memberikan bukti awal, tetapi CI IB2d0 − M0 masih serasi dengan kelebihan kecil kedua-dua arah. Anggaran Opus MDE80 ≈ .023 ialah pengiraan pendekatan berdasarkan SD per-sasaran .032 dan andaian sasaran bebas serta variasi yang sama pada sampel baharu. Ia bukan had pasti yang menyingkirkan semua kesan ≥ .023, dan had atas CI bukan MDE. Tiga seed pada latihan dan satu draw pasangan tidak mencukupi untuk memastikan variasi seed bukan isu. Sasaran boleh berkongsi perkataan atau artikel, dan bootstrap sasaran tidak secara automatik mengukur variasi merentas artikel, korpus dan pasangan.

[Ukur] Kedua-dua IB2d0 dan IB2s menggunakan 6,000 update, tetapi IB2d0 turut menerima fit 6,000 langkah dan guru B2. Satu restart distill pada R4 telah ditetapkan sebelum run. Fit KL split .307–.317 berbanding .11–.12 pada R3 ialah objektif pada tugas dan vocab berbeza. CE PW-EVAL ialah 7.196 untuk IB2d0 dan 7.127 untuk IB2s. Dua belas checkpoint latihan yang dipautkan oleh run keputusan berstatus FINISHED dan hash SHA-256 masing-masing sepadan dengan `results.json`.

[Inferens] IB2s lebih tinggi daripada IB2d0 pada fixture dan interval sasaran ini. Bukti itu belum memisahkan sama ada perbezaan berpunca daripada teacher, fungsi distill, satu restart, initialization atau interaksi dengan jadual latihan. Nilai KL merentas dua dataset sahaja belum membuktikan sebabnya.

[Ukur] Kod latihan menggunakan teacher checkpoint dan PW-TRAIN. Evaluator menggunakan PW-EVAL dan label origin untuk pasangan, null dan skor selepas latihan. Bacaan kod dan ujian yang dibuat tidak menemui penggunaan PW-EVAL dalam fit atau pemilihan parameter. Audit ini tidak membuka SemCor atau holdout, dan tidak menjalankan latihan, tuning atau penilaian baharu pada PW-EVAL.

## 2. Kritik hipotesis

[Ukur] P10 IB dari kosong pada R3 gagal gate .747 dengan AUC .62–.66. Pada R4 pseudoword, IB2s dari kosong mendapat .583 dan lulus primary berbanding null. Kedua-dua ujian mempunyai dataset, sasaran dan kriteria kelulusan berbeza. R3 memerlukan sekurang-kurangnya separuh jurang oracle, sedangkan primary R4 menguji kelebihan terhadap null.

[Inferens] Oleh itu, kedua-dua keputusan tidak bercanggah. Kejayaan R4 menunjukkan resipi dari kosong boleh menghasilkan isyarat pemisahan penggunaan pseudoword pada tugas ini. Ia tidak membuktikan bahawa isyarat berasal sepenuhnya daripada satu ciri code tertentu, atau bahawa hasilnya mencapai piawaian R3.

[Ukur, post hoc] Critic membandingkan generator sintetik baharu pada seed data 4242 dan dua seed model. Dalam keadaan independent IB2s mendapat .619/.613, sementara keadaan shared .935/.968. Dalam shared, center tambahan berkongsi taburan topik secara tepat. Korpus sintetik mempunyai saiz yang sama antara dua keadaan menurut laporan critic.

[Inferens] **H_shared** ialah pesaing yang munasabah: perkongsian struktur cue merentas center boleh membantu code Ising belajar dari kosong. Ujian post hoc itu mempunyai satu draw generator dan hanya dua seed model. Ia juga mengubah topologi statistik data dan memberikan perkongsian yang lebih bersih daripada teks. Ia belum menetapkan bahawa perkongsian ialah penyebab kejayaan R4 atau satu-satunya penyebab kegagalan R3. Perbezaan saiz dataset, vocab, kesukaran, kriteria gate dan pengoptimuman juga calon penjelasan.

[Inferens] Dakwaan lama bahawa “IB tidak mempelajari code sendiri” perlu dihadkan kepada resipi dan hasil R3 tersebut. Dakwaan bahawa “Ising membaca pecahan guru” kekal sesuai sebagai kemungkinan yang disokong oleh P12 R3 dan kawalannya. Pada R4, prestasi IB2d0 hampir guru dan kawalan M0 serta IB2s turut melepasi null. Peranan unik pemindahan pecahan guru belum dikenal pasti oleh perbandingan itu.

## 3. Semakan Lean dan ujian

[Lean] Aku menyemak semula [IsingBP15Critic.lean](../theory/IsingBP15Critic.lean) dengan Lean 4.36.0 dan Mathlib pin projek. Dari root projek, `cd theory` diikuti `lake env lean IsingBP15Critic.lean` memberikan exit 0. Theorem `verdict_ignores_paired_specificity` membuktikan bahawa fungsi verdict yang ditranskripsikan tidak bergantung pada kontras berpasangan IB2d0 − M0 atau IB2s. `specific_advantage_not_sufficient` dan `transfer_with_m0_better` membina dua contoh balas kepada tafsiran T3 sebagai ujian berpasangan.

[Lean] Probe daripada source yang sama, disalurkan kepada `lake env lean --stdin` bersama `#print axioms` untuk tiga theorem tersebut, memberikan exit 0. Setiap theorem melaporkan `[propext, Classical.choice, Quot.sound]`. Bukti meliputi fungsi keputusan Lean yang ditranskripsikan. Aku membandingkan syaratnya dengan `primary` dan `decide` dalam Python secara manual. Lean tidak mengesahkan kod Python, AUC atau bootstrap.

[Ukur] `.venv/Scripts/python.exe -m unittest tests.test_ising_b_r4` lulus 5 ujian, exit 0. Ujian merangkumi campuran marginal pada fixture, persamaan pengiraan emisi, init dan jadual verdict. Ia tidak mengaudit semua kemungkinan data atau menjalankan semula keseluruhan penilaian R4.

## 4. Persetujuan dan percanggahan dengan critic Opus

[Inferens] Aku setuju bahawa verdict beku dikira dengan betul, T3 bukan ujian beza berpasangan, guru tidak terbukti memberi manfaat khusus pada R4 ini, dan dakwaan kegagalan latihan dari kosong perlu dihadkan kepada tugas yang diuji. Aku juga setuju bahawa H_shared wajar diuji secara prospektif.

[Inferens] Aku tidak setuju dengan ayat bahawa semua pecahan selector mula-mula dicipta selepas latihan. Teorem posterior tepat 1/2 memerlukan **κ=0**, sedangkan init P15 menggunakan κ rawak kecil. Apabila κ bukan sifar, posterior awal boleh berubah mengikut cue. Arah split guru memang tidak disalin terus ke κ, tetapi asal semua pemisahan akhir tidak ditentukan oleh semakan itu.

[Inferens] Aku tidak menerima bahawa tiga seed sudah pasti mencukupi atau bahawa menambah sasaran tidak membantu. Lebih banyak sasaran bebas boleh mengecilkan ketidakpastian kontras, manakala lebih banyak seed dan draw data mengukur sumber variasi lain. Prestasi IB2s yang tinggi menjadikan manfaat guru lebih sukar dikenal pasti, dan tidak menjadikan kajian berkuasa lebih tinggi mustahil. Aku juga menilai dakwaan bahawa generator R3 ialah punca kegagalan sebagai hipotesis: topik dicabut secara bebas, namun set cue boleh bertindih secara kebetulan.

[Inferens] Ulasan asal aku sebelum P15 mencadangkan R4 dengan T3 berasaskan kegagalan M0. Aku telah menyatakan keperluan kontras terus IB2d0 − M0, tetapi kriteria cadangan itu masih membenarkan keputusan bergantung pada lulus/gagal dua ujian null. Keputusan P15 memperlihatkan had reka bentuk tersebut.

## 5. Sub-semakan Astra

[Inferens] Astra GPT-6.2 medium menyemak secara terhad pembinaan M0 dan init, tanpa menjalankan latihan atau membuka data penilaian. Penemuan marginal yang masih membawa struktur guru dan syarat κ=0 telah disepadukan di atas. Laporan ini dan tafsiran akhirnya ialah tanggungjawab Terra.

## 6. Satu tindakan seterusnya yang terhad

[Inferens] **Pradaftar satu eksperimen sintetik H_shared berpasangan** dengan generator independent dan shared yang dipadankan dari segi bilangan center, vocab, window, prevalens dan bajet, dengan sekurang-kurangnya tiga seed generator bebas dan tiga seed latihan berpasangan. Bekukan sebelum run ukuran utama perbezaan AUC IB2s antara keadaan, sel 50:50 dan minoriti, serta analisis berkelompok mengikut seed generator. Eksperimen ini menguji sama ada perkongsian struktur cue membantu resipi dari kosong pada generator terkawal.
