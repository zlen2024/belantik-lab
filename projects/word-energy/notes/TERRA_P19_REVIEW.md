# Ulasan Terra: Pindaan 19 soft berbanding hard

[Ukur] Semakan pada 29 November 2026, branch `sense-mechanism-gate`, HEAD `9a19c59`. Verdict beku MLflow `50a268dd50ce4660983a81031e697f70` ialah **`hard_breaks_pure`**. Aku membaca spec §P19, kod, keputusan, artifact critic Opus dan run latihan. Semakan ini menggunakan data sintetik dan artifact yang sudah direkod. [Spec](SENSE_MECHANISM_GATE_PROTOCOL.md) · [Keputusan](ISING_B_RESULTS.md) · [Critic Opus](P19_CRITIC.md)

## 1. Kritik eksperimen dan pengukuran

[Ukur] Hard − soft pada `pure` ialah **−.286 AUC** secara purata dan negatif pada 5/5 generator. Soft-pure lulus gate 5/5, hard-pure gagal 5/5. Pada `mixed`, hard − soft purata −.0069, dengan kedua-duanya gagal gate 5/5. Aturan keputusan memeriksa kegagalan hard-pure dahulu, lalu menghasilkan `hard_breaks_pure`. Unit utama ialah lima generator, dengan tiga seed latihan dipuratakan dalam setiap generator.

[Ukur] Aku menyemak 60 run P19 yang FINISHED, mempunyai nama unik, sejarah 6,000 update dan SHA-256 checkpoint yang sepadan dengan hasil MLflow. Fixture `tests.test_ising_b_softhard` lulus **5 ujian** dengan exit 0 dan satu amaran deprecation Optax. Ia membandingkan nilai surrogate dengan gelung bebas, stop-gradient, pemecah seri dan jadual keputusan pada fixture. Tiada bug pelaksanaan yang menerangkan verdict ditemui dalam semakan ini. [Trainer dan evaluator](../scripts/run_ising_b_softhard.py) · [Fixture](../tests/test_ising_b_softhard.py)

[Ukur] Soft dan hard menggunakan posterior daripada cue lain yang dihentikan gradientnya. Surrogate menggunakan tanggungjawab yang sama untuk kedua-dua `log ρ` dan `log p(c|h)`. Hard memilih satu komponen termasuk untuk mengemas kini prior. Soft menimbang kedua-dua komponen. Rujukan LOO menggunakan objective berbeza dan checkpoint P17 yang sudah wujud.

[Inferens] P19 menguji hard berbanding soft **dalam surrogate yang dibekukan ini**. Hasil negatif itu sah untuk resipi tersebut. Kedua-dua laluan kemas kini prior dan emisi berubah bersama apabila tanggungjawab ditukar, jadi kesannya tidak boleh diberikan secara unik kepada satu laluan. Surrogate soft yang berhenti gradient juga tidak sama dengan latihan LOO asal.

[Ukur] Pada 90:10, hard mendapat AUC_bal .803 pada pure dan .822 pada mixed, tetapi AUC bagi pasangan minoriti `bb` hanya **.418/.410**. LOO mendapat `bb` .655/.745. Soft pula sekitar .510/.494. Kumpulan 90:10 ini deskriptif dan tidak menentukan verdict.

[Inferens] AUC_bal yang lebih tinggi pada 90:10 perlu dibaca bersama `bb`. Kedua-duanya menilai pasangan yang berlainan, jadi ukuran majoriti boleh kelihatan baik sementara perbandingan minority–minority dengan pasangan berlainan sense lemah.

[Ukur] Penggunaan komponen minoriti ialah pecahan window EVAL yang argmax posteriornya jatuh pada komponen yang kurang sering dipilih bagi setiap center. Hard-mixed ≈ .00018, soft-mixed .020 dan LOO-mixed .100. Ini ukuran penggunaan selector, dengan identiti komponen dan label sense yang boleh bertukar.

[Inferens] Penggunaan argmax yang hampir sifar konsisten dengan selector yang sangat tidak seimbang. Ia tidak bersendirian menunjukkan sebab kegagalan atau sama ada kebarangkalian posterior yang kecil masih membawa isyarat ranking.

## 2. Kritik hipotesis dan prior

[Ukur] Critic Opus melaporkan **post hoc** pada TRAIN satu generator bahawa hard-pure dengan π bebas mempunyai penjajaran .659, dan hard dengan π=0 mencapai .975 pada seed 17. Pada mixed, hard-π0 mencapai .850/.700 dan LOO-π0 .914/.889 bagi seed 17/29. Ini **penjajaran TRAIN** berdasarkan padanan label terbaik, bukan AUC_bal pada EVAL. Aku memeriksa JSON trajektori yang dilog dalam run critic `ddbf5ae9b72b4809a8bcf1b1439dfec3` tanpa menjalankan semula latihan.

[Inferens] Intervensi π=0 menyokong bahawa prior atau dinamik yang berubah apabila prior dibekukan boleh mempengaruhi hasil. Namun ia dibekukan untuk **semua center**, termasuk anchor, dan mengubah gradient serta clipping yang berkongsi code cue. Ia tidak mengasingkan prior center sasaran sahaja. Satu generator, satu atau dua seed dan penjajaran TRAIN tidak mengesahkan saiz pemulihan pada AUC_bal EVAL.

[Inferens] π=0 memberikan prior 50:50, sepadan dengan prevalens sasaran yang dinilai pada generator ini. Ia ialah kawalan diagnostik yang menggunakan pengetahuan tentang reka bentuk data. Pada center 90:10 dan anchor pure, prior yang sama tidak sepadan dengan prevalens generator. Jadi kejayaan kawalan itu belum menetapkan kaedah tanpa oracle.

[Ukur] Critic juga melaporkan soft-mixed dengan π bebas mempunyai purata skew prior .080 dan norm κ .11. Dengan π=0, penggunaan komponen minoriti meningkat kepada .398 tetapi penjajaran TRAIN hanya .561 pada run yang dilaporkan.

[Inferens] Ini melemahkan pernyataan bahawa **semua** arm mixed gagal melalui mekanisme runaway prior yang sama. Bagi hard, skew prior besar dan pemulihan selepas intervensi menjadikannya calon penjelasan yang kuat. Bagi soft, simetri atau hampir tiadanya perbezaan emisi kekal calon lain. Nilai `σ(π)` ialah prior, sedangkan peratus window yang dipilih posterior diukur secara berasingan.

[Inferens] Aku tidak menerima frasa bahawa hipotesis hard assignment “belum diuji” tanpa penjelasan. P19 memang mengujinya dalam satu surrogate dan hasilnya buruk pada pure. Ia belum menolak **semua** cara hard assignment, termasuk kaedah dengan peraturan prior atau inisialisasi lain. MSSG memilih sense menggunakan mekanisme konteks tersendiri, jadi P19 bukan penghasilan semula penuh MSSG.

## 3. Lean

[Lean] Dari `theory/`, `lake env lean P19Critic.lean` selesai exit **0**. Enam `#print axioms` dalam source masing-masing melaporkan `[propext, Classical.choice, Quot.sound]`. Antara kenyataan yang dibuktikan ialah nilai surrogate soft merupakan had atas LOO pada parameter yang sama dengan andaian theorem, dan jika prior log-odds melebihi jumlah magnitud bukti cue, argmax terkunci bagi konfigurasi yang memenuhi syarat itu. [Bukti Lean](../theory/P19Critic.lean)

[Inferens] Ketaksamaan itu tentang **nilai**, dan tidak menjadikan gradient stop-gradient sama dengan gradient LOO. Syarat penguncian ialah syarat mencukupi pada nilai parameter/cue yang dinyatakan. Oleh sebab latihan turut mengubah emisi, theorem itu sendiri tidak membuktikan latihan memasuki atau kekal dalam keadaan terkunci, kadar Adam, ataupun sebab AUC yang diperhatikan.

## 4. Persetujuan dan percanggahan dengan Opus

[Inferens] Aku setuju verdict beku `hard_breaks_pure`, penemuan awal prior hard yang sangat condong, dan keperluan menguji kesan prior pada lebih banyak generator dengan evaluasi terpisah. Aku juga setuju bahawa keputusan sintetik ini tidak menetapkan prestasi R4, teks atau cip thermodynamic.

[Inferens] Aku mengehadkan dakwaan “kegagalan hard terutamanya disebabkan prior” kepada **hipotesis yang disokong diagnostik awal**, bukan mediator yang sudah dikenal pasti. Aku tidak menyamakan prior `σ(π)≈.835` secara automatik dengan pecahan sebenar argmax window. Aku juga tidak menganggap semua arm mixed runtuh melalui mekanisme prior yang sama.

[Inferens] Cadangan surrogate terdahulu dalam ulasan D19 ialah cadangan aku bersama input Astra, termasuk terma `log ρ` dan stop-gradient. P19 menunjukkan bahawa pilihan itu perlu diuji secara berasingan sebelum kita menyimpulkan apa yang hard assignment boleh lakukan.

[Inferens] Astra GPT-6.2 medium menyemak secara terhad surrogate, prior dan tafsiran critic. Terra menyemak kod, run dan Lean serta bertanggungjawab terhadap laporan ini. Tiada SemCor, holdout atau PW-EVAL dibuka untuk audit ini, dan tiada latihan eksperimen baharu atau cloud digunakan.

## 5. Satu tindakan seterusnya yang terhad

[Inferens] **Perincikan draf P20 sebelum dibekukan** dengan menyatakan bahawa π=0 di semua center ialah intervensi oracle dan bahawa kontras utamanya menguji kesan *membekukan seluruh prior* pada resipi, bukan prior sasaran secara terasing. Bekukan pelaporan AUC_bal dan `bb` 90:10, usage, skew serta perbandingan paired merentas generator. Untuk ujian hard-credit yang lebih khusus pada masa depan, arm dengan tanggungjawab hard untuk emisi dan soft yang dihentikan gradient untuk prior ialah alternatif yang boleh memisahkan dua pilihan itu; ia belum dijalankan.
