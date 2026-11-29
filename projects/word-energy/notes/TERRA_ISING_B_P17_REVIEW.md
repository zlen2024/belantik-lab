# Ulasan Terra: Pindaan 17 dan Diagnostik D17a

[Ukur] Semakan pada 29 November 2026, branch `sense-mechanism-gate`, HEAD `abf07cb`. Keputusan beku P17 dalam MLflow `d44c8a6b0d3c4b8380c30ce383a15916` ialah **`purity_needed`**. Ia ditentukan oleh perbandingan `pure` dengan `mixed` 50:50. IB2s mencapai AUC .990 pada pure, .888 pada p75 dan .575 pada mixed. Pure lulus gate pada 5/5 generator, mixed gagal 5/5, dan purata Δ pure − mixed ialah +.41445. [Protokol §17](SENSE_MECHANISM_GATE_PROTOCOL.md) · [Keputusan P17 dan D17a](ISING_B_RESULTS.md)

[Inferens] Kesan pengagihan window kepada center jelas pada generator dan resipi yang diuji. Nama verdict **tidak membuktikan bahawa ketulenan 100% diperlukan**. Keadaan p75 mencapai gate pada 5/5 generator dalam ukuran deskriptif, walaupun ia tidak digunakan untuk menentukan verdict.

## 1. Kritik eksperimen dan padanan

[Ukur] Aku menjalankan semakan bebas terhadap data sintetik yang dijana semula untuk **semua lima generator** dan tiga keadaan. `train_cues`, `train_k`, `train_sense` dan `train_doc` sama tepat antara keadaan. Setiap satu daripada 70 center menerima 600 window. Untuk setiap sasaran 50:50 dan setiap sense, empat center tambahan menerima jumlah tepat **1,200** window daripada sense itu.

[Ukur] Tambahan 1,200 itu tepat. Jumlah pendedahan **termasuk window asal** ialah 1,200 ditambah bilangan sense yang dicabut untuk center asal. Nilai 1,500 ialah jangkaan apabila prevalens .5, bukannya jumlah tepat yang dijamin oleh kod. Dalam lima generator ini, jumlah sebenar berada antara **1,472 dan 1,528** mengikut sasaran dan sense. Bilangan itu sama antara keadaan yang dipadankan. [Generator](../scripts/run_ising_b_purity.py)

[Ukur] Untuk setiap seed 17/29/43 aku membandingkan semua indeks `batches(..., 6000)` antara keadaan dan mendapat padanan tepat. Cue pada kedudukan batch adalah sama, sementara ID center bagi sebahagian window tambahan berubah. Aku juga membandingkan keseluruhan pasangan `same/diff`, `aa/bb/ab` dan indeks sasaran asal antara tiga keadaan untuk setiap generator. Padanan yang diperiksa adalah tepat.

[Inferens] Padanan urutan **indeks** tidak bermakna gradient atau trajectory optimizer sama. ID center yang berubah menyebabkan medan dan gradient setiap center berubah. Itulah intervensi yang diuji. Peruntukan blok berturut-turut juga memasangkan segmen window tertentu kepada ID tertentu. Pengulangan dengan peruntukan rawak yang dibekukan boleh menguji kepekaan terhadap peruntukan tersebut.

[Ukur] Center tambahan pada `pure` mempunyai satu sense dalam generator. Pada `p75` dan `mixed`, center itu mempunyai dua sense dengan prevalens berbeza. Bilangan center aktif dan window per center tetap sama, tetapi bilangan center yang benar-benar satu-sense berubah. Model IB2 masih memberi `a`, `κ` dan `π` kepada setiap center. EVAL center tambahan dicabut daripada taburan masing-masing menggunakan aliran RNG berasingan dan memang berbeza antara keadaan. Gate utama hanya menilai center asal 10–19, yang EVAL dan pasangannya sama. [Model selector](../word_energy/ising_selector_b.py)

[Inferens] Perbezaan AUC pada center asal boleh ditafsir sebagai kesan intervensi **mengubah pengelompokan sense mengikut ID center** dalam resipi ini. Ia turut mengubah bilangan center satu-sense, kontras cue antara center, objective mengikut center dan gradient yang berkongsi parameter. Kesan tersebut belum menentukan pemboleh ubah dalaman yang menjadi perantara. AUC klon tambahan mixed ialah ukuran deskriptif pada taburan EVAL klon mixed, dan tidak mempunyai padanan klon dua-sense pada pure.

[Ukur] **Pengangkutan Modal.** Kod P17 menggunakan Volume khusus, nama input/output dengan awalan hash input, pengesahan hash array input di container, manifest JSON ditulis selepas NPZ, dan SHA-256 NPZ dikira di container serta diperiksa oleh collector. Rekod kesetaraan `eeaf6232a92f41d1ad85a8a4b538682e` menggunakan laluan Volume dan menunjukkan beza final loss **1.07e−14**, AUC **0**, dan parameter maksimum **1.49e−10** bagi satu job.

[Ukur] Aku semak metadata MLflow tempatan. Terdapat 90 nama latihan unik FINISHED, 1 tempatan dan 89 remote. Hash checkpoint yang disimpan di MLflow sepadan dengan `results.json` untuk kesemua 90 run. Semua 89 run remote mempunyai tag hash NPZ worker dan input. Nota run melaporkan collector menerima 89/89 dan menolak 0. [Pengangkutan](../scripts/modal_p17.py)

[Inferens] Ini pembaikan yang tepat terhadap kelemahan P16 dan menyokong integriti checkpoint yang dikumpul. Aku tidak menyambung ke Modal untuk mengaudit semula manifest asal. Hash input berasaskan data dan ID job tidak memasukkan hash kod, environment atau ID cubaan. Jika Volume yang sama digunakan semula dengan input/seed sama tetapi kod berubah, fail lama masih memerlukan pengurusan identiti cubaan yang jelas. Kesetaraan satu job tidak membuktikan kesetaraan setiap job dan kedua-dua arm. Tiada bukti ditemui bahawa risiko tersebut menjejaskan run ini.

## 2. Kritik hipotesis dan tafsiran

[Ukur] B2 mendapat AUC purata sekitar .991 pada pure, p75 dan mixed, dan .991 pada klon mixed. IB2 mendapat .576 pada klon mixed. Pada center asal 0–29, held-out-cue CE IB2 ialah **4.566 pure**, **4.492 p75** dan **4.500 mixed**. AUC 90:10 IB2, yang topiknya tidak disalin ke center tambahan P17, ialah .795/.865/.889 mengikut urutan pure/p75/mixed.

[Inferens] Pada resipi dan dataset ini, B2 memisahkan sense dalam keadaan mixed dengan lebih baik daripada IB2. Pemerhatian ini tidak mengasingkan sama ada batas IB berpunca daripada keluarga emisi, objective, initialization, optimizer, bajet atau interaksi antara faktor itu. Perbezaan CE dan AUC menunjukkan bahawa ranking sense dan ramalan cue pada kumpulan yang diringkaskan tidak bergerak seiring dalam perbandingan ini. CE ialah purata merentas center 0–29 dan tidak menentukan prestasi setiap sense secara tersendiri.

[Inferens] **Pesaing paling kecil** ialah intervensi purity mengubah betapa mudahnya ID center meramal profil cue. Pada mixed, dua ID tambahan yang berlawanan majoriti mempunyai marginal yang sama dalam jangkaan. Pada p75 dan pure, marginalnya semakin berbeza. Parameter medan center dan cue code berkongsi boleh menggunakan isyarat itu, sedangkan kesukaran melatih `κ/π`, simetri awal selector dan clipping gradient global juga mungkin menyumbang. P17 belum mengukur mediator itu.

[Inferens] Satu ramalan pembeza yang boleh dipradaftar ialah membekukan **`κ=π=0` hanya bagi center tambahan** semasa latihan pure dan mixed, dengan center asal kekal IB2 serta seed, batch dan bajet dipadankan. Jika jurang pure − mixed kekal, selector tambahan yang dilatih tidak diperlukan bagi kesan dalam resipi itu. Jika jurang hilang, fungsi selector tambahan atau perubahan dinamik pengoptimuman menjadi calon penjelasan. Kawalan itu masih belum membuktikan geometri cue sebagai mediator.

[Inferens] P17 menyokong ramalan pada perkongsian sintetik yang hampir sempurna, dengan 2–4 cue per window dan topik yang didefinisikan generator. Ia belum menetapkan tahap ketulenan yang diperlukan pada teks sebenar. R4 menggabungkan token pseudoword `b → a` sebelum window dibina, jadi komponen asal tidak kekal sebagai dua center anchor berasingan. Center lain yang kontekstualnya serupa masih mungkin membantu, tetapi P17 dan D17a belum menunjukkan bahawa mereka menerangkan R4. Hasil P10–P14 juga kekal sah pada tugas dan resipi masing-masing. [Pembinaan window](../scripts/build_pseudoword_fixture.py)

## 3. Lean dan semakan teknikal

[Lean] Aku menyemak dua identiti dalam fail sementara `.tmp/p17_allocation_audit.lean` menggunakan Lean 4.36.0 dan Mathlib pin `fc4f59e5`. Dari `theory/`, arahan `lake env lean ../.tmp/p17_allocation_audit.lean` memberi exit **0**. `p17_allocation` membuktikan, bagi nombor asli `m ≤ 600`, dua blok `m` dan dua blok `600−m` berjumlah **1,200**, dan satu blok major/minor berjumlah **600**.

[Lean] `p17_contrast` membuktikan `(p·a+(1−p)·b)−((1−p)·a+p·b)=(2p−1)(a−b)`. Jika `a,b` ialah kebarangkalian cue dua sense, kontras marginal center berlawanan ialah sifar pada p=.5, separuh pada p=.75, dan penuh pada p=1. `#print axioms` bagi kedua-dua theorem melaporkan `[propext, Classical.choice, Quot.sound]`.

[Inferens] Lean menyemak identiti peruntukan dan campuran yang dienkodkan. Aku memadankan kenyataan itu dengan gelung Python dan menyemak array generator secara berasingan. Bukti tidak mengesahkan bahawa optimizer menggunakan kontras marginal atau membuktikan generalisasi.

[Ukur] `.venv/Scripts/python.exe -m unittest tests.test_ising_b_purity` lulus **7 ujian**, exit 0. Semakan ini menggunakan generator sintetik, metadata dan artifact yang telah direkod. Tiada model baharu dilatih.

## 4. D17a, indeks anchor PW-TRAIN

[Ukur] Artifact kalibrasi `9ce1c025ce6c4c278a5199bd23f817b4` melaporkan median I pure **1.010**, p75 **.577**, dan mixed **.199**. Artifact PW-TRAIN `6877469f61494951a2db595f4abc4557` melaporkan hanya **16/45** sasaran random layak. Bagi 50:50, median I **.963** dan median I_null **.852**. Bagi 70:30, I **1.072** dan I_null **.732**. Kumpulan 90:10 hanya mempunyai satu sasaran layak, dengan I **6.17**, menunjukkan sensitiviti nisbah kepada penyebut kecil. Semua sembilan kawalan gagal syarat N.

[Ukur] `anchor_index` mengambil maksimum skor merentas calon menggunakan profil calon yang sama untuk skor sebenar dan null. Satu permutasi label origin dibuat bagi setiap sasaran. `I_null` membahagikan skor maksimum null dengan **ceiling daripada label sebenar**, bukannya ceiling null. Ceiling dianggar daripada salinan terhingga dan boleh hampir sifar. Nisbah ini tidak terikat pada 1. [Kod D17a](../scripts/measure_anchor_index.py)

[Inferens] Tafsiran **“tidak bermaklumat untuk mengelaskan ketulenan anchor pada skala kalibrasi ini” adalah adil**. Ia lebih tepat daripada mengatakan ukuran mengandungi sifar maklumat. Sebanyak 14/15 sasaran 50:50 dan 70:30 mempunyai I > satu I_null, suatu petunjuk deskriptif yang belum cukup untuk memetakan ketulenan, mengukur kadar positif palsu atau mengesahkan signifikans. Sasaran yang layak juga dipilih berdasarkan sokongan dan belum mewakili semua 45 sasaran.

[Inferens] Lantai null yang tinggi konsisten dengan gabungan maksimum atas 76–465 calon, profil sparse pada vocab 2,000, serta ceiling sebenar yang kecil dan bising. Bilangan calon yang sama digunakan dalam skor sebenar dan null, jadi lantai tinggi itu tidak disebabkan oleh ketidakpadanan bilangan calon **antara dua skor tersebut**. Sumber relatifnya belum diasingkan. Satu permutasi per sasaran dan perkongsian data/profil menghalang pengukuran ketidakpastian null yang kukuh.

[Ukur] Nota melaporkan kalibrasi sintetik post hoc pada N=60 masih memisahkan pure/p75/mixed, tetapi menyatakan semakan itu tidak dilog sebagai run keputusan. Aku tidak menjalankannya semula. Ia melemahkan penjelasan bahawa N kecil **sahaja** mencukupi, tetapi ia tidak memadankan vocab, jumlah calon, struktur artikel, kekerapan atau kontras origin pw3b.

[Inferens] Ukuran lanjutan boleh menggunakan skor cue berlicin atau unnormalised yang dipilih pada satu bahagian PW-TRAIN dan dinilai pada bahagian TRAIN lain yang dipisahkan mengikut artikel. Ulang permutasi dengan unit yang sesuai dan lapor ceiling mentah, ketidakpastian serta kadar sasaran yang gagal liputan. Kalibrasi perlu memadankan vocab, N, bilangan calon, frekuensi, kontras origin dan struktur dokumen, serta memasukkan contoh tanpa anchor dan anchor separa. Prosedur itu masih mengukur keserupaan profil, sedangkan penggunaan profil tersebut oleh model memerlukan eksperimen lain.

## 5. Persetujuan dan percanggahan dengan bacaan asal

[Inferens] Aku setuju bahawa padanan P17 lebih kuat daripada `shared50`–`relabel50`, bahawa kesan pure–mixed besar pada setup ini, dan bahawa D17a tidak menjawab kewujudan anchor tulen dalam pw3b. Aku setuju dengan skop klasik CPU dan pemisahan keputusan berdaftar daripada diagnostik.

[Inferens] Aku mengehadkan frasa “ketulenan diperlukan” kepada **pure berbanding mixed 50:50 dalam aturan beku**. p75 sendiri melepasi gate, maka ketulenan sempurna tidak diperlukan pada lima generator ini. Frasa “ketulenan menentukan” tidak mengenal pasti mediator atau menyingkirkan pengoptimuman. B2 yang stabil menunjukkan perbezaan antara dua resipi yang diuji, tetapi belum menetapkan sifat semua model Ising dan semua model campuran.

[Inferens] Sub-semakan Astra GPT-6.2 medium menyemak mekanisme, mengenal pasti p75 yang melepasi gate dan mencadangkan kawalan selector tambahan. Terra menyemak kod dan nombor MLflow serta bertanggungjawab terhadap tafsiran ini. Audit ini tidak membuka SemCor, holdout atau PW-EVAL, tidak menggunakan cloud dan tidak melatih model baharu.

## 6. Satu tindakan seterusnya yang terhad

[Inferens] **Pradaftar satu diagnostik anchor PW-TRAIN yang dikalibrasi dan dinilai pada data terpisah mengikut artikel**. Bekukan satu skor mentah atau berlicin, prosedur pilih–nilai center calon, permutasi berulang serta simulasi yang dipadankan dengan saiz sampel, vocab dan bilangan calon pw3b. Laporkan liputan dan keberkesanan pada anchor tulen, separa dan tiada anchor sebelum mentafsir skor pw3b. Diagnostik ini tidak memerlukan latihan model atau membuka PW-EVAL.
