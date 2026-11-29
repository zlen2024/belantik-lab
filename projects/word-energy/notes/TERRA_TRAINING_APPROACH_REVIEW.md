# Semakan pendekatan latihan Word Energy menuju Z1

[Ukur] [Terra] Tarikh 30 November 2026. Skop ialah cadangan reka bentuk, berdasarkan `AGENT.md`, protokol P30–P34, keputusan dan ulasan S1/S1b/Z1G/Z1G-PT/Z1G-W, `Z1_CLAIMS_CHECK.md`, kod model serta skill `ebm-training`, `thrml`, `extropic` dan `modal`. Astra GPT-6.2 High meneliti loss, gradien, gadget dan pilihan latihan; Terra menyemak semula rumus terhadap `word_energy/ising_selector_b.py` dan pemetaan dalam `scripts/run_r5_thrml.py`, serta bertanggungjawab atas cadangan. Tiada training, panggilan cloud/hardware, penerbitan atau pembukaan dataset larangan dalam semakan ini.

## 1. Model dan bukti semasa

[Ukur] [Terra] S1 merekod IB2 sekitar .5595 berbanding B2 .5741, dengan verdict beku `ib_b2_inconclusive`. Selang bootstrap 1,000 ulangan bagi beza IB2−B2 ialah [−.0292, −.0003], tetapi critic memperoleh [−.0292, +.0004] dengan 10,000 ulangan: tanda hujung atas sensitif kepada Monte Carlo. S1b eksploratori mendapati B2-d6−IB2 sekitar +.016 [.004, .028] keseluruhan. Rujukan: `TERRA_S1_REVIEW.md`, `S1_CRITIC.md`, dan `ISING_B_RESULTS.md` P30–P31.

[Inferens] [Terra] Belum ada bukti IB2 mengatasi B2 dalam tugasan tersebut. S1b menolak satu penjelasan kapasiti yang diuji, bukan semua kemungkinan kapasiti, objektif dan pengoptimuman. Ini masih layak menjadi **model penyelidikan eksperimen** jika disertai keputusan negatif dan hadnya; ia bukan bukti model WSD yang unggul atau universal.

[Ukur] [Terra] Z1G membina gadget exact secara matematik untuk k≤2 dengan 43 spin dan 72 edge pada k=2, tertakluk kepada andaian penempatan dan coupling. Z1G-PT asal ialah `gadget_pt_partial`; Z1G-W merekod W* lulus diagnostik pada 3/3 seed dan median nisbah τ gadget/original kira-kira 5.39 **per segmen PT**. Ini simulator, satu window dan observable tertentu; bukan prestasi cip. Kebolehprograman edge masing-masing, zero edge, julat/ketepatan J, bias dan state retention semasa flashing belum disahkan pada backend sebenar.

[Inferens] [Astra, disemak Terra] Pilih **IB2 sedia ada dengan k≤2**, dioptimumkan dalam parameter logik, dan terbitkan graf gadget yang dikompil daripada checkpoint sebagai representasi inferens tambahan. Ini memelihara kaitan dengan keputusan lepas dan memberikan baseline exact. k=2 bermakna hanya dua cue dalam window eksperimen; bagi leave-one-out, posterior ramalan satu posisi hanya melihat satu cue lain. Ini belum model bahasa penuh.

[Inferens] [Terra] Bandingkan B2 dan B2-d6 serta baseline cue-blind/majority pada split, konteks, vocabulary, seed dan evaluator yang sama; nyatakan parameter dan kos compute kedua-duanya. Jangan memilih hanya seed yang baik. Varian baharu boleh menyusul dengan protokol berasingan, tetapi tidak dibenarkan menyamar sebagai peningkatan IB2 asal.

## 2. Loss, latihan dan peranan extro-sim

[Ukur] [Terra] IB2 menggunakan leave-one-cue-out conditional cross-entropy, dengan selector h=±1, cue Ising6 dan normalisasi emisi merentas vocabulary. Kod sedia ada mengira 64 keadaan cue dan posterior selector secara exact; Adam ialah pengoptimum klasik. Pada graf R5, bias h mengandungi normalizer emisi yang dikira di host dan berubah dengan parameter serta bilangan cue.

[Inferens] [Astra, disemak Terra] Untuk cue S dan cue yang ditahan j, takrif `f_S(h)=log ρ_w(h)+Σ_{i∈S} log pθ(c_i|w,h)` dan `A_S=log Σ_h exp f_S(h)`. Loss ialah `A_(S\j)−A_S`, dengan gradien `E_{r_(S\j)}[∇f_(S\j)]−E_{r_S}[∇f_S]`. Oleh itu anggaran sampler memerlukan **dua posterior**, bagi konteks penuh dan leave-one-out; normalizer emisi dan gradiennya tetap diperlukan. Sampel exact yang pegun memberi anggaran linear tidak bias jika ∇f exact, tetapi run PT terhingga boleh bias kerana belum bercampur. Jangan mengambil log atau nisbah daripada anggaran sampel lalu menganggapnya tidak bias.

[Inferens] [Terra] Reka bentuk **hibrid** yang disyorkan: host mengira emisi, normalizer dan kemas kini Adam; THRML pada extro-sim mengambil sampel h daripada graf gadget. Mula dengan perbandingan exact autodiff, oracle Bernoulli IID dan sampler gadget pada parameter serta minibatch yang sama. CD/PCD biasa bukan pengganti automatik: likelihood generatifnya berbeza daripada loss conditional IB2. Jangan backpropagate naif melalui sampel diskret dan menggelarnya gradien yang sah.

[Inferens] [Terra] Latihan exact klasik pada CPU/GPU extro-sim ialah fallback sah dan menghasilkan checkpoint sebenar; jelaskan bahawa ia **classical training on Extropic remote simulator**, manakala gadget digunakan untuk verifikasi sampling. Jika laluan gradien berasaskan sampel lulus gate, jalankan pilot hibrid dan labelkan bahagian yang benar-benar disampel. Satu langkah belum membuktikan model boleh dilatih pada semua checkpoint: ulang audit gradien selepas parameter bergerak dan lapor keseluruhan kos host/normalizer.

[Ukur] [Terra] Skill extropic menerangkan runtime remote CPU/GPU dengan THRML/JAX dan had pakej; ia bukan pelaksanaan pada cip. Ia menyenaraikan CPU 1 vCPU/4 GB, L4 4 vCPU/16 GB RAM, dan tier lebih besar. Ketersediaan versi, `optax`, `word_energy`, pemindahan kod/data, masa startup, tempoh maksimum, harga akaun dan had concurrency perlu disahkan pada runtime apabila dibenarkan. Skill menyebut `.submit()`; dakwaan 'hanya satu job pada satu masa' tidak disahkan sebagai had umum. Gunakan urutan sequential sebagai andaian bajet konservatif, bukan fakta platform.

[Inferens] [Terra] Manfaat extro-sim ialah keserasian dan pengalaman menjalankan workflow Extropic pada persekitaran remote, bukan bukti lebih cepat atau lebih dekat kepada cip daripada THRML tempatan/Modal. Bekalkan hanya modul yang runtime secara sah menyokong, pin versi dan hash, semak import dahulu, pulangkan checkpoint berintegriti dan jangan hantar credentials. Jangan anggap local imports atau fail projek tersedia secara automatik. Penyimpanan, transit dan terma corpus perlu diperiksa sebelum menghantar teks ke pihak ketiga.

## 3. Dataset dan pengasingan

[Ukur] [Terra] Projek mempunyai sejarah penggunaan WikiText-2/pseudoword dan SemCor inner development; ia bukan data yang sepenuhnya baharu. `TERRA_S1_REVIEW.md` menyatakan pembinaan terdahulu pernah membaca artikel train sebelum menapis FIT; jangan menerangkan keseluruhan sumber sebagai tidak pernah disentuh. Ini tidak dengan sendirinya membuktikan artikel holdout digunakan untuk latihan. Rekod lama mesti dikekalkan.

[Inferens] [Terra] Cadangan mula ialah **WikiText-2 FIT yang sudah dibenarkan sebagai development**, tanpa PW-EVAL, untuk menguji pipeline dan membina model penyelidikan; prestasi pada data pembangunan tidak menjadi penilaian bebas. Untuk kesimpulan baharu, pilih sumber/split yang sah dengan artikel dan target diasingkan sebelum preprocessing, tokenizer, vocabulary dan pemilihan model; periksa pertindihan dengan corpus lama menggunakan manifest yang dibenarkan. Bekukan evaluator dan gunakan test sekali selepas pilihan model. WikiText-103 tidak secara automatik bebas pertindihan dengan WikiText-2.

[Ukur] [Terra] Dokumentasi projek merekod 352 dokumen SemCor dengan 282 outer-fit dan 70 outer-reserved, dan kerja terdahulu telah menggunakan inner development. Maklumat ini daripada nota/metadata, bukan pembukaan SemCor dalam audit ini. Jika pengguna memilih SemCor kemudian, allowlist 282 dibekukan **sebelum pembaca fail dijalankan**; asingkan 70 secara fizikal/akses, elakkan pemprosesan metadata kandungan, vocabulary atau pemilihan parameter menggunakan 70, dan rekod siapa mengaksesnya. Guna label hanya untuk peranan yang diisytihar: latihan supervised dan penilaian model unsupervised ialah dakwaan berbeza. Jangan panggil 70 ujian bersih jika provenance/akses lampau tidak dapat disahkan.

[Ukur] [Terra] Lesen [WikiText card](https://huggingface.co/datasets/Salesforce/wikitext/blob/main/README.md) sendiri tidak konsisten: metadata menyebut CC BY-SA 3.0 dan GFDL, sedangkan teks menyebut CC BY-SA 4.0. Semak versi, provenance dan attribution sebenar sebelum pemindahan/penerbitan; lesen dataset tidak secara automatik menentukan lesen weights. [NLTK](https://www.nltk.org/howto/corpus.html) menerangkan SemCor sebagai Brown yang ditag; [isu NLTK terbuka](https://github.com/nltk/nltk_data/issues/250) mempertikaikan hak pengedaran teks asas. Ini isu yang perlu diselesaikan, bukan keputusan undang-undang muktamad.

[Ukur] [Terra] [WiC rasmi](https://pilehvar.github.io/wic/) ialah penilaian pasangan konteks dan menyatakan CC BY-NC 4.0. Ia pilihan untuk penilaian WSD selepas pemisahan/provenance dan hak guna disemak; batas noncommercial tidak boleh diabaikan. Semak penggunaan terdahulu dan overlap sebelum menggelarnya fresh. Jangan muat naik semula ayat dataset atau mengandaikan label WiC boleh digunakan tanpa mengubah dakwaan unsupervised.

## 4. Gate sebelum training dan laporan

[Inferens] [Terra] **G0 — kontrak data dan compute:** bekukan senarai artikel yang dibenarkan, hash sumber dan versi, peranan setiap split, objective, baseline, seed, metrik, toleransi dan had kredit. Fail closed jika parser cuba membaca fail di luar allowlist, lesen/transit belum jelas, atau set development dan test tidak dapat dipisahkan. Angka gate di bawah ialah cadangan untuk dipradaftar selepas calibration, bukan keputusan sedia ada.

[Inferens] [Astra, disemak Terra] **G1 — fixture exact tempatan:** pada graf kecil k=1 dan k=2, enumerasi marginal logik dan posterior asal/gadget; cadangkan toleransi mutlak ≤1e−10 dalam float64 serta ujian kedua-dua tanda J, 0 dan ±ε. Banding gradien loss asal autodiff dengan finite differences jauh dari 0 dan rumus dua posterior; cadangkan ralat mutlak ≤1e−7 selepas semakan skala. Uji normalizer untuk setiap k dan perubahan parameter; berhenti jika ketidakpadanan. Simpan konfigurasi, hash dan output.

[Inferens] [Terra] **G2 — parity remote:** setelah pengguna memilih data dan bajet, uji fixture sintetik tanpa teks dengan versi dan dtype yang sama di local/extro-sim. Perbandingan deterministic dan statistik sampler terhadap oracle exact memerlukan ambang, bilangan seed, MCSE dan raw diagnostics dibekukan sebelum run; jangan gunakan satu `R-hat` atau z semata-mata sebagai bukti. Berhenti jika dependencies, hash, normalizer, mixing atau parity gagal. Ujian ini mengukur simulator, bukan hardware.

[Inferens] [Astra, disemak Terra] **G3 — proof of learning:** banding satu update dan kemudian beberapa update berpasangan pada minibatch sama untuk exact, IID-oracle dan PT gadget. Pradaftar had ralat arah/magnitud gradien serta MCSE dan perubahan exact loss, dengan lantai norma bagi gradien hampir sifar. Audit semula checkpoint yang berubah; hentikan sampel jika bias/mixing tidak memenuhi gate. Jika gagal, exact training remote masih boleh diteruskan hanya dengan label dan laporan fallback yang jelas, tertakluk kepada bajet yang diluluskan.

[Inferens] [Terra] **G4 — latihan dan penilaian beku:** selepas gate lulus, guna sekurang-kurangnya tiga seed dan baseline yang setara. Laporkan objective, loss, target-level AUC dan ketidakpastian bootstrap berpasangan pada artikel/target yang relevan, serta kegagalan seed, false split dan bilangan contoh. Pilih model pada development sahaja; jalankan locked test selepas satu peraturan keputusan dibekukan. S1/S1b yang sudah dilihat kekal deskriptif, tidak menjadi test baharu. MLflow merekod versi, split hash, seeds, checkpoint, resources, masa, semua run gagal dan justifikasi stopping.

## 5. Kos dan masa — anggaran, bukan sebut harga

[Ukur] [Terra] Kadar kredit extro-sim, concurrency sebenar, caj startup dan masa training untuk model ini tidak diketahui daripada bukti yang disemak; tiada job atau query akaun dibuat. Maka kos USD dan wall time sebenar tidak boleh dianggarkan dengan yakin. Sebelum sebarang job, semak kadar akaun dan tetapkan hard cap serta tindakan bila cap dicapai.

[Inferens] [Terra] Contoh **bajet pilot sahaja**, bukan janji full training: tiga seed × maksimum 900 saat kerja aktif = sehingga 2,700 saat komputasi, tambah fixture, queue, compilation, retry dan evaluation. Jika sequential, komputasi sekurang-kurangnya 45 minit pada had itu; ia boleh gagal menyelesaikan training. Kos extro-sim = Σ(masa bilable tier × kadar akaun) + kos berkaitan; hentikan jika anggaran melepasi cap pengguna. Ukur satu smoke job dahulu selepas kelulusan.

[Ukur] [Terra] Sebagai perbandingan semata-mata, [harga Modal](https://modal.com/pricing) yang dibaca menyenaraikan base Functions CPU $0.0000131/physical-core-second dan RAM $0.00000222/GiB-second; non-preemptible 3×. [Modal resources](https://modal.com/docs/guide/resources) menyatakan CPU request ialah physical core, bukan vCPU. Harga dan hak kredit perlu disemak semula sebelum komitmen.

[Inferens] [Terra] Contoh tiga job × 900 saat, masing-masing 2 physical core dan 4 GiB, ialah `2700×(2×.0000131+4×.00000222)` ≈ **USD .095** pada kadar asas, atau kira-kira **USD .284** pada kadar 3×. Ini contoh tempahan, bukan runtime yang telah diukur; belum termasuk startup/idle, penggunaan melebihi request, retry, storage, egress, cukai dan kredit. Modal tidak digunakan dalam audit ini.

## 6. Hugging Face dan keselamatan dakwaan

[Inferens] [Terra] Sediakan checkpoint logik dalam format selamat seperti safetensors apabila sesuai, config dan vocabulary/tokenizer, kod inferens berlesen, versi dependency, graph gadget/koordinat dan manifest hash, bersama fixture kecil serta arahan mereproduksi posterior. Nyatakan input, output, k≤2, cara normalizer host dikira, dan bahawa fail graf bukan pengesahan deploy ke Z1. Semak juga hak kod, checkpoint dan dataset; jangan sertakan raw corpus, credentials atau data peribadi tanpa hak.

[Inferens] [Terra] Model card perlu memuatkan tier sebenar (local, extro-sim CPU/GPU, bukan cip), objective dan seed, split provenance, baseline serta keputusan negatif S1/S1b, uncertainty, had mixing, kekangan topologi dan hak lesen model/dataset secara berasingan. HF menerangkan struktur dan metadata [model card](https://huggingface.co/docs/hub/model-cards). Cadangan: siapkan artifact lokal dan draf private dahulu; public experimental release tetap munasabah walaupun belum mengatasi baseline jika hasil, lesen dan batas dilaporkan jujur. Public/private diputuskan pengguna; audit ini tidak upload.

## 7. Lean dan had bukti

[Ukur] [Astra, disemak Terra] Bagi satu edge J, jumlah ke atas auxiliary ialah `2 exp(|J|) exp(Jxy)`; hasil P32/nota `Z1_CLAIMS_CHECK.md` mengesahkan enumerasi hingga ralat numerik sekitar 1e−15 pada fixture. Untuk graf sama, faktor `C(θ)=∏_e 2 exp(|J_e|)` muncul pada numerator dan denominator; jika dibandingkan graf berlainan atau skor tak ternormal, ia tidak boleh diabaikan. Faktor boleh berubah dengan θ.

[Lean] [Terra] Semakan kecil dalam fail sementara `%TEMP%/WordEnergyGadgetTrain.lean`, import khusus `Mathlib.Analysis.SpecialFunctions.Log.Basic` dan `Mathlib.Tactic.FieldSimp`: teorem `gadget_factor_cancels (c f g : ℝ) (hc : c ≠ 0) (hg : g ≠ 0) : (c*f)/(c*g)=f/g`, dibuktikan `field_simp`. Arahan dari `projects/word-energy/theory`: `lake env lean $env:TEMP/WordEnergyGadgetTrain.lean`; exit 0. `#print axioms gadget_factor_cancels` menghasilkan `[propext, Classical.choice, Quot.sound]`, tanpa `sorryAx`.

[Inferens] [Terra] Lean hanya membuktikan pembatalan pecahan real di bawah andaian tersebut; ia **tidak** membuktikan identiti exponential gadget, kesetaraan implementasi, penukaran derivatif, mixing atau gradien PT. Kesamaan fungsi ternormal yang telah dibuktikan untuk setiap θ memberi kesamaan derivatif di tempat kedua-duanya differentiable, tetapi ini masih perlu dibuktikan/diuji untuk keseluruhan model. Pada J=0, koordinat gadget yang melibatkan `sqrt(|J|)` boleh singular walaupun objektif logik licin: optimumkan J logik, uji 0/±ε dan jangan mengabaikan derivatif normalizer bagi skor tidak ternormal.

## 8. Keputusan

[Inferens] [Terra] **Satu approach disyorkan:** IB2 logik k≤2 dengan gadget exact untuk sampling, dimulakan dengan fixture dan parity gradien terhadap exact, kemudian pilot latihan hibrid pada extro-sim jika gate lulus; jika tidak, latihan klasik exact di extro-sim dengan framing jujur. Sertakan B2/B2-d6 dan model card hasil negatif. Ini memajukan tujuan training sambil menguji bahagian probabilistik secara nyata, tanpa melompat kepada dakwaan cip.

[Inferens] [Terra] **Keputusan pengguna yang diperlukan sebelum fasa bergantung padanya:** (1) dataset: WikiText-2 FIT untuk development, SemCor selepas semakan hak/split, atau sumber lain; (2) artifact HF mula private atau terus public selepas semakan; (3) siling kos extro-sim dan sama ada bajet Modal juga dibenarkan. Pemilihan ini bukan dibuat secara automatik oleh laporan.

[Inferens] [Terra] **Satu tindakan pertama terhad untuk sesi utama:** sediakan dan pradaftar fixture sintetik G1 yang membandingkan loss serta gradien exact dengan formulasi dua posterior dan marginal gadget, termasuk J=0/±ε; jalankan hanya secara lokal. Ini belum memerlukan pilihan dataset, transaksi berbayar atau akses kepada split terlarang.

## 9. Keutamaan bersama: laluan hardware dan semantik

[Inferens] [Terra] S1 dan S1b perlu terus menjadi penanda aras semantik, tetapi ketidakpastian dalam hasilnya tidak mewajibkan kita menghentikan kerja menuju hardware. Kedua-dua soalan perlu dijawab: adakah model boleh dilatih dan disampel melalui laluan yang berpotensi serasi dengan Z1, dan adakah model itu membezakan makna dengan hasil yang berguna berbanding baseline?

[Inferens] [Terra] Urutan yang dicadangkan ialah: **(1)** siapkan fixture tempatan G1 untuk memeriksa loss dan gradien; **(2)** jika gate lulus dan pengguna telah memilih data serta bajet, jalankan pilot training kecil di extro-sim dengan baseline B2 dan B2-d6 pada split, konteks dan evaluator yang sama; **(3)** gunakan keputusan kedua-dua jalur untuk menentukan kerja seterusnya sebelum scale yang lebih besar.

[Inferens] [Terra] Jika latihan dan sampling berfungsi tetapi prestasi semantik masih lemah, keutamaan seterusnya ialah menyiasat objective, data dan reka bentuk model berdasarkan perbandingan yang telah dibekukan. Jika kedua-dua jalur menunjukkan hasil yang memuaskan, kita boleh merancang scale dengan gate baharu. Jika gate sampler gagal, diagnosis atau fallback exact perlu dijelaskan sebelum membuat dakwaan tentang latihan berasaskan sampler. Tiada satu pun hasil simulator ini dengan sendirinya membuktikan prestasi pada cip.
