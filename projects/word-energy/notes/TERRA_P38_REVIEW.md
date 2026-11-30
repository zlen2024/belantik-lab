# Semakan bebas G1–G3 dan P38

[Ukur] Skop: `sense-mechanism-gate`, HEAD `6fac097`; protokol P35–P38, keputusan `.g1_results.json`, `.g2_results.json`, `.g3_results.json`, `.p38_classical.json`, `.p38_results.json` dan `.p38_log.txt`, kod host/driver dan ujian dibaca. Astra 6.2 High meneliti punca P38 dan pematuhan kod; dapatan disemak semula terhadap kod dan artifak oleh Terra. `notes/P38_CRITIC.md` belum wujud semasa semakan; `theory/P38Critic.lean` dan skrip diagnostik tersedia. Keputusan skrip diagnostik itu tidak dijumpai dan tidak dianggap sudah dijalankan.

[Ukur] Tiada akses SemCor, holdout atau PW-EVAL, tiada training baharu, Modal, extro-sim atau hardware digunakan dalam semakan ini. Protokol dan verdict tidak diubah. Ujian tempatan `python -m unittest tests.test_p38` dan `tests.test_g23` masing-masing lulus 5/5.

## 1. Semakan tertangguh G1, G2 dan G3

[Ukur] **G1 `g1_pass`:** 11 window sintetik dan lima nilai J sekitar sifar. Perbezaan maksimum formula dua-posterior/autodiff `1.56e−15`, finite difference `1.54e−10`, posterior gadget `3.00e−15`, dan gradien gadget/autodiff `8.89e−15`; semua di bawah had beku. G1 menggunakan `max(1, ‖g‖∞)` sebagai penyebut perbandingan gradien, bukan semata-mata `‖g‖∞` untuk setiap kemungkinan gradien. Kod meliputi kedua-dua posterior k=2 dan k=1 serta J=0, ±1e−8, ±1e−3. `G1Grad.lean` menyokong identiti kalkulus, bukan pelaksanaan atau pencampuran.

[Inferens] G1 menyokong formula dan pemetaan pada fixture yang diuji, termasuk hubungan finite difference berhampiran sifar. Ia belum membuktikan estimator PT finite-run tidak bias atau latihan atas teks berjaya. Kecerunan dikira dalam parameter logik; koordinat auxiliary boleh menjadi singular berhampiran J=0.

[Ukur] **G2 `g2_pass`:** 27 window host tempatan/Modal, perbezaan ternormal maksimum `3.3e−16`; sijil k=1 dan TV maksimum `1.81e−15`; tiga hash trace pendek sama; 48/48 posterior pilot melepasi diagnostik, minimum ESS 7,033, max R-hat 1.004. Kunci dan seed sama pada fixture bitwise, jadi ia parity persekitaran, bukan replikasi statistik bebas. Modal CPU ialah simulator, bukan extro-sim atau cip.

[Ukur] **G3 `g3_pass`:** satu minibatch sintetik 16 window k=2 dari checkpoint P21, lima langkah pada minibatch yang sama. Exact loss 4.4586 → 2.80388; gadget sekitar 2.80381–2.80388, dan 1,008 posterior meluluskan diagnostik yang ditetapkan. Keputusan merekod beza learning ≤7e−5 berbanding had kira-kira .168, cosine gradien hampir satu dan tiada perbezaan dikesan sepanjang arah yang diuji. Trajektori exact pernah dilihat semasa semakan hos sebelum run utama; protokol menyatakan tiada parameter diubah selepas itu.

[Inferens] G3 ialah bukti positif yang terhad bahawa hibrid boleh meniru exact pada **minibatch sintetik mudah dan bajet sampling panjang**. z kecil dan R-hat/ESS lulus tidak membuktikan bias sifar; had learning agak longgar, hanya beberapa arah diuji, dan latihan lima kali menggunakan minibatch sama bukan ujian generalisasi. P38 menggunakan teks, minibatch berbeza dan rantai lebih pendek, jadi G3 tidak menjamin hasil P38.

## 2. P38 — kritik eksperimen

[Ukur] Fixture F1–F4 dan Lean direkod lulus: F2 pada lapan window seed 17 `3.61e−16`, F3 max TV `3.14e−15`, dan F4 mempunyai tiga hash trace yang sama untuk satu window serta tiga subset. F4 ialah sampling fixture pendek, **bukan** trajektori latihan hibrid. Tiga hash checkpoint permulaan yang aku kira semula sepadan dengan manifest. F1 melaporkan hanya dua kunci `pw4_center` dan `pw4_cues` dibaca daripada NPZ; ia bukan audit penuh sejarah pembinaan sumber.

[Ukur] `modal_p38.py` memulakan Adam semula pada setiap checkpoint 500 update, lr .01, tanpa clip, dan mengambil 16 minibatch B=16. Exact Δ FIT-dev ialah seed 17 **+.0114466**, 29 **+.0208689**, 43 **+.0190645**; IID masing-masing **+.0118240**, **+.0208834**, **+.0191589**. Peraturan P38 mensyaratkan Δ exact < 0 bagi setiap seed, maka `p38_invalid` dan penghentian sebelum trajektori hibrid adalah betul. `integrity=false` dalam output terhasil kerana baris hibrid dan Δ hibrid kosong selepas stop; ia tidak dengan sendirinya membuktikan checkpoint rosak.

[Inferens] Kenaikan yang hampir sama pada exact dan IID memindahkan perhatian kepada resipi optimisasi, sampling minibatch atau perubahan train→dev, bukan hingar IID atau PT sebagai penjelasan utama. Ia tidak mengasingkan satu punca. F2 menentang bug tanda/gradien yang luas pada contoh itu, tetapi lapan window satu seed tidak menolak semua bug optimizer, split atau data.

[Lean] Untuk Adam baharu dengan bias correction dan `eps_root=0`, langkah pertama setiap koordinat ialah `−η g/(|g|+ε)`. Jika `|g| ≫ ε`, magnitud hampir η, maka ramai koordinat kecil boleh bergerak hampir sama jauh: ini menerangkan **mekanisme yang munasabah** bagi update yang besar. Ia hanya langkah pertama, bukan bukti bahawa 16 langkah pasti menaikkan FIT-dev. Global norm clipping sebelum Adam baharu juga tidak secara automatik mengecilkan langkah pertama sebanding faktor clipping apabila ε kecil; kesan clipping perlu diukur.

[Ukur] Training klasik 6,000 update menggunakan B=128 dan clip 5, dengan purata CE dev IB2 6.9910 berbanding sekitar 7.0851 pada checkpoint 500 update. Perbandingan itu mengubah tempoh, batch, optimizer state dan minibatch; ia menunjukkan sambungan training boleh mencapai loss lebih rendah, **bukan** bahawa reset Adam semata-mata menyebabkan kenaikan 16 langkah. Perbezaan arah train minibatch dengan dev, varians minibatch, besar langkah, curvature atau tahap fit checkpoint kekal pesaing.

[Ukur] Split P38 dibuat secara rawak mengikut **window** daripada 200,000 contoh FIT: 190,000 train dan 10,000 dev. Kod ini tidak menggunakan ID artikel untuk mengelompokkan split. Maka overlap artikel atau konteks hampir sama antara kedua-duanya adalah mungkin; kadar overlap tidak diukur dalam artifak yang disemak.

[Inferens] Overlap yang mungkin mengehadkan generalisasi dan boleh mempengaruhi CE dev, tetapi bukan bukti sebab Δ dev positif; ia sering juga boleh menjadikan dev lebih mudah. Syarat bahawa setiap seed mesti menurun dalam hanya 16 update stochastic pada dev yang bising adalah gate yang sah kerana dipradaftar, namun ketat dan tidak membuktikan objektif training tidak boleh dioptimumkan.

[Ukur] Dua ketidakpadanan spec–kod yang belum aktif memerlukan pembetulan melalui erratum sebelum run seterusnya: §P38.6 menetapkan **lima arah tetap**, tetapi `audit` menambah arah gradien kepada lima arah itu, sehingga enam z apabila norma bukan sifar; ambang Bonferroni dihitung untuk 240, bukan 288 ujian. §P38.6 menyatakan `sd(ΔL_iid)`, sedangkan `learning_ok` menggunakan `sd(ΔL_iid−ΔL_exact)` merentas seed. Untuk data exact/IID sedia ada, literal sd yang direkod ialah .00481, dan sd bagi beza berpasangan kira-kira .00020; toleransi boleh menjadi jauh berbeza. Kedua-dua audit hibrid dan learning gate belum berlaku, jadi ketidakpadanan ini **tidak menyebabkan verdict sejarah**.

[Inferens] Anggaran sd bagi hanya tiga seed yang mempunyai checkpoint berbeza ialah ukuran hingar yang tidak stabil; beza berpasangan mungkin lebih khusus kepada perubahan IID tetapi tidak sama dengan ketetapan beku, dan kedua-dua ukuran mempunyai tafsiran berbeza. Pilih serta kalibrasi definisi sebelum keputusan baharu; jangan ubah keputusan P38 secara retroaktif.

## 3. P38 — kritik hipotesis dan nilai semantik

[Inferens] P38 **belum menguji** sama ada latihan gadget PT atas data sebenar boleh meniru exact: kembar exact gagal gate dahulu dan `rows=[]`. Ia tidak menyangkal atau mengesahkan hipotesis hibrid. G1–G3 masih menyokong bahagian sintetik yang diuji; F4 P38 hanya menunjukkan parity pada satu fixture. Saiz sampel PT yang lebih pendek, mixing pada teks dan trajektori berbilang langkah tetap terbuka.

[Ukur] Pada FIT-dev P38 selepas 6,000 update, CE lebih rendah lebih baik: IB2 **6.9910**, B1w cue-blind **6.9252**, B2 **6.8829**, B2-d6 **6.8939**. Beza IB2−B1w kira-kira **+0.0658 nats per cue** dalam laporan ini; IB2 kalah kepada B1w pada ketiga-tiga seed yang dilog. B1w dan IB2 bukan pasangan model yang sama dengan suis konteks sahaja: family dan parameter juga berbeza.

[Inferens] Bacaan jujur: dalam tugasan ramal jiran pw2 dan resipi yang diuji, IB2 tidak memanfaatkan tambahan konteks sehingga mengatasi baseline cue-blind yang dilatih berasingan. Ini bukti amaran tentang nilai **predictive** model pada split pembangunan tersebut. Ia bukan ukuran langsung accuracy sense/WSD, bukan bukti IB2 tidak pernah memanfaatkan konteks, bukan perbandingan causal khusus kesan mematikan konteks, dan bukan bukti model selamanya tidak boleh diperbaiki. Ujian context-on/off checkpoint yang sama, dengan bootstrap artikel/target pada split yang sesuai, ialah diagnostik lain; jangan menyamakan CE dengan AUC S1 empat-cue.

## 4. Lean

[Lean] Dengan Lean 4.36.0 dan Mathlib pin projek, arahan dari `theory/`: `lake env lean P38Critic.lean` — exit **0**. `adam_first_step` membuktikan identiti langkah pertama di atas untuk nombor real dengan β₁≠1 dan β₂≠1; `adam_first_step_abs_le` memberi `|Δ|≤η` apabila η, ε ≥0; `adam_first_step_eps0` menyatakan kesamaan |Δ|=η untuk ε=0 dan g≠0; `sign_step_sq_norm` mengira norma kuasa dua untuk langkah tanda. `#print axioms` bagi setiap satu: `[propext, Classical.choice, Quot.sound]`; tiada `sorryAx`.

[Lean] `lake env lean G1Grad.lean` — exit **0**; `hasDerivAt_logsumexp2` dan `hasDerivAt_loss` masing-masing menggunakan `[propext, Classical.choice, Quot.sound]`. `lake env lean G3Linear.lean` — exit **0**; ia membuktikan perbezaan gradien berwajaran linear dalam ralat posterior untuk dua state dan jumlah terhingga. Salinan sementara dengan `#print axioms` untuk `binary_weighted_diff` dan `weighted_sum_diff` turut lulus exit **0**; kedua-duanya bergantung pada `[propext, Classical.choice, Quot.sound]`.

[Inferens] Teorem Lean bersyarat pada definisi nombor real, bias correction dan andaian yang dinyatakan. Ia tidak memeriksa konfigurasi Optax/JAX secara menyeluruh, floating-point, arah perubahan dev, konvergensi PT, atau penggunaan pada cip.

## 5. Satu tindakan seterusnya yang terhad

[Inferens] **Cadangan: satu audit optimizer berpasangan, lokal dan post hoc** — dari tiga checkpoint 500-update yang hash-nya disahkan, banding 16 update exact pada minibatch yang dipadankan dengan reka bentuk 2×2: Adam fresh versus state asal yang dipulihkan secara reproducible, dan B=16 versus B=128; kekalkan learning rate serta dasar clipping yang sama dalam empat arm. Rekod loss train pada minibatch semasa, loss FIT-dev, norma update/gradien dan perbezaan reconstruction checkpoint, tanpa memilih hyperparameter terbaik berdasarkan FIT-dev sebagai bukti confirmatory. Ini membezakan kesan reset dan batch dengan lebih baik, walaupun masih tidak membuktikan generalisasi atau memisahkan semua interaksi. Bekukan analisis sebelum menjalankannya dan biarkan verdict P38 kekal.

[Inferens] Anggaran kos **Modal USD 0** untuk tindakan lokal ini; tiada job semasa Modal dijeda dan tiada extro-sim. Kos pengguna bagi CPU/waktu tempatan tidak diukur. Rekod kumulatif sedia ada kira-kira USD 2.07 daripada siling USD 5 ialah anggaran pada kadar 3×, bukan invois disahkan; baki nominal kira-kira USD 2.93. Sebarang cadangan cloud seterusnya memerlukan unjuran baharu dan keputusan pengguna.
