# Semakan bebas P41 — stationary init pada posterior sukar

[Ukur] Skop: branch `sense-mechanism-gate`, HEAD `b9f0d12`; spec P41 `222b337`, `scripts/run_p41.py`, `.p41_results.json`, `theory/P41Stationary.lean`, rekod P40/P41 dan `tests/test_p41.py`. Astra 6.2 High menyemak statistik rare event dan alternatif kernel; Terra mengira semula nilai penting dan meneliti kod. `notes/P41_CRITIC.md` belum tersedia semasa semakan. Tiada SemCor, holdout atau PW-EVAL dibuka; tiada model baharu dilatih atau cloud/hardware digunakan.

## 1. Kritik eksperimen

[Ukur] F1–F4 direkod lulus: rekonstruksi 48 oracle pada t5/t6 hingga `≤7.8e−16`, F2 satu trace h init default sama bit, F3 T1 rung sejuk dengan 100,000 draw memberikan h-z `−.037` dan basin-z `−.612`, dan Lean exit 0. Keputusan mengandungi 40 gabungan `(target,k,arm)` unik. Test tempatan `.venv/Scripts/python -m unittest tests.test_p41` lulus **1/1**. Mengikut jadual keputusan beku, E gagal kalibrasi pada T1 dan T2, maka `p41_kernel_or_se` adalah verdict yang betul.

[Inferens] Verdict itu ialah **nama cabang aturan P41**, bukan bukti bahawa kernel rosak atau SE terbukti salah. F2 memeriksa satu trace h pada satu tetapan, bukan semua state, ladder dan RNG. F3 memeriksa dua marginal T1 pada rung sejuk sebelum dinamika, bukannya keseluruhan joint 5 rung, conditional auxiliary dan setiap sasaran. T3 lulus dengan lima seed menyokong kawalan pada contoh itu sahaja; ia tidak menolak bug yang hanya muncul pada T1/T2.

[Ukur] Dalam lima seed, z̄ default D untuk T1/T2/T3 ialah `+7.104/+5.481/+3.152`, manakala stationary E `−2.402/−2.511/−.179`. Untuk T1, anggaran mean purata D `.6353` berbanding oracle `.40918`; E `.4013`. Pada T1 E seed 0, basin B tidak dilawat dalam rekod cold, mean `.381125`, SE `.002555`, z `−10.978`, namun R-hat `1.00025` dan ESS `32000`. T2 E mencatat hanya 26 sampel cold dalam B daripada 160,000 bacaan merentas lima run; bacaan bersiri sangat berkorelasi, jadi angka itu bukan 160,000 Bernoulli bebas.

[Inferens] Hasil berpasangan D berbanding E menyokong **komponen transient yang bergantung kepada permulaan** dalam jadual yang diuji. Rekod basin dikira selepas warm-up dan sepanjang sampling; ia tidak merekod secara langsung bilangan basin pada saat `hinton_init`, jadi dakwaan bahawa terlalu banyak chain *sudah* berada di B sejurus selepas init lebih kuat daripada ukuran yang ada. Pemulihan E tidak membuktikan kernel atau swap betul.

[Ukur] Jisim basin cold ialah T1 `0.031488` dan T2 `0.0020747`. Bagi 32 draw cold yang bebas pada **saat init sahaja**, kebarangkalian tiada draw B ialah `(1−p)^32`: kira-kira **35.9%** untuk T1 dan **93.6%** untuk T2; jangkaan bilangan ialah sekitar 1.01 dan .066. Angka ini dikira terus daripada kebarangkalian binomial, bukan ukuran sepanjang PT. Swap dengan empat rung lain dan pergerakan selepas init mengubah peluang melawat B.

[Inferens] Rare event bersama rantai yang melekit ialah penjelasan munasabah untuk taburan z yang sangat tidak simetri dan SE yang kecil apabila basin tidak terwakili. Tetapi SE yang terstudent dengan 32 purata rantai boleh mempunyai ekor berat walaupun estimator purata unbiased; z̄ negatif daripada lima run tidak membuktikan bias jangkaan atau kernel rosak. `|z̄|≤3/√5` mengandaikan z terkalibrasi seperti normal dan run bebas; justeru ia **peraturan beku**, bukan kalibrasi empirikal yang sudah dibuktikan pada kes rare event.

[Ukur] **Semakan tambahan terhadap definisi basin:** `basin_star` memilih kluster daripada satu keadaan joint paling berat bersyarat h=−1, walaupun prosa menyebut mod *marginal* kluster. Keduanya tidak sama secara umum. Pada T1 dan T2, enumerasi lokal menggunakan `.p40_critic_theta.npz` mendapati kedua-dua kaedah memilih kluster yang sama dan memberikan jisim B masing-masing `.031488` dan `.002075`; jadi ketidakpadanan definisi ini tidak mengubah dua angka itu pada checkpoint yang disemak. Pengiraan ini menggunakan parameter direkonstruksi, bukan pembacaan dataset.

[Ukur] **Had penjelasan “hanya terlepas B”, T1 E seed 0:** oracle `q=.40917749`, jisim B `p=.031488` dan mean cold diperhati `.381125` dengan B kosong. Oleh sebab `0≤P(h=+1|B)≤1`, nilai exact conditional di luar B mestilah sekurang-kurangnya `(q−p)/(1−p)=.389969`. Itu lebih tinggi daripada mean diperhati di luar B sebanyak `.008844`; walaupun B diberi kebarangkalian h=+1 maksimum 1 dan conditional luar B ditetapkan pada mean yang diperhati, jumlah hanya `.400612`.

[Inferens] Oleh itu, kehilangan B **sahaja** tidak menerangkan seluruh ralat titik tersebut jika mean luar B yang diperhati dianggap sebagai conditional exact. Turun naik sampling dalam luar-B, sub-basin lain, atau masalah kernel/estimator masih mungkin. Perbandingan itu bukan ujian signifikan yang bebas dan tidak membuktikan satu mekanisme tertentu.

[Inferens] `decide` menyemak bilangan 40 dan z finite, tetapi tidak mengesahkan keunikan semua kunci; artifak semasa mempunyai 40 kunci unik, jadi kelemahan fail-closed untuk run masa depan itu tidak mengubah verdict sejarah. Input D/E berkongsi kunci; kesamaan C0 konsisten dengan coupling rantai cepat tetapi kedua-dua lengan bukan replikasi bebas.

## 2. Kritik hipotesis: Ising IB2 dan ladder κ

[Inferens] P40 dan P41 menunjukkan bahawa **resipi semasa** dengan hinton init, warm 200, N=1000, 32 chain dan ladder κ-sahaja tidak boleh diharap pada semua posterior teks yang telah diuji. P41 menambah bukti bahawa keadaan awal penting dan penilaian kes jarang bermasalah. Ini tidak membuktikan bahawa latihan hibrid IB2 mustahil, bahawa keseluruhan model semantik gagal, atau bahawa menambah langkah sahaja pasti membaiki semuanya.

[Inferens] Pembaikan yang patut disiasat selepas audit kernel termasuk ladder yang turut melemahkan gandingan intra-cue atau keseluruhan Hamiltonian, kawalan permulaan dan kaedah pensampelan rare basin. Menukar gandingan bermakna setiap rung perlu bias normalizer serta auxiliary dan tenaga swap yang konsisten; tempoh, kadar swap, ketepatan dan kos mesti diuji semula. Penambahan C sahaja mengurangkan risiko terlepas tetapi bukan jaminan mixing; stationary exact init di P41 menggunakan enumerasi dan bukan penyelesaian skala atau cip yang sudah ditunjukkan.

[Inferens] Jika kernel mengekalkan taburan exact, percubaan stationary bebas yang banyak akan mempunyai purata raw h dan basin yang serasi dengan oracle dalam ketidakpastian yang dikalibrasi, walaupun z setiap run boleh berat sebelah secara bentuk. Sebaliknya, penyimpangan raw yang boleh diulang sejurus selepas sub-langkah Gibbs atau swap di bawah init product-stationary akan menyokong audit implementasi; kegagalan statistik sedemikian masih perlu dipisahkan daripada pepijat pada init atau oracle.

## 3. Lean

[Lean] Dalam Lean 4.36.0 dan Mathlib pin projek, arahan dari `theory/` ialah `lake env lean P41Stationary.lean` — **exit 0**. `stationary_iterate` menyatakan `step P π = π → (step P)^[n] π = π`; `stationary_expectation` memindahkan identiti itu ke finite-sum expectation; `comp_preserves` menyatakan komposisi dua langkah yang masing-masing mengekalkan π juga mengekalkannya. `#print axioms` bagi ketiga-tiganya: `[propext, Classical.choice, Quot.sound]`, tanpa `sorryAx`.

[Inferens] Andaian invarians ialah premis, bukan sesuatu yang Lean semak pada THRML, pasangan swap, keadaan product-rung atau implementasi init. Teorem tidak membuktikan z normal, SE terkalibrasi, finite-run mixing atau pelaksanaan pada cip.

## 4. Satu tindakan seterusnya

[Inferens] **Cadangan: satu audit invarians satu-segmen secara lokal** pada T1 dan T2 yang dipilih P41. Bekukan parameter dan bina, contohnya, 20,000 ensemble product-rung bebas daripada init exact termasuk auxiliary; ukur h, indikator B dan `h∩¬B` sebelum update, selepas satu blok/sapuan Gibbs, dan selepas swap setiap pariti. Bandingkan purata mentah dengan exact rung masing-masing, dengan seed, toleransi dan pembetulan ujian dibekukan dahulu; sertakan ujian fixture kecil yang menyemak joint init dan tenaga silang. Ini memisahkan hanyutan implementasi awal daripada kegagalan self-normalized z, tetapi lulus dalam toleransi tidak membuktikan tiada bug atau mixing jangka panjang. Saiz sampel perlu disahkan sesuai untuk rare B sebelum run; kawalan ini bersifat diagnostik post hoc, bukan verdict P41 baharu.

[Inferens] **Anggaran Modal USD 0**, kerana cadangan menggunakan CPU lokal dan tidak melatih model. Runtime dan RAM belum diukur; hentikan jika melebihi sumber lokal yang munasabah. Baki nominal sebelum pengawal USD 4.75 kira-kira **USD 1.27**, berdasarkan rekod anggaran sebelumnya; sebarang penggunaan Modal memerlukan kelulusan pengguna, dan extro-sim belum dibenarkan.
