# Semakan bebas P42–P44: invarians, cluster flip dan latihan hibrid

[Ukur] Skop: `sense-mechanism-gate`. Semakan bermula pada `608a08f`; HEAD bergerak ke `66c2623` semasa audit, yang merekod keputusan bajet pengguna, tanpa mengubah kod atau keputusan P42–P44. Sumber: protokol P40–P44, `ISING_B_RESULTS.md` P40–P44, `P41_CRITIC.md`, `TERRA_P41_REVIEW.md`, source, ujian dan tiga JSON/log. Astra 6.2 High mengaudit mekanisme MCMC dan gate; Terra menyemak sendiri kod, artifak dan pengiraan. Tiada SemCor, holdout, PW-EVAL atau kunci `eval_*` dibaca; tiada training atau cloud/hardware dijalankan.

## A. Kritik eksperimen

### 1. P42: ujian invarians bukan bukti seluruh joint law

[Ukur] `.p42_results.json`: 184 ujian, `max_abs_z=2.97209`, had `4.04`, verdict `p42_invariant`; F1–F4 lulus. `scripts/run_p42.py:124` menguji tiga sasaran pada dua checkpoint direkonstruksi, 50,000 ensemble setiap sasaran, lima rung, `P(h)`, `P(B)` dan `P(h∩A)` sebelum/selepas Gibbs, serta selepas parity swap 0 dan 1. S2 dan S3 masing-masing bermula daripada S1 yang sama; kedua-dua parity diuji berasingan. Empat ujian tambahan ialah conditional dalam-A selepas 1/10 langkah.

[Inferens] Data menyokong bahawa **statistik yang diukur** tidak menunjukkan hanyutan melebihi had pada contoh dan ketepatan ini. Ia tidak membuktikan persamaan penuh product-rung joint law, kebebasan antara rung, auxiliary tersembunyi atau semua fungsi state; perbezaan joint boleh mempunyai marginal yang sama. Ini juga bukan bukti kernel sempurna atau penjelasan tunggal bagi residual P41. Ujian berasaskan threshold tidak menunjukkan bias kecil sifar, dan target telah dipilih selepas pemerhatian P40.

[Ukur] F2 membandingkan cold logical state satu langkah melalui code path yang berkongsi komponen; F3 membandingkan dua laluan enumerasi yang juga berkongsi struktur model (`run_p42.py:109–121`). Ia fixture berguna, bukan dua pelaksanaan yang sepenuhnya bebas. `P42Swap.lean` membuktikan identiti aliran Metropolis untuk berat positif, dengan andaian nisbah yang betul; ia tidak mengesahkan penggunaan tenaga atau RNG dalam Python.

### 2. P43: set flip, tenaga penuh dan komposisi

[Ukur] `scripts/run_p43.py:16–32` mengumpulkan enam daun setiap cue dan 15 auxiliary yang kedua-dua endpointnya berada dalam cue itu. `run_z1g.py:34–43` menambah tepat satu auxiliary bagi setiap edge non-h; edge yang melibatkan h dikekalkan terus. Kod memeriksa bahawa setiap edge non-h mempunyai kedua-dua endpoint sama ada di dalam atau di luar cue yang dipilih. Pada graf semasa `run_r5_thrml.py:82`, tiada edge daun silang-cue atau auxiliary h–daun; bias auxiliary ialah 0. Andaian-andaian ini penting untuk membatalkan auxiliary; graf atau bias baharu perlu diaudit semula.

[Ukur] Pemeriksaan bebas lokal: dari `.p40_critic_theta.npz` pada t5, dua set cue k=1/k=2, lima rung, setiap cue dan 1,000 state rawak bagi setiap kes: **15,000 state**, auxiliary dipadankan dengan `Z.gadget` dan ketiadaan edge silang/zero bias diperiksa. Aku mengira skor penuh `Σ b_i s_i+Σ J_ij s_i s_j` dan skor logical dengan pengiraan NumPy sendiri; maksimum `|ΔlogP_full−ΔlogP_logical| = 1.78e−14`, di bawah had F3 `1e−12`. Flip dua kali memulangkan state asal. Ini menggunakan graf daripada kod projek, bukan bukti semua graf masa depan.

[Inferens] Untuk graf ini, setiap sebutan auxiliary `t(a x+b y)` kekal apabila x, y dan t diterbalikkan serentak; edge logical dalaman `xy` juga kekal. Edge pusat–daun dan bias daun berubah dan disertakan dalam skor logical. Oleh sebab proposal yang ditentukan bagi satu cue ialah involution, proposal reverse mempunyai peluang yang sama; acceptance `min(1, exp(ΔlogP))` menggunakan perubahan penuh yang sama. Ini menyokong ketepatan MH secara matematik pada model dan aritmetik yang dinyatakan, bukan bukti floating-point/kernel sebenar untuk semua parameter.

[Inferens] Jika setiap kernel Gibbs mengekalkan target rung, setiap CF mengekalkan rung yang sama, dan swap betul mengekalkan product law, **komposisi** Gibbs → CF → swap mengekalkannya. Susunan CF cue yang tetap tidak perlu menjadikan keseluruhan scan reversible; invarians komposisi sudah mencukupi. Swap logical sahaja memerlukan auxiliary terms yang sama antara rung; ia benar untuk ladder κ semasa yang diaudit, tetapi tidak secara automatik benar jika rung juga mengubah gandingan auxiliary atau β.

[Ukur] `.p43_results.json`: 90 ujian invarians observable, `inv_max_abs_z=3.40665` di bawah `3.86`; F3 yang direkod maksimum `7.11e−15`; 160 baris kalibrasi unik, 20/20 CF converged pada setiap sasaran. OLD z̄ T1/T2/T3 `6.29/5.20/3.38`, CF `−.246/.048/−.066`. Keputusan menyokong `p43_calibrated` bagi empat sasaran dan seed yang diuji.

[Inferens] P43 menunjukkan peningkatan besar pada kes yang memotivasikan reka bentuk CF, bukan jaminan bagi basin bergeometri lain atau distribution masa depan. `run_p43.py:89` mengira perubahan label basin **slot cold** antara sampel berturutan; swap juga boleh menukar label itu, maka angka `crossings` dalam jadual bukan semestinya lintasan Gibbs atau CF sebuah replika fizikal. Ujian invarians P43 hanya memeriksa tiga observable, bukan keseluruhan joint distribution.

### 3. P44: statistik, fidelity dan keputusan

[Ukur] `.p44_results.json` dan `.p44_log.txt`: 1,152/1,152 posterior lulus kriteria `converged`, `max_abs_z=3.5801`, `max_abs_zd=2.7634`, `max_tau=2.7652`, `min_cos=.9998846`; 24 audit `(seed,t)` unik dengan enam arah dan nilai finite. `d_hyb/median(d_iid)` ialah `.32697/.13168/.16237`. F1–F4, Lean dan R1 direkod lulus; `integrity=true`, `cost_ok=true`, verdict `p44_pass` konsisten dengan `run_p44.py:56–67`. Tiga ujian fail-closed P44 bersama ujian P42/P43 selesai **6/6**, exit 0.

[Ukur] P44 menggunakan minibatch P40 t=0..7 dengan sengaja supaya dua window sukar yang sudah diketahui muncul, tetapi trajectory θ hibrid P44 berubah dan seed sampler berbeza (`key(44)`). Pada enam posterior dalam dua window itu, max |z| ialah `2.7124`; contohnya t5 full oracle `.409153` vs mean `.406531`. Ini bukan ulangan buta atau perbandingan tepat pada θ P40 yang sama. Tiga seed berkongsi dataset dan hanya satu trajectory hibrid per seed.

[Inferens] R-hat, ESS dan SE lebih meyakinkan untuk observable h apabila CF menyeberangi basin yang sebelum ini melekit, tetapi tidak menjamin semua auxiliary/cue mode bercampur atau membuktikan sifar bias. SE kod ialah SD 32 chain means dibahagi √32 (`run_r5_thrml.py:153`); ia masih boleh mengecil apabila semua chain terlepas mode yang sama. Simpan dan banding trace, occupancy, replikasi bebas dan ketidakpastian terhadap oracle untuk mengkalibrasi had; mean CF acceptance yang dilog merentasi rung/cue/masa boleh menyembunyikan penerimaan yang sangat rendah bagi satu cue.

[Inferens] Gate fidelity hanya mengukur jarak L2 parameter **pada langkah 8** berbanding 3× median daripada 10 trajectory IID dengan M=1000 (`run_p40.py:61`). Ia boleh melepasi bias kecil, kesilapan setempat pada satu posterior atau perbezaan sementara yang kemudian saling membatalkan. Satu trajectory hibrid per seed tidak menetapkan kuasa atau false-pass rate; nilai `.33/.13/.16` menunjukkan jarak akhir dalam ambang tersebut, bukan equivalence untuk semua langkah atau jangka panjang. P44 tidak menyelesaikan kelemahan semantik S1/S1b.

[Ukur] Pengiraan `scipy.stats.norm.isf(.005/1152)=4.44767` dan `norm.isf(.005/144)=3.97818`, jadi cutoff beku `4.45/3.98` sepadan selepas pembundaran ke arah lebih ketat. Tetapi setiap keluarga posterior dan gradien masing-masing diberi α=.01; gabungan dua keluarga dijamin paling banyak kira-kira **.02** oleh union bound jika setiap ujian dikalibrasi, bukannya keseluruhan .01 seperti frasa `§P44.4`. Ujian normal memerlukan asumsi tambahan. Sebagai sensitiviti, jika statistik posterior benar-benar `t₃₁`, `1152×2×P(t₃₁>4.45)≈.119` ialah union bound, bukan kadar false positive sebenar; pergantungan dan hukum sebenar tidak diketahui.

### 4. Ketepatan fail-closed dan sejarah spec

[Ukur] Dua counterexample tempatan **tanpa mengubah kod**: `run_p43.decide(True,[{'z':4.0}],[],160)` memberi `p43_invalid`. Dalam `run_p43.py:152`, bahagian B memang dilangkau jika invariance A gagal, lalu semakan bilangan baris di `:96` menghalang verdict `p43_not_invariant`; ujian unit hanya menyuntik baris lengkap secara buatan. Keputusan P43 sebenar lulus A dan mempunyai 160 baris unik, jadi counterexample tidak mengubah verdict sejarah.

[Ukur] `run_p44.decide(True,True,True,complete_rows,[],True)` memberi `p44_pass`: integriti baris posterior tidak memeriksa bilangan/keunikan audit gradien, dan `g_norm=NaN` juga boleh mengelak pemeriksaan cosine kerana perbandingan dengan lantai menjadi false. Kes sebenar mempunyai **24 audit unik, enam arah setiap satu, semua finite**, jadi kelemahan ini tidak membuktikan P44 salah. `run_p42.decide` dan `run_p43.decide` juga tidak mengesahkan semua kunci/kuantiti ujian yang dijangka secara menyeluruh; tiga artifak yang dibaca masing-masing mempunyai bilangan dilog yang sepatutnya.

[Ukur] `git show --stat` menunjukkan P42 spec `d2290a5` mendahului commit `4abd81f` yang mengandungi **kod dan hasil serentak**; P43 spec `c3b8690` mendahului `b4ac976` yang juga mengandungi kod dan hasil serentak; P44 spec `ae1bab3` mendahului kod `23056f4` dan hasil `5560785`. Ini menunjukkan susunan commit, tetapi P42/P43 tidak mempunyai commit kod berasingan sebelum hasil: sejarah Git sahaja tidak membuktikan masa kod atau eksperimen sebenar dilaksanakan. Tiada perubahan spec post hoc yang dikenal pasti dalam commit yang diperiksa. P44 sengaja mengubah T dan kunci selain menambah CF, seperti yang dinyatakan di §P44.3, jadi ia bukan perbandingan hanya satu perbezaan pada keseluruhan run.

## B. Kritik hipotesis dan laluan Z1

[Inferens] P42–P44 menyokong **proof of concept** bahawa simulator THRML bersama host-side CF dan PT boleh menghasilkan gradien/trajectory yang hampir dengan exact untuk lapan update IB2 k≤2 pada window yang diuji. P43 menambah bukti untuk basin yang telah dikenal pasti. Bukti ini belum menunjukkan latihan panjang yang stabil, generalisasi merentasi pelbagai bentuk basin, kelebihan semantik, scaling k>2 atau performance/energy fizikal.

[Inferens] CF membalikkan daun **dan** auxiliary sebagai operasi host pada state penuh (`run_p43.py:35–44`); native block Gibbs pada cip bukan operasi yang sama. Jalan Z1 memerlukan pengesahan boleh baca dan menulis state yang diperlukan, sincronisasi, kos host/device dan swap, kebolehprograman parameter/zero edge, serta julat dan resolusi coupling. Tiada dakwaan bahawa interface Z1 kini menyediakan semua operasi ini. Jika tiada full-state write, pendekatan ini mungkin memerlukan mekanisme berbeza; itu belum ditunjukkan.

[Inferens] Ramalan yang masih boleh gagal ialah bahawa window atau checkpoint baharu mempunyai **mode yang tidak berkaitan dengan flip semua enam daun**, atau acceptance CF terlalu rendah sehingga bias kembali pada horizon lebih panjang. Pesaing paling kecil: CF menyelesaikan basin terbalik yang dipilih, tetapi ada satu basin lain yang jarang dan tidak ditangkap oleh observable h atau gate endpoint. Keputusan sekarang tidak membezakan pesaing itu daripada generalisasi yang berjaya.

## Lean

[Lean] Pada Lean 4.36.0/Mathlib pin projek, dari `theory/`: `lake env lean P42Swap.lean`, `lake env lean P43ClusterFlip.lean`, dan salinan sementara `G3Linear.lean` dengan `#print axioms` masing-masing exit **0**. Teorem `mh_swap`, `mh_flow_min`, `aux_term_invariant`, `involution_detailed_balance`, `binary_weighted_diff` dan `weighted_sum_diff` masing-masing melaporkan `[propext, Classical.choice, Quot.sound]`, tanpa `sorryAx`.

[Lean] Audit tambahan `%TEMP%/P44CompositionAudit.lean`, `lake env lean $env:TEMP/P44CompositionAudit.lean`, exit **0**: untuk finite-state law `lawStep`, jika `lawStep G π=π`, `lawStep C π=π` dan `lawStep S π=π`, maka `lawStep S (lawStep C (lawStep G π))=π`. `#print axioms gibbs_cf_swap_invariant` memberi `[propext, Classical.choice, Quot.sound]`. Ini membuktikan komposisi **di bawah premis invarians**; tiada premis bahawa kod sebenar memenuhi hukum itu dibuktikan oleh teorem. Proof tidak membuktikan ergodicity, ketepatan statistik atau hardware.

## Satu tindakan seterusnya

[Inferens] **Repair the measurement:** sediakan erratum dan regression tests fail-closed untuk **satu audit gate** yang memastikan P43 melaporkan invariance failure apabila B memang sengaja tidak dijalankan, serta P44 menolak audit yang hilang, pendua atau non-finite sebelum verdict. Semak terhadap spec beku dan kekalkan verdict sejarah; jangan lancarkan run atau ubah protokol/kod dalam semakan ini. Kos cloud bagi audit rancangan/ujian lokal: USD 0.
