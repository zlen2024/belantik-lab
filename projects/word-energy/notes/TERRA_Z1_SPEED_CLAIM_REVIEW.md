# Semakan dakwaan kelajuan gadget pada Z1

[Ukur] [Terra] Skop: `sense-mechanism-gate`, HEAD `70c5275`; P32–P34, `Z1GPT_CRITIC.md`, `TERRA_Z1GPT_REVIEW.md`, `Z1_CLAIMS_CHECK.md`, kod sampling, artifak `.z1gw_results.json`/`.z1gw_traces.npz` dan MLflow `1290632b90434cf89922cf6c91e5443e`. Astra 6.2 High menyemak reasoning dan angka secara berasingan; Terra menyemak semula dan bertanggungjawab atas laporan. Tiada spec/verdict/kod diubah, model dilatih, cloud/Modal/hardware digunakan, SemCor/holdout/GATE/PW-EVAL dibuka, atau push dilakukan.

[Inferens] [Terra] **Dakwaan pengguna sebahagiannya betul.** Pada cip, masa sebenar atau tenaga per effective sample boleh berbeza kerana cara update dilaksanakan. Tetapi jika cip menjalankan **kernel PT keseluruhan yang sama**, lebih cepat per langkah tidak menghapuskan nisbah korelasi dalam **bilangan langkah**. Sama ada kelebihan parallelism cukup mengatasi nisbah tersebut dan kos host/flash masih belum diketahui; tiada prestasi cip diukur.

## 1. Apa yang sebenarnya diukur

[Ukur] [Terra] MLflow `z1gw-wstar` berstatus FINISHED dan artifaknya sama dengan `.z1gw_results.json`; verdict beku `wrep_h_slow`. Keenam-enam packed cold h traces `.z1gw_traces.npz` sepadan dengan SHA-256 yang dilog; mean dan ESS dapat dikira semula daripada trace. Terdapat tiga seed gadget dan tiga seed original, dengan `N=8000` segmen bacaan, `C=32`, 500 segmen warm-up, 2 sweep per replika per segmen dan lima rung PT. Ladder κ dan Δ_s, swap host dan observable cold h adalah sebahagian kernel yang dibandingkan.

[Ukur] [Terra] τ yang dilaporkan **bukan ukuran masa fizikal** dan bukan anggaran ACF langsung: kod mengira `τ̂ = C·N/ESS`, dengan ESS batch-means berdasarkan variasi min 32 chain dan variance pooled h. Gadget: `89.23, 133.70, 157.11` segmen; original: `27.69, 21.03, 29.13`; nisbah mengikut label seed `3.222, 6.357, 5.393`, median `5.393`. Seed bernombor sama dipadankan untuk laporan, tetapi kunci RNG dilipat dengan arm yang berlainan; ia bukan common-random-number pairing.

[Inferens] [Astra, disemak Terra] Ketiga-tiga run gadget lulus gate R-hat/ESS dan |z| pada W*, tetapi itu tidak membuktikan convergence sempurna atau bias sifar. Hanya tiga anggaran nisbah, satu window sintetik dan satu jadual diuji; tiada CI untuk median nisbah. τ̂ di sini ialah anggaran finite-run, diinterpretasi sebagai integrated autocorrelation time untuk h di bawah andaian kecukupan mixing/stationarity; jangan memindahkan angka kepada semua checkpoint, tail, metrik atau jadual swap. H_slow didukung mengikut gate beku, bukan bukti kausal bahawa spin bantu sahaja puncanya. Acceptance/round trips yang hampir sama tidak mengenepikan semua masalah ladder atau local dynamics.

[Ukur] [Terra] Satu chain gadget seed 2 direkod sebagai outlier `|z_c|=4.15`; ia deskriptif dan gate P34 masih lulus. Setiap chain dalam trace mempunyai sekurang-kurangnya 2 cold flips, tetapi flip yang diperhatikan sahaja tidak menjamin semua basin telah dieksplorasi. Fixture tanpa sampling `.venv/Scripts/python -m unittest tests.test_z1gw.Decision -v` lulus 1/1, exit 0; ini menguji jadual keputusan, bukan simulator/cip.

## 2. Dua maksud “lambat”

[Inferens] [Terra] **Algoritma:** kiraan korelasi dalam segmen bergantung pada kernel Markov yang dilaksanakan, observable, taburan dan aturan baca. Jika seluruh kernel — termasuk lima rung, dua sweep, pemilihan swap, readout cold dan peralihan state — sama pada hardware, hukum trace yang stationary dalam indeks langkah sama, maka τ teori dalam langkah yang sama juga sama. Hardware yang sekadar mempercepat jam tidak menjadikan 5.4 langkah berkorelasi bertukar menjadi satu langkah berkorelasi. Ini andaian perbandingan ideal; persamaan kernel tidak dibuktikan oleh penggunaan nama THRML atau Z1.

[Inferens] [Terra] **Hardware:** masa/tenaga untuk setiap segmen PT boleh berubah dengan masa fasa, berapa p-bit dikemas kini serentak, 43 berbanding 13 spin, jumlah replika/perkakasan, memory, komunikasi, normalizer klasik, swap, reprogramming dan pengesahan ketepatan. Untuk observable dengan variance sasaran sama, cukup sampel dan estimator yang sah, masa per effective sample secara kasar bertambah dengan `τ × kos per segmen`. Burn-in, bias, ketidakpastian τ, latency, throughput dan penggunaan tenaga tambahan perlu dinilai berasingan.

[Ukur] [Terra] Graf gadget k=2 mempunyai 43 spin, 72 edge dan dua blok; graf asal mempunyai 13 spin, 42 edge dan tujuh blok apabila edge penuh bukan sifar. Graf asal K7 mengandungi segi tiga dan **bukan graf langsung native Z1 bipartite**; menganggapnya sebagai program tujuh fasa pada cip yang sama ialah model hipotetikal, bukannya baseline Z1 yang sudah tersedia. Placement gadget pada offset diterbitkan ialah sijil kombinatorik dengan andaian edge tambahan boleh dimatikan, bukan bukti backend fizikal.

## 3. Adakah kernel cip sama?

[Ukur] [Terra] [Paper *Thermalizing Stochastic Programs* §II.2](https://arxiv.org/html/2608.01615v2) menerangkan update probabilistik p-bit dan dua kelas warna yang dikemas kini bergilir. Pada model ideal, coupling simetri, bias dan β yang dipadankan, rule ini sepadan dengan block Gibbs dua warna yang digunakan THRML. Paper ialah penerangan seni bina/model; ia tidak menunjukkan hasil P34 pada cip atau keseluruhan ladder dan swap PT projek.

[Inferens] [Terra] **Ketepatan dan quantization:** pembundaran, clipping, offset dan drift J/bias boleh menjadikan coupling gadget berbeza daripada ideal (Z1G melaporkan auxiliary hingga kira-kira 2.25 untuk grid, dan nilai sebenar range/precision belum disahkan). Ini boleh menaikkan **atau** menurunkan τ — contohnya halangan lebih rendah kadang-kadang mempercepat lompat — sambil mengubah taburan target. Hasil lebih laju tidak boleh dikira kejayaan jika posterior atau O2 menjadi bias. Hinging kepada simetri penting; directional couplings tidak simetri boleh menghasilkan stationary law yang bukan Boltzmann sasaran.

[Inferens] [Terra] **Noise dan β:** random updates yang mematuhi conditional Gibbs dengan parameter yang sama ialah sebahagian kernel, bukan faktor tambahan yang mesti merosakkannya. Analog noise, correlated RNG, time drift atau effective β berbeza boleh mengubah conditional, τ dan/atau taburan; kesannya boleh mempercepat atau memperlahankan mixing. Kalibrasi effective `βJ` dan `βb` pada setiap rung perlu, termasuk Δ_s. Jika seluruh suhu berubah, identiti marginal gadget perlu disemak semula: ketepatan pada β=1 tidak automatik bagi coupling fizikal tetap dan β lain.

[Inferens] [Terra] **Timing/asynchronous:** random-scan single-site Gibbs exact atau continuous-time dynamics yang memenuhi syarat stationarity boleh mengekalkan taburan tetapi mempunyai τ yang berbeza, jadi lebih cepat atau lebih lambat dalam unit yang didefinisikan. Update serentak dengan stale neighbours, delay atau ketidaksimetrian boleh pula menyimpang daripada detailed balance dan mengubah taburan. Dua fasa yang sama nama tidak membuktikan kesamaan coupling antara node, jadual, independence p-bit atau masa; perlu validasi conditional, joint/marginal dan transition kernel.

## 4. Anggaran kos bersyarat, bukan prestasi cip

[Inferens] [Astra, disemak Terra] Untuk perbandingan **hipotetikal** pada target h dan ketepatan sama, ambil `T_g/T_o ≈ r × D_g/D_o`, di mana `r=τ_g/τ_o`, `D_g=4 t_g + s_g`, `D_o=14 t_o + s_o`. Di sini satu segmen ada dua sweep; gadget dua blok → 4 fasa, original tujuh → 14 fasa; `t` ialah masa per fasa dan `s` meliputi swap/host/readout/reprogramming per segmen pada skop paralel yang sama. Ini mengabaikan burn-in, compilation, kesan saiz batch dan perubahan variance/bias. Original pada Z1 adalah rujukan hipotetikal yang belum boleh dipasang secara langsung.

[Inferens] [Astra, disemak Terra] Pada nisbah median yang dilog, gadget hanya menang pada anggaran ini jika jumlah kos satu segmennya `D_g` kurang daripada kira-kira **18.54%** kos segmen pembanding `D_o`. Ambang itu bersyarat pada τ̂ yang digunakan, observable/precision sama dan kos-kos lain yang dimasukkan dengan betul; ia bukan spesifikasi backend.

[Inferens] [Terra] Jika `r=5.3927`, `t_g=t_o` dan `s_g=s_o=0`, nisbah ialah `5.3927×2/7 ≈ 1.54`: gadget mengambil lebih banyak **masa model** untuk effective sample. Nisbah seed individu menjadi kira-kira `.92`, `1.82`, `1.54`, menunjukkan betapa tiga estimate ini terdedah kepada variasi. Dengan sifar overhead, gadget hanya menang terhadap comparator hipotetikal ini jika masa satu fasa gadget kurang daripada kira-kira `0.649×` masa fasa original. Ini bukan ukuran Z1 dan bukan jaminan fasa hardware original wujud.

[Inferens] [Terra] Contoh masa rekaan untuk menunjukkan unit: jika `τ_o=25`, `τ_g=135` segmen dan setiap fasa kedua-duanya mengambil **1 ns**, model tanpa swap memberi `350 ns` lawan `540 ns` per unit effective sample relatif. Jika setiap segmen kedua-duanya ditambah **1,000 ns** overhead yang tidak bergantung pada bilangan blok, hasil model menjadi `25.35 μs` lawan `135.54 μs`. Nilai 1 ns dan 1,000 ns adalah **andaian ilustrasi semata-mata**, bukan spesifikasi atau anggaran fizikal Z1/GPU; overhead sebenar boleh berbeza antara arm dan batching.

[Ukur] [Terra] [Paper §II.2.2](https://arxiv.org/html/2608.01615v2) menganggarkan **tenaga** readout kira-kira `10²–10³` Gibbs iteration dan flashing lebih mahal; ia membincangkan reflash yang jarang. Nisbah tenaga itu tidak boleh terus ditukar menjadi nisbah latency. `pt_label` P33 mengira kira-kira 275,188 perubahan label replika untuk W* merentas 32 ensemble termasuk warm-up, bukan flash sebenar; P34 menguji `pt_state`, bukan flashing fizikal.

[Inferens] [Terra] Untuk membandingkan gadget pada Z1 dengan original pada CPU/GPU, perlu ukuran atau andaian berasas bagi masa dan tenaga **kedua-dua** platform pada ketepatan yang sama, readout/flash, occupancy/batching, serta kos host. Kita tidak mempunyai semua angka itu. Maka kedua-dua “mungkin lebih cepat” dan “mungkin lebih perlahan” boleh berlaku dalam model berbeza; kiraan dua warna sahaja tidak memilih salah satunya.

## 5. Apa boleh diuji tanpa cip

[Inferens] [Terra] Dengan seed dan oracle beku, simulasi boleh melaporkan `τ̂(h)` dan uncertainty mengikut **segmen**, sweep, fasa, jumlah node-update dan bilangan edge-update. Pengiraan per-fasa atau node-update ialah normalisasi usaha, bukan pengukuran masa sebenar: semua model masih menjalankan update 43/13 spin dan swap pada cara berbeza. Simpan trace raw, nilai extreme dan ESS untuk h serta observable O2, dan bandingkan total error serta bias dengan oracle pada budget/seed yang dibekukan.

[Inferens] [Terra] Sensitiviti boleh disimulasi dengan quantization/clipping, ralat coupling simetri, variasi β dan model timing/asynchronous yang dinyatakan. Bagi setiap tahap, uji **kedua-dua** kelajuan mixing dan kesetiaan joint/posterior/O2, termasuk uncertainty dan rare-state; jangan memilih parameter hanya kerana ia menurunkan τ. Hasil hanya menguji model gangguan yang dipilih, bukan ciri chip yang belum diukur.

[Inferens] [Terra] Yang memerlukan pengesahan backend sebenar: kernel dan calibration pada kadar operasi, julat/resolusi dan error/correlation p-bit, state retention ketika flash, apakah `pt_state` atau `pt_label` boleh dilaksanakan, reprogramming per-replika, kadar/batching/sinkronisasi, penggunaan tenaga/latency end-to-end, serta yield/penempatan graf. Simulasi CPU/GPU tidak mengesahkan angka ini.

## 6. Lean

[Lean] [Terra] Aku membuktikan identiti finite-prefix `tau_prefix_invariant` dalam Lean: bagi `r₁,r₂ : ℕ→ℝ`, jika `∀ i, r₁ i = r₂ i`, maka `1+2∑_{i∈range N}r₁(i) = 1+2∑_{i∈range N}r₂(i)`. Ia menunjukkan takrif τ terpotong sama jika autocorrelation pada setiap lag sama. Hipotesis “kernel/initial law sama ⇒ autocorrelation sama” **tidak** diformalkan di sini; waktu per langkah juga tidak muncul dalam pernyataan. Ia bukan bukti tentang hardware atau estimator finite-run.

[Lean] [Terra] Dalam fail sementara kedua, `phase_comparison : (54:ℝ)/10 * (2/7) = 54/35` disahkan dengan `norm_num`; ini hanya aritmetik ilustrasi `5.4×2/7`. Kedua-dua fail dijalankan dari `theory/` dengan `lake env lean <fail-sementara>`, Lean 4.36.0/Mathlib `fc4f59e5`, masing-masing **exit 0**. `#print axioms` untuk kedua-dua theorem memberi `[propext, Classical.choice, Quot.sound]`, tanpa `sorryAx`.

## 7. Jawapan dan tindakan

[Inferens] [Terra] **Jawapan ringkas kepada pengguna: sebahagian betul.** Pelaksanaan sebenar mungkin mengubah masa/tenaga setiap langkah dan bahkan kernel; tetapi jika kernel PT kekal sama, kelajuan chip semata-mata tidak mengubah τ yang dikira dalam bilangan langkah. Arah dan magnitud perbezaan end-to-end masih belum diketahui.

[Inferens] [Terra] **Satu tindakan seterusnya yang terhad:** pradaftar satu audit kos dan ketepatan **offline untuk W*** menggunakan trace dan keputusan sedia ada: bezakan τ̂ per segmen/fasa/node-update, kira model kos parametrik untuk swap/readout/flash serta threshold kemenangan, dan tetapkan andaian, uncertainty dan data backend yang belum ada. Ia boleh dibuat tanpa latihan atau cip; hasilnya akan menentukan ujian simulator seterusnya tanpa mengubah verdict P34.
