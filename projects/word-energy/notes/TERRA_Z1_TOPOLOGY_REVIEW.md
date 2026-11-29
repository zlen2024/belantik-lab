# Semakan topologi Z1 untuk graf Word Energy R5–R5g

[Ukur] **Skop.** Branch `sense-mechanism-gate`, HEAD `b2806a3`; sintesis asal `d1ae775` kemudian dikemas kini, dan audit ini merujuk juga `TERRA_SYNTHESIS_HARDWARE_REVIEW.md`, protokol P23–P29 dan `scripts/run_r5_thrml.py`. Astra 6.2 High membuat reasoning graf dan gadget, tanpa tools; Terra memeriksa kod, sumber, aritmetik dan bertanggungjawab atas cadangan. Tiada latihan, cloud/Modal/hardware, pembukaan SemCor/holdout/GATE/PW-EVAL, perubahan kod/spec/verdict atau push dalam audit ini.

[Inferens] **Penemuan utama.** Pengguna betul: graf logik R5 generik tidak dapat dipasang **secara langsung sebagai subgraf** pada topologi Z1 yang diterbitkan. Sekurang-kurangnya satu blok dengan semua gandingan bukan sifar mengandungi segi tiga; bagi `k≥3`, selector juga berdegree lebih daripada 16. Ini mengenal pasti jurang hardware yang penting, tanpa membatalkan hasil simulator R5–R5g. Pendapat terdahulu Terra bahawa semantik ialah langkah seterusnya perlu disemak: **keserasian seni bina mesti diselesaikan sebelum kita menganggap calon semantik itu bakal muat Z1.**

## 1. Sumber dan apa yang boleh disahkan

[Ukur] Sumber utama [Amico et al., *Thermalizing Stochastic Programs*, arXiv:2608.01615v2, §II.2–II.2.1](https://arxiv.org/html/2608.01615v2) menerangkan Z1 sebagai graf setempat dua warna dengan degree 16 untuk nod dalaman; boundary mungkin mempunyai kurang jiran. Sambungan fizikal ditentukan oleh putaran offset `(1,0)`, `(2,1)`, `(2,3)`, `(4,1)`. Setiap offset mempunyai jumlah koordinat ganjil, jadi setiap edge menghubungkan warna bertentangan pada checkerboard. §IV.4 menyatakan kesan bipartite dan topology terhadap model boleh direalisasi. Ini mengesahkan had **graf langsung yang diterbitkan**, bukan semua kaedah pengiraan hibrid.

[Ukur] Nota workspace `.agents/skills/torx/references/hardware-facts.md` juga merekod degree 16 sebagai hardwired, tetapi bukan bukti lengkap tentang placement. Paper yang sama menyebut pembacaan, pemuatan parameter dan clamping serta kos yang dianggarkan; ia bukan bukti bahawa workflow PT projek telah dijalankan atau semua operasi yang diperlukan tersedia dengan API yang kita miliki. Keupayaan state write/swap, julat dan resolusi bias/J, kuantisasi, sempadan core, compiler, serta tarikh akses perlu disahkan dengan backend sebenar. Paper menerangkan reka bentuk dan unjuran, bukan pengukuran eksperimen Word Energy pada cip.

[Inferens] Degree ≤16 dan dua warna ialah **syarat perlu, bukan cukup** untuk pemetaan langsung: edge logik juga mesti dijumpai pada pasangan tapak fizikal dengan offset yang dibenarkan, tanpa perlanggaran, dengan parameter dan jadual yang disokong. Dua warna graf interaksi bukan larangan menjalankan algoritma berperingkat atau menggunakan auxiliary/host; penyelesaian sebegitu memerlukan bukti kesetiaan dan kos tersendiri.

## 2. Graf R5 dan maksudnya untuk hasil lama

[Ukur] `mapping` membina selector `h`, 6 spin setiap cue, `6k` edge h–daun, dan `15k` edge intra-cue; `coloring` membentuk satu blok untuk h dan enam blok dimensi daun. Dengan semua edge satu cue bukan sifar, `h` dan enam daun membentuk **K7**; maka ada segi tiga dan kromatiknya 7, jadi tujuh blok adalah sah dan minimum bagi graf penuh itu. Degree h ialah `6k`: k=2 → 12, k=3 → 18, k=4 → 24. Edge yang tepat sifar boleh dibuang daripada graf interaksi berkesan; graf jarang tertentu mesti dinilai mengikut edge bukan sifar, bukannya dianggap mempunyai segi tiga secara automatik.

[Inferens] Untuk graf R5 penuh, `k=1` dan `k=2` pun gagal pemasangan terus kerana segi tiga, walaupun degree h ≤16. `k≥3` menghadapi kedua-dua masalah. Membuang atau menukar warna tujuh blok dalam simulator tidak menghapuskan gandingan logik; penjadualan tujuh warna juga tidak secara automatik mencipta wayar yang tiada pada cip.

[Inferens] R5–R5g masih menyokong apa yang benar-benar diukur: pemetaan IB2 ke Ising **simulator**, diagnostik sampling, PT hibrid dan analisis interval pada contoh yang diterangkan dalam sintesis. Keputusan itu tidak membuktikan graf tersebut native pada Z1, kesamaan trajectory selepas embedding, kemampuan PT pada cip, atau kelebihan tenaga/latency. Kelemahan khusus topologi ini sepatutnya telah disebut secara jelas dalam ulasan hardware terdahulu; ia pembetulan terhadap skop **kesimpulan hardware**, bukan perubahan verdict eksperimen.

## 3. Pilihan reka bentuk: penilaian Astra dan semakan Terra

### A. Auxiliary bagi setiap edge dalaman — calon utama untuk k=1 atau 2

[Inferens] **[Astra, disemak Terra]** Kekalkan `h` dan enam daun setiap cue serta edge h–daun; ganti setiap edge intra-cue `(x,y)` dengan satu auxiliary `t` yang disambungkan kepada x dan y. Letak semua daun pada satu warna, manakala h dan semua auxiliary pada warna lain. Bagi graf penuh, ini memberi `1+21k` spin, `36k` edge, degree daun 6, degree auxiliary 2 dan degree h `6k`. Oleh itu k=1,2 memenuhi had degree abstrak; k≥3 masih memerlukan penyelesaian selector. Pemetaan koordinat pada fabric Z1 **belum dibuktikan**.

[Inferens] Pada unit log-weight dan β=1, untuk `x,y,t∈{−1,+1}` dan `J` terhingga, pilih `a = ½ arcosh(exp(2|J|))` dan `b = sign(J)·a` (b=0 apabila J=0). Maka `Σ_t exp(axt+bty) = 2 exp(|J|) exp(Jxy)` untuk setiap pasangan x,y. Penggantian bebas bagi semua edge menghasilkan faktor constant yang tidak bergantung pada keadaan logik; selepas auxiliary dimarginalkan dan diternormalkan, **joint marginal spin logik tepat sama** pada β yang ditetapkan, andaian real arithmetic, gandingan/bias simetri dan tiada had ketepatan. Ini pemeliharaan taburan, bukan pemeliharaan dynamics atau bilangan sweep.

[Ukur] Terra menguji identiti empat keadaan dengan aritmetik CPU post hoc untuk `J ∈ {−2, −.3, 0, .7, 2}`; ralat mutlak maksimum `2.85e−14`. Ini fixture angka terpilih, bukan bukti semua J. Formula diperoleh daripada nisbah weight sama/berbeza `cosh(2a)=exp(2|J|)`; constant ialah `2 exp(|J|)`. Δ asal pada h dan normalizer emisi masih perlu dikira/disediakan dengan betul. Auxiliary menambah 15k spin dan boleh mengubah mixing, precision, bandwidth, keperluan swap PT dan kos; bukan penyelesaian kos sifar.

[Inferens] Semakan lanjutan Astra, diperiksa secara aljabar oleh Terra: untuk `15k` edge yang diganti, `log Z_gadget = log Z_asal + 15k log 2 + Σ_edge |J_edge|`. Constant bagi suatu window ini bebas daripada semua spin logik termasuk h, lalu terhapus dalam nisbah dua sektor h. Jangan abaikan constant apabila membandingkan partition function mutlak; semak semula bagi setiap rung PT dan setiap perubahan parameter kerana constant boleh berubah antara model/rung.

[Inferens] **Fixture yang dicadangkan:** sebelum latihan, uji simbolik identiti satu edge untuk kedua-dua tanda J; enumerasi semua 2^7 keadaan logik untuk satu K7 dan marginalkan auxiliary dengan pemfaktoran tepat, bandingkan setiap weight ternormal, posterior h, dua conditional leaf dan held-out-cue O2 dengan oracle asal. Kemudian bandingkan estimator sampler, mixing dan tail secara berasingan, bukan sekadar marginal exact. Bagi penempatan, cari koordinat h, daun dan auxiliary pada peraturan offset Z1 sebenar, semak degree, warna, setiap edge, jumlah tapak, julat J dan precision; lapor **unembedded** jika gagal. Tiada fixture ini dijalankan sebagai latihan atau simulasi baharu di sini.

### B. Model bipartite baharu dengan edge leaf–leaf dibuang

[Inferens] **[Astra, disemak Terra]** Menghapus `15k` edge menjadikan star dua warna dengan `1+6k` spin dan `6k` edge, mudah dari segi abstrak. Ini mengubah score emisi dan landscape kecuali edge yang dibuang memang bernilai sifar; ia bukan pemetaan tepat checkpoint semasa. Jika dibandingkan secara saintifik, train semula model terhad atau ukur degradasi checkpoint yang diproyeksi dengan normalizer `Z_w(h)` dihitung semula. Degree h masih melanggar 16 bagi `k≥3`, dan bintang abstrak bukan bukti placement sebenar. Model baharu mungkin mudah atau sukar mixing; normalizer masih boleh bergantung pada h.

[Inferens] Fixture: pada k=1/2, enumeration exact model lama dan model baharu, jarak TV/KL kedua-dua joint dan posterior h, normalizer serta O2, termasuk kawalan semua edge dalaman sifar. Seterusnya latihan dan benchmark dengan budget sepadan memerlukan kebenaran berasingan. Risiko utama ialah kehilangan expressive power dan confounding jika membandingkan model yang dilatih dengan objektif berbeza.

### C. Degree splitting dengan salinan selector

[Inferens] **[Astra, disemak Terra]** Bahagikan edge h antara salinan yang dihubungkan melalui chain/tree dengan coupling ferromagnetic. Dengan coupling terhingga dan suhu positif, salinan boleh tidak sependapat; marginal serta pembacaan selector umumnya berubah. Had coupling tak terhingga/constraint keras boleh memaksa equality dalam model ideal, tetapi bukan representasi fizikal terhingga yang sudah terbukti. Menurunkan `k` atau dimensi daripada 6 mengelakkan degree besar tetapi mengubah input atau model; k≤2 masih perlu menangani K7.

[Inferens] Fixture: dua atau tiga salinan, enumerasi semua state; bandingkan taburan logical selepas memilih readout/decoding yang dibekukan, kadar chain-break, P(h), O2, dan sensitiviti kepada kekuatan coupling serta quantization. Ukur mixing/R-hat/ESS di beberapa kekuatan, termasuk bias pecahan chain dan kos tapak. Jangan menganggap coupling sangat kuat percuma: ia boleh meningkatkan trapping dan melebihi range backend. Placement pada fabric tetap perlu dibuktikan.

### D. Embedding/routing ke grid dan compiled kernels

[Inferens] **[Astra, disemak Terra]** Cari embedding eksplisit pada graf offset sebenar selepas mengubah graf, atau kaji kompilasi kernel Gibbs dengan bantuan host/auxiliary. Grid hanya menetapkan lokasi dan wayar; ia tidak dengan sendirinya mengekalkan marginal atau menghapus segi tiga. `Thermalizers` dalam paper menerangkan pendekatan **approximate** kernel compilation; residual finite-coupling/topology dan keadaan stationary perlu diukur, bukan dianggap exact. Equality chains boleh menjadi pendekatan penghampiran. Berhati-hati: grid Z1 dengan wayar jarak jauh tidak boleh disamakan secara automatik dengan grid planar nearest-neighbour sahaja.

[Inferens] Fixture: bekukan subset kecil, hasilkan sijil koordinat dan semua edge terpasang pada offset sah, kemudian bandingkan taburan/conditional terhadap exact, normalizer, error dan mixing merentas bilangan spin bantu serta had J. Bagi kernel compiled, ukur error conditional dan stationary secara berasingan, serta kos clamping, pengaturcaraan, readout dan host; ketepatan langkah individu tidak dengan sendirinya membuktikan masa mixing atau keuntungan end-to-end.

## 4. Lean dan semakan matematik

[Lean] `triangle_not_two_color (a b c : Bool) : ¬ (a ≠ b ∧ b ≠ c ∧ c ≠ a)` dibuktikan dengan `cases a <;> cases b <;> cases c <;> decide`. Setiap Boolean mewakili satu daripada dua warna, dan tiga ketaksamaan mewakili tiga edge segi tiga. `r5_degree_at_three : 16 < 6 * (3 : Nat)` dibuktikan dengan `norm_num`; untuk semua integer `k≥3` implikasinya mengikuti aritmetik biasa, tetapi lemma Lean yang dijalankan hanya kes k=3.

[Lean] Lean 4.36.0/Mathlib pin `fc4f59e5`; fail sementara mengimport `Mathlib.Analysis.SpecialFunctions.Log.Basic` dan `Mathlib.Tactic.NormNum`. Dari `projects/word-energy/theory`, `lake env lean <fail-sementara>` memberi **exit 0**. `#print axioms triangle_not_two_color` melaporkan tiada aksiom; `#print axioms r5_degree_at_three` memberi `[propext, Classical.choice, Quot.sound]`; tiada `sorryAx`. Lean tidak memeriksa sumber Z1, kewujudan setiap edge bukan sifar, gadget cosh, placement atau floating point. Semakan gadget di atas ialah reasoning dan fixture angka, bukan theorem Lean.

## 5. Kesan pada benchmark dan cadangan utama

[Inferens] Benchmark semantik masih diperlukan, tetapi aku menyemak pendirian dahulu: benchmark asal R5/IB2 sahaja boleh menjawab soalan sains model, bukan prestasi kandidat native Z1. Bekukan ia sebagai rujukan dan masukkan satu arm yang telah melalui **gate topologi dan equivalence**, atau labelkan jelas bahawa arm baharu ialah model berbeza. Ini mengelakkan menuntut kelebihan semantik bagi seni bina yang belum ada laluan ke Z1. Jika S1 sudah dipradaftar atau berjalan, jangan ubah protokol/verdictnya; perlakukan arm serasi sebagai kajian lanjutan baharu.

[Inferens] **Satu cadangan reka bentuk utama:** mulakan dengan **gadget auxiliary tepat untuk edge dalaman, k≤2**, dan lakukan dahulu audit exact + placement pada offset Z1 yang diterbitkan. Ia mengekalkan marginal model asal dalam matematik ideal serta menunjukkan isu terbesar yang tinggal tanpa latihan semula; namun ia masih **calon**, bukan reka bentuk yang telah terbukti muat secara fizikal. Jika placement/range atau mixing gagal, laporan perlu menyatakan kegagalan itu dan barulah menilai pemotongan edge atau compiler anggaran sebagai model/pendekatan berasingan.

## Soalan kepada critic Opus

[Inferens] Minta Opus menyemak: (1) identiti gadget, constant dan tanda bagi semua J, termasuk β dan pembatalan normalizer; (2) kiraan degree/spin/edge serta syarat semua coupling bukan sifar; (3) adakah penempatan konkrit k=1/2 wujud pada offset Z1 dengan semua edge dan range yang diperlukan; (4) adakah equivalence yang dikehendaki meliputi joint logical, posterior, O2 dan bukan hanya satu skor; (5) berapa risiko mixing, quantization dan kos PT/host; (6) bagaimana membezakan S1 yang telah beku daripada benchmark arm baharu; dan (7) fixture serta kriteria berhenti jika exact mapping atau embedding tidak wujud.
