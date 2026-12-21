# Word Energy — storyboard dokumentari penyelidikan untuk Claude Opus

**Snapshot** sense-mechanism-gate, HEAD 85775bf (20 Disember 2026). Durasi sasaran 60 minit, BM santai dan English technical terms. Audiens awam dan penyelidik. Dokumen ini memberikan alur narasi, visual dan data per eksperimen. Opus membina skrip voice-over dan video.

## Arahan produksi

- Buat dokumentari 16:9, Manim untuk matematik/graf/spin, Hyperframes atau skill video workspace untuk montage, carta, caption. Ikut AGENT.md dan skill video berkaitan. Boleh guna semula animasi selector yang telah dirender.
- Guna warna konsisten: biru classical reference, ungu simulator THRML, jingga topology chip dan kelabu belum diuji. Hijau untuk gate lulus.
- Setiap run ada masalah, hipotesis, perubahan, hasil, kaitan dengan run seterusnya. Jadual di bawah ialah shot/data ledger, boleh kelompok beberapa run dalam satu animasi tetapi nama experiment mesti kelihatan. Tunjuk verdict beku dan kritik selepasnya jika ada.
- [Ukur] angka dalam rekod, [Lean] statement matematik yang telah diformalkan, [Inferens] interpretasi atau hipotesis. Gambar lembah 1D/2D ialah ilustrasi slice. Jangan label sebagai landscape hasil checkpoint melainkan artifact benar-benar dijana daripada weights.
- Baca sumber per bab, semak angka, CI, units, nama panel, seed dan skop. Jangan buka SemCor, holdout, GATE, PW-EVAL atau eval_*; guna nota, artifact dan keputusan yang telah dilog. Jangan jalankan model atau eksperimen baharu untuk video.
- Gemini TTS: pemilik memberi fail konfigurasi private <LOCAL_HOME>\.api-key-store.env. Gunakan credential dalam proses TTS sahaja; jangan cetak atau salin ke skrip, caption, log, voice-over, video atau laporan. Audio per bab; semak sebutan Ising, IB2, THRML, TORX, Z1, p-bit, MRR, Word2Vec. Subtitle BM sepadan suara.
- Gunakan chapter markers. Berikan source card pada setiap keputusan, contohnya “P33 · ISING_B_RESULTS.md”. 

## Jadual masa

| Masa | Bab | Persoalan |
|---|---|---|
| 00:00–04:00 | 1. Idea asal | Bagaimana perkataan mempunyai energy landscape? |
| 04:00–08:30 | 2. IB2 | Bagaimana suis makna berfungsi? |
| 08:30–14:30 | 3. Pintu makna | Bolehkah Ising belajar makna sendiri? |
| 14:30–21:00 | 4. Anchor dan prior | Kenapa makna kedua hilang? |
| 21:00–26:00 | 5. THRML R5 | Bolehkah sampler mengikut formula? |
| 26:00–31:00 | 6. Z1 | Bagaimana menukar graf yang tidak muat? |
| 31:00–39:00 | 7. Latihan hibrid | Bagaimana IB2 melalui G1–G4-0? |
| 39:00–44:00 | 8. Word2Energy | Kenapa tukar arah kepada embedding? |
| 44:00–49:00 | 9. Word2Vec dan 128 spin | Bagaimana baseline dan v1 dibina? |
| 49:00–53:30 | 10. THRML dan joint energy | Kenapa tambah training kadang-kadang menurunkan skor? |
| 53:30–58:30 | 11. E1 dan direct energy | Bagaimana skor nominal melepasi .18157? |
| 58:30–60:00 | 12. Kesimpulan | Apa yang telah dicapai dan masih terbuka? |

## Bab 1 · 00:00–04:00 — Daripada spring ke perkataan

**00:00–00:40, hook.** Paparkan BANK di tengah, RIVER kiri, MONEY kanan dan BANANA jauh. “Bagaimana satu perkataan boleh ada dua kawasan makna yang berbeza? Bolehkah komputer menjumpai makna melalui tenaga?” Flash .18157 dan .19124, beri konteks kedua-duanya MRR dev. Janjikan perjalanan eksperimen daripada idea sehingga effort menuju chip.

**00:40–01:35, spring.** Animasi E(x)=½k(x−x₀)²+C. x keadaan sekarang, x₀ dasar lembah, k kekakuan spring, C baseline. Naikkan k dan tunjuk lembah semakin curam. Satu mangkuk convex mempunyai satu minimum; tambah dimensi sahaja belum menjadikan beberapa lembah. Interaksi dan bentuk fungsi menentukan flexibility.

**01:35–02:45, bikar.** Animasi air, minyak, pasir, bulu. Ketumpatan sebagai analogi sifat perkataan yang dilatih. Idea asal Q merupakan landscape, K titik di atasnya. Idea baharu kedua-dua perkataan mempunyai sifat tenaga sendiri, dipengaruhi interaksi W, diukur dari perspektif Q. Semua bahan di sistem yang sama ialah analogi; keserasian semantik memerlukan geometri dipelajari. Global energy Σ_i U_i(z_i;θ_i)+Σ_{i<j} I_ij(z_i,z_j;W). θ sifat perkataan, W gandingan yang boleh dilatih.

**02:45–03:30, double well.** U_bank(z)=(z²−4)²; U_river=(z+2)²; U_money=(z−2)². Dua dasar −2/+2. Ilustrasi min_z[U_Q+U_K] memberi bank/money=0, bank/river=0, money/river=8. Tunjukkan overlap kawasan rendah, satu bank mempunyai dua kemungkinan makna. Ini fungsi hand-chosen. Hipotesis ialah model boleh belajar lembah sendiri daripada bahasa.

**03:30–04:00, EBM.** Latih tenaga relatif rendah untuk pasangan sesuai, tinggi untuk negatif. Skip-gram Word2Vec belajar tekaan jiran (positive/negative sampling) melalui weight vektor. Satu static vector menggabungkan penggunaan; multisense embedding dan contextual model ada mekanisme pengasingan. Kita mahu energy representation yang boleh disambung kepada sistem probabilistik thermodynamic. 

Sumber: notes/RESEARCH_SUPPORT_PLAN.md, report/REPORT.md, report/GLOSSARY.md; pandangan reka bentuk asal dalam perbincangan pengguna. Analogi bukan measurement.

## Bab 2 · 04:00–08:30 — Daripada landscape ke IB2

**04:00–05:15.** Ising: spin +1/−1, bias b dan coupling J. E(s)=−Σ b_i s_i−Σ J_ij s_i s_j. Boltzmann p(s)=exp(−E)/Z. Tenaga rendah lebih mungkin; state tinggi masih boleh dilawati. 6 spin =64 states per perkataan/cue; bilangan perkataan berasingan daripada bilangan state. Visual spin flip, histogram dan lembah.

**05:15–06:45.** Montage eksperimen awal: Text8, Gaussian lexical/joint, 4-spin THRML, learnable W, Ising6. Tujuan menguji pair relevance, retrieval, pemisahan sense dan parity simulator. Gunakan source index lampiran untuk shot tambahan. Pintu awal berikut mewajibkan model membuktikan sense pada synthetic sebelum teks.

| Run [Ukur] | Perubahan dan keputusan |
|---|---|
| Stage 1 v1 / P1–3 | 600 update, generator sense eksklusif, 0/3 semua H/A/B/C/D. Critic objective memilih solution buta-sense, reka bentuk tidak sah. |
| Stage 1 v2 | Topik dikongsi/8 target, witness oracle .981. 600 update, D 1/3 sahaja. |
| P4 v2x6k | 6000 update, D 1/3, C 0/3. Ada loss lebih baik daripada witness walau sense tidak terpisah. |
| P5 histeresis λ | λ awal 5.5 berbanding 0.8, C dan D 6/6 validation dan 6/6 synthetic test. C0/3→3/3, D1/3→3/3. Coupling kuat sejak awal membantu mengelakkan basin buta-sense bagi generator ini. |
| P6 Stage 2 | WikiText natural, C0/3 D0/3, S_native=.0011–.046 berbanding gate.10. Vector baseline loss lebih rendah; code center tajam dan role conflict jadi hipotesis. |
| P7 D-u | Code center dan cue diasingkan. 0/3 pass, S_native .064/.100/.088, median.088 ambiguous. Semua turun dari init. Loss ~5.82 vs D ~6.36; masih kalah V1u ~5.36. |
| P8 Du-f | Prior penuh α=1, prediction A1 lulus; A2 balanced .515 vs K-means K=2 .594, minority gagal. |
| P9 B | Mixture dua sense→cue. Lean 9 teorem, fixture7/7, R3 synthetic lulus. B2 jadi reference klasik. |

**06:45–08:30.** IB2: h suis sense ±1. Setiap cue ada 6 daun dan 15 edge internal code Ising6. a_w tarikan biasa, κ_w pengaruh suis pada cue, π_w kecenderungan sense sebelum context. Dua cue 13 spin pada graf asal. Parameter per token berbeza daripada spin fizikal; semak count daripada kod. B2 mixture guru/reference, B1w cue-blind. AUC kira-kira .5 rawak, 1 sempurna untuk ukuran sense ini. Normalizer h-dependent memastikan emission probability sah. Label latent boleh bertukar tanpa mengubah model. Animasi bank + river h condong satu arah, bank + money arah lain. Ilustrasi bukan checkpoint.

Sumber: notes/SENSE_GATE_STAGE1_RESULTS.md, DUF_RESULTS.md, SENSE_B_RESULTS.md, SENSE_MECHANISM_GATE_PROTOCOL.md P1–9, ISING_B_RESULTS.md R1–R3, word_energy/ising_selector_b.py.

## Bab 3 · 08:30–14:30 — Ujian makna IB2

Visual dua basin, label jawapan hanya digunakan evaluasi, seed 17/29/43 dan AUC .747 gate synthetic. Pseudoword ialah perkataan buatan yang menggabungkan dua origin supaya pemisahan boleh diukur tanpa label dalam training.

| Run | Hipotesis dan perubahan | Result [Ukur] / makna |
|---|---|---|
| P10/R1/R2/R3 | Selector Ising belajar dua sense sendiri. | Lean dan fixture lulus, R3 gagal 0/3, AUC .62–.66 vs gate .747. Formula sah, pembelajaran gagal. |
| P11 | Warm start IB1, uji optimizer. | ib_opt_not_sufficient, TRAIN loss turun, sense semakin buruk. |
| P12 | Distill code Ising6 dari B2, IB2d salin κ/π, IB2d0 kecil dan π0. | ib_codes_recover_senses. Guru membantu membina signal; init vs selepas training perlu dipisahkan. |
| P13 | Lengkung pergantungan guru. | ib_adds_beyond_teacher mengikut gate, critic: tafsiran bercampur termasuk baseline guru lemah. |
| P14 | Putar pecahan guru. | ib_tracks_teacher, seed berselisih. |
| P15/R4 | Pseudoword teks, uji transfer specific. | transfer_not_specific. B2 .580, IB2d0 .569, M0 marginal .562, R0 .556, IB2s scratch .583; T3 gagal, M0 melepasi null. n15, IB2d0−IB2s −.013 CI[−.022,−.005]; sel 70:30/90:10 deskriptif tertinggal. |

Narasi: B2 dan IB2s hampir sama pada R4 tetapi P10 sintetik jauh berlainan. Mungkin struktur data menentukan kekuatan model. Jangan banding angka R3/R4 sebagai satu benchmark. Critic Astra/Terra/Opus mengaudit bug, leakage, formula, tafsiran. Verdict sejarah kekal; eksperimen baharu dipradaftar.

Sumber: ISING_B_RESULTS.md P10–15, ISING_B_P11_CRITIC.md hingga P15, TERRA_ISING_B_P15_REVIEW.md, theory/IsingBP*Critic.lean. Lean membuktikan statement bersyarat; fixture menguji implementation tertentu.

## Bab 4 · 14:30–21:00 — Anchor, prior, dan perubahan penjelasan

Visual dua kelompok. Anchor ialah perkataan yang sangat bermaklumat untuk satu sense. Jika context bercampur, signal lemah. Prior π seperti bias suis yang memilih makna sebelum context. Animasi p(+)=sigmoid(π) terkunci terlalu awal.

| Run [Ukur] | Perubahan dan hasil |
|---|---|
| P16 H_shared | Scratch independent .56→shared .96, 5/5 generator, min Δ+.405. Prosa/formula bercanggah, 90:10 turut shared. Post hoc relabel50 .620, base30 .650, shared50 .988. |
| P17 purity | Pure .990, p75 .888, mixed .575. B2 .991 semua. Pure5/5 mixed0/5, min Δ+.414. |
| D17a | Synthetic indeks pure1.01/p75.58/mixed.20; pw3b null .73–.85, hanya16/45 layak. Alat tidak bermaklumat pada data ini. |
| P18 | Beku selector center tambahan, pure .99 mixed sekitar .52, jurang kekal. |
| D19 | Arah d dikongsi, bias pemenang/penyebut kecil, 27/45 R>1, R sampai13, null−176. Korelasi R4−.11; tiga hala post hoc .34–.45. Perkataan generik dipilih juga. |
| P19 soft/hard | hard_breaks_pure; prior liar dikenal pasti oleh critic. |
| D19b | Alat tiga hala calibration, verdict alat_sah tetapi V1 kosong dan kuasa rendah; ditangguh. |
| P20 | Semua π=0, mixed .575→.856, gate5/5, jurang .41→.13. Pure .99; 90:10 bal turun .13–.15, bb naik, false split meningkat. |
| R4 prior diag | Median sebenar90:10 .87, scratch .57, distill .67. Tiada skew besar seperti synthetic. Prior sahaja tidak menggambarkan posterior assignment. |
| P21 | Warm-up bebas oracle π frozen update1–3000, generator baharu .567→.841; ~98% manfaat oracle, clipping0. False split .13→.20, kos bal90:10−.025. |
| P22 | warm_equivalent_r4, Dw−.0035 CI[−.010,+.003]. Warm-up hampir neutral pada teks. |
| D23 | 15 target, median Spearman .80, SS scorer2.1% dari SS target, 5 target membawa69–77% lebihan. Benchmark kurang membezakan; saiz sampel juga kecil. |

Beat P17→P21: awalnya ketulenan anchor nampak punca; intervensi all-center prior menyelesaikan kebanyakan jurang mixed synthetic. P18 beku center tambahan sahaja. Purity masih mempengaruhi input, baki jurang belum selesai. P22 belum menyokong penjelasan ini untuk R4. Papar graf AUC mixed .575/.856, prior warm-up lock dibuka pada 3000. 

Sumber: ISING_B_RESULTS.md P16–22, D17a/D19/D19b/D23, SYNTHESIS_P17_P22.md, TERRA_SYNTHESIS_REVIEW.md, P19_CRITIC.md, D19_CRITIC.md. MLflow P17 d44c8a6b0d3c4b8380c30ce383a15916; P20 38af4ef1769c490bb41469f18ea4018d; P21 cbf8e4fea2f242d59ba692ddd0671a82; P22 32015e24142f4d56adb0390d7b992f07; D23 53201a4c19eb4fbfb031c307b736f7bd.

## Bab 5 · 21:00–26:00 — THRML dan masalah mixing

Classical reference menjumlah state kecil tepat. THRML mensimulasi update block-Gibbs pada CPU/GPU, TORX berkaitan alat ecosystem Extropic (semak fungsi tepat daripada skill dan dokumentasi yang telah disimpan), Modal sewaan compute, Z1 target chip sebenar. Animasi chain tersangkut pada lembah. PT jalankan replika κ scale {1,.7,.5,.35,.25}, normalizer masing-masing dan swap Metropolis. Slot sejuk target. R-hat mengesan perbezaan chain, ESS anggar bacaan efektif, z jarak dari exact relatif kepada uncertainty.

| Run [Ukur] | Hasil |
|---|---|
| P23 R5 | Mapping ≤8e−16, enam toy κ kuat tidak flip. Predicted ESS .05–36 <400. Normalizer host diperlukan; tanpa bias posterior tersasar .78. |
| P24 R5b | PT21/21 match, zmax1.96 R-hat≤1.007, ESS4624–24202, acceptance .62–.88, round trip388–582. Baseline sama bajet sapuan gagal. |
| P25 R5c | 60 trained windows: PT51, Base-W49, Base-T50 converge. 9 PT extreme/degen. Critic lawatan minoriti terlalu jarang, init h overwritten, z5.37 noise. |
| P26 R5d | Init h ± dan sampel daun bersyarat, interval-t odds ×2. 42 measurable, PT35 pass/7 inconclusive, Base-W34, Base-T39; 18 unresolvable. W* exact .0257, PT .0177, CI log odds[−.77,−.10]. |
| P27 R5e | Calibration .072>.07, tiada run PT W*. |
| P28 R5f | Interval probability lalu log odds, kalibrasi lulus. 20 independent PT W* mean .025263 exact .025664, CI[−.073,+.038]; long10 CI[−.047,+.005]. Tiada minority bias dikesan. |
| P29 R5g | Audit replikasi subset 90/90 coverage; scope subset sahaja. |

PT membantu window sukar. Mudah boleh murah guna baseline; median masa R5d PT40s, Base-W8s, Base-T12s. Posterior ekstrem tidak semestinya resolvable pada bajet. Putar animasi daripada mode tersangkut kepada lawatan replika panas/slot sejuk.

Sumber: SYNTHESIS_HARDWARE_R5.md, TERRA_SYNTHESIS_HARDWARE_REVIEW.md, ISING_B_RESULTS.md P23–29, R5_CRITIC.md, R5C_CRITIC.md, theory/R5Mapping.lean/R5bSwap.lean. MLflow R5 f6e81d0540a34da8a85b07b1ae34d09c; R5b f0961d2a4df74a61bdee1220b3ddf53a; R5d f1a6e798a72542bda84d10fa0b35cadc; R5f 9a5681ae56d34ddf975e4ea0e1ab8c6f.

## Bab 6 · 26:00–31:00 — Semantik dan topology Z1

| Run [Ukur] | Hasil |
|---|---|
| P30 S1 | n35 pseudoword, IB2 .559 B2 .574, Δ−.0146 CI[−.0292,−.0003], margin.02, ib_b2_inconclusive. Sukar+.014, mudah−.044; kuasa kecil dan belum menunjukkan kelebihan pada sukar. |
| P31 S1b | B2-d6 hampir setara B2; penjelasan kapasiti mudah tidak cukup. |
| P32 Z1G | Ganti setiap edge daun dengan auxiliary memelihara marginal logik. k1 22 spin, k2 43 spin vs7/13 asal; fixture exact, placement kombinatorik. |
| P33 Z1G-PT | Gadget5/6, W* R-hat1.057>1.05 ESS601, grafik asal6/6 W* ESS2403. Swap state dan label bitwise sama. |
| P34 Z1G-W | W* run panjang3/3, max abs z.89. τ gadget3.2–6.4× median5.4× per segmen. |

Visual asal h degree6k >16 pada k≥3, K6 internal mempunyai segi tiga h-daun-daun. Graf 7 warna. Z1 paper/claim workspace: topologi checkerboard, maksimum16 jiran, dua warna. Sahkan detail di Z1_CLAIMS_CHECK; animasi penggantian 15 edge/cue dengan auxiliary, jumlah ke atas ±1 memelihara marginal. Gadget 2-color degree≤12 jika k≤2. [Lean] Gunakan mapping/gadget proof yang benar-benar ada, jangan dakwa placement hardware keseluruhan. 
Visual label swap suhu tanpa tulis full-state; harga 220k–310k coupling reprogram/run prototype. Dua fasa vs tujuh fasa; τ per langkah dan masa per langkah berbeza. Chip sebenar mungkin lebih murah per langkah, kernel boleh berubah akibat quantization/noise/async. Kekangan: J range/precision, J=0 edge tambahan, bias normalizer, read/write/clamp, latency flashing. 

Sumber: ISING_B_RESULTS.md P30–34, Z1_CLAIMS_CHECK.md, TERRA_Z1_TOPOLOGY_REVIEW.md, TERRA_Z1GPT_REVIEW.md, TERRA_Z1_SPEED_CLAIM_REVIEW.md, theory/Z1GptSwap.lean. MLflow S1 5b9230d902e244428a81889ff90ae045; Z1G-PT fb379e91115e4e0d82ae268052d24715; Z1G-W 1290632b90434cf89922cf6c91e5443e.

## Bab 7 · 31:00–39:00 — Training hibrid G1–G4-0

Visual exact twin lawan hybrid twin, checkpoint sama. Exact mengira expectation gradient, THRML menganggar expectation; Adam klasik update weight. T jumlah update, B minibatch. PT, CF dan normalizer host ditunjukkan.

| Run [Ukur] | Perubahan/hasil |
|---|---|
| P35 G1 | Exact mapping/gradient fixture lulus. |
| P36 G2 | Local–Modal parity fixture lulus (~3.3e−16). |
| P37 G3 | Gadget PT gradient, lima Adam steps dekat exact; g3_pass. |
| P38 | FIT WikiText-2, exact twin16 steps dev loss bertambah+.011,+.021,+.019, p38_invalid; hybrid belum run. CE IB2 6.991, B2 6.883, B2-d6 6.894, cue-blind6.925. |
| P39 P38b | Audit2×2 reset Adam/batch, p38b_explained, optimizer dan minibatch kecil faktor utama. |
| P40 | 1726/1728 converge, one hard window τ122–155 z9.4, lain z4.90 walau mixing lulus, p40_mixing_fail; fidelity lulus tetapi longgar. |
| P41 | Stationary init buang bias positif, basin rare .2–3% cuma0–2/32 chain; T1/T2 z̄−2.4/−2.5, T3 calibrated. p41_kernel_or_se. |
| P42 | Invarians Gibbs + swap product law,184 test max z2.97, p42_invariant. |
| P43 | Cluster flip enam daun + auxiliary internal; involution MH. OLD z̄+6.3/+5.2/+3.4→−.25/+.05/−.07. p43_calibrated. |
| P44 | PT+CF T8 restored Adam,1152/1152 converge, max z3.58, z_d2.76, fidelity .33/.13/.16, τ≤2.8. p44_pass. |
| P45 | Errata, fail-closed, historical verdict kekal. |
| P46 | M3 warm50/N_SEG100, hard panel z3.66 vs3.84 threshold; kos ~7s tetap/posterior. |
| P47 | Cache JIT,116 bitwise fixture,9.9× laju. |
| P48/48a–c | T100, M3 cache; SE0/z NaN pada posterior ekstrem, p48_invalid. |
| P49 | Probe extro-sim L4 tidak dapat run kerana platform. |

P43 visual: flip satu cue bersama auxiliary bagi edge internal, Metropolis acceptance. [Lean] Involusi exact dan weight invariance bersyarat set edge. Host CF perlu direalisasikan atau diganti apabila guna chip. P42 invarians belum membuktikan mixing cepat.

P50: Astra audit prereg, all-zero trace bagi r=.01 rho=.8 boleh berlaku dengan P=.99^32 × .998^3168≈.001276, estimator lama false rejection. CP upper bound, unresolved dan manifest fail-closed dibetulkan melalui P50a/b/c. P50a membekukan pembaikan Rule A, kalibrasi/DP dan margin trajektori; P50b menambah kriteria stage control, kanari dan fail-closed; P50c mempradaftar semula seluruh run selepas probe median 42.8s/pusingan, tiada hasil run1 digunakan semula. Review loop Terra/Sol/Astra dan author; rating critic ialah rating plan, bukan model score. GPU port Tier A4 equivalence fixture T4/JAX/chunk48; Tier C smoke sahaja. Run1 berhenti isu operasi/kos. G4-0 Run2 6 Disember 2026 g4_0_pass, T300×3=900/900 update;43,200 bacaan,43,151 tested,36 unresolved_by_design,13 unresolved; tiada p<2e−7; τmax3.14. Gate trajektori lulus. Scope simulator; uncertainty calibration/sensitivity dan unresolved masih perlu disebut. G4-1/P51 ditahan tanpa spec/evaluasi akhir.

Sumber: ISING_B_RESULTS.md P35–49, SENSE_MECHANISM_GATE_PROTOCOL.md P50–50c, G4_0_RUN2_RESULT.md, ASTRA_G4_0_PREREG_CRITIC.md, ASTRA_G4_0_RECHECK.md, TERRA_P45_P48_REVIEW.md, P40/P41/P48_CRITIC.md, gpu_port/README.md/BENCHMARKS.md.

## Bab 8 · 39:00–44:00 — Kenapa kita pilih Word2Energy?

Turning point: walaupun IB2 engineering berjaya di simulator, S1 dan R4 belum menunjukkan kelebihan semantik yang jelas. Pemilik memilih soalan asas embedding dahulu: bolehkah kita bina model seperti Word2Vec yang representasinya suatu energy landscape? G4-1 pause; laluan embedding baharu, dengan matlamat hardware yang sama. Tunjukkan simpang dalam timeline.

Visual skip-gram “ular itu ada bisa yang kuat”. Center 'bisa', 'ular'/'kuat' positive, 'kereta'/'nasi' sampled negative. Semakin banyak pasangan yang bermakna, semakin stable weight. Word2Energy awal menggunakan parameter 6-spin dan exact energy distribution. Hellinger/Bhattacharyya mengukur overlap distribution. Training prediction dan similarity ranking mengukur sasaran berlainan.

| Run [Ukur] | Tujuan, perubahan, hasil |
|---|---|
| Phase A/A-B | Exact transfer matrix, 6-spin, 7 arm, synthetic multiwell fixture,18 tests. WT2 450 FIT/150 dev, vocab2k,100k directed pairs×3 seed. H1 inconclusive, H2 STOP. |
| R0 SWORDS | Panel60 anchors, gold coverage26%, B Hellinger MRR@10 .002, SGNS6 .012, J0K11 .020. Neighbor MRR B .164 vs SGNS6 .172, count .174, signed11 .177. Raw G hanya .002–.03. Audit sinonim inconclusive. |
| WordNet coverage | V2k17.6%, V5k28.4%, V10k43.9%, 20k unavailable min_count5. FIT1.26m token, siling semua jenis76.1%. Gold jarang tiada dalam corpus. |
| WT103 corpus scale | Audit coverage ~81.3m token selepas keluarkan artikel lama; V150k coverage91.2%,60 anchors. GoogleNews pretrained .2356,29/60 hit; frequency .0017. Panel sensitif. |
| WT103 SGNS6/B | 10m directed pairs,19,530 updates×3 seeds. SGNS6 cosine dan B Hellinger 0, B raw .0167, signed11 cosine .0115. Baseline matched di lantai; neighbor CE masih memberi signal. |

Cara baca MRR: jika sinonim pertama rank1, sumbang1; rank4, .25; tak jumpa top10,0. Tiga anchor contoh (1+.25+0)/3=.4167. Hit@10 jumlah anchor minimum satu jawapan gold top10. Recall@10 pecahan gold yang ditemui. AUC sense ialah metric lain. MRR.5 untuk60 anchor memerlukan jumlah reciprocal ranks30, 55–60 hit sahaja belum menjamin .5.

Sumber: W2E_IMPLEMENTATION_REPORT.md, W2E_R0_RESULT.md (MLflow e0ef1fa432f945319fffa7e31571a803), W2E_VOCAB_COVERAGE_RESULT.md (a1d43a1f1e6545af93bd6909e8b459b5), W2E_CORPUS_SCALE_RESULT.md.

## Bab 9 · 44:00–49:00 — Baseline yang adil dan 128 spin

| Run [Ukur] | Perubahan dan hasil |
|---|---|
| SGNS50 CPU | d50 LR.01, MRR0. Jiran kategori kerap memberi sedikit struktur, sinonim lemah. |
| SGNS50 LR grid | Modal T4, .001/.003/.01×3 seeds. Pilih .003 melalui CE dev, MRR.018 L95 gain+.006. .001 deskriptif .051, .01 0. LR dan training target penting. |
| SGNS100 Modal | 3 seed10 epoch, .00833/.01667/.00167, purata .00889 vs frequency .00167, CI gain crosses0. 26,194 daripada150k entri tidak pernah center, median exposure3. |
| Word2Vec300 | Gensim, full train-only WT103 80.315m token,5 epoch, vocab158,796; seed17 .18156746,20/60 hit. Target local. Pretrained GoogleNews .2356 menggunakan corpus lain. |
| J0/128 | ~69.64m positive pairs,5 pass, .12076,14 hits. Energy model mula memberi retrieval jelas. |
| IB2 selector v1 | 128 visible+21 selector=149 spin per word,298 per pasangan,380 edges max degree6,2 warna. .121151,13 hits, satu seed. Exact training. |

Visual selector 45:30–47:30. Guna animasi word2energy_selector_480p.mp4 sedia ada jika ditemui di results; atau bina semula mengikut W2E_Z1_LAYOUT.md. Tile word Q kiri, K kanan, 21 modul, setiap modul enam visible spin dan satu selector, serta dua visible bebas. Selector hanya berhubung ke enam daun sendiri; pair score jumlah atas empat kombinasi selector. Grid ideal pasangan 80×36. Warna bipartite. 2^128 visible configurations, 2^149 bersama selector; factorization membolehkan marginal exact tanpa enumerate semua state. Vocabulary berasingan daripada state. Program graf per perkataan/pasangan jika backend menyokong; keseluruhan kamus tidak diletak serentak dalam eksperimen ini.
 
Contoh manusia daripada artifact: 'shut'→'closed', 'teaching'→'instruction', 'happy'→'scared' (association/kesilapan, bukan sinonim). Semak actual ranking dahulu. CPU latency 149,459 candidate warm Word2Vec12.8ms, selector77.4ms, uncached7.88s, cache808MB vs179MB. Tunjukkan unit masa dan caching. Chip latency belum diukur. 

Sumber: W2E_SGNS100_DECISION.md, W2E_CORPUS_SCALE_RESULT.md (SGNS50 grid MLflow cbe04a60134b4deaa1098a9c6adce738), W2E_WORD2VEC300_SCALE.md, W2E_WT103_SCALE_RUN.md, W2E_IB2_SELECTOR_RUN.md, W2E_HANDOFF_SGNS100_TO_SELECTOR_Z1.md, W2E_Z1_LAYOUT.md.

## Bab 10 · 49:00–53:30 — THRML, recipe dan joint energy readout

Tunjuk tiga checkpoint yang pengguna pernah tanya. v1 .12115 exact; S1 .12558 THRML sampling + classical optimizer; S2 .10093 sambungan THRML panjang. Simulator berjalan di compute biasa; physical Z1 belum diuji. 

| Run [Ukur] | Perubahan dan hasil |
|---|---|
| THRML bridge F1/F2 | Gradient dan exact fixture, expectation melalui THRML, optimizer classical. |
| S1 | 131,072 positives, ~53s stage, .125575,14 hit; exact ranking hampir/sama. |
| S2 | 4.19m positives, ~426s stage, hybrid .100926 exact .100787,14 hit. Exact juga jatuh. Batch64 vs2048, prefix exposure mungkin menyebabkan. |
| S3 frozen context readout | 64 train-only landmark. v1 .054233, S1 .054444, S2 .042983. Semuanya lebih lemah dari BC. |
| S4 recipe | Exact prefix .100787, spread .120463 dekat v1 .121151. Update schedule/exposure penting. |
| Plan A A0/A1/A2 | 65.536m positive per arm; tied128 .126945, untied128 .060159, tied256 .116429. A1 combined .104491; tiada advancement. |
| Joint readout | A0 joint .160278,16 hit; v1 .15250, S1 .14556, intervals gain termasuk0. |
| O0/O1/O2 | Objective alignment signed continuation .08167, joint neighbor .08926, shared context ~.11988; tiada advancement. |
| Gauge affinity | .158056,16 hit; fixed diagnostic. |
| Fresh pass F0/F1 | .130437/15 hit dan .099927/14 hit. Belum melebihi A0. |
| D1 teacher distill | Teacher mixture .17416/23 hit, student .15488/16 hit, A0 .160278. KL turun, MRR belum naik. |

Visual: BC(P,Q)=Σ_s sqrt(P_s Q_s); visible marginals vs joint selector state. Skor training pair yang mengandungi signed couplings boleh berbeza daripada affinity. [Lean] counterexample single independent spin di S3 readout. Tunjukkan vektor readout berubah dan re-ranking walau weight sama; satu kaedah lebih sesuai pada historical dev. Penerangan: ukuran objective/readout, resipi dan exposure semua perlu diasingkan. Plan A score critic 9.6 ialah penilaian reka bentuk, bukan markah performance.

Sumber: W2E_THRML_BRIDGE_RESULT.md, W2E_THRML_SCALE_S1.md hingga S4_RECIPE.md, W2E_PLAN_A_RESULT.md, W2E_OBJECTIVE_ALIGNMENT_RESULT.md, W2E_JOINT_READOUT_REPLICATION.md, W2E_GAUGE_AFFINITY_PROTOCOL.md, W2E_JOINT_FRESH_PASS_PROTOCOL.md, W2E_JOINT_DISTILL_RESULT.md.

## Bab 11 · 53:30–58:30 — E1: energy field dan training langsung

### E1 exact energy encoding (53:30–54:40)

[Ukur] Tiga Word2Vec300 seed17 .181567,29 .164074,43 .167216. Encode ensemble 900 field per perkataan melalui h=atanh(sin(x/2)) untuk normalized coordinate x. Spin independent P(s)∝exp(hs). Affinity per spin cos((x−y)/4). Secara tepat,
S(h,g)=log Z((h+g)/2)−½[log Z(h)+log Z(g)], Z(h)=2cosh(h).
Untuk multi-spin jumlah skor setiap spin. S=0 bila field sama; lebih negatif bila kurang serasi. 
[Lean] Semak proof/fixture di W2E_ISING_ENSEMBLE_RESULT.md. [Ukur] E1 .181058,21 hit; ranking 60/60 tepat sama dengan mean cosine ensemble, Δ−.000509 CI[−.012893,+.008989] vs seed17. Teacher-derived encoding; scoring selepas export boleh guna field sahaja. Independent field product mempunyai 2^900 konfigurasi; jangan menyamakan ini dengan bilangan makna, multiwell dan interaksi. Layout ideal stride5 30×30 positions extent146×146, degree0; perlukan backend bias/zero coupling/site capacity.

### E1-D Wide direct field training (54:40–55:45)

Visual direct training mengubah h dengan objective rank/affinity train-only, gradient .5[tanh((h+g)/2)−tanh(h)]. Hash-line split FIT64.276m token/proxy16.039m. PPMI/context corpus menghasilkan signal positif; gold tidak dihantar ke Modal.

| Run [Ukur] | MRR/hit | Makna |
|---|---|---|
| E1-D adjacent | .174577/22 | Context bersebelahan. |
| E1-D Wide ±1±2 | **.18272487/22** | Nominal melepasi target .18156746, Δ+.001157 CI[−.009342,+.009719]. Quadratic control sama agregat. |
| Wide W2 legacy12 updates | .175734/22 | Sambungan menurunkan skor. |
| Wide diverse128 | .171409/22 | Proxy pilih step0 semula .182725; model baharu tidak maju. |
| Candidate coverage | 22@10,31@64,35@256,39@1024, diverse128 42/60 | Oracle max.70 jika 42 rank1; cuma coverage. |

### E1-R direct ranking (55:45–57:00)

Hipotesis: objective lebih serupa ranking sinonim. Positional shared frame kiri/kanan + coordination heuristic; 35,356 FIT pseudopos,18,906 validation, overlap agreement34.9%. Listwise objective. Proxy .1988→.3291, novel .0→.0983. MRR E1-R **.19124339**,20 hit; fixed list .191429,20 hit, quadratic same aggregate. Gain CI[−.04074,+.06998] melintasi0. Carta .181567→.182725→.191243 diletak sebagai kemajuan point estimate pada historical dev. [Inferens] Tidak ada bukti superiority independent dan belum mengasingkan keuntungan exact Ising daripada aproksimasi.

### E1-L lexical supervision (57:00–58:30)

Hipotesis lexical signal membantu ranking. CoInCo/SWORDS dev dengan sumber lesen, pengecualian panel512 identiti (expanded1509),20 dokumen4 held,413 validation families, FIT1896 anchor5219 positive, val150 anchor336 positive. Tiada exact endpoint overlap dikesan; semantic/source leakage lebih luas perlu terus diaudit. Shared PCA64 residual B compiled ke energy fields, cap.35 radius.18. Initial NaN gradient dibetulkan sebelum evaluasi.

| Run [Ukur] | Independent lexical val MRR | Historical MRR/hit |
|---|---|---|
| E1-R mula | .159108 | .191243/20 |
| E1-L true labels | .17113 | .190694/20 |
| Shuffle labels | .16649 | .19375/21 |
| Cap.35 repeat | True .171056 vs shuffle mean .164893 | Tiada eval historical tambahan |
| Cap.70 repeat | True .178579 vs shuffle mean .167347 | Tiada eval historical tambahan |

Interaction .00507 CI[−.00091,+.01248], gate false. Shuffled historical lebih tinggi boleh berlaku secara kebetulan; jangan promote. E1-R masih genuine trained best point estimate historical .191243. Wide .182725 membawa22 hit vs20. Target.5 dan55–60/60 belum tercapai. Lexical val meningkat sedikit, historical tidak meningkat.

Sumber: W2E_ISING_ENSEMBLE_RESULT.md, W2E_E1_DIRECT_RESULT.md, W2E_E1_SCALE_RESULT.md, W2E_E1_RANK_RESULT.md, W2E_E1_LEXICAL_RESULT.md, W2E_E1_LEXICAL_CAP_PROTOCOL.md. Fail memuat IDs/hashes/masa/checkpoints. Papar snapshot 85775bf.

## Bab 12 · 58:30–60:00 — Kesimpulan dan hala tuju

| Jalur | Pencapaian |
|---|---|
| IB2 | Sense selector, exact mapping, PT+CF gadget, G4-0 lulus simulator training; S1 belum menunjukkan kelebihan semantik, G4-1 masih ditahan. |
| W2E 128 selector v1 | 149 spin/word, exact training, graf ideal 2 warna, .121151 dev. |
| W2E THRML | S1 .125575, S2 .100926. Simulator sampling + classical optimizer. |
| Joint A0 | .160278 dev. |
| E1 | 900 independent fields, encode teacher, .181058. |
| E1-D Wide | .182725 dev,22 hits, direct refinement. |
| E1-R | .191243 dev,20 hits, direct rank refinement. |
| E1-L | Lexical val naik, historical .190694; cap ablation gagal gate. |
| Physical Z1 | Topology dan math disiasat. Hardware, calibration, latency, throughput, energy belum diukur. |
| Target | MRR≥.5 dan 55–60/60 hits masih aspirasi. |

Narasi penutup: “Daripada idea dua lembah untuk perkataan bank, kita belajar cara model mencari makna, bagaimana sampler boleh tersangkut, dan cara membina tenaga yang boleh dikira. Model energy field kini secara nominal mendahului Word2Vec local pada panel pembangunan. Kerja seterusnya ialah menguji generalisasi semantik secara bebas, memperbaiki ranking dan mengesahkan backend thermodynamic. Setiap checkpoint, keputusan negatif dan pembetulan direkod supaya hasil boleh diuji semula.”

[Inferens] Portable model package berpotensi menyimpan weights field, vocabulary, graph/config, inference dan model card yang menerangkan tier bukti. Format Equinox atau format deployment sebenar perlu disahkan dengan Extropic. HF upload/physical chip belum disahkan untuk E1. 

---

## Lampiran A — Sumber Opus, shot tambahan dan audit sebelum rakaman

Semua nama fail notes merujuk projects/word-energy/notes/. Jadual utama merangkum jalur IB2→W2E. Eksperimen awal dan sampingan boleh memakai montage/lampiran video; baca sumber sebenar sebelum voice-over. 

| Bahagian | Sumber |
|---|---|
| Konteks asal | report/README.md, REPORT.md, TIMELINE.md (snapshot lama P10–46), GLOSSARY.md, notes/RESEARCH_SUPPORT_PLAN.md |
| Text8 dan 4-spin | TEXT8_LEXICAL_DEVELOPMENT_RESULTS.md, TEXT8_FREQUENCY_SHUFFLE_RESULTS.md, TEXT8_FRESH_MULTI_SHUFFLE_RESULTS.md, THRML_FOUR_SPIN_PARITY_RESULTS.md, THRML_LEARNED_PAIR_RESULTS.md, LEARNABLE_W_STRENGTH_TRAINING_RESULTS.md, ISING_CAPACITY_FEASIBILITY_AUDIT_RESULTS.md |
| Gate awal | SENSE_GATE_STAGE1_RESULTS.md, SENSE_GATE_STAGE1_CRITIC.md, SENSE_GATE_STAGE1_V2_CRITIC.md, SENSE_GATE_STAGE2_CRITIC.md, SENSE_GATE_DU_ROOT_CAUSE_CRITIC.md, DUF_RESULTS.md, SENSE_B_RESULTS.md |
| P10–49 | SENSE_MECHANISM_GATE_PROTOCOL.md dan ISING_B_RESULTS.md, semua critic Pxx dan review Terra/Astra yang dirujuk per bab, theory/ |
| P50–50c | G4_0_RUN2_RESULT.md, ASTRA_G4_0_PREREG_CRITIC.md, ASTRA_G4_0_RECHECK.md, OPUS_G4_0_CODE_REVIEW_*.md, protocol dan gpu_port/ |
| W2E | W2E_* result/protocol/handoff files yang dirujuk oleh bab8–11 |
| Hardware | Z1_CLAIMS_CHECK.md, TERRA_Z1_TOPOLOGY_REVIEW.md, TERRA_Z1_SPEED_CLAIM_REVIEW.md, W2E_EXTROPIC_RESEARCH_MESSAGE.md, W2E_EXTROPIC_OUTREACH.md, skills thrml/torx/extropic |
| Jejak data | logbook/MLFLOW_LOGBOOK.md, literature/REFERENCES.md, tracking/mlflow.db read-only, experiments/w2e/ JSON yang dirujuk oleh nota |

## Lampiran B — Format shot dan quality check

Setiap eksperimen tampilkan (1) masalah, (2) pemboleh ubah, (3) actual angka, (4) verdict, (5) peralihan eksperimen. Label panel dan n dan seed. Papar error bar hanya bila benar-benar direkod. Untuk historical dev tulis “exploratory, reused dev”. Bezakan S1 IB2 dan S1 W2E THRML. Jangan keliru mixture D1 dengan actual student. Gunakan jadual lengkap P5–7 daripada sumber jika paparan setiap seed diperlukan. Jangan menggambarkan Lean sebagai bukti training atau hardware. 

Opus hasilkan shot list, script narration, clip visuals, subtitles dan source ledger dahulu. Render bab demi bab agar semak pacing, formula, font, crop, diksi, caption dan audio. Jika perlu tambah durasi hingga semua eksperimen utama diterangkan. Sahkan tiada credential atau data protected muncul dalam visual. 

**Kriteria penerimaan** semua P10–50c dan W2E run utama dinamakan dalam timeline, kegagalan dijelaskan, tier hardware jelas, nombor dapat dijejak kepada laporan asal, dan penonton awam faham kenapa kita menukar model, sampler serta objektif. 


## Lampiran C — Montage eksperimen sebelum IB2 (opsyen 2–3 minit tambahan)

Ini jambatan ke Bab2 untuk memberi konteks kenapa gate formal diperlukan. Boleh guna montage 8–12 saat setiap baris, atau tambah durasi jika pengguna mahu setiap seed. Data berikut datang daripada laporan asal; nota lain pada Lampiran A memberi run sampingan yang lebih granular.

| Run [Ukur] | Hipotesis/ubah | Result dan kesimpulan |
|---|---|---|
| Text8 lexical development, 17 Nov | Ising ranking vs shuffle, SGNS, vector ranking, frequency-only; 4 arm×3 seed. | AUC Ising .6399±.0086, shuffle .6220, SGNS .6898, vector .6786, freq .6602. MRR@21 .2745/.2424/.3280/.3342/.2658. Ada signal, baseline vector lebih kuat, frequency confound. |
| Capacity feasibility synthetic227 | Read-only 10 checkpoint untuk cari punca kapasiti/coupling; independent exact audit. | Critic dapat semula metrik hingga 5e−16. AUC, sense dan context gain dinilai bersama. Jejak MLflow a2d4245bb9ce4dc7ad964b5f6bf520f4. |
| THRML learned pair 18 Nov | Empat spin, bank→river/bank→money, exact 16-state law. 2000→8000 samples/chain, gate sama. | Mula gagal9/30 MCSE>.01, susulan lulus30/30, max MCSE .00729. Sample budget penting. Runs 219a97eea88f4a3487b0aaa87f29fb79 dan a5c8caebda284e4f9fd3b1271cc449db. |
| THRML four-spin parity | Enumerasi vs sampling observables. | Exact normalized score sepadan 1e−11, enam gate gagal; critic 109/120 observable pass. River rare event p~1.267e−5, jangkaan .406 minority/32k iid; finance MCSE .01045–.01213. Ini pendahulu isu degenerasi R5c. |
| Learnable W 22 Nov | λ tetap .8 lawan trainable, model6-spin, sama parameter dan data,3 seed. | Trainable λ akhir1.3462/1.3293/1.3510; loss ~1.04–1.05 vs fixed~1.08. Optimizer mahu coupling kuat; generalisasi dan polysemy belum disahkan. Ini menghubung idea spring kepada P5 dan P17. |

Sumber tepat: TEXT8_LEXICAL_DEVELOPMENT_RESULTS.md, ISING_CAPACITY_FEASIBILITY_AUDIT_RESULTS.md, THRML_LEARNED_PAIR_RESULTS.md, THRML_FOUR_SPIN_PARITY_RESULTS.md, LEARNABLE_W_STRENGTH_TRAINING_RESULTS.md. Semak note frequency-shuffle, Gaussian lexical/joint, role-factorial dan run 4/6 spin lain yang berkaitan jika mahu montage panjang. Jangan tarik angka AUC lama ke carta MRR@10 WordNet kemudian.


## Lampiran D — Lokasi fail dan folder untuk Opus

Root workspace ialah `<WORKSPACE>`. Root projek ialah `<WORKSPACE>\projects\word-energy`. Semua path projek relatif dalam dokumen ini bermula daripada root projek tersebut.

| Lokasi | Kegunaan |
|---|---|
| `<WORKSPACE>\AGENT.md` | Panduan workspace dan routing skill. |
| `notes\WORD_ENERGY_RESEARCH_VIDEO_STORYLINE.md` | Rangka utama, susunan bab, angka dan sumber setiap bab. |
| `notes\SENSE_MECHANISM_GATE_PROTOCOL.md` | Protokol dan pradaftar P1–P50c. |
| `notes\ISING_B_RESULTS.md` | Keputusan IB2, P10–P49 serta tafsiran dan pembetulan critic. |
| `notes\G4_0_RUN2_RESULT.md` | Hasil terkini G4-0 run 2. |
| `notes\SYNTHESIS_P17_P22.md` dan `notes\SYNTHESIS_HARDWARE_R5.md` | Sintesis anchor/prior dan jalur hardware. Rujuk juga ulasan Terra yang dinamakan dalam Lampiran A. |
| `notes\W2E_IMPLEMENTATION_REPORT.md`, `notes\W2E_R0_RESULT.md`, `notes\W2E_CORPUS_SCALE_RESULT.md` | Permulaan Word2Energy, audit sinonim dan scale corpus. |
| `notes\W2E_SGNS100_DECISION.md`, `notes\W2E_WORD2VEC300_SCALE.md`, `notes\W2E_HANDOFF_SGNS100_TO_SELECTOR_Z1.md` | Perjalanan SGNS100, baseline Word2Vec dan selector 128 spin. |
| `notes\W2E_THRML_BRIDGE_RESULT.md`, `notes\W2E_THRML_SCALE_S1.md` hingga `S4_RECIPE.md` | Bridge THRML dan hasil scale. Nama S4 penuh ialah `W2E_THRML_SCALE_S4_RECIPE.md`. |
| `notes\W2E_PLAN_A_RESULT.md`, `notes\W2E_OBJECTIVE_ALIGNMENT_RESULT.md`, `notes\W2E_JOINT_DISTILL_RESULT.md` | Plan A, joint readout dan distillation. |
| `notes\W2E_ISING_ENSEMBLE_RESULT.md`, `notes\W2E_E1_DIRECT_RESULT.md`, `notes\W2E_E1_SCALE_RESULT.md`, `notes\W2E_E1_RANK_RESULT.md`, `notes\W2E_E1_LEXICAL_RESULT.md` | E1 dan semua hasil utama direct training, ranking dan lexical supervision. |
| `notes\Z1_CLAIMS_CHECK.md`, `notes\TERRA_Z1_TOPOLOGY_REVIEW.md`, `notes\TERRA_Z1_SPEED_CLAIM_REVIEW.md` | Semakan tuntutan topologi dan kelajuan Z1. |
| `report\` | Laporan, timeline dan glossary lama. Semak tarikh dan bandingkan dengan nota terkini. |
| `experiments\w2e\` | Artifact W2E, checkpoint, output ranking dan evaluation JSON yang dirujuk oleh laporan. Buka hanya artifact yang dibenarkan dan diperlukan. |
| `tracking\mlflow.db` dan `logbook\MLFLOW_LOGBOOK.md` | Rekod run tempatan dan logbook. Baca sahaja untuk menyemak angka dan metadata. |
| `theory\` | Fail Lean dan statement matematik yang dinyatakan dalam laporan. |
| `scripts\` dan `word_energy\` | Skrip eksperimen dan implementation model untuk semakan teknikal. |
| `results\word2energy_selector_480p.mp4` dan `results\word2energy_selector_z1.png` | Animasi dan gambar selector yang boleh diguna semula jika fail tersedia. |
| `<WORKSPACE>\.agents\skills\` dan `.claude\skills\` | Skill video dan penyelidikan workspace. Mulakan dengan `hyperframes`, kemudian baca skill yang diperlukan. |

Urutan semakan yang dicadangkan ialah storyline, laporan bagi bab yang sedang ditulis, kritik/erratum yang berkaitan, kemudian artifact atau MLflow jika perlu sahkan angka. Rujukan per bab dan Lampiran A/C memberikan fail tambahan serta ID run. Jika fail sudah dipindah, cari nama fail dalam workspace dan rekodkan lokasi baharu. Kekangan data dan pengendalian credential pada awal dokumen tetap terpakai.

## Motivasi penyelidikan — masukkan pada pembukaan selepas hook

**Apa yang mendorong pemilik projek.** Banyak model neural moden memproses representasi berangka menggunakan operasi linear algebra, termasuk multiplication matriks dan dot product, yang CPU/GPU laksanakan dengan cekap. Word2Vec mewakili setiap perkataan melalui satu vector yang mengandungi banyak nombor. Dimensi vector ialah pilihan reka bentuk; model Word2Vec tempatan projek ini menggunakan 300 dimensi. Skip-gram dengan negative sampling belajar melalui dot product antara vector perkataan dan vector context. Batched operations boleh dilaksanakan sebagai matrix multiplication.

Pemilik mahu meneroka pendekatan yang lebih sesuai dengan sifat sistem thermodynamic/probabilistic, yang dibina berasaskan keadaan spin, bias dan coupling. Pada hardware dengan topologi dan bilangan sambungan terhad, memetakan operasi linear algebra dense secara langsung mungkin melibatkan overhead pemetaan, sumber tambahan dan kekangan komunikasi. Kos serta kebolehlaksanaan bergantung pada hardware dan pelaksanaan sebenar; ini persoalan untuk disahkan pada backend Z1.

Graf sparse mengehadkan sambungan langsung antara komponen. Jika kita membuang sambungan daripada sesuatu model dense tanpa kaedah yang mengekalkan kesannya, tingkah laku dan maklumat yang dibawanya boleh berubah. Sesetengah model sparse dilatih untuk berfungsi dengan struktur tersebut, dan auxiliary variables atau teknik pemetaan lain boleh mengekalkan taburan tertentu dengan kos tambahan. Eksperimen gadget IB2 dalam projek ini ialah contoh pemetaan marginal pada skop yang diuji.

Hipotesis Word2Energy ialah mewakili perkataan melalui parameter yang menentukan energy landscape atau distribution Ising, lalu membandingkan perkataan melalui tenaga atau keserasian distribution. Objektif jangka panjangnya ialah mengkaji sama ada representasi tersebut boleh dipelajari dengan kualiti semantik yang berguna dan direalisasikan pada hardware probabilistic. Perkataan yang sesuai diharapkan mempunyai keserasian lebih tinggi. Varian E1 semasa menggunakan independent energy fields yang dipetakan daripada Word2Vec dan kemudian diperhalusi, sementara IB2 meneroka selector dan interaksi yang lebih kaya. Penerokaan ini masih memerlukan pengesahan semantik bebas dan pengukuran pada chip.

**Cadangan narasi.** “Komputer AI hari ini banyak bekerja dengan senarai nombor dan operasi matematik yang besar. Untuk setiap perkataan, Word2Vec belajar satu senarai nombor yang mewakili penggunaannya. Saya tertanya-tanya, kalau komputer masa depan menggunakan keadaan tenaga dan spin, bolehkah kita mewakili perkataan menggunakan tenaga juga? Itulah sebabnya saya mulakan Word2Energy. Kita mahu model yang memahami hubungan perkataan dan pada masa yang sama ada laluan yang boleh dikaji ke arah hardware thermodynamic.”

**Visual.** Mulakan dengan ribuan word vectors dan animasi dot product pada CPU/GPU. Tukar kepada p-bit, bias dan coupling dalam graf terbatas. Paparkan garis padat yang memerlukan pemetaan kepada rangkaian sambungan terhad. Kemudian animasikan satu perkataan kepada distribution atau landscape tenaga; tunjuk dua perkataan mempunyai kawasan keserasian. Beri label “hipotesis penyelidikan” dan “target hardware”.

**Rujukan teknikal untuk produksi.** Paper asal skip-gram/negative sampling: https://arxiv.org/abs/1310.4546. Untuk kekangan Z1 dan keputusan mapping projek, baca `notes/Z1_CLAIMS_CHECK.md`, `notes/TERRA_Z1_TOPOLOGY_REVIEW.md`, dan Bab 6 dokumen ini. Untuk dimensi dan keputusan baseline projek, baca `notes/W2E_WORD2VEC300_SCALE.md`. Jangan menyamakan 300 dimensi dengan 300 vector bagi satu perkataan, atau menganggap setiap model Word2Vec menggunakan dimensi yang sama.
