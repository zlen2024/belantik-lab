# Word2Energy v2 — Plan A/B/C menuju Word2Vec dan Z1

**Status · Cadangan untuk pelaksanaan seterusnya, 18 Disember 2026.**  
**Matlamat · Beat Word2Vec 300 (MRR@10 0.18156746) menggunakan Word Energy Embedding dengan laluan latihan THRML dan topologi Z1.**

**Sasaran aspirasi pengguna · MRR@10 ≥0.50 dan Hit@10 ≥55/60 (ideal 60/60).** Dua metrik ini berasingan: hit mengira sekurang-kurangnya satu sinonim gold dalam top 10; MRR memberi lebih ganjaran kepada kedudukan tinggi. Hit 55/60 pada rank 10 hanya memberikan MRR .09167. Untuk aspirasi, laporkan kedua-dua sasaran pada setiap seed dan pada checkpoint tunggal yang dipilih mengikut aturan development yang dibekukan. Sasaran ini tidak dianggap terbukti daripada panel development sahaja dan bukan syarat untuk menghentikan pilot engineering.

Pelan ini ialah roadmap eksperimen. Setiap protokol khusus perlu dibekukan sebelum hasilnya dilihat. Angka gate dan bajet di bawah ialah cadangan awal.

## 1. Titik permulaan

[Ukur] Baseline pembangunan menggunakan panel WordNet tetap (60 anchor, 47 kelompok bootstrap, vocab 150k).

| Checkpoint / eksperimen | MRR@10 | Catatan |
|---|---:|---|
| Word2Vec standard d300 | **0.18157** | Sasaran rujukan, Hit@10 20/60 |
| Word2Energy v1 | 0.12115 | 128 visible spin + 21 selector, classical exact |
| THRML S1 | **0.12558** | Tambahan 131,072 pasangan positif dari v1, Hit@10 14/60 |
| THRML S2 | 0.10093 | Tambahan 4.19 juta positif dari v1 |
| S2 exact | 0.10079 | Kawalan tanpa sampling, pendedahan sama |
| S4 exact, batch 2048, data spread | 0.12046 | Pendedahan lebih meluas sepanjang corpus |

[Ukur] S2 menunjukkan penurunan nominal pada kedua-dua arm. S4 mendapati pertukaran batch 64 kepada 2048 memberikan MRR yang sama pada setiap anchor apabila pair stream dikekalkan. Menyebarkan data sepanjang corpus menaikkan point estimate daripada .10079 kepada .12046, tetapi CI bagi perbezaan merangkumi sifar. S3 pula mendapati context-profile 64 landmark lebih lemah daripada Bhattacharyya. [S2](W2E_THRML_SCALE_S2.md) · [S3](W2E_THRML_SCALE_S3_READOUT.md) · [S4](W2E_THRML_SCALE_S4_RECIPE.md)

[Inferens] Keutamaan adalah menguji seni bina pembelajaran baharu dengan kawalan yang adil, sebelum menambah jutaan update. Simpan v1 sebagai release candidate dan S1 sebagai checkpoint THRML terbaik setakat ini.

## 2. Plan A — Untied word/context energy embedding

**Soalan:** Adakah memisahkan parameter center dan context membolehkan model mempelajari semantik dengan lebih baik?

### A1. Reka bentuk

Dalam Skip-gram standard, center word dan context word mempunyai parameter berasingan ketika belajar hubungan jiran. Word2Energy v1 berkongsi satu jadual energy embedding untuk kedua-dua peranan. Rujukan [Word2Vec Skip-gram dan negative sampling](https://arxiv.org/abs/1310.4546).

Cadangan v2 menggunakan dua jadual parameter.

- Q(w) ialah energy embedding untuk perkataan center w.
- K(w) ialah energy embedding untuk perkataan context w.
- Setiap jadual menyimpan 128 visible bias, 21 selector bias dan 126 selector-leaf coupling bagi setiap jenis perkataan.
- Satu pasangan Q dan K menggunakan 298 spin. Coupling fizikal Ising kekal simetri dan dua warna kekal sah.

Selepas latihan, jadual Q boleh dieksport sebagai energy embedding sendiri. Jadual K boleh disertakan untuk tugas prediction dan reproduksi.

### A2. Formula dan objective

Tetapkan L_Q(s,h) dan L_K(t,g) sebagai log-weight Ising bagi setiap perkataan, dengan s,t dalam {-1,+1} bagi visible spin dan h,g bagi selector. Energy dimensionless menggunakan E = -L pada beta = 1. Graf pasangan menambah jumlah coupling diagonal tetap lambda_i s_i t_i.

Score pasangan yang perlu digunakan ialah

$$
S(Q,K)=\log Z_{Q,K}-\log Z_Q-\log Z_K-\sum_i\log\cosh(\lambda_i).
$$

Tambah bias logit global b. Untuk center w, jiran positif v dan lima negatif n_j, gunakan loss Skip-gram contrastive

$$
\ell=\operatorname{softplus}[-S(Q_w,K_v)-b]
+\sum_{j=1}^{5}\operatorname{softplus}[S(Q_w,K_{n_j})+b].
$$

Gunakan Hellinger/log-Bhattacharyya pada visible marginal Q untuk carian sinonim. Bekukan kaedah readout ini bagi kedua-dua arm. Uji K atau Q+K kemudian hanya sebagai ablation berasingan.

### A3. Eksperimen terkawal

| Arm | Parameter center/context | Latihan perbandingan |
|---|---|---|
| A0 | Tied, seperti v1 | Exact |
| A1 | Untied | Exact |
| A2 | Tied D256, parameter-matched | Exact, kawalan kapasiti wajib |

Untuk ujian utama A0/A1, inisialisasi dari awal menggunakan medan awal yang sama. Untuk A1, salin nilai awal A0 kepada kedua-dua jadual Q dan K, kemudian biarkan kedua-duanya belajar secara bebas. Hold constant lambda, selector, vocab, train data, negative draws, optimizer dan pair budget. A0 mempunyai 275 scalars per word. A1 mempunyai tepat 550 scalars per word, sama dengan A2 tied D256 (256 visible bias + 252 internal J + 42 selector bias); semua mempunyai satu bias global tambahan. A2 mengawal jumlah parameter tetapi mempunyai lebar, topology footprint, FLOPs dan output score scale berbeza. Gunakan coupling ±.7 dengan separuh negatif pada setiap D. Untuk kawalan A1/A0, coupling dan skala skor sama. A2 laporkan raw dan per-spin score dan gunakan skala loss/optimizer yang dibekukan sebelum run (default raw sama seperti A0; sebarang kalibrasi hanya menggunakan train dan memerlukan protokol tersendiri).

- Data WT103 train-only yang sama, guna full-corpus randomization atau stratified block interleaving yang boleh direproduksi. Jangan hadkan stream kepada prefix corpus.
- Pilot 4,194,304 positif per arm pada seed 17 ialah engineering/coverage checkpoint semata-mata. Fresh init hanya mendapat sekitar 6% exposure v1 pada titik itu, maka skor awal tidak digunakan untuk menolak seni bina. Gunakan batch 2048, lima negatif dan jadual SGD .08 → .02 sepanjang lima pass. Bekukan seed, RNG, learning-rate schedule, manifest pasangan dan checkpoint sebelum ranking.
- Jalankan semua A0/A1/A2 seed 17 sehingga lima pass penuh, masing-masing dengan bajet positif yang sama per seed dan pass. Tetapkan 13,107,200 pasangan per pass (6,400 batch), jumlah 65,536,000 per arm. Preflight membina manifest seluruh lima pass daripada setiap full-corpus pool dan mengesahkan cardinality sebelum memulakan optimizer. Hash pair IDs dan negative draws yang tetap. Pilih global tanpa penggantian dan gunakan susunan sama pada setiap arm. Jika pool kurang, fail sebelum run. Ini hampir exposure v1 (69,644,288) dengan aturan yang dapat dimadankan. Simpan checkpoint pada 4,194,304 positif, selepas pass pertama dan kelima. Tetapkan final pass sebagai perbandingan utama. Tiada pruning semantik sebelum full budget. Jika mana-mana A1 atau A2 lebih baik daripada A0 pada final MRR atau Hit count, ulang semua tiga arm untuk seed 29 dan 43, dalam batas compute berasingan. Jika kedua-dua arm gagal meningkatkan mana-mana metrik, lakukan kritik dan berhenti selepas paling banyak satu pembaikan yang dibekukan berasingan.
- Rujukan Gensim standard dilatih 306,877,538 effective words sepanjang lima pass, sedangkan W2E menjana subset pasangan 4% daripada corpus. Perbandingan Word2Vec ialah perbandingan resipi keseluruhan; bilangan effective words tidak disamakan dengan bilangan positif. Rekod exposure dan compute kedua-dua resipi.
- Periksa center dan context coverage mengikut frequency bin. Simpan jumlah token, pasangan positif/negatif, min/median count, dan jumlah vocab tanpa center exposure.

### A4. Gate

1. Fixture exact bagi modul 14 spin dan gradient mesti sepadan dengan brute-force enumeration, dengan ralat float64 maksimum 1e-10.
2. Gate engineering memerlukan loss/parameter finite, manifest cardinality dan full corpus coverage audit. Tiada ambang MRR untuk checkpoint 4.19 juta atau pass pertama. Gate full budget sebagaimana A3.
3. Untuk membuat dakwaan untied membantu, purata tiga seed mesti lebih baik daripada A0 dan paired cluster CI 95% perbezaan berpasangan mempunyai had bawah >0. Bandingkan A1 dan A2 juga dan hadkan tafsiran apabila A2 menyamai A1. Freeze 20,000 cluster bootstrap draws seed 1807 dengan kuantil .025 dan .975 untuk CI dua hala 95%. Bagi tiga seed, puratakan nilai per-anchor merentas seed dahulu dan cluster-bootstrap perbezaan tersebut. Laporkan seed individu kerana CI ini bersyarat pada seed terpilih. Fungsi lama r0.cluster_bootstrap menggunakan .05/.95 (central 90% / dua bound satu hala 95%); simpan hasil lama dengan tafsiran yang tepat.

[Inferens] A ialah eksperimen pertama kerana ia mengubah cara Word2Energy belajar konteks, sambil menggunakan graf Ising yang sama pada satu pasangan. Hipotesis pesaing ialah kelebihan yang muncul hanya kerana dua kali jumlah parameter.

## 3. Plan B — Tambah kapasiti energy landscape

**Soalan:** Adakah lebih banyak visible spin dan selector meningkatkan kemampuan representasi semantik?

Replikasi modul enam daun + satu selector. Lebihan visible spin menjadi spin bebas, sama seperti v1. Jika D bilangan visible spin dan B = floor(D/6), setiap perkataan mempunyai D+B spin. Graf pasangan mempunyai 2(D+B) spin dan D+12B edge. Konvensyen coupling tetap signed diagonal kekal.

| Visible spin D | Selector B | Spin setiap perkataan | Spin pasangan | Edge pasangan |
|---:|---:|---:|---:|---:|
| 128 | 21 | 149 | 298 | 380 |
| 256 | 42 | 298 | 596 | 760 |
| 512 | 85 | 597 | 1,194 | 1,532 |

[Inferens] Kiraan ini menganggap setiap modul mempunyai enam selector-leaf edge bagi setiap perkataan dan satu cross-edge bagi setiap visible spin. Darjah aktif maksimum 6 dan graf kekal bipartite secara logik. Kapasiti dan penempatan fizikal Z1 bagi 256 / 512 perlu disahkan secara berasingan secara matematik dan executable.

### B1. Eksperimen

- Gunakan senibina dan resipi terbaik daripada A, kemudian bandingkan D=128 dan D=256 menggunakan seed dan exposure sama.
- Jika D256 memberi peningkatan material pada full-budget development (purata seed-sepadan ΔMRR ≥ .01 dan lower CI 95% >0), tambah D512. Sediakan anggaran RAM, data movement dan throughput daripada run sebenar sebelum memilih D512. Saiz lebih kecil menang apabila perbezaan tidak memenuhi margin ini.
- Mulakan setiap saiz secara fresh, dengan skala inisialisasi yang dibekukan dan skor per D dikalibrasi pada train sahaja. Bandingkan parameter, pair budget, elapsed time dan prestasi.
- Buat fixture exact satu modul, lengkapkan zero-coupling parity serta derivatif per saiz, dan bina sijil grid ideal untuk graf penuh. Jika grid tidak muat dalam satu core, cadangkan pemisahan modul atau jadual program berasingan, dengan kos dan ketepatannya dinyatakan.
- Gunakan gate A untuk peningkatan semantik. Jika D512 tidak memberi peningkatan jelas berbanding D256, pilih saiz terkecil yang memenuhi keperluan prestasi dan laluan hardware.

Kapasiti adalah hipotesis, bukan jaminan. Lebih banyak modul bebas tidak dengan sendiri membuktikan pembelajaran banyak maksud.

## 4. Plan C — Scale latihan THRML

**Soalan:** Bolehkah architecture terbaik A/B dengan sampler THRML mengejar prestasi exact, pada kos yang boleh diterima?

### C1. Kaedah latihan

Guna exact host logits untuk objective contrastive. THRML menjalankan two-colour Gibbs pada graf pasangan yang menggunakan Q/K, serta graf dengan cross-coupling sifar. Kecerunan skor bergantung kepada beza expectation sufficient statistics bagi graf bersama dan graf bebas.

$$
\nabla_\theta S=\mathbb E_{pair}[T]-\mathbb E_{independent}[T].
$$

Mulakan daripada implementasi `thrml_scale.py` yang sudah diuji. Gunakan Rao-Blackwell untuk leaf moments bersyarat pada selector dan SGD pada host. Catat dengan jelas pengiraan mana melalui THRML dan pengiraan mana exact di host. Jika mengubah estimator, lakukan audit semula. 

### C2. Verification ladder

1. **Exact reference** — enumerasi modul kecil dan banding gradient exact untuk Q/K. Semak tying semula, zero coupling dan duplicate tokens.
2. **THRML fixture** — banding sampled gradient, selector/leaf/edge moments dan mixing dengan exact. Gunakan dispersed chains, ESS/MCSE serta R-hat. Kalibrasi ketidakpastian pada fixture dan ukur kemungkinan rare-state degeneration. Skor S1/S2 merupakan pengalaman terdahulu, jadi jadual tidak boleh dianggap automatik sah untuk model baharu.
3. **Audit gradient dan trajectory** — gunakan tiga minibatch training dari frequency strata berbeza, masing-masing dengan repeated token, empat RNG replicate. Exact dan hybrid bermula pada state parameter sama. Banding gradient sampled Q/K sebelum scatter dan selepas scatter/add yang betul untuk token berulang, asingkan bias global db yang exact. Lapor RMSE, relative L2, max absolute error per block/strata, uncertainty, R-hat, ESS/MCSE dan resolvability. Jadual calon (chain,warm-up,samples) ialah (4,16,32), (8,32,64), (16,64,128), (32,128,256); lalui secara tertib pada train sahaja. Syarat awal: relative L2 bagi gradient purata empat replicate (norm(mean(g_hat)−g)/max(norm(g),epsilon)) ≤.20 sebelum dan selepas scatter untuk setiap minibatch, gradient max abs ≤.06 bagi audit unit pair berkalibrasi, R-hat ≤1.05 dan ESS ≥400 pada momen yang resolvable dalam fixture audit berasingan dengan bajet mencukupi. Bekukan epsilon=1e-8; bagi norm(g)<epsilon gunakan absolute L2 ≤2e-9 sebagai guard, dan laporkan berasingan. Degenerate diisytihar inconclusive kecuali bound exact menunjukkan kesan pada gradient kekal dalam margin. S2 (4,16,32) mempunyai mean-of-four error .20166–.20743, jadi jadual itu tidak automatik lulus gate baharu. Jika semua jadual gagal, hentikan dan jalankan kritik. Untuk trajectory overlapping tokens, freeze test IID reference, T, B, absolute/relative fidelity margin dan coverage calibration sebelum pilot. Perbezaan parameter relatif S2 sekitar 45.9% walaupun MRR hampir sama, jadi audit perlu melaporkan kedua-duanya. Tahap C yang memerlukan keputusan kalibrasi hendaklah mempunyai spec tersendiri sebelum sebarang full-scale run.
4. **Pilot GPU** — terapkan resipi terbaik pada 131,072 positif, kemudian 4.19 juta positif dengan taburan data seluruh corpus dan kawalan exact sama. Checkpoint awal ialah fidelity/engineering sahaja; jangan prune berdasarkan skor fresh init. Jika gate sampler gagal, lalui critic dan pembaikan sebelum sambung.
5. **Scale** — jika pilot fidelity lulus, gunakan pasangan, manifest, seed, batch/accumulation dan 65,536,000 exposure yang sama seperti arm exact terpilih. Uji seed 17,29,43 jika bajet yang ditetapkan mengizinkan. Simpan checkpoint pada exposure yang ditetapkan; jangan pilih checkpoint menggunakan final test. Bekukan budget compute dan dapatkan kelulusan cloud/hardware sebelum pelancaran Plan C. Jika kedua-dua arm merosot pada final, kembali kepada A/B.

### C3. Gate kejayaan

- **Milestone development:** purata MRR tiga seed mesti >0.18156746031746032 pada panel WordNet development, dengan kandidat vocab 150k dan evaluator tetap. Laporkan Hit count daripada 60, stretch .50 dan 55/60 secara berasingan.
- **Kemenangan saintifik:** sebelum evaluasi, bina set sinonim baharu dengan tepat 60 anchor (20 per tertil frekuensi train), sekurang-kurangnya satu gold dalam vocab bagi setiap anchor, liputan gold keseluruhan ≥80%, tanpa pertindihan komponen tersambung anchor/gold panel development. Freeze sebelum ranking: definisi sinonim, aturan calon (150k vocab, exclude self, tie-break ID, Word2Vec OOV dianggap calon skor −∞ dan anchor OOV mempunyai MRR, Hit dan Recall sifar), eligibility, sample seed, manifest panel dan gold. Jika syarat set tidak dapat dipenuhi, lapor INCONCLUSIVE. WordNet labels digunakan untuk evaluator sahaja. Evaluasi Word2Vec d300 serta model final pada set sama, sekali selepas freeze. Pilih seni bina melalui perbandingan tiga seed development pada exposure final sahaja; seed 17 ialah checkpoint tunggal yang ditetapkan terlebih dahulu untuk eksport. Estimand utama ialah purata tiga hybrid seed per-anchor minus frozen Word2Vec checkpoint, CI dua hala 95% menggunakan paired cluster bootstrap dengan lower bound >0. Laporkan setiap seed, per-anchor, Hit@10, Recall@10, liputan dan frequency strata. Benchmark baharu mempunyai skor Word2Vec sendiri.
- **Laluan simulator:** lulus semakan gradient, sampler, runtime dan fidelity yang dipradaftar. Kejayaan semantik tidak menentu tanpa semakan ini.
- **Laluan Z1:** berjaya mendapatkan pengesahan compiler/backend dan menjalankan fixture fizikal yang dibandingkan dengan exact.

## 5. Hardware Z1 dan export HF

[Ukur] Model 128 mempunyai sijil peletakan pada graf offset Z1 ideal, 298 spin setiap pasangan, 380 edge, dua warna dan degree maksimum enam. Model v1 dan S1 tersedia sebagai checkpoint, dan eksport v1 mempunyai fixture 14 spin serta momen exact. [Pemetaan](W2E_Z1_LAYOUT.md) · [Model v1](../models/word2energy-v1/README.md)

[Inferens] A menggunakan graf pasangan yang sama tetapi jadual parameter center/context berasingan. B perlu sijil pemetaan baharu, dan C perlu memperbaharui audit sampling apabila weights berubah. Backend perlu mengesahkan kapasiti core, orientasi coupler, sokongan signed symmetric J dan bias, pengasingan tapak tidak aktif, range dan precision, pengkuantuman, operasi flashing dan readout. Score/ranking host dan SGD mempunyai kos tersendiri.

- Gunakan Lean 4 pinned bagi dakwaan formal apabila sesuai (formula gradient, kiraan graf, edge embedding, pengasingan dua warna). Rekod arahan, exit code dan `#print axioms`. Gunakan enumerasi/numerik untuk kesetaraan kod.
- Hantar [draft pertanyaan Extropic](W2E_EXTROPIC_RESEARCH_MESSAGE.md) apabila pengguna memberikan arahan untuk menghantar. Rujukan teknologi [Extropic THRML](https://extropic.ai/software) dan [Z1T](https://extropic.ai/writing/z1t).
- Kekalkan eksport v1 berasingan. Untuk v2, eksport `model.safetensors`, `config.json`, vocabulary, schema Q/K, graph dan koordinat, loader energy, fixture exact serta model card. Sertakan format Equinox atau program backend jika Extropic mengesyorkannya. Semak lesen dataset dan weights sebelum publish.

## 6. Operasi, batas compute dan rekod

Gunakan MLflow sedia ada melalui `word_energy.tracking.tracking_uri()` sebagai ledger. Setiap run mencatat identiti arm, source SHA, data hash/pair manifest, seed, parameter count, graph, beta, sampler, optimizer, jumlah positif dan negatif, belanjawan, elapsed time, kegagalan, checkpoint SHA dan tier. Simpan per-anchor result untuk audit.

[Ukur] S2 L4 memproses 4.19 juta positif dalam 425.67 s dengan hybrid dan exact bersama. Purata kira-kira 9,853 positif/s dalam resipi tersebut. Mengunjur 65.536 juta pada throughput itu memberi sekitar 1.85 jam bagi satu run, sebelum mengira perbezaan saiz B, peruntukan GPU atau kos luaran. Ini anggaran daripada simulator. [Rekod S2](W2E_THRML_SCALE_S2.md)

[Inferens] Batas Plan A untuk giliran pertama ialah maksimum tiga arm × satu seed × 65,536,000 positif = 196,608,000 positif, satu L4 setiap job dengan hard timeout 40 minit. Jika memenuhi gate untuk confirmatory seeds, tambahan enam arm-run hanya dalam belanjawan berasingan yang ditetapkan daripada throughput sebenar. Satu run semula untuk kesalahan infrastruktur dengan checkpoint sah dibenarkan, dan mesti dicatat. A/B/C dan ujian fizikal tidak dijalankan serentak tanpa batas. Tiada hardware run atau akses SemCor/PW-EVAL/holdout lama dalam skop pelan ini. Kekalkan set final baharu tertutup sehingga pemilihan selesai.

## 7. Urutan kerja dan keputusan pertama

| Fasa | Hasil yang dikehendaki | Bila bergerak |
|---|---|---|
| A | Uji manfaat untied dan kawalan kapasiti | Gate full-budget A3 menentukan confirmatory seed atau pembaikan; jika A2 lebih baik, hasilnya juga memandu B |
| B | Saiz yang memberi kapasiti semantik terbaik dengan topologi Z1 | Gain saiz terukur dan layout diperiksa |
| C | Latihan hibrid THRML bertahan pada scale serta mengejar Word2Vec | Gate simulator dan semantik lulus |
| Pengesahan final | Perbandingan buta dan eksport v2 | Model, benchmark dan kriteria dibekukan |

**Tindakan pertama yang dicadangkan:** bina A0/A1/A2, buat exact fixture dan engineering checkpoint 4.19 juta pasangan pada seed 17 dengan pendedahan tersebar di seluruh corpus, kemudian jalankan lima pass fixed-budget bagi ketiga-tiga arm. Gunakan kedua-dua kawalan tied, 128 dan 256, untuk menilai sama ada jadual Q/K berasingan memberi manfaat yang melebihi kesan parameter.

## 8. Log semakan Astra 6.3 HIGH

- **7.3/10** — perlu target Hit dan MRR berasingan, full-budget matched controls, perbandingan parameter, CI yang betul dan audit sampler.
- **9.2/10** — perlu aturan A2-only success, minimum gain B, estimator dan gate C yang jelas, estimand final serta aturan seed.
- **9.6/10 · LULUS UNTUK IMPLEMENTASI A** — critic mengesahkan ketiga-tiga isu terakhir diperbaiki. Markah ini menilai rancangan, dan tidak memberikan bukti prestasi atau approval backend.

[Lean] Astra menyemak dalam `theory/` dengan Lean 4.36.0 dan Mathlib pin projek, `lake env lean --stdin` melalui import `Mathlib.Tactic.NormNum`, exit 0. `capacity_eq` membuktikan 2*(128+7*(128/6))=256+7*(256/6) atas ℕ, tiada aksiom. `two_gates` membuktikan 55/(60*10)<18157/100000, 20/60<55/60 dan 20/60>18157/100000 atas ℚ, dengan aksiom `propext`, `Classical.choice`, `Quot.sound`. Dua contoh itu menerangkan bahawa sasaran MRR dan Hit boleh berbeza. Ini bukti aritmetik untuk reka bentuk dan metrik; kesetaraan kod serta semantik memerlukan eksperimen.

Plan A freeze selepas semakan 9.6. Implementasi dan hasil akan direkod secara berasingan.
