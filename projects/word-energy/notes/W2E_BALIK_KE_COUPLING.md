# Word2Energy: balik kepada coupling

Tarikh: 24 Disember 2026. Status: **isu dan cadangan arah**. Belum ada protokol beku, latihan baharu, kos cloud atau run hardware.

Label: [Ukur] = diukur dalam projek. [Semak] = disemak secara berangka untuk nota ini. [Inferens] = tafsiran. [Cadangan] = belum diuji.

## 0. Mula di sini (konteks untuk sesi baharu)

Fail ini ialah titik mula. Baca ikut turutan:

1. `AGENT.md` di root workspace, terutamanya **Working rules at a glance**, **Thermodynamic-computing research contract**, **Model graph figure** dan **Model record**.
2. Fail ini sepenuhnya.
3. `Z1_CLAIMS_CHECK.md` (peraturan grid dan spin pembantu) dan `W2E_IB2_SELECTOR_RUN.md` (cubaan coupling dalam v1).
4. Selebihnya dalam bahagian Sumber, hanya bila perlu.

**Projek dalam satu perenggan.** Word2Energy mewakili perkataan sebagai program spin Ising yang direka untuk grid Z1 Extropic. IB2 ialah model awal: selector dan coupling memilih makna perkataan ikut konteks. v1 cuba selector untuk 150 ribu perkataan. v2 hingga v4 membuang semua coupling dan menggunakan 900 spin bebas. v4 ialah versi terkini dan sudah diterbitkan.

**Matlamat sesi baharu.** Latih embedding cara Word2Vec (skip-gram + negative sampling, SGNS) **dari kosong**, tetapi dengan pengiraan latihan yang dibuat oleh spin yang bersambung, menggunakan apa yang dibina dalam IB2. Butiran dalam §4 hingga §6. Hala tuju ini ditetapkan oleh pengguna pada 24 Disember 2026 dan menggantikan cadangan awal tentang perkataan dua makna.

**Istilah**

| Istilah | Maksud |
|---|---|
| spin `s` | nilai −1 atau +1, satu p-bit pada chip |
| field `h` | kecenderungan satu spin |
| coupling `J` | sambungan antara dua spin (satu edge) |
| selector | spin tersembunyi yang bertindak sebagai suis makna |
| cue | perkataan konteks di sekeliling perkataan sasaran |
| spin pembantu | spin tambahan yang menggantikan satu edge yang tidak dibenarkan oleh grid |
| B2 | campuran klasik yang menjadi lawan IB2 |
| SGNS | cara latihan Word2Vec: bezakan pasangan perkataan sebenar daripada pasangan rawak |
| spin padanan `y` | spin baharu yang menjawab "adakah pasangan ini sebenar?" |

**Fail dan kod penting** (relatif kepada `projects/word-energy/`)

| Apa | Di mana |
|---|---|
| v4 yang diterbitkan, dengan loader | `hf_release/word2energy-v4/` (`model.safetensors` default, `model-base.safetensors` base, `w2e.py`, `graph.json`) |
| v1 dengan coupling dan graf pasangan | `hf_release/word2energy-v1/` (`pair_graph.json`: 298 spin, 380 edge) |
| Kod IB2 | `word_energy/ising_selector_b.py` |
| Semakan susunan Z1 | `scripts/w2e_z1_layout.py`, fungsi `certificate` |
| Python projek | `.venv/Scripts/python.exe` |
| MLflow | SQLite lokal `tracking/mlflow.db`, lihat `TRACKING_DECISION.md` |

**Status pada 24 Disember 2026**

- Branch `sense-mechanism-gate`. v4 di-commit sebagai `b0a672d`.
- Fail `proposal/` dan `notes/TERRA_PROPOSAL_IDEA_ONLY_REVIEW.md` mungkin kelihatan berubah dalam Git. Itu bukan sebahagian kerja ini. Jangan sentuh.
- Nota ini sudah dimasukkan dalam giliran semakan: `shared/reviews/2026-12-24_w2e-balik-ke-coupling.md` (dari root workspace). Semak sama ada bahagian Review sudah diisi.
- Belum bermula: semua langkah dalam §6.

**Peraturan kerja**

- **Sebelum setiap latihan, tunjukkan graf model:** semua node dan edge, dan kedudukannya pada grid Z1 jika model itu untuk Z1. Selepas latihan, tunjukkan graf yang sama dengan nilai `h` dan `J` yang dipelajari.
- **Simpan metadata** dalam `model_record.json` di sebelah kod latihan, ikut `shared/templates/model_record.template.json`.
- Latihan lokal boleh terus berjalan selepas graf dan metadata ditunjukkan. Guna Modal hanya jika latihan lama, dengan anggaran kos dan "ya" pengguna untuk setiap run.
- Commit kerja sendiri secara lokal selepas siap dan disemak. Push dan publish hanya bila pengguna meminta.
- Jangan padam atau overwrite checkpoint, keputusan atau fail pengguna.
- Jangan buka SemCor, holdout, GATE atau PW-EVAL.
- Asingkan tiga perkara dalam setiap laporan: kiraan klasik, simulator THRML dan chip sebenar. Setakat ini tiada run pada chip sebenar.
- Balas pengguna dalam Bahasa Melayu dengan istilah teknikal English, dan terangkan jargon.

**Tindakan pertama:** ringkaskan pemahaman kepada pengguna, kemudian mulakan Langkah 0.

## 1. Isu yang dibangkitkan

Selepas melihat semula v2 hingga v4, pengguna membangkitkan tiga perkara:

1. Semua 900 spin tiada coupling. Ia "sama je macam vector", iaitu senarai 900 dimensi.
2. Kalau begitu, chip biasa pun boleh buat. Tak perlu thermodynamic computing.
3. Apa yang dibina dalam IB2 (selector, coupling, susunan pada grid Z1) sudah tidak digunakan.

**Ketiga-tiganya betul untuk v2 hingga v4.** Pengguna mahu projek ini kekal sebagai latihan embedding cara SGNS, tetapi dikaji cara melakukannya atas thermodynamic hardware dengan konsep IB2.

Pengguna juga menegaskan supaya jangan "menipu" seperti v2 hingga v4. Maksudnya dalam rekod projek:

- v2 bermula daripada tiga Word2Vec yang ditukar menjadi field;
- v3 belajar daripada embedding pretrained dan guru Qwen;
- v4 menggabungkan field sedia ada, dan versi default menambah vector Google News.

Ketiga-tiganya didokumenkan dengan jujur, tetapi tiada satu pun belajar embedding dari kosong melalui spin yang bersambung. **Yang paling hampir ialah v1**: ia dilatih dengan SGNS dari kosong dan ada coupling, tetapi semua pengiraannya klasik dan tepat.

![IB2, satu cue pada grid Z1: selector h, enam daun dan 15 spin pembantu](figures/ib2_satu_cue_grid_z1.png)

*IB2 untuk satu cue pada grid Z1 yang ideal. Ungu: selector `h` dan coupling ke enam daun. Emas: 15 spin pembantu yang menggantikan coupling antara daun. Inilah struktur yang hilang.*

## 2. Apa yang hilang, versi demi versi

| Versi | Spin | Coupling | Selector | Konteks ayat | CPU boleh kira tepat? |
|---|---|---|---|---|---|
| IB2 | 1 + 6 setiap cue | selector–daun dan daun–daun | ya | ya | ya |
| v1 | 149 setiap perkataan | selector–daun sahaja (126) | ya, 21 | tidak | ya |
| v2, v3, v4 | 900 setiap perkataan | **tiada, J = 0** | tidak | tidak | ya, sangat mudah |

Kenapa coupling dibuang [Ukur]: dalam v1, MRR@10 dengan selector .12115 dan tanpa selector .12076. Beza +.00039, had bootstrap [−.0085, +.0072], satu seed. Selepas itu spin bebas dipilih kerana skornya boleh dikira tepat dan susunannya mudah.

Akibatnya:

- Untuk field kecil, `log overlap ≈ −‖h₁ − h₂‖² / 8`. Ini jarak biasa antara dua vector.
- Pada set final, v4 base mendapat 44.62 dan kawalan cosine klasik 44.21, beza +0.41 [0.05, 0.79] [Ukur]. Beza itu kecil, dan tanpa coupling ia tidak boleh dikira sebagai bukti kelebihan Ising [Inferens].
- Satu perkataan ada satu corak tetap. `bank` dalam "river bank" dan "bank loan" ialah 900 nombor yang sama.

## 3. Jangan salin IB2 bulat-bulat

Mengembalikan coupling memang perlu, tetapi belum mencukupi. Empat fakta mesti dibawa bersama:

1. **Selector tanpa coupling daun–daun hanyalah campuran dua vector.** Kalau `z` disambung kepada daun sahaja, taburannya sama tepat dengan campuran dua model spin bebas (ralat 5e-16 pada 200 kes rawak 8 spin) [Semak]. Itulah struktur v1. Jadi selector sahaja tidak memberi sesuatu yang campuran klasik tidak boleh buat.
2. **IB2 pun boleh dikira tepat oleh CPU.** Bila `h` ditetapkan, setiap cue terpisah dan hanya ada 64 corak. Kosnya kira-kira `2 × k × 64` untuk `k` cue. Grafnya memerlukan spin pembantu, tetapi pengiraannya tetap mudah.
3. **Pada teks sebenar, IB2 belum menang.** AUC .559 lawan .574 bagi model klasik B2, 35 pasangan pseudoword, verdict `ib_b2_inconclusive` [Ukur]. Pada data sintetik ia berfungsi selepas masalah latihan dibaiki (.567 → .841 dengan warm-up prior) [Ukur].
4. **Coupling kuat menyebabkan sampling tersangkut.** Block Gibbs biasa gagal pada kes sukar; parallel tempering membetulkannya pada fixture yang diuji (21/21) [Ukur, simulator THRML].

## 4. Soalan kajian dan peraturan jujur

**Soalan utama:** bolehkah SGNS dilatih dari kosong dengan gradient yang datang daripada sampling spin bersambung, dan sejauh mana embeddingnya menghampiri Word2Vec biasa?

**Bukan dakwaan:** kajian ini tidak mendakwa chip lebih pantas, lebih jimat atau lebih baik. Itu soalan berasingan yang memerlukan chip sebenar.

**Peraturan jujur**

1. Bermula daripada nombor rawak. Tiada Word2Vec, Google News, RoBERTa, Qwen, Wiktionary atau checkpoint v1 hingga v4 sebagai permulaan, guru atau komponen.
2. Coupling mesti aktif. Laporkan kekuatannya, dan sertakan kawalan yang coupling padanannya dimatikan.
3. Dalam lengan "sampled", gradient mesti datang daripada sampel THRML sahaja. Kiraan tepat hanya untuk menyemak, dan tidak boleh masuk ke dalam update.
4. Word2Vec pembanding dilatih pada corpus, pasangan, negatif, dimensi, bilangan update dan seed yang sama.
5. Laporkan juga keputusan yang kalah.

**Apa yang tetap sama:** setiap perkataan masih disimpan sebagai satu senarai nombor, sebab itulah maksud embedding. Yang berubah ialah cara nombor itu dipelajari dan cara skor dikira.

## 5. Cadangan: selector IB2 menjadi spin padanan

SGNS sentiasa bertanya satu soalan ya atau tidak: *adakah pasangan perkataan ini sebenar atau rawak?* Itu tugas yang sesuai untuk satu spin. Jadi selector IB2, yang dahulu memilih makna, kini menjadi **spin padanan `y`**:

- `y = +1`: pasangan sebenar. Coupling antara dua perkataan dihidupkan.
- `y = −1`: pasangan rawak. Coupling dimatikan.

```
E(s, t, y) = − Σ h_w,i s_i − Σ g_c,i t_i − b y − Σ J_i · (1 + y)/2 · s_i t_i

s : spin perkataan tengah, field h_w      t : spin perkataan konteks, field g_c
β = 1, semua spin {−1, +1}
```

### 5.1 Kenapa ini benar-benar SGNS

- **Kebarangkalian `y` ialah sigmoid SGNS.** `P(y = +1 | w, c) = σ(skor)` dengan `skor = Σ log[cosh J_i (1 + tanh h_i · tanh g_i · tanh J_i)] + 2b`. Ralat 1e-15 pada 200 kes rawak, 4 dimensi [Semak].
- **Untuk field kecil, skor itu menjadi dot product Word2Vec.** Dengan `J` yang sama pada setiap dimensi, `skor ≈ tanh J · (h · g) + pemalar`. Pada skala field .1, korelasi .9999 (64 dimensi, J = .5) [Semak].
- **Gradient tidak memerlukan partition function.** Ia ialah beza dua purata:

```
gradient = purata bila y dikunci pada label − purata bila y dibiarkan bebas
```

  Kedua-dua purata boleh diambil daripada sampel. Formula ini sepadan dengan finite difference (ralat 2e-10) [Semak].

Ini lebih jauh daripada ujian THRML v1 (F2). Di sana host masih mengira logit dan faktor loss secara tepat. Di sini spin `y` menggantikan pengiraan itu.

### 5.2 Kenapa ia sesuai untuk chip

`J` boleh ditetapkan sama untuk semua perkataan. Maka wayar dan coupling chip kekal, dan **hanya field yang ditukar** bagi setiap pasangan perkataan. Ini juga mengurangkan risiko jika Z1 tidak membenarkan setiap coupling diprogram berasingan (§7).

### 5.3 Masalah yang perlu diselesaikan

1. **Sambungan tiga hala.** Terma `y·s·t` melibatkan tiga spin, sedangkan Z1 hanya menyambung dua. Ia boleh ditukar menjadi sambungan dua spin dengan **empat spin pembantu bagi setiap dimensi**: satu pembantu berfield yang berjiran dengan `s`, `t` dan `y`, dan tiga pembantu gaya IB2. Taburannya sama tepat untuk J = .1, .3 dan .5 (ralat ≤ 3e-13) [Semak]. J = 1 gagal dengan tetapan pembantu yang dicuba, jadi julat J perlu dikaji.
2. **Jiran `y`.** Reka bentuk itu memberi `y` tiga jiran bagi setiap dimensi. Dengan had 16, satu `y` hanya cukup untuk 5 dimensi. Dimensi lebih besar memerlukan salinan `y` yang disambung kuat. Ini masalah yang sama seperti selector IB2 dengan tiga cue.
3. **Salinan `y` yang kuat boleh menyebabkan sampling tersangkut.** Parallel tempering daripada IB2 ialah calon penyelesaian.
4. **Sampel yang sedikit memberi gradient bising.** Perlu diukur berapa banyak sampel cukup untuk belajar.
5. **Kos.** Resipi F2 mengambil kira-kira 12 s bagi setiap positif pada CPU. Ujian mesti kecil dan dijalankan secara batch.

### 5.4 Batas yang mesti diakui

Tanpa coupling di dalam satu perkataan, setiap dimensi terpisah apabila `y` ditetapkan. CPU masih boleh mengira model ini dengan tepat. Jadi versi pertama menjawab **bagaimana** SGNS dilatih secara thermodynamic, bukan **kenapa** chip diperlukan. Langkah 4 menambah coupling dalaman yang menjadikan pengiraan benar-benar sukar.

## 6. Langkah dan syarat berhenti [Cadangan]

| Langkah | Kerja | Teruskan jika | Berhenti jika |
|---|---|---|---|
| 0 | Fixture kecil: ulang semakan §5 dalam kod projek, kemudian THRML lawan kiraan tepat, dengan dan tanpa spin pembantu | semua sepadan dalam ralat sampling | tidak sepadan |
| 1 | SGNS-Ising dari kosong dengan gradient **tepat**, corpus kecil, lawan Word2Vec biasa | ia belajar, dan setara dengan Word2Vec dalam margin yang dibekukan | jauh lebih lemah |
| 2 | Latihan yang sama dengan gradient daripada **sampel THRML sahaja** | menghampiri lengan tepat dalam margin yang dibekukan, 3 seed | tidak belajar, atau hanya belajar dengan sampel yang terlalu banyak |
| 3 | Susunan pada grid Z1, termasuk spin pembantu dan salinan `y` | susunan sah dan sampling masih sepadan | tidak muat atau tersangkut |
| 4 | Tambah coupling di dalam blok perkataan, pada wayar Z1 yang sedia ada | lebih baik daripada versi tanpa coupling dalaman | tiada beza |
| 5 | Chip sebenar | ada akses dan kebenaran khusus | — |

**Kerjakan Langkah 0 hingga 2 dahulu, kemudian berhenti dan lapor.**

**Data [Cadangan]:** WikiText-2 FIT, vocabulary kecil (contohnya 1,000 hingga 2,000 perkataan). Data ini sudah ada, dan cukup kecil untuk sampling.

**Lengan wajib dalam Langkah 1 dan 2:**

- Word2Vec SGNS biasa;
- SGNS-Ising, gradient tepat;
- SGNS-Ising, gradient daripada sampel;
- coupling padanan dimatikan (`J = 0`): ia sepatutnya **tidak** boleh belajar hubungan antara perkataan;
- embedding rawak yang tidak dilatih.

**Ukuran:** utama ialah keupayaan membezakan pasangan sebenar daripada pasangan rawak pada teks yang ditahan (AUC dan loss). Jiran terdekat dan benchmark similarity hanya sokongan, sebab vocabulary kecil dan benchmark sudah pernah dilihat. Laporkan juga bilangan sampel, masa dan ralat gradient.

Semua latihan mesti didahului oleh graf node dan edge serta `model_record.json`. Untuk Langkah 2, lukis graf sebenar termasuk spin pembantu jika digunakan. Kedudukan pada grid Z1 mesti ditunjukkan sebaik sahaja susunannya wujud; sebelum itu tulis "belum disusun pada Z1".

## 7. Risiko dan perkara yang belum diketahui

- **Hasil terbaik yang munasabah untuk Langkah 2 ialah setara dengan Word2Vec, bukan lebih baik.** Nilainya ialah latihan itu dibuat melalui sampling. Keputusan negatif yang bersih masih berguna.
- **Z1 sebenar mungkin tidak membenarkan setiap wayar diprogram berasingan.** `Z1_CLAIMS_CHECK.md` §4 merekodkan angka 215,904 parameter coupling yang belum disahkan. Kalau betul, coupling mungkin dikongsi. `J` yang tetap (§5.2) mengurangkan risiko ini, tetapi susunannya masih perlu disemak.
- **Precision, julat J dan pengasingan tapak** pada chip belum diketahui.
- **Data ujian:** sembilan benchmark dan set final v4 sudah dilihat, jadi ia hanya boleh digunakan secara exploratory. Bekukan pembahagian data, margin dan ukuran utama sebelum melihat skor. SemCor, holdout, GATE dan PW-EVAL kekal dilindungi.
- v4 kekal sebagai rujukan. Checkpoint dan release sedia ada tidak diubah.

## 8. Keputusan pengguna

- [24 Disember 2026] Kekal dengan SGNS atau skip-gram untuk melatih embedding. Kaji cara melakukannya atas thermodynamic hardware dengan konsep IB2.
- [24 Disember 2026] Jangan ambil jalan pintas seperti v2 hingga v4.
- Spin padanan `y` (§5) ialah cadangan Claude. Ia belum diuji dalam latihan.

## Sumber

- IB2: `ISING_B_RESULTS.md`, `SYNTHESIS_P17_P22.md`, `SYNTHESIS_HARDWARE_R5.md`
- Topologi Z1: `Z1_CLAIMS_CHECK.md`, `W2E_Z1_LAYOUT.md`
- v1: `W2E_IB2_SELECTOR_RUN.md`, `W2E_THRML_BRIDGE_RESULT.md`
- Kod v1: `word_energy/w2e/scale_selector.py`, `word_energy/w2e/thrml_scale.py`
- v4: `W2E_V4_FINAL_RESULT.md`, `W2E_V5_GNEWS_RESULT.md`
