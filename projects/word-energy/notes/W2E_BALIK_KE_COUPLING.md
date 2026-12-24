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

**Matlamat sesi baharu.** Bawa balik coupling ke dalam Word2Energy, dan uji dengan adil sama ada ia membantu makna. Butiran dalam §5 dan §6.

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
- Belum bermula: Langkah 0 dan Langkah 1. Pengguna belum memilih data konteks (§8).

**Peraturan kerja**

- **Sebelum setiap latihan, tunjukkan graf model:** semua node dan edge, dan kedudukannya pada grid Z1 jika model itu untuk Z1. Selepas latihan, tunjukkan graf yang sama dengan nilai `h` dan `J` yang dipelajari.
- **Simpan metadata** dalam `model_record.json` di sebelah kod latihan, ikut `shared/templates/model_record.template.json`.
- Latihan lokal boleh terus berjalan selepas graf dan metadata ditunjukkan. Guna Modal hanya jika latihan lama, dengan anggaran kos dan "ya" pengguna untuk setiap run.
- Commit kerja sendiri secara lokal selepas siap dan disemak. Push dan publish hanya bila pengguna meminta.
- Jangan padam atau overwrite checkpoint, keputusan atau fail pengguna.
- Jangan buka SemCor, holdout, GATE atau PW-EVAL.
- Asingkan tiga perkara dalam setiap laporan: kiraan klasik, simulator THRML dan chip sebenar. Setakat ini tiada run pada chip sebenar.
- Balas pengguna dalam Bahasa Melayu dengan istilah teknikal English, dan terangkan jargon.

**Tindakan pertama:** ringkaskan pemahaman kepada pengguna, dapatkan jawapan §8, kemudian mulakan Langkah 0. Jangan terus melatih model.

## 1. Isu yang dibangkitkan

Selepas melihat semula v2 hingga v4, pengguna membangkitkan tiga perkara:

1. Semua 900 spin tiada coupling. Ia "sama je macam vector", iaitu senarai 900 dimensi.
2. Kalau begitu, chip biasa pun boleh buat. Tak perlu thermodynamic computing.
3. Apa yang dibina dalam IB2 (selector, coupling, susunan pada grid Z1) sudah tidak digunakan.

**Ketiga-tiganya betul untuk v2 hingga v4.** Pengguna mahu Word2Energy disambung dengan mengambil semula konsep coupling.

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

## 4. Dua soalan yang mesti dipisahkan

| | Soalan A: makna | Soalan B: chip |
|---|---|---|
| Hipotesis | Coupling membantu model memilih makna ikut konteks | Masalahnya cukup rumit sehingga sampling diperlukan |
| Lawan yang adil | v4 tanpa coupling, dan campuran klasik yang sama saiz | kiraan tepat, dan sampling di GPU |
| Gagal jika | Tidak mengatasi kedua-dua lawan itu | CPU boleh kira tepat, atau GPU lebih baik |

Lulus A tidak membuktikan B, dan sebaliknya. Versi baharu patut dinamakan mengikut apa yang benar-benar dibuktikannya.

## 5. Cadangan arah [Cadangan]

### 5.1 Coupling terus pada wayar Z1

IB2 menyambungkan semua daun dengan semua daun, jadi ia memerlukan 15 spin pembantu bagi setiap enam daun. Cadangannya terbalik: **mulakan daripada wayar yang Z1 memang ada**, dan latih coupling pada wayar itu sahaja.

- Blok 30 × 30 yang rapat memuatkan 900 spin dan **6,384 sambungan sah** mengikut offset Z1, darjah maksimum 16, dua warna [Semak, grid ideal]. Menyambung semua pasangan pula memerlukan 404,550.
- Tiada spin pembantu diperlukan.
- Susunan v4 sekarang menjarakkan spin lima petak supaya tidak bersambung. Susunan baharu mesti dibuat rapat, dan spin yang berkaitan mesti diletakkan berjiran.
- Graf ini penuh dengan gelung, jadi partition function tidak lagi mudah. Di sinilah THRML mula ada kerja sebenar.

### 5.2 Semua perkataan berkongsi satu J

Coupling sendiri bagi setiap perkataan bermakna 6,384 × 149,459 ≈ 954 juta parameter. Cadangannya: `h` untuk setiap perkataan (bermula daripada v4), dan satu `J` yang dikongsi.

```
E_w(s) = − Σ h_w,i s_i − Σ_(i,j) J_ij s_i s_j        (β = 1, s ∈ {−1, +1})

log overlap(a, b) = log Z((h_a + h_b)/2) − ½ log Z(h_a) − ½ log Z(h_b)
```

Identiti ini tepat apabila `J` dikongsi (ralat 2e-15 pada 200 kes rawak 8 spin) [Semak]. Bila `J = 0`, ia kembali **tepat kepada skor v2 hingga v4**. Jadi v4 menjadi titik mula sekaligus kawalan: kalau J tidak berguna, kita boleh nampak.

Kos yang perlu diterima: `log Z` kini mesti dianggar, maka mencari jiran antara 149 ribu perkataan tidak lagi murah. Coupling sesuai untuk menyusun semula calon yang sudah dipilih oleh v4, bukan mengimbas seluruh kamus.

### 5.3 Konteks masuk semula

Ambil idea utama IB2: perkataan sekeliling mengubah keadaan spin.

```
river ─┐
       ├─ coupling ─→ spin "bank" ─→ corak tebing
money ─┘                          └→ corak duit
```

Setiap cue membawa field v4 miliknya. Coupling antara blok cue dengan blok sasaran menentukan corak mana yang menang. Inilah yang satu vector tetap tidak boleh buat.

### 5.4 Tugas yang memang perlukan sampling

Untuk Soalan B, carian sinonim bukan tugas yang sesuai. Cadangan tugas: **isi beberapa perkataan kosong serentak dalam satu ayat**, dengan setiap pilihan mempengaruhi yang lain. Outputnya ialah beberapa kemungkinan yang serasi, jadi sampling ialah sebahagian daripada jawapan.

Perhatian: slot yang disambung sebaris sahaja masih boleh dikira tepat dengan transfer matrix. Graf mesti ada gelung yang lebar.

## 6. Langkah dan syarat berhenti [Cadangan]

| Langkah | Kerja | Teruskan jika | Berhenti jika |
|---|---|---|---|
| 0 | Fixture kecil: identiti §5.2, J = 0 sama dengan v4, THRML lawan kiraan tepat | semua sepadan dalam ralat sampling | tidak sepadan |
| 1 | Soalan A, klasik dan kecil: perkataan dua makna dengan konteks | coupling mengatasi v4 J = 0 **dan** campuran klasik sama saiz, pada 3 seed | tiada beza yang jelas |
| 2 | Letakkan pada 900 spin dengan wayar Z1, latih melalui THRML | R-hat baik, sepadan dengan rujukan | sampling tersangkut walaupun dengan tempering |
| 3 | Soalan B: isi beberapa slot serentak | kiraan tepat terbukti tidak praktikal, dan kualiti setara atau lebih baik daripada GPU | CPU atau GPU sudah mencukupi |
| 4 | Chip sebenar | ada akses dan kebenaran khusus | — |

**Mulakan dengan Langkah 0 dan 1 sahaja.** Kedua-duanya klasik atau simulator kecil. Langkah 1 menjawab soalan paling penting, iaitu sama ada coupling membawa makna, sebelum masa dihabiskan untuk hardware.

Langkah 1 dan 2 melibatkan latihan, jadi kedua-duanya mesti didahului oleh graf node dan edge. Langkah 2 mesti juga menunjukkan kedudukan setiap spin pada grid Z1.

Kawalan wajib dalam Langkah 1:

- `J = 0` (v4 sahaja);
- purata vector konteks ditambah v4, dengan cosine;
- campuran klasik dua komponen dengan bilangan parameter sepadan;
- konteks yang dikocok, untuk memastikan model benar-benar menggunakan konteks.

## 7. Risiko dan perkara yang belum diketahui

- **Coupling mungkin tetap tidak membantu.** v1 dan IB2 kedua-duanya belum menunjukkan kelebihan. Keputusan negatif yang bersih masih berguna.
- **Z1 sebenar mungkin tidak membenarkan setiap wayar diprogram berasingan.** `Z1_CLAIMS_CHECK.md` §4 merekodkan angka 215,904 parameter coupling yang belum disahkan. Kalau betul, coupling mungkin dikongsi, dan §5.1 perlu diubah.
- **Precision, julat J dan pengasingan tapak** pada chip belum diketahui.
- **Data ujian:** sembilan benchmark dan set final v4 sudah dilihat, dan semuanya tanpa konteks. Langkah 1 memerlukan set konteks yang dipilih dan dibekukan sebelum skor dibuka. SemCor, holdout, GATE dan PW-EVAL kekal dilindungi.
- v4 kekal sebagai rujukan. Checkpoint dan release sedia ada tidak diubah.

## 8. Keputusan yang diperlukan daripada pengguna

1. Setuju bermula dengan Langkah 0 dan 1?
2. Data konteks mana untuk Langkah 1? Cadangan: pseudoword baharu daripada WikiText, sebab jawapannya diketahui dan tiada set dilindungi perlu dibuka.

## Sumber

- IB2: `ISING_B_RESULTS.md`, `SYNTHESIS_P17_P22.md`, `SYNTHESIS_HARDWARE_R5.md`
- Topologi Z1: `Z1_CLAIMS_CHECK.md`, `W2E_Z1_LAYOUT.md`
- v1: `W2E_IB2_SELECTOR_RUN.md`
- v4: `W2E_V4_FINAL_RESULT.md`, `W2E_V5_GNEWS_RESULT.md`
