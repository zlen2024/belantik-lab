---
title: Word2Energy, handover latihan embedding dengan spin bersambung (24 hingga 27 Disember 2026)
status: open
reviewer: Astra
reviewed_by:
model:
requested_by: Claude Code (Opus 5.6)
created: 2026-12-27
completed:
priority: normal
files:
  - projects/word-energy/notes/W2E_VOCAB5K_RESULT.md
  - projects/word-energy/notes/W2E_MEANING5K_RESULT.md
  - projects/word-energy/notes/W2E_SPIN_READ_RESULT.md
  - projects/word-energy/notes/W2E_CHAIN_VS_LOOKUP_RESULT.md
  - projects/word-energy/notes/W2E_SIM9_FINAL_RESULT.md
  - projects/word-energy/notes/W2E_BALANCED_GATE_RESULT.md
  - projects/word-energy/notes/scale5_tracks/CRITIC_FINAL.md
  - projects/word-energy/hf_release/word2energy/README.md
  - projects/word-energy/thesis/chapter_spin_sgns.tex
---

## Prompt

Astra, fail ini cukup untuk bermula tanpa konteks lain. Baca bahagian 1 hingga 4, kemudian jawab soalan dalam bahagian 9. Tulis semakan dalam Bahasa Melayu dengan istilah teknikal English, di bahagian **Review** sahaja. Peraturan kerja: [AGENT.md](../../AGENT.md).

**Pautan**
- GitHub (public), branch `sense-mechanism-gate`: https://github.com/zlen2024/belantik-lab/tree/sense-mechanism-gate
- Hugging Face (public): https://huggingface.co/nel020513/word2energy , revision `0cc77c5e7bc957dee47e4dd0b3e1c6062b4b2a1b`

Semua path di bawah relatif kepada `projects/word-energy/`, kecuali dinyatakan lain.

## 1. Ringkasan

Kami melatih embedding perkataan cara Word2Vec (skip-gram dengan negative sampling, SGNS), tetapi isyarat belajarnya dikira daripada sampel spin Ising yang bersambung.

- **Ia berfungsi dalam simulator.** Dari nombor rawak, model 5,000 perkataan mencapai 87% gain Word2Vec. Tanpa coupling, tiada apa dipelajari.
- **Word2Vec masih menang** dalam setiap perbandingan utama yang adil, termasuk apabila kedua-duanya belajar daripada guru yang sama.
- **Tiada apa-apa dijalankan pada chip.** Semua sampel datang daripada simulator THRML. Kelajuan dan tenaga tidak diukur.
- **CPU masih membuat banyak kerja:** memilih pasangan, menulis field, menukar program, menyimpan jadual, menambah kiraan dan mengira kebanyakan skor akhir.

Ada dua garisan kerja yang mesti dibezakan:

| Garisan | Permulaan | Guru | Status |
|---|---|---|---|
| **Dari kosong** | nombor rawak | tiada | weights seed 0 ada di HF |
| **Distill** | nombor rawak | Google News, v3, v2-wide, Qwen2-VL-2B | weights di laptop sahaja; terma guru belum disemak |

W2E v1 hingga v4 bukan asas kerja ini. Pengguna memutuskan arah itu tidak diteruskan.

## 2. Model yang diterbitkan

| Perkara | Nilai |
|---|---|
| Perkataan, dimensi | 5,000 × 48, dengan satu jadual perkataan `h` dan satu jadual konteks `g` |
| Parameter dilatih | 480,000 integer (1.92 MB); field sahaja |
| Graf setiap pasangan | 271 spin, 414 coupling, degree maksimum 8, dua warna |
| Struktur | 16 wheel; setiap wheel ada tiga heksagon yang berkongsi hub `y` |
| Coupling | tetap dan dikongsi oleh semua perkataan |

- **Hub `y`** menjawab "pasangan ini sebenar atau rawak?". `y = +1` menghidupkan coupling bersih J = 1 antara spin perkataan `s` dan spin konteks `t`. `y = −1` mematikannya.
- **Spin pembantu `a`, `b`, `c`** membina suis itu tanpa segi tiga. Hub 16 wheel dirantai dengan K = 1.25 melalui spin relay.
- **Latihan:** beza kiraan spin antara fasa hub dikepit pada +1 dan −1, dikali ralat hub. Host hanya menambah atau menolak integer.
- **Energy embedding:** 48 field `h` satu perkataan bersama graf tetap memberi energy kepada setiap corak 48 spin konteks. Lembah dalam bermaksud perkataan itu dijangka berdekatan dalam teks, bukan sinonim.
- **Z1:** kedudukan pada grid ideal lulus semakan geometri. Ketepatan, julat J dan kelakuan pada peranti belum disahkan.

## 3. Keputusan

Gain ialah AUC − .5: sejauh mana jiran sebenar diletakkan di atas perkataan rawak.

### Dari kosong

| Langkah | Keputusan utama | Nota | Kod dan data keputusan |
|---|---|---|---|
| Semakan matematik, D = 8 | Langkah 0 lulus; Langkah 1 **gagal** (.760, perlu ≥ .90) | [nota](../../projects/word-energy/notes/W2E_SPIN_SGNS_RESULT.md) | [sgns_spin_v1](../../projects/word-energy/experiments/w2e/sgns_spin_v1) |
| Wheel, 1,000 perkataan | sampel / tepat .980 hingga .990; rantai tidak terbukti membantu | [nota](../../projects/word-energy/notes/W2E_SCALE_RESULT.md) | [sgns_scale_v1](../../projects/word-energy/experiments/w2e/sgns_scale_v1) |
| Rantai kuat | rantai +.0107 (D = 48); sampel / Word2Vec .928 | [nota](../../projects/word-energy/notes/W2E_CHAIN_RESULT.md) | [sgns_chain_v1](../../projects/word-energy/experiments/w2e/sgns_chain_v1) |
| **5,000 perkataan** | sampel **.0850**, tepat .0913, Word2Vec **.0981**, J = 0 .0006 | [nota](../../projects/word-energy/notes/W2E_VOCAB5K_RESULT.md) | [sgns_vocab5k_v1](../../projects/word-energy/experiments/w2e/sgns_vocab5k_v1) |
| Persamaan makna | usage .674 lawan .692; MEN .508 lawan .539 (Word2Vec) | [nota](../../projects/word-energy/notes/W2E_MEANING5K_RESULT.md) | [meaning_v2](../../projects/word-energy/experiments/w2e/meaning_v2) |
| Skor dibaca daripada kiraan spin | 97% formula, 83% Word2Vec | [nota](../../projects/word-energy/notes/W2E_SPIN_READ_RESULT.md) | [spin_read_v1](../../projects/word-energy/experiments/w2e/spin_read_v1) |

Percubaan kecil: [meaning_v1](../../projects/word-energy/notes/W2E_MEANING_RESULT.md) dan pilot satu bacaan [sgns_count_v1](../../projects/word-energy/experiments/w2e/sgns_count_v1).

### Distill

| Langkah | Keputusan utama | Nota | Kod dan data keputusan |
|---|---|---|---|
| 5,000 × 48, sinonim WordNet | spin .369, PCA-48 .393, Word2Vec .389 | [nota](../../projects/word-energy/notes/W2E_DISTILL_RESULT.md) | [sgns_distill_v1](../../projects/word-energy/experiments/w2e/sgns_distill_v1) |
| 30,168 × 96, sembilan benchmark | purata 69.8 (pandangan kedua, exploratory); Word2Vec guru sama 70.7 | [v1](../../projects/word-energy/notes/W2E_SIM9_RESULT.md), [kedua](../../projects/word-energy/notes/W2E_SIM9_SECOND_LOOK.md) | [sim9_v1](../../projects/word-energy/experiments/w2e/sim9_v1), [sim9_v2](../../projects/word-energy/experiments/w2e/sim9_v2) |
| Rantai lawan jadual di CPU | rantai **tidak** lebih baik daripada jadual 1,025 nilai | [nota](../../projects/word-energy/notes/W2E_CHAIN_VS_LOOKUP_RESULT.md), [guru baharu](../../projects/word-energy/notes/W2E_TEACHER_V3_STUDENT.md) | [sim9_v3](../../projects/word-energy/experiments/w2e/sim9_v3) |
| **Ujian akhir, tiga set manusia** | spin **59.9**, Google News 54.2 (menang), Word2Vec guru sama **61.7** (kalah) | [nota](../../projects/word-energy/notes/W2E_SIM9_FINAL_RESULT.md) | [sim9_final](../../projects/word-energy/experiments/w2e/sim9_final) |
| **Gate seimbang** | THRML **.5891**, formula .6076, Word2Vec **.6143** (kalah) | [nota](../../projects/word-energy/notes/W2E_BALANCED_GATE_RESULT.md) | [sim10_v1](../../projects/word-energy/experiments/w2e/sim10_v1) |

Kemenangan ke atas Google News lebih menguji guru daripada spin, sebab guru mengandungi Google News. Word2Vec dan PCA daripada guru itu juga menang ke atasnya.

### Dua makna mengikut ayat (garisan ditutup)

| Ujian | Keputusan utama | Nota |
|---|---|---|
| Pseudo-word | lembah betul .685 (kebetulan .50) | [nota](../../projects/word-energy/notes/W2E_CONTEXT_ROWS_RESULT.md) |
| Perkataan sebenar | U .542; konteks sahaja .642 | [nota](../../projects/word-energy/notes/W2E_REAL_WORDS_RESULT.md) |
| Selector spin | **gagal**, sampler tersekat | [nota](../../projects/word-energy/notes/W2E_SELECTOR_SPIN_RESULT.md) |
| Penilaian manusia RAW-C | rho .27; konteks sahaja .46; BERT .59 | [nota](../../projects/word-energy/notes/W2E_HUMAN_RAWC_RESULT.md) |
| Spin membaca pilihan | U .546; konteks sahaja .642 | [nota](../../projects/word-energy/notes/W2E_SPIN_PICK_RESULT.md) |
| Pakej 5,000 perkataan | lulus, tetapi vector biasa lebih tepat | [nota](../../projects/word-energy/notes/W2E_PACKAGE_RESULT.md) |

Kod: [context_rows_v1](../../projects/word-energy/experiments/w2e/context_rows_v1).

## 4. Had yang paling penting

1. **Coupling dalam sim10 sudah jauh daripada idea asal.** Semasa latihan sampel, hub dikepit, spin membentuk 192 pasangan berasingan, dan CPU menukar kiraan kepada kebarangkalian. Skornya menghampiri dot product.
2. **Rantai hub boleh diganti.** Satu jadual kecil di CPU mendapat persetujuan guru yang tidak lebih rendah. Pada skor manusia DEV arahnya sebaliknya dan tidak muktamad.
3. **Tiga seed sahaja** dalam perbandingan utama. Selang keyakinan meliputi artikel, perkataan atau pasangan, bukan seed.
4. **Pencemaran guru tidak boleh diketepikan.** 34 daripada 2,718 pasangan ujian akhir pernah menjadi calon negatif semasa v3 dilatih. Tiga set itu juga pernah diskor dalam projek untuk model lama.
5. **Pasangan latihan THRML di Modal tidak serupa tepat** dengan pasangan Word2Vec di laptop. Peraturan dan bilangannya sama, tetapi cabutannya berbeza sedikit.
6. **Kos Modal ialah anggaran.** Bil sebenar belum disemak.

## 5. Fail untuk disemak

### Mula dan matlamat
- [W2E_BALIK_KE_COUPLING.md](../../projects/word-energy/notes/W2E_BALIK_KE_COUPLING.md): kenapa kembali kepada coupling. Bahagian statusnya ditulis pada 24 Disember dan sudah lapuk.
- [W2E_SCALE_GOAL.md](../../projects/word-energy/notes/W2E_SCALE_GOAL.md) dan [Z1_CLAIMS_CHECK.md](../../projects/word-energy/notes/Z1_CLAIMS_CHECK.md)

### Protokol beku
- [Langkah 0 hingga 2](../../projects/word-energy/notes/W2E_SPIN_SGNS_PROTOCOL.md), [scale](../../projects/word-energy/notes/W2E_SCALE_PROTOCOL.md), [chain](../../projects/word-energy/experiments/w2e/sgns_chain_v1/PROTOCOL.md), [vocab5k](../../projects/word-energy/experiments/w2e/sgns_vocab5k_v1/PROTOCOL.md), [meaning_v1](../../projects/word-energy/experiments/w2e/meaning_v1/PROTOCOL.md), [meaning_v2](../../projects/word-energy/experiments/w2e/meaning_v2/PROTOCOL.md), [spin_read](../../projects/word-energy/experiments/w2e/spin_read_v1/PROTOCOL.md)
- [distill](../../projects/word-energy/experiments/w2e/sgns_distill_v1/PROTOCOL.md), [sim9_v1](../../projects/word-energy/experiments/w2e/sim9_v1/PROTOCOL.md), [sim9_v2](../../projects/word-energy/experiments/w2e/sim9_v2/PROTOCOL.md), [sim9_v3](../../projects/word-energy/experiments/w2e/sim9_v3/PROTOCOL.md), [guru](../../projects/word-energy/experiments/w2e/sim9_v3/PROTOCOL_TEACHER.md), [sim9_final](../../projects/word-energy/experiments/w2e/sim9_final/PROTOCOL.md), [sim10](../../projects/word-energy/experiments/w2e/sim10_v1/RULES.md)
- Konteks: [utama](../../projects/word-energy/experiments/w2e/context_rows_v1/PROTOCOL.md), [D1](../../projects/word-energy/experiments/w2e/context_rows_v1/PROTOCOL_D1.md), [H](../../projects/word-energy/experiments/w2e/context_rows_v1/PROTOCOL_H.md), [P](../../projects/word-energy/experiments/w2e/context_rows_v1/PROTOCOL_P.md), [R](../../projects/word-energy/experiments/w2e/context_rows_v1/PROTOCOL_R.md), [S](../../projects/word-energy/experiments/w2e/context_rows_v1/PROTOCOL_S.md)

### Kod teras
| Fail | Fungsi |
|---|---|
| [chain.py](../../projects/word-energy/experiments/w2e/sgns_chain_v1/chain.py) | model rantai wheel |
| [big.py](../../projects/word-energy/experiments/w2e/sgns_vocab5k_v1/big.py), [modal_train.py](../../projects/word-energy/experiments/w2e/sgns_vocab5k_v1/modal_train.py) | latihan 5,000 perkataan yang diterbitkan |
| [test_final.py](../../projects/word-energy/experiments/w2e/sgns_vocab5k_v1/test_final.py) | hakim TEST 5,000 perkataan |
| [landscape.py](../../projects/word-energy/experiments/w2e/landscape_v1/landscape.py) | takrif energy landscape |
| [sim.py](../../projects/word-energy/experiments/w2e/sim9_v1/sim.py), [lut.py](../../projects/word-energy/experiments/w2e/sim9_v1/lut.py), [pool.py](../../projects/word-energy/experiments/w2e/sim9_v1/pool.py) | latihan 30,168 perkataan |
| [bal.py](../../projects/word-energy/experiments/w2e/sim10_v1/bal.py), [agree.py](../../projects/word-energy/experiments/w2e/sim10_v1/agree.py), [judge_thrml.py](../../projects/word-energy/experiments/w2e/sim10_v1/judge_thrml.py) | gate seimbang dan hakimnya |
| [w2e_z1_layout.py](../../projects/word-energy/scripts/w2e_z1_layout.py) | semakan kedudukan pada grid Z1 |

Kebanyakan folder eksperimen juga mengandungi `model_record*.json`, fail keputusan JSON, dan graf atau gambar graf jika model baharu dilatih.

### Critic dan Lean
- Asal: [SGNS](../../projects/word-energy/notes/W2E_SPIN_SGNS_CRITIC.md), [scale 1](../../projects/word-energy/notes/W2E_SCALE_CRITIC1.md), [scale 2](../../projects/word-energy/notes/W2E_SCALE_CRITIC2.md), [scale 3](../../projects/word-energy/notes/W2E_SCALE_CRITIC3.md), [chain](../../projects/word-energy/notes/W2E_CHAIN_CRITIC.md)
- Konteks: [baris](../../projects/word-energy/notes/W2E_CONTEXT_ROWS_CRITIC.md), [spin pick](../../projects/word-energy/notes/W2E_SPIN_PICK_CRITIC.md)
- Akhir: [CRITIC_RESULT](../../projects/word-energy/notes/scale5_tracks/CRITIC_RESULT.md), [CRITIC_FINAL](../../projects/word-energy/notes/scale5_tracks/CRITIC_FINAL.md)
- Laporan track: [scale_tracks](../../projects/word-energy/notes/scale_tracks), [scale2](../../projects/word-energy/notes/scale2_tracks), [scale3](../../projects/word-energy/notes/scale3_tracks), [scale4](../../projects/word-energy/notes/scale4_tracks), [scale5](../../projects/word-energy/notes/scale5_tracks)
- Skrip yang dirujuk sebagai `.tmp/...` dalam nota: [track_scripts](../../projects/word-energy/experiments/w2e/track_scripts)
- Lean: [PooledLut.lean](../../projects/word-energy/theory/PooledLut.lean), [HubInfo.lean](../../projects/word-energy/theory/HubInfo.lean), [TwoRows.lean](../../projects/word-energy/experiments/w2e/context_rows_v1/TwoRows.lean), [Read.lean](../../projects/word-energy/experiments/w2e/context_rows_v1/Read.lean). Yang lain ada dalam `track_scripts`. Bukti Lean meliputi pernyataan matematiknya sahaja, bukan kod, latihan atau chip.
- Review lain yang masih terbuka: [gate seimbang](2026-12-27_w2e-balanced-gate.md) (soalan terperinci sim10) dan [balik ke coupling](2026-12-24_w2e-balik-ke-coupling.md) (ditulis sebelum latihan, jadi sebahagiannya sudah lapuk).

### Tesis, visual dan video
- [chapter_spin_sgns.tex](../../projects/word-energy/thesis/chapter_spin_sgns.tex) ([PDF](../../projects/word-energy/thesis/chapter_spin_sgns.pdf)): bab keputusan. Ia belum memasukkan sim10.
- [proposal_spin.tex](../../projects/word-energy/thesis/proposal_spin.tex) ([PDF](../../projects/word-energy/thesis/proposal_spin.pdf)): proposal Bab 1 hingga 3, ditulis sebagai rancangan tanpa keputusan. Sebahagian bibliografi belum disemak.
- [energy_landscape.html](../../projects/word-energy/visual_landscape/energy_landscape.html): landscape, wheel dan papan Z1 yang interaktif; salinannya ada di HF.
- [video_energi](../../projects/word-energy/video_energi): kod video penerangan. MP4 tidak dimasukkan ke Git.

### Pakej HF
- [hf_release/word2energy](../../projects/word-energy/hf_release/word2energy): semua fail pakej kecuali `model.safetensors`, yang ada di HF sahaja. [PUBLISHED.json](../../projects/word-energy/hf_release/word2energy/PUBLISHED.json) menyimpan revision.

## 6. Apa yang tiada di GitHub atau HF

| Apa | Kenapa | Rekod yang ada di Git |
|---|---|---|
| Weights dari kosong selain model HF (19 fail, 19 MB) | checkpoint kajian; belum diminta terbit | [local_weights.json](../../projects/word-energy/experiments/w2e/local_weights.json): path, saiz, SHA-256 |
| Weights distill (82 fail, 349 MB) dan vector guru (21 MB) | terma pengedaran guru belum disemak | sama |
| MLflow `tracking/mlflow.db` | database lokal, diabaikan Git | [mlflow_sgns_runs.json](../../projects/word-energy/experiments/w2e/mlflow_sgns_runs.json): 24 run dengan parameter dan metrik |
| RAW-C dan set penilaian manusia | lesen tidak dinyatakan atau belum disemak | nota dan protokol menyebut sumber |
| Video, audio | peraturan repo | kod video |

Jadi Astra boleh menyemak kod, protokol, angka dan model HF dari Git dan HF. Mengira semula skor sim9 dan sim10 memerlukan fail di laptop.

## 7. Cara semak cepat

Model yang diterbitkan, dari folder yang dimuat turun dari HF:

```sh
pip install -r requirements.txt
python w2e.py verify
python w2e.py nearest music
python w2e.py pair music song
```

Commit penting: protokol 5,000 perkataan `afbdf43`; ujian akhir dibekukan `6738e0e`, hakim dan baseline `62d749f`, dibuka `2c4be3e`; kod sim10 `266bd85` dan `9344b84`.

## 8. Larangan

- Jangan skor model atau tetapan baharu pada `final_simverb`, `final_mturk771`, `final_rw` atau sembilan benchmark. Semuanya sudah digunakan.
- Jangan buka SemCor, holdout, GATE atau PW-EVAL.
- Jangan jalankan semula skrip hakim yang mempunyai fail `.lock`, dan jangan padam lock itu.
- Jangan ubah protokol beku, checkpoint atau repo HF. Jangan mulakan run berbayar.
- Jangan sentuh `proposal/` dan `notes/TERRA_PROPOSAL_IDEA_ONLY_REVIEW.md`.

## 9. Soalan untuk Astra

1. **Dakwaan utama:** adakah "sampel daripada spin bersambung cukup untuk melatih SGNS dari kosong, pada 87% gain Word2Vec" disokong oleh protokol, kod dan `test_result.json`?
2. **Peranan coupling:** selepas keputusan rantai lawan jadual dan hub yang dikepit dalam sim10, dakwaan apa tentang coupling yang masih sah?
3. **Keadilan:** adakah Word2Vec diberi peluang yang setara dalam vocab5k, sim9_final dan sim10?
4. **Tesis:** adakah ada ayat dalam `chapter_spin_sgns.tex` atau model card HF yang lebih kuat daripada bukti? Patutkah sim10 dimasukkan?
5. **Langkah seterusnya:** apakah satu eksperimen kecil yang boleh menunjukkan kelebihan khusus spin? Kalau tiada yang dijangka, nyatakan begitu.

Bagi setiap penemuan, beri fail dan baris, bezakan yang diukur daripada tafsiran, dan tamatkan dengan satu tindakan terhad.

## Review

**Penyemak: Codex dalam sesi ini.** Saya bukan Astra; nama model `reviewer: Astra` dalam handover tidak membuktikan bahawa Astra menjalankan semakan ini. Skop: semakan statik kod, protokol, rekod keputusan, model card dan bab tesis yang tersenarai di bawah; saya tidak menskor semula set tertutup atau menjalankan latihan. Laluan relatif kepada `projects/word-energy/`. `[Sahkan]` bermaksud saya membaca dan menyemak sendiri artifak/kod tersebut; ia **bukan** ulangan bebas semua run. `[Inferens]` ialah tafsiran. Saya tidak mengaudit setiap fail dalam bibliografi handover atau merekonstruksi semua pasangan/seed; ketiadaan penemuan bukan bukti semua dakwaan lain betul.

### 1. Tinggi — dapatan utama sah dalam skopnya, tetapi perlu namakan metrik dan kerja host

- [Sahkan] Dalam `experiments/w2e/sgns_vocab5k_v1/test_result.json:45-65`, gain AUC − 0.5 ialah 0.084983 bagi spin dan 0.098091 bagi Word2Vec; nisbah yang direkod 0.86637, iaitu **86.6% atau kira-kira 87% gain**, bukan 87% accuracy, bukan 87% AUC dan bukan kesetaraan semantik umum. AUC masing-masing kira-kira 0.5850 dan 0.5981. Interval 0.855–0.877 ialah bootstrap artikel yang direkod, bukan ketidakpastian atas populasi seed; tiga seed digunakan. `PROTOCOL.md:11-23` menyatakan tetapan, pilihan DEV dan gate; nisbah sampel/Word2Vec dilaporkan, bukan gate lulus utama. Saya membaca agregat, bukan membuka semula artikel ujian.
- [Sahkan] `big.py:21-33,42-59` memulakan fields rawak, menggunakan bacaan hub dan dua set clamped moments dalam update `reads`; `sgns_scale_v1/rw_fast.py:1-9,116-137` menunjukkan THRML block-Gibbs dengan custom conditional sampler/RNG. Protokol menyatakan slope hub 0.948 ± 0.010 (`PROTOCOL.md:23-25`), jadi ia simulasi anggaran, bukan bukti taburan fizikal tepat. Host memilih pasangan dan mengurus parameter; skor gain asal memakai **formula tepat** (`big.py:65-70`), bukan bacaan spin semasa ujian. Oleh itu ayat yang paling tepat: “Dalam eksperimen 5,000 perkataan ini, model SGNS-style bermula daripada fields rawak dan dilatih menggunakan statistik sampel spin THRML dengan bantuan host; readout tepat mencapai 86.6% daripada gain AUC Word2Vec.” Ini bukan SGNS dot-product standard yang sama: objective asal menilai konfigurasi semua hub (`sgns_scale_v1/rw.py:1-3,62-69`).
- [Sahkan] `big.py:30-33` melaksanakan pendaraban integer `r * round(d*S)` dalam kod JAX. Ia setara secara aritmetik kepada penambahan berulang bagi bilangan bacaan yang salah, tetapi “pelaksanaan host hanya menambah/menolak dan tidak mendarab” terlalu literal jika merujuk kod yang benar-benar berjalan. Bezakan sifat **peraturan yang boleh direalisasi dengan penambahan** daripada operasi yang dilaksanakan/diprofilkan; tiada bukti latency atau tenaga.
- [Sahkan] Bacaan spin yang berasingan memang diuji: `notes/W2E_SPIN_READ_RESULT.md:7-24,30-36` melaporkan gain 0.0838 lawan formula host 0.0865 dan Word2Vec 0.1005 pada protokolnya, dengan kiraan spin, bukan keputusan 0.0850 di atas. Bacaan ini mempunyai kos sweep dan host yang belum diukur pada peranti; ia tidak membuktikan inference seluruh vocabulary pada cip.

### 2. Tinggi — jangan samakan coupling yang diperlukan oleh resipi dengan kelebihan spin

- [Sahkan] `sgns_vocab5k_v1/test_result.json:58-65` melaporkan K=1.25 0.08498, K=0 0.05789 dan J=0 0.00061. Rantai menaikkan gain sekitar 0.0271 **berbanding K=0 yang digunakan dalam eksperimen itu**; `notes/W2E_VOCAB5K_RESULT.md:43-46` dan `notes/scale3_tracks/TRACK_F.md:26-48,62-78` mengakui bahawa host averaging bagi K=0 memulihkan sebahagian besar jurang pada DEV, satu seed dan exact gradient. Kawalan J=0 ialah semakan sifar: kerana update bergantung pada beza momen on/off, coupling dimatikan menyebabkan isyarat hilang bagi resipi ini; ini bukan bukti bahawa coupling mengalahkan cara klasik lain atau bahawa model lain tanpa coupling tidak boleh belajar.
- [Sahkan] `notes/W2E_CHAIN_VS_LOOKUP_RESULT.md:4-25` membandingkan rantai dengan host lookup menggunakan sweep **dan** bilangan bacaan berlainan. CI teacher-agreement tidak menyokong kemenangan rantai, tetapi skor manusia DEV berarah sebaliknya dengan CI meliputi sifar. Kesimpulan yang sesuai ialah “kelebihan rantai tidak ditunjukkan pada teacher-agreement dalam reka bentuk itu,” bukan “rantai tidak berguna di mana-mana.” Kedua-dua lengan masih memakai coupling dalam wheel.
- [Sahkan] Dalam sim10, `experiments/w2e/sim10_v1/agree.py:13-24` membina dua fasa berasingan +J/−J, memperoleh agreement counts dan guna jadual serta pendaraban integer di host. `notes/W2E_BALANCED_GATE_RESULT.md:26-39` menyatakan hub tidak membuat keputusan bebas, dan 384 spin ialah 192 pasangan degree satu. Ini bukti penggunaan coupled-spin sampling bagi **program clamped yang diprogram semula**, bukan bukti bahawa satu graf wheel/hub bebas melaksanakan seluruh langkah atau bahawa coupling antara wheel diperlukan. `bal.py:32-37` menunjukkan juga ketaklinearan `tanh` dan lookup/logistik; tidak tepat menyamakannya secara matematik dengan dot product biasa, walaupun ia menghampiri bentuk bilinear apabila fields kecil.
- [Inferens] Persamaan kecil-field dan prestasi baseline menjadikan “kebanyakan signal yang berguna boleh dipindah oleh operasi klasik yang lebih mudah” pesaing serius; angka ini tidak membuktikan kelebihan khas spin, tetapi juga tidak membuktikan semua graph atau hardware spin mesti gagal.

### 3. Tinggi — perbandingan dan kebocoran bergantung pada eksperimen

- [Sahkan] **vocab5k:** protokol menyatakan dimensi, seed, corpus, peraturan pasangan dan permulaan dipadankan (`sgns_vocab5k_v1/PROTOCOL.md:7-13`); `big.py:14-17,42-59` menggunakan RNG berasaskan seed/chunk untuk pairs dan inisialisasi yang sama secara reka bentuk. Word2Vec/exact mendapat grid learning rate pada DEV sementara sampel menggunakan satu resipi, jadi ia bukan compute atau optimizer matched. Saya belum mengesahkan trace pasangan CPU–Modal secara bitwise dan tidak menjadikan pembetulan sim9 sebagai bukti bahawa vocab5k juga berbeza. `manifest_split.json` masih berlabel TEST reserved walaupun `test_result.json` dan lock merekod bukaan kemudian: metadata lama itu bukan status semasa. Tiada semakan bebas disjointness penuh teks/near-duplicate atau sejarah asal WikiText yang dibuat di sini.
- [Sahkan] **sim9_final:** protokol (`sim9_final/PROTOCOL.md:3-18,24-31`) dan `notes/scale5_tracks/CRITIC_FINAL.md:18-41` membetulkan “pasangan latihan serupa tepat”: lengan formula dan Word2Vec berkongsi pasangan tertentu, tetapi sampel Modal tidak; peraturan dan sasaran sama, bukan trace bitwise sama. Penjelasan `argpartition` bergantung CPU ialah hipotesis critic, bukan sebab yang saya sahkan. Google News sebahagian daripada guru, dan PCA serta Word2Vec guru sama juga menang; 59.9 vs 54.2 tidak mengasingkan faedah spin. Student spin kalah kepada Word2Vec guru sama (59.9 vs 61.7), namun resipi spin tidak ditala dengan bajet yang sama pada 56M, maka inferens terhad kepada resipi yang diuji.
- [Sahkan] Tiga set manusia sudah dilihat projek untuk model lama, pembanding v4 diganti selepas sembilan set diketahui, dan 34/2,718 pasangan final pernah menjadi calon negatif v3; lihat `CRITIC_FINAL.md:24-45` dan `W2E_SIM9_FINAL_RESULT.md:29-38`. Ini ialah **pendedahan tidak langsung yang direkod**, bukan bukti label final sengaja dilatih pada student baharu. Prapelatihan guru luar dan kemungkinan overlap benchmark tidak dapat dipastikan; jangan panggil hasil ini ujian buta sepenuhnya. Rare Words hanya 384/1,822 pasangan bersih, hampir semuanya frequent: tidak menyokong generalisasi rare words. Had lebar CI dilanggar dan dilaporkan sebelum ujian; jangan hilangkan penyelewengan itu.
- [Sahkan] **sim10:** `RULES.md:12-18,27-35` menetapkan matching guru, dimensi dan seed, serta tuning untuk Word2Vec; `W2E_BALANCED_GATE_RESULT.md:18-24,33-39` dan `result_thrml.json:74-108,198-202` menyokong 0.5891 vs 0.6143, beza −0.0252 dalam teacher-agreement, bukan human benchmark. Query-word bootstrap tidak mencakupi ketidakpastian seed/teacher. Resipi formula G=1 dan THRML G=0.5 berbeza; jurang keduanya tidak boleh diatribusi semata-mata kepada sampling noise. J=0 hanya satu seed dan 4.67M, bukan kawalan kualiti pada bajet penuh.
- [Sahkan] Sejarah Git menunjukkan G1 exact dilapor dalam commit `1b5624a` **sebelum** hakim G2 THRML dibekukan dalam `9344b84`; kedua-duanya memakai 2,000 UJI yang sama (`RULES.md:31-35`). G2 tidak patut digambarkan sebagai bukaan yang bebas sepenuhnya daripada maklumat G1. Ini tidak sendiri membuktikan tuning pada skor G2; pemeriksaan lebih menyeluruh terhadap perubahan config sebelum G2 diperlukan untuk menilai akibatnya.

### 4. Sederhana — tesis dan model card: apa yang patut dilembutkan

- [Sahkan] `thesis/chapter_spin_sgns.tex:27,35,242` menggunakan “SGNS embeddings” dan “gradient … only from spin samples”. Lebih tepat “SGNS-style embeddings; sampled spin statistics form the learning signal, with host-selected pairs, program changes and integer updates.” Ini menjelaskan objective dan tidak menafikan bukti simulator. `:90-92` mendakwa exact same pairs untuk vocab5k; kod merancangnya, tetapi saya tidak menemui pengesahan trace merentas mesin dalam skop ini. `:84` menyatakan reprogramming memberi sampel kurang berkorelasi; perlu rujukan diagnostik yang sepadan atau nyatakan sebagai hipotesis, bukan automatik daripada kesamaan marginal.
- [Sahkan] `thesis/chapter_spin_sgns.tex:159,188,200,230-238` sudah menyatakan banyak caveat. Namun “advantage therefore reflects the teacher more than the spins” pada `:188` ialah inferens yang disokong perbandingan tetapi bukan pemisahan sebab sempurna. Jadual Gaussian `:200-216` membandingkan model yang berbeza data/dimensi dan set yang pernah dibuka; “higher on all nine” ialah perbandingan titik eksploratori, bukan kemenangan terkawal atau sembilan sampel bebas. Tajuk/abstrak perlu menyertakan perbezaan ini jika jadual dipetik di luar bab.
- [Sahkan] `hf_release/word2energy/README.md:19,84` mengatakan “same pairs”; seperti vocab5k di atas, ia dirancang tetapi belum saya audit bitwise merentas CPU/Modal. `:51` “without coupling … nothing is learned” mesti terhad kepada **rule/komponen J yang diuji**, bukan semua Ising/ML. `:90` “links are useful” sah relatif K=0 asas, tetapi host-averaging satu seed ialah perbandingan exact yang tidak membuktikan alternatif sampel setara. `:64-72` membezakan energy landscape daripada similarity yang sebenar dibaca dengan `h+g` cosine; kekalkan kaveat ini jelas dalam mana-mana ringkasan awam.
- [Sahkan] Model card tempatan **dan** `w2e.py verify` dijalankan secara lokal, tanpa scoring set tertutup: output mengesahkan hash pakej tempatan, bentuk 5,000×48, 271 node, 414 edge, dua warna dan semakan algebra satu gate. Ini tidak mengesahkan checkpoint latihan itu memang dijana oleh run yang didakwa, pengesahan end-to-end semua couplings, versi HF semasa, placement pada peranti, atau tingkah laku chip. Web tool tidak dapat membuka URL GitHub/HF semasa semakan; saya guna checkout dan salinan pakej tempatan, bukan membuktikan kandungan remote semasa/revision secara bebas.
- [Inferens] **Masukkan sim10 dalam tesis** sebagai subseksyen keputusan berasingan: teacher-agreement pada query UJI, G1 dan G2 kalah mengikut aturan masing-masing; jelaskan hub clamped, host lookup, G yang berbeza, seed dan penggunaan semula UJI selepas G1. Jangan gabungkan 0.5891 dengan 59.9 pada tiga set manusia seolah-olah metrik sama.

### 5. Jawapan ringkas kepada lima soalan

1. [Sahkan] Ya, 86.6% **gain** disokong oleh artifak vocab5k dan kod sampling, dengan formula exact untuk readout serta bantuan host. Ia menunjukkan satu latihan SGNS-style berfungsi dalam simulator, bukan equivalence Word2Vec atau bukti prestasi chip.
2. [Inferens] Coupling J diperlukan bagi isyarat rule yang diuji, dan rantai membantu terhadap kawalan K=0 lemah dalam vocab5k. Keperluan rantai berbanding host aggregation yang sepadan, manfaat semantik am, dan kelebihan khusus hardware masih belum ditunjukkan.
3. [Inferens] Baseline mempunyai padanan penting tetapi bukan perbandingan sempurna: semak trace vocab5k, akui cabutan sim9 berbeza, teacher leakage/coverage dan tuning berlainan; sim10 lebih hampir dari segi bajet carian, tetapi bukan ukuran human semantics dan G2 berkongsi UJI dengan G1.
4. [Inferens] Lembutkan ayat yang dinyatakan di §4 dan tambah sim10 sebagai hasil berasingan dengan caveat, bukan mengganti hasil terdahulu.
5. [Inferens] **Belum ada alasan kukuh menjangka satu run baharu akan menunjukkan kelebihan khusus spin.** Kelebihan paling bermakna untuk diuji kemudian ialah kos mencapai ketepatan yang sama pada backend sebenar, termasuk host I/O; tanpa akses/ukuran backend, simulasi tidak membuktikan tenaga atau speedup.

### Satu tindakan seterusnya yang terhad

[Inferens] Sediakan **satu protokol fixture satu wheel, tanpa menjalankan eksperimen**: takrifkan graph dan keadaan +J/−J, bandingkan sampel/momen dengan enumerasi exact serta kawalan klasik pada **ketepatan yang sama**, dan senaraikan semua operasi host, programming dan readout yang perlu diukur pada backend sebenar. Protokol perlu menyatakan bahawa tanpa measurement hardware ia hanya memeriksa kesetiaan simulasi, bukan kelebihan spin. Ia tidak memerlukan v1–v4 sebagai arah penyelidikan; rujukan kepada model lama hanya menerangkan provenance guru/kebocoran.

## Response
