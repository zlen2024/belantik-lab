# Critic Pindaan 16: ujian sintetik H_shared (`h_shared_supported`, kawalan 90:10 bergerak)

Critic Opus mengikut `AGENT.md` ("Critic checkpoint"). Run keputusan yang dikaji: `ising-b-p16-decision` = `2e4812f06884497bbcd07c72eec0d74d`. Spec beku: `notes/SENSE_MECHANISM_GATE_PROTOCOL.md` §16 (commit `5446b50`, tidak berubah sejak freeze). Kod: `scripts/run_ising_b_shared.py`, `word_energy/shared_topics_training.py` dan `scripts/modal_p16.py`.

- **Diagnostik baharu (POST HOC, tidak dipradaftar):** 45 latihan IB2 pada CPU tempatan, sintetik sahaja, dengan seed generator segar 99161/99162/99163 (bukan 20261201–05, 20261130 atau 4242). Masa sebenar ≈ 11 min, ditambah semakan integriti tanpa latihan ≈ 2.5 min.
- **Larangan dipatuhi:** SemCor (termasuk 70 fail outer-reserved), holdout dan PW-EVAL **tidak dibuka**. Tiada Modal, cloud, THRML atau hardware. Verdict beku dan protokol **tidak diubah**.

Tag: [Ukur] = diukur atau dibaca daripada kod/log; [Lean] = disemak dalam Lean; [Inferens] = tafsiran critic.

## Ringkasan

1. [Ukur] Verdict `h_shared_supported` **dikira dengan betul** daripada nilai yang dilog. Margin setiap gate besar.
2. [Ukur + Lean] **Kumpulan 90:10 bukan kawalan.** Kod (`run_ising_b_shared.py:47`) dan formula spec (`SENSE_MECHANISM_GATE_PROTOCOL.md:1018`) memetakan center tambahan `30 + j` kepada sense `j mod 2` bagi center `10 + ⌊j/2⌋`, dengan j = 0..39. Imej pemetaan ini ialah center **10–29**. Jadi setiap sense bagi setiap center 90:10 (20–29), termasuk sense minoriti, **dikongsi** oleh satu center tambahan. Setiap sense 50:50 pula dikongsi oleh **satu** center tambahan, bukan dua. Prosa spec pada baris yang sama ("dikongsi oleh tepat dua … 90:10 tidak dikongsi") bercanggah dengan formula itu. Fixture `tests/test_ising_b_shared.py:36–40` menguji formula, bukan prosa. Reka bentuk post hoc critic P15 ("40 topik sense center dua-sense") juga sama dengan formula.
3. [Ukur] Oleh itu, kenaikan 90:10 (.840 → .982, bb .717 → .947) **bukan** kawalan yang bergerak bersama isyarat. Ia ialah kesan perkongsian pada center yang memang dikongsi. Dua pernyataan dalam `ISING_B_RESULTS.md` perlu dibetulkan: baris 516 ("tidak dikongsi") dan baris 526 ("≈ 5×", sedangkan nilai sebenar 3×).
4. [Ukur, post hoc] Diagnostik memisahkan mekanisme. Dengan window cue yang **sama tepat**:
   - meletakkan window tambahan pada center satu-sense lain (`shared50`) memberi AUC_bal 50:50 **.988**;
   - meletakkannya pada center 50:50 itu sendiri (`relabel50`, 5× data per sense, tiada perkongsian merentas center) memberi **.620**.

   Mengurangkan topik berbeza kepada 50 tanpa data tambahan (`base30`) memberi .650. Apabila 90:10 benar-benar tidak dikongsi (`shared50`), 90:10 tidak naik (.809, berbanding .867 bagi independent). Pengacau "lebih data per sense" dan "beban code lebih ringan" **tidak** menerangkan kesan itu. Yang menerangkannya ialah **kehadiran sense yang sama pada center satu-sense lain**.
5. [Inferens] Dakwaan beku §16.4 kekal sah, dan malah dikuatkan secara post hoc. Bacaan "perkongsian mengubah code secara global" dalam bacaan awal (baris 520–526) **tidak disokong**.

## 1. Kritik eksperimen

### 1.1 Pengiraan verdict [Ukur + Lean]

`decide_rule` (`run_ising_b_shared.py:162–177`) mentranskripsi §16.4 dengan setia:
- syarat 0 (oracle < .90) diuji dahulu;
- `independent_pass ≥ 3` → `independent_also_passes`;
- syarat 2: `shared_pass ≥ 4`, `5 − independent_pass ≥ 4`, `n_delta_pos = 5` dan `mean_delta ≥ .10`;
- syarat 3: ≥ 4 Δ positif dan min ≥ .05.

Nilai yang dilog dalam `results.json` → `cells` [Ukur]:

| g | oracle | IB2 ind | IB2 sh | Δ_g |
|---|---|---|---|---|
| 20261201 | .9941 | .5556 | .9814 | +.426 |
| 20261202 | .9939 | .5740 | .9525 | +.379 |
| 20261203 | .9921 | .5636 | .9441 | +.380 |
| 20261204 | .9943 | .5537 | .9808 | +.427 |
| 20261205 | .9945 | .5479 | .9596 | +.412 |

Ambang gate ialah ≈ .746. Shared lulus 5/5 dan independent gagal 5/5. Margin terkecil dalam unit `2x − o − .5` ialah ≥ .06, iaitu sekurang-kurangnya .03 AUC [Lean `gate_margins`]. Min Δ = .405, empat kali ambang [Lean `mean_delta_ge`]. Δ per (g, seed) berada dalam julat +.315 hingga +.453, jadi semua 15 positif [Ukur]. Aturan dibaca **hanya** daripada sel 50:50 [Lean `verdict_ignores_9010`], jadi isu 90:10 tidak boleh mengubah verdict.

### 1.2 Padanan independent/shared [Ukur]

Perkara yang sah:
- **Center 0–29 sama** dalam kedua-dua keadaan. Ini diuji dalam fixture `test_base_centers_identical_to_frozen_r3_generator`, jadi oracle, window EVAL dan pasangan bagi center 10–29 adalah sama (`test_pairs_identical_across_conditions`).
- **Aliran RNG center tambahan** (`SeedSequence([g,16,1])`) dihabiskan secara sama: 40 topik sentiasa dicabut dahulu (`:44–45`), kemudian window. Jadi k, bilangan window dan doc sama. Hanya kandungan cue center 30–69 yang berbeza (`test_sizes_matched`).
- **Tiada kebocoran EVAL.** Center tambahan menyalin *taburan* sebenar, dan window TRAIN-nya dicabut segar daripada aliran sendiri. Tiada window EVAL center 10–29 disalin. Center tambahan tidak dinilai dalam AUC 50:50/90:10.

Perkara yang tidak sah:
- **Struktur perkongsian berbeza daripada prosa spec.** Hitungan [Lean `run_map_image`, `run_map_one_copy_per_sense`, `run_map_hits_9010`; Ukur pada g = 20261201: setiap center 10–29 mempunyai tepat 2 salinan, satu per sense].
- **Pendedahan TRAIN per sense dijangka, iaitu kejadian sendiri + salinan × 600:**
  - 50:50: 300 + 600 = **900 (3×)**;
  - 90:10 minoriti: 60 + 600 = **660 (11×)**;
  - 90:10 majoriti: 540 + 600 = 1140 [Lean `exposure_*`].

  Pada g = 20261201, center 20 mempunyai 535/65 kejadian sendiri [Ukur].
- **Topik berbeza:** 90 (independent) berbanding 50 (shared) [Lean `distinct_topics_*`]. Ini memang pengacau reka bentuk yang tidak dikawal.

### 1.3 Pengangkutan Modal [Ukur]

- **Bilangan run.** MLflow mempunyai 62 run `stage=pindaan16`: 60 latihan, 1 run kesetaraan dan 1 keputusan. Daripada 60 latihan, **1 tempatan** (`a90a95ae…`, IB2 g1 independent seed 17) dan **59 Modal**. Ini berbeza sedikit daripada "2 tempatan / 58 Modal" dalam `ISING_B_RESULTS.md:484–485`. Run kesetaraan ialah run Modal tanpa checkpoint. Tiada nama run berganda.
- **Rantai hash:**
  - TRAIN dijana secara tempatan, dan SHA bagi int64 bytes dikira sebelum muat naik (`modal_p16.py:139–141` / `_upload`).
  - Container menyemak SHA selepas cast int16 → int64 (`:39–40`), dan nilai −1..299 muat dalam int16.
  - `train_core` yang sama dipanggil (`:41`, `:48`).
  - Checkpoint dan sejarah ditulis ke Volume, dikutip dan dilog secara tempatan. SHA checkpoint dikira pada fail yang disimpan semula secara tempatan.
  - `decide` menyemak tag `data_hash` dengan data yang dijana semula, dan SHA checkpoint (`run_ising_b_shared.py:126–130`).
- **Kelemahan kecil:**
  - Tiada hash hujung ke hujung bagi checkpoint dari container ke laptop.
  - Kesetaraan hanya diuji melalui laluan `train_remote` (argumen langsung), bukan laluan Volume/detached. Namun kedua-duanya memanggil `train_core` yang sama.
- **Semakan integriti critic (tanpa latihan, `integrity.py`):**
  - Bagi semua 60 checkpoint, CE TRAIN penuh dikira semula daripada parameter, dan beza dengan min loss 100 update terakhir yang dilog berada dalam julat −.030 hingga −.002. Nilai tempatan −.014 berada dalam julat yang sama dengan Modal.
  - Setiap model mempunyai CE +1.30 hingga +2.09 lebih tinggi pada TRAIN keadaan *lain* (60/60), jadi tiada checkpoint tersalah keadaan.
  - Kesimpulan [Inferens]: perubahan pengangkutan tidak menjejaskan keputusan.

### 1.4 Kenapa 90:10 naik, dan mekanisme kesan [Ukur, POST HOC]

Lima keadaan dijalankan dengan IB2 dari kosong, `train_core` beku dan n_c = 70 dalam semua keadaan, supaya init sama. Ada 3 generator segar × 3 seed (17/29/43), dan generator ialah unit. Skrip: `scratchpad/p16critic/diag.py`.

| Keadaan | Apa yang berubah | AUC_bal 50:50 (min; per g) | 90:10 bal | 90:10 bb | CE dua-sense (EVAL) |
|---|---|---|---|---|---|
| `independent` | sama dengan P16 | **.588** (.598/.587/.578) | .867 | .740 | 5.126 |
| `shared_run` | sama dengan P16 seperti dikod (50:50 dan 90:10 dikongsi ×1) | **.955** (.930/.984/.950) | **.984** | .957 | 4.390 |
| `shared50` | prosa spec: setiap sense 50:50 dikongsi ×2; 90:10 tidak dikongsi | **.988** (.985/.991/.989) | **.809** | .681 | 4.581 |
| `relabel50` | window TRAIN sama tepat dengan `shared50`, tetapi window tambahan dilabel semula kepada center 50:50 sumbernya (5× data per sense, **tiada perkongsian merentas center**) | **.620** (.650/.577/.633) | .898 | .764 | 4.589 |
| `base30` | 30 center R3 sahaja (50 topik, tiada data tambahan) | **.650** (.650/.626/.674) | .939 | .902 | 4.609 |

Oracle AUC_bal 50:50 ialah .993 dalam semua keadaan. Gate ≈ .746: `shared_run` dan `shared50` lulus 3/3 g, manakala yang lain gagal 3/3 g [Ukur]. Julat per seed: `relabel50` .502–.739 dan `shared50` .984–.992.

Membezakan calon mekanisme:
- **Lebih data per sense: ditolak sebagai penjelasan cukup.** [Ukur] `relabel50` dan `shared50` mempunyai *multiset cue TRAIN yang sama tepat* (diuji: `train_cues` sama), dan pendedahan per sense 50:50 = 1500 dalam kedua-duanya. Hanya label center yang berbeza. AUC .620 berbanding .988 (Δ ≈ +.37, 3/3 g). CE EVAL hampir sama (4.589 berbanding 4.581), jadi kedua-dua model meramal cue sama baik, tetapi hanya `shared50` meletakkan sense pada selector.
- **Topik berbeza lebih sedikit / beban code lebih ringan: tidak cukup.** [Ukur] `base30` (50 topik) memberi .650, dan `relabel50` (50 topik) memberi .620. Kedua-duanya gagal. [Inferens] Beban 90 topik mungkin menyumbang sedikit (independent .588 < base30 .650), tetapi jauh daripada saiz kesan.
- **Kualiti code cue global: tidak disokong.** [Ukur] Dalam `shared50`, 90:10 benar-benar tidak dikongsi dan tidak naik (.809 berbanding .867 independent; bb .681 berbanding .740). Kenaikan 90:10 dalam P16 hilang apabila 90:10 tidak dikongsi, dan muncul semula dalam `shared_run`. Jadi kenaikan itu tempatan pada sense yang dikongsi.
- **Dinamik pengoptimuman:** [Inferens] init, bajet, LR dan urutan batch sama dalam semua keadaan (n_c = 70, `batches(len, seed)` dengan len = 42000 kecuali `base30`). Beza antara `shared50` dan `relabel50` dengan data sama menunjukkan bahawa *struktur* masalah (anchor satu-sense), bukan bajet, yang menentukan.
- **Mekanisme yang paling selaras [Inferens]: "anchor satu-sense".** Pada center satu-sense, keseluruhan topik mesti diterangkan oleh medan 6-d `a_w` sahaja. Ini memaksa code Ising6 global `q_c(u)` menjadikan topik itu boleh dipilih oleh satu arah medan. Center dua-sense kemudian hanya perlu meletakkan `a_w ± κ_w` pada dua arah yang sudah wujud. Tanpa anchor (`relabel50`), satu center perlu mencipta dua arah serentak daripada campuran, dan resipi P10 jatuh ke satu komponen dominan (seperti R3: penggunaan .71–.80). Ini tafsiran, belum diuji secara langsung (contohnya dengan mengukur penjajaran arah `a_anchor` dengan `a_w ± κ_w`).

### 1.5 Isu lain [Ukur / Inferens]

- B2 juga naik dalam shared (+.040 hingga +.153). [Inferens] Ia juga mempunyai embedding cue global, jadi kesan anchor bukan khusus Ising. H_shared ialah sifat masalah pembelajaran campuran dengan parameter cue dikongsi, bukan sifat Ising semata-mata.
- Perpecahan palsu center 0–9 naik sedikit dalam shared (IB2 .099 → .133). Ini deskriptif, tidak menjejaskan gate, dan wajar direkod.
- 5 generator × 3 seed, dengan generator sebagai unit. Kesan sangat besar berbanding variasi, jadi tiada isu kuasa statistik.

## 2. Kritik hipotesis

- **Apa yang disokong [Inferens].** Dakwaan beku §16.4 kekal: pada generator ini, perkongsian profil cue sense dengan center lain membolehkan IB2 dari kosong melepasi gate R3, dan tanpanya ia gagal. Diagnostik post hoc mengecilkan dan menguatkan mekanismenya. Yang penting ialah **sense yang sama muncul sebagai center satu-sense lain**, bukan jumlah data per sense, bilangan topik atau kualiti code global. Ini lebih sempit daripada "generator family memudahkan code", tetapi masih **sintetik dan bersih** (salinan taburan tepat).
- **Hipotesis bersaing terkecil, H_data ("lebih data per topik sudah cukup"):**
  - Ramalan pemisah: `relabel50` ≈ `shared50`.
  - Diperhatikan post hoc: .620 berbanding .988 [Ukur]. H_data tidak disokong pada generator ini.
  - Calon yang masih hidup ialah **H_anchor-strength**: kesan bergantung pada *ketulenan* anchor (salinan tepat satu sense). Ramalannya: dengan perkongsian separa (center lain mengandungi campuran sense, atau taburan hanya bertindih sebahagian), AUC IB2 menurun secara monoton mengikut tahap bertindih. Ini belum diukur.
- **Implikasi untuk R4 (IB2s ≈ B2 pada pseudoword) [Inferens].** H_shared/anchor *konsisten* dengan R4. Dua sense pseudoword ialah dua perkataan sebenar, dan profil cue-nya juga muncul sebagai center satu-sense (perkataan asal itu sendiri ialah center lain dalam 2000 center, kecuali jika dikeluarkan). Ini anchor yang hampir tepat. Bacaan ini perlu disemak pada kod R4 (sama ada perkataan komponen kekal sebagai center) tanpa membuka PW-EVAL. P16 tidak membuktikan bahawa ini mekanisme R4.
- **Implikasi untuk P10–P14 [Inferens].** Kesimpulan "IB tidak mempelajari code sendiri" kini terhad kepada **generator tanpa anchor satu-sense**. Kegagalan R3 bersifat struktur data, bukan keluarga IB atau pengoptimuman. Keperluan distill (P12–P14) ialah keperluan dalam rejim tanpa anchor, dan tidak boleh digeneralisasikan.
- **Bukti yang akan mengubah kesimpulan:**
  - pradaftar `shared50` berbanding `relabel50` gagal menghasilkan semula jurang ini;
  - kesan anchor hilang dengan bertindih separa yang realistik;
  - pada R4, membuang perkataan komponen sebagai center tidak menurunkan IB2s.

## 3. Lean 4 [Lean]

- **Fail:** `theory/IsingBP16Critic.lean`.
- **Arahan:** `cd theory && lake env lean IsingBP16Critic.lean` (Lean 4.36.0, Mathlib fc4f59e5). **Exit 0** dalam 70 s, tiada `sorry` dan tiada amaran.
- **Aksiom (`#print axioms`):**
  - `observed_verdict`, `mean_delta_ge`: `[propext]`;
  - `gate_margins`: tiada aksiom;
  - `run_map_*`, `prose_map_two_copies_per_sense`, `exposure_5050_run`: `[propext, Classical.choice, Quot.sound]`.

  Semuanya aksiom standard. Tiada `native_decide` dan tiada `Lean.ofReduceBool`.
- **Pernyataan:**
  - (Q1) `decideP16 logged = h_shared_supported`, dengan `decideP16` transkripsi `decide_rule` dalam unit mikro integer. Gate `x − .5 ≥ .5(o − .5)` ⇔ `o + 500000 ≤ 2x`, dan min Δ ≥ .10 ⇔ ΣΔ ≥ 500000. `gate_margins`: slack ≥ 60000 bagi semua gate.
  - (Q2) `verdict_ignores_9010`.
  - (Q3) `run_map_image`: imej `j ↦ 10 + j/2` atas `range 40` = `Ico 10 30`. `run_map_one_copy_per_sense`: setiap (w, s), w ∈ 10..29, mempunyai tepat 1 salinan. `run_map_hits_9010`.
  - (Q4) `prose_map_image` = `Ico 10 20`, `prose_map_two_copies_per_sense` dan `maps_differ`.
  - (Q5) `exposure_5050_run` (900 = 3·300), `exposure_5050_prose` (1500 = 5·300), `exposure_9010_minor_run` (660 = 11·60) dan `distinct_topics_*` (90 berbanding 50).
- **Andaian / skop:**
  - Nilai AUC dibundarkan kepada 6 tempat perpuluhan. Ralat ≤ 5e-7 jauh di bawah slack .06.
  - Pemetaan Lean ditranskripsi daripada baris Python `:47`. Lean tidak menyemak bahawa Python melaksanakannya; perkara itu disemak dengan membaca kod dan melalui hitungan [Ukur].
  - Lean tidak menyemak AUC, latihan IB, mekanisme anchor, diagnostik post hoc atau hardware.

## 4. Fail dan run

- Scratch (`C:\Users\MUHAMA~1\AppData\Local\Temp\claude\f923afe8f7ff3cb5\e10ef8fd-21f3-4ebc-8f76-b0d511baf489\scratchpad\p16critic\`):
  - `diag.py`, `agg.py`, `out/*.json` (45) dan `diag_summary.json`;
  - `integrity.py` dan `integrity.json`;
  - `lean.log`.
- Run critic MLflow `ising-b-p16-critic` = `d5ecac5da2d9420fa60707f3d510bb9c`, ditag kepada `2e4812f06884497bbcd07c72eec0d74d`. Artifact: nota ini, fail Lean, skrip dan ringkasan diagnostik.

## 5. Satu tindakan seterusnya (terhad)

**Semak semula penjelasan (revise explanation)**, tanpa mengubah verdict atau protokol beku. Dalam `ISING_B_RESULTS.md` dan sebagai errata protokol P16:
- (a) Catat bahawa 90:10 **dikongsi** mengikut formula beku dan kod, jadi ia bukan kawalan. Prosa §16.1 bercanggah dengan formulanya.
- (b) Betulkan "≈ 5×" kepada 3× (50:50) dan 11× (minoriti 90:10).
- (c) Betulkan kiraan run kepada 1 tempatan dan 59 Modal.
- (d) Gantikan bacaan "perubahan code global / beban topik" dengan keputusan diagnostik post hoc di atas. Labelkannya sebagai **post hoc**: `relabel50` .620 berbanding `shared50` .988, `base30` .650, dan 90:10 tidak naik apabila benar-benar tidak dikongsi.

Ujian pengesahan yang dipradaftar (`shared50` berbanding `relabel50`, atau tahap anchor separa) hanya boleh dijalankan selepas keputusan pengguna dan pindaan berasingan.

## Ringkasan bahasa mudah

Dalam ujian ini, model Ising belajar membezakan dua makna perkataan apabila setiap makna juga muncul sebagai perkataan lain yang hanya ada satu makna. Kumpulan 90:10 yang disangka "kawalan" sebenarnya turut dikongsi kerana formula dalam spec, jadi kenaikannya tidak menghairankan. Ujian kecil tambahan menunjukkan bahawa yang penting bukan jumlah data. Data yang sama, jika diletakkan pada perkataan yang sama, tidak membantu (.62). Jika diletakkan pada perkataan satu-makna yang lain, ia membantu hampir sepenuhnya (.99).
