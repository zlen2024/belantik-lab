# Critic checkpoint: kegagalan V3 pseudoword (R4a langkah 3)

22 November 2026. Critic dipanggil di bawah peraturan critic checkpoint dalam AGENT.md kerana semakan pra-daftar V3 gagal.

- **Skop:** baca sahaja. Tiada latihan model Ising atau vector. SemCor dan holdout tidak disentuh. Skrip beku tidak diubah.
- **Run yang disemak:** fixture `1bc4d785bb8a4ca2a92fbf596a5b59c1`, validasi `12450c5e37a9481893b2be0da2ece40f`.
- **Run critic:** `pseudoword-v3-critic`. Run id `93c51a94849a49f6883d7771950378ce`.
- **Persekitaran:** classical, `cpu_gpu_simulator`. Tiada THRML, Torx atau hardware.
- **Label:** [Ukur] = diukur dalam run ini; [Lean] = kernel-checked; [Inferens] = tafsiran critic.

## 1. Apa yang dijalankan

| Skrip (scratch, dilog sebagai artifact) | Data | Tujuan |
|---|---|---|
| `v3_diagnostics.py` | PW-TRAIN fit, PW-EVAL skor (sama seperti spesifikasi beku) | Mereproduksi gelung validasi beku dengan urutan RNG yang sama, kemudian menambah diagnostik |
| `candidate_controls_pwtrain_inner.py` | **PW-TRAIN sahaja** (artikel genap untuk fit, ganjil untuk skor); array PW-EVAL tidak dimuat | Meninjau kawalan alternatif tanpa memilih kaedah berdasarkan PW-EVAL |
| `PseudowordV3Critic.lean` | — | Tiga claim terhingga (C1–C3) |

**Arahan:**
```
.venv/Scripts/python <scratch>/s4critic/v3_diagnostics.py
.venv/Scripts/python <scratch>/s4critic/candidate_controls_pwtrain_inner.py
cd theory && lake env lean <scratch>/s4critic/PseudowordV3Critic.lean      # exit 0
```

**[Ukur] Reproduksi.** `auc_mssg` dan `auc_ctx_cos` bagi semua 52 target yang dimasukkan sepadan dengan `results.json` beku dalam toleransi 1e-12. Diagnostik di bawah dikira atas centroid k-means yang **sama persis** dengan run beku.

**Amaran label.** Dua skor menggunakan label asal PW-TRAIN, jadi ia **diagnostik maklumat oracle** dan bukan kawalan positif:
- `truecentroid`: centroid asal sebenar daripada PW-TRAIN, softmax(10·cos);
- `probe`: logistic regression daripada context vector kepada asal, fit pada PW-TRAIN.

Ia hanya menganggarkan berapa banyak maklumat asal yang dibawa oleh representasi. Kedua-duanya memberi ≈ .5 pada kawalan label rawak (.49–.51), jadi tiada kebocoran label.

## 2. Keputusan diagnostik (purata makro, pasangan rawak)

| Ukuran | 50:50 | 70:30 | 90:10 |
|---|---:|---:|---:|
| Prevalens sebenar PW-TRAIN | .52 | .69 | .87 |
| **Saiz cluster besar k-means (PW-TRAIN)** | **.57** | **.60** | **.58** |
| ARI k-means ↔ asal (PW-TRAIN) | .143 | .052 | .013 |
| k-means bermula **pada pemisahan sebenar** → saiz cluster besar | .56 | .61 | .57 |
| k-means bermula pada pemisahan sebenar → ARI | .193 | .112 | .025 |
| Objektif spherical k-means: pemisahan sebenar / k-means | .629 / .636 | .627 / .638 | .631 / .641 |
| cos antara centroid sebenar / centroid k-means | .904 / .788 | .904 / .775 | .887 / .808 |
| Purata cos occurrence ke centroid asal sendiri | .61–.63 | .61–.62 | .61–.62 |
| MSSG beku (κ = 10) | .584 | .524 | .507 |
| MSSG κ = 1 / 3 / 30 / keras | .577 / .578 / .587 / .549 | .521 / .522 / .520 / .516 | .507 / .507 / .501 / .498 |
| MSSG, 20 seed k-means++ lain: min (sd) / restart objektif terbaik | .577 (.022) / .590 | .521 (.016) / .524 | .514 (.016) / .511 |
| `ctx_cos` | .549 | .555 | .581 |
| *Oracle-info:* `truecentroid` | .622 | .619 | .654 |
| *Oracle-info:* `probe` pasangan (seimbang kelas) | .643 (.643) | .674 (.647) | .740 (.688) |
| *Oracle-info:* `probe` AUC occurrence tunggal | .800 | .789 | .833 |

**Penguraian AUC mengikut jenis pasangan sama-asal.** Pasangan baharu merentas artikel, RNG berasingan. `aa` = majoriti–majoriti, `bb` = minoriti–minoriti; kedua-duanya dibanding dengan `ab`. `w_aa` ialah bahagian `aa` dalam pasangan sama-asal.

| Skor | 50:50 aa / bb | 70:30 aa / bb | 90:10 aa / bb | `w_aa` | Ramalan campuran vs AUC beku |
|---|---|---|---|---|---|
| MSSG | .602 / .570 | .520 / .579 | **.512** / .598 | .56 / .86 / .98 | .588/.584; .531/.524; .513/.507 |
| `ctx_cos` | .525 / .558 | .547 / .551 | .584 / .555 | | .540/.549; .548/.555; .584/.581 |
| `truecentroid` | .622 / .612 | .619 / .594 | .668 / .632 | | |

**Korelasi Pearson merentas 29 target rawak.** AUC MSSG berbanding prevalens: −.51. AUC `probe` berbanding prevalens: +.40.

**Peninjauan PW-TRAIN sahaja (tidak sah sebagai keputusan).** Nilai ialah AUC pasangan pada 50:50 / 70:30 / 90:10.

| Kawalan | 50:50 | 70:30 | 90:10 | Nota |
|---|---:|---:|---:|---|
| k-means K = 2 | .549 | .539 | .552 | |
| k-means K = 5 | .548 | .549 | .573 | |
| k-means K = 10 | .553 | .539 | .569 | |
| GMM-2 spherical | .535 | .516 | .446 | Berat minimum .21–.27 |
| GMM-2 diag | .538 | .496 | .431 | Berat minimum .18–.23 |
| `truecentroid` (oracle-info) | .618 | .630 | .681 | |

Tiada kaedah tanpa label yang menghampiri siling oracle-info. GMM dengan berat bebas lebih teruk, kerana ia memisahkan paksi lain.

## 3. Soalan 1: kritik eksperimen

**Punca yang diuji dan ditolak:**

| Calon punca | Bukti | Keputusan |
|---|---|---|
| AUC / tie / pensampelan pasangan | V1 lulus. [Lean] C1: AUC oracle = 1 bagi sebarang saiz kelas. Kawalan rawak ≈ .5 untuk semua skor, termasuk `probe` | Bukan punca |
| Reka bentuk null | Null tertumpu .499–.501, q97.5 ≈ .513. Permutasi dalam target mengekalkan kiraan label | Bukan punca |
| Sokongan | Semua 29 target rawak yang dimasukkan mempunyai ≥ 93 occurrence minoriti dalam PW-EVAL. Hanya `federer/held` dikecualikan (0 occurrence majoriti) | Bukan punca |
| Artikel | Pasangan merentas artikel. Kawalan label rawak memberi ≈ .5 | Tiada bukti kebocoran |
| κ = 10 | κ ∈ {1, 3, 30, ∞} memberi .498–.522 pada 70:30 dan 90:10 | Bukan punca |
| Seeding / iterasi | 20 seed: sd .016–.022, dan restart objektif terbaik tidak membantu. **Bermula pada pemisahan sebenar pun, Lloyd hanyut ke pemisahan hampir seimbang** | Bukan punca |
| Vector PPMI terlalu lemah | `probe` mencapai .64–.74 pada pasangan dan .79–.83 pada occurrence tunggal, dan ia **paling tinggi pada 90:10** | Bukan punca utama; isyaratnya sederhana tetapi ada |
| Kolokasi (`united/states`) / cue gabungan digugurkan | Hanya menyentuh pasangan sukar, yang deskriptif dan tiada dalam V3 | Tidak relevan kepada V3 |

**[Ukur] Punca yang disokong ialah objektif clustering itu sendiri.**
- Spherical k-means K = 2 memberi cluster besar .57–.60 **tanpa mengira** prevalens sebenar (.52 hingga .87).
- Objektif pemisahan asal sebenar (.627–.631) **lebih rendah** daripada objektif pemisahan k-means (.636–.641). Maka pemisahan asal bukan penyelesaian terbaik objektif itu, dan k-means betul kerana tidak memilihnya.
- Occurrence tersebar luas: cos ke centroid sendiri ≈ .62, manakala cos antara centroid asal ≈ .90. Asal ialah arah **kecil** dalam awan konteks. k-means menemui paksi lain yang lebih dominan (cos centroid ≈ .79) dan hampir seimbang.

**[Ukur + Lean] Interaksi dengan reka bentuk AUC.**
- Pada 90:10, 98% pasangan sama-asal ialah `aa` (`w_aa` = .98). [Lean] C2: AUC seimbang berada dalam 1/82 daripada AUC `aa`.
- MSSG memotong majoriti kepada dua, jadi `aa` jatuh ke .512. Sebaliknya `bb` masih .598, kerana minoriti agak tertumpu dalam satu cluster.
- Ramalan campuran sepadan dengan AUC beku dalam ±.01 dalam semua strata.

**[Inferens] Kesimpulan kritik eksperimen.**
- V3 gagal kerana **kelemahan sebenar kawalan positif**, bukan kesilapan ukuran.
- K = 2 tanpa label tidak menemui pembahagian asal yang condong apabila arah asal bukan paksi varians dominan.
- AUC seimbang pada kecondongan hampir sepenuhnya mengukur "kekalkan majoriti bersama". Ini sifat yang diingini bagi model sense, tetapi recall minoriti tidak kelihatan dalam AUC itu.
- **Had kebolehtafsiran.**
  - Strata dikelirukan dengan jenis perkataan: dalam 90:10 rawak, 10/10 ahli majoriti ialah kata fungsi atau kata kerap (has, have, its, been, who, also…).
  - n = 9–10 target bagi setiap strata.
  - Kegagalan 70:30 ialah hampir lulus (had bawah −.005), tetapi kegagalan 90:10 jelas (.507, CI [−.014, .032]).
  - Peninjauan PW-TRAIN memberi k-means K = 2 .552 pada 90:10, jadi saiz kesan k-means pada strata condong tidak stabil dan kecil, bukan sifar yang pasti.

## 4. Soalan 2: adakah ujian AUC masih sah, dan kenapa `ctx_cos` naik

**[Ukur] Instrumen AUC sah untuk apa yang ia ukur.** V1 dan V2 lulus, null tertumpu .50, dan kawalan memberi .5 untuk setiap skor termasuk `probe` yang berlabel.

**[Lean] Claim yang kernel-checked.** Fail: `PseudowordV3Critic.lean` (scratch, dilog sebagai artifact; tidak ditambah kepada `theory/`).
- **Persekitaran:** Lean 4.36.0 (commit `611c117`), Mathlib `fc4f59e5`, `import WordEnergy.Boltzmann`.
- **Arahan:** `lake env lean` daripada `theory/` → exit 0.
- **Semakan:** 7 teorem, tiada `sorry`. `#print axioms` bagi setiap satu memberi `propext`, `Classical.choice` dan `Quot.sound` sahaja.

| Teorem | Kandungan |
|---|---|
| `oracle_auc_one` | Jika setiap skor sama > setiap skor beza, pengangka Mann–Whitney = \|S\|·\|D\|, iaitu AUC = 1 bagi sebarang prevalens (C1) |
| `mw_union` | Pengangka Mann–Whitney adalah aditif atas kesatuan terpisah set pasangan sama (C2) |
| `mixture_close` | `\|w A₁ + (1−w) A₂ − A₁\| ≤ 1 − w` bagi AUC dalam [0, 1] (C2) |
| `wMaj_mono`, `wMaj_ge` | `w(p) = p²/(p² + (1−p)²)` menaik pada [½, 1], dan `w ≥ 81/82` apabila p ≥ .9 (C2) |
| `merged_sse`, `true_sse`, `split_majority_better` | Fixture 1-D (C3): majoriti m titik di −1 dan m titik di +1, minoriti k titik di d. Pemisahan sebenar SSE = 2m. Pemisahan {−1} \| {+1 ∪ minoriti} SSE = mk(d−1)²/(m+k), iaitu < 2m apabila k(d−1)² < 2(m+k). Contoh: m = 45, k = 10, d = 3 |

**Skop Lean.**
- C2 ialah identiti campuran tepat. Hubungannya dengan `sample_pairs` beku (pasangan seragam, jadi komposisi ≈ `w_aa` secara jangkaan) ialah langkah kebarangkalian yang **tidak** diformalkan. Ia disemak secara numerik: ramalan campuran ±.01.
- C3 ialah k-means Euclidean 1-D. Ia **bukan** bukti untuk spherical k-means 50-d. Ia hanya contoh balas yang tepat kepada andaian "K = 2 akan memisahkan minoriti". Analog empirik ialah objektif sebenar < objektif k-means dalam jadual §2.
- Lean tidak menyemak data, pensampelan atau kod Python.

**[Inferens + Ukur] Kenapa `ctx_cos` naik dengan kecondongan.**
- Mengikut C2, `ctx_cos` ≈ `w_aa`·AUC_aa + (1 − `w_aa`)·AUC_bb. Ramalan .540 / .548 / .584 sepadan dengan beku .549 / .555 / .581.
- Kenaikan datang daripada AUC_aa `ctx_cos` (.525 → .547 → .584). Pada 90:10, majoriti hampir selalu kata fungsi, dan konteks kata fungsi lebih serupa sesama sendiri berbanding dengan konteks kata kandungan. Ini dikelirukan dengan identiti pasangan, bukan kesan prevalens sejati.
- Instrumen sendiri tidak berubah dengan prevalens (C1). Namun, bagi skor bukan oracle, AUC seimbang ialah campuran berpemberat prevalens atas jenis pasangan, jadi ia **boleh** berubah dengan prevalens walaupun keupayaan aa/bb tetap.

## 5. Soalan 3: tahap hipotesis

- **[Inferens] Hipotesis yang dibuat secara tersirat:** "kawalan positif tanpa label gaya MSSG akan mengatasi null dalam semua strata". Hipotesis ini **ditolak** pada skala ini. Maksudnya, kebolehan ujian mengesan pemisahan asal condong **oleh pembelajar tanpa label** belum ditunjukkan.
- **[Ukur] Ujian AUC ada kuasa.** Maklumat asal wujud dalam representasi (siling oracle-info .62–.74), dan kawalan 50:50 lulus. Ujian ini **sensitif**, dan ia sah sebagai instrumen.
- **Untuk Du-f (A).**
  - **[Inferens]** Ramalan beku Du-f (cerun bias ≈ 0, W) tidak menggunakan AUC pseudoword. Jadi kegagalan V3 tidak menghalang Du-f secara logik.
  - Pelan §7.4 meletakkan langkah 3 sebelum langkah 4. Melangkau syarat urutan itu ialah keputusan pengguna.
- **Untuk B.**
  - **[Inferens]** Sebarang dakwaan "B memisahkan sense" pada kecondongan belum boleh ditafsir dengan kawalan ini.
  - Ada amaran ramalan: model K = 2 simetri (prior seragam) yang dilatih tanpa label mungkin mewarisi bias yang sama, iaitu memotong majoriti. Ini selaras dengan AdaGram (#5), yang memerlukan prior DP dan init satu sense, dan Arora (#7), yang menunjukkan sense minoriti tertimbus.
  - B patut dilaporkan dengan AUC_aa dan AUC_bb berasingan, berbanding lantai K = 1, kawalan K = 2 k-means dan siling `probe`.
- **Bukti yang akan mengubah kesimpulan:**
  1. Kawalan tanpa label yang dipradaftar (contohnya pertumbuhan sense gaya AdaGram, atau prior berat tidak seimbang) mengatasi null pada 70:30 dan 90:10 di fixture baharu;
  2. ulangan dengan pasangan baharu menunjukkan kegagalan 70:30 hanyalah varians.
- **Hipotesis bersaing terkecil:** asal ialah arah varians kecil dalam ruang purata-konteks PPMI-SVD. Objektif K = 2 tanpa label mengunci paksi lain yang hampir seimbang (sintaksis atau topik) tanpa mengira prevalens. Diagnostik yang boleh menyemaknya: pecahan varians sepanjang `T₁ − T₀` berbanding PC pertama occurrence setiap target.

## 6. Satu tindakan seterusnya (bounded)

**Baiki ukuran (repair the measurement) dengan spesifikasi baharu V3b yang dipradaftar.** Ia tidak mengubah status V3 (kekal GAGAL) dan tidak mengubah skrip beku.

1. **Fixture baharu.** Pasangan rawak dicabut semula dengan seed baharu daripada 540 artikel fit yang sama, dengan pemisahan PW-TRAIN/PW-EVAL baharu. Sebabnya: PW-EVAL semasa sudah dilihat oleh critic ini.
2. **Laporan.** Laporkan AUC seimbang **serta** AUC_aa dan AUC_bb setiap strata, termasuk recall minoriti seperti yang diminta pelan §4.
3. **Siling.** Tambah `probe` PW-TRAIN sebagai siling oracle-info yang dilabel, dan nisbah kepekaan `(control − null)/(probe − null)` sebagai **deskriptif**.
4. **Kriteria lulus V3b dibekukan sebelum dijalankan.**
   - Kawalan K = 2 mesti mengatasi null pada 50:50.
   - Bagi strata condong, AUC_bb > null dilapor sebagai bukti kepekaan minoriti.
   - Tiada strata dikeluarkan secara senyap.

Du-f boleh diteruskan secara berasingan jika pengguna menerima bahawa ramalannya tidak bergantung pada AUC pseudoword.

## Penjelasan ringkas

Kita menggabungkan dua perkataan sebenar menjadi satu perkataan rekaan, kemudian menguji sama ada sesuatu kaedah dapat meneka perkataan asal setiap kemunculan daripada konteksnya. Alat ukur AUC itu sendiri betul: jawapan sempurna mendapat 1, tekaan buta mendapat .5, dan label rawak mendapat .5. Kawalan positif, iaitu k-means dengan dua kumpulan, hanya berjaya apabila kedua-dua perkataan asal sama kerap. Apabila satu perkataan 90% dan satu lagi 10%, k-means masih memotong data kepada dua bahagian yang hampir sama besar, jadi ia memotong perkataan majoriti kepada dua. Ini bukan masalah seed, suhu softmax atau vector yang terlalu lemah: probe berlabel menunjukkan maklumat asal memang ada, dan k-means yang dimulakan pada jawapan sebenar pun lari dari jawapan itu. Kita juga membuktikan dalam Lean bahawa pada 90:10, skor AUC hampir sepenuhnya ditentukan oleh pasangan perkataan majoriti, jadi prestasi perkataan minoriti tidak kelihatan. Langkah seterusnya ialah spesifikasi baharu yang melaporkan prestasi majoriti dan minoriti secara berasingan, pada pasangan perkataan baharu.

## Artifact

Run MLflow `pseudoword-v3-critic` (`93c51a94849a49f6883d7771950378ce`) dalam eksperimen `word-energy-sense-mechanism-gate`. Ia mengandungi:
- nota ini;
- `v3_diagnostics.py` / `.json` / `.log`;
- `candidate_controls_pwtrain_inner.py` / `.json` / `.log`;
- `PseudowordV3Critic.lean` dan `lean_check.log`.
