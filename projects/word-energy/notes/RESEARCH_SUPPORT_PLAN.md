# Research Support Plan: supaya penyelidikan Word Energy tidak tersekat

22 November 2026. Draf, untuk dibincang dengan pengguna. Ini rancangan **proses**: bagaimana kita memutuskan eksperimen seterusnya. Ia bukan eksperimen baharu.

## 0. Mengapa rancangan ini perlu

Pada teks semula jadi, kita sudah tiga kali mengubah satu perkara kecil dan menjalankan semula (C/D, kemudian Du), dan masih tidak lulus. Setiap lelaran kecil menyelesaikan sebahagian masalah tetapi mendedahkan masalah seterusnya. Itulah tanda **tersekat**: kita membaiki gejala tanpa memahami punca.

Tiga perkara yang kita tidak buat awal-awal:

1. **Rujukan literatur sebelum reka bentuk.** Masalah "satu code per perkataan mencampurkan sense" dan "model mengabaikan konteks" sudah dikaji sejak 2010 ([LITERATURE_POLYSEMY_AND_TYING.md](LITERATURE_POLYSEMY_AND_TYING.md)).
2. **Kawalan positif pada teks sebenar.** Kita tidak pernah menunjukkan bahawa **mana-mana** model boleh lulus G2 secara bermakna pada WikiText. Tanpa kawalan positif, gagal tidak memberitahu sama ada mekanisme kita salah atau ujian kita mustahil.
3. **Kawalan negatif untuk G2.** Parameter init yang belum dilatih sudah lulus G2 (`S` ≈ .15). Ini persis amaran Dubossarsky et al. 2018 tentang penugasan rawak.

## 1. Peraturan "tersekat" (pencetus wajib)

Status **tersekat** diisytiharkan apabila salah satu berlaku:

- **(a)** Dua arm dipradaftar berturut-turut, bagi soalan mekanisme yang sama, tidak lulus.
- **(b)** Satu keputusan "ambiguous" muncul selepas lelaran pemboleh ubah tunggal.
- **(c)** Baseline ringkas (vector) terus mengatasi model kita pada metrik yang sama tanpa sebab yang dijangka.

Apabila tersekat:

1. **Berhenti mengubah hiperparameter atau arm.** Jangan buat lelaran ketiga yang serupa.
2. **Semakan punca:** jalankan critic dengan Lean ke atas claim mekanisme (AGENT.md).
3. **Semakan literatur:** cari sekurang-kurangnya tiga kerja yang menghadapi masalah analog. Rekod mekanisme penyelesaian mereka, dan bezakan dakwaan pengarang daripada tafsiran kita. Baca teks penuh dengan `paper-reader` sebelum sesuatu rujukan menyokong keputusan reka bentuk.
4. **Laporan bahasa mudah kepada pengguna:** apa yang tersekat, mengapa, dan 2–3 pilihan. Pengguna memilih arah.
5. Hanya selepas itu, pradaftar eksperimen baharu.

## 2. Tangga bukti untuk setiap hipotesis mekanisme baharu

Ini disesuaikan daripada tangga verifikasi `ebm-training`. Setiap rung mesti lulus sebelum rung seterusnya:

| Rung | Soalan | Contoh bagi projek ini |
|---|---|---|
| R0 Literatur | Siapa pernah menyelesaikan masalah analog, dan dengan mekanisme apa? | MSSG, AdaGram, Word2GM (pemboleh ubah sense eksplisit); Bowman 2016 (collapse) |
| R1 Matematik | Bilakah mekanisme ini secara prinsip **boleh** memberi anjakan, dan bilakah **tidak boleh**? | Lean: bila state dominan dalam semua window, point mass optimum |
| R2 Fixture tepat | Pada model kecil yang boleh dienumerasi, adakah anjakan muncul seperti yang diramalkan? | 2 perkataan, 2 sense, cue jelas |
| R3 Synthetic | Generator dengan sense yang ditanam, kawalan monosemi | planted-polysemy v2 (sudah ada) |
| R4 Teks sebenar + kawalan | Kawalan positif, kawalan negatif, baseline setara parameter | lihat §3 |
| R5 Label (SemCor) | Hanya selepas R4 lulus, dan dengan keputusan pengguna | evaluator sekali sahaja |

Stage 1 kita melangkau R0 dan R1 untuk teks sebenar. Stage 2 pula tiada kawalan R4.

## 3. Reka bentuk gate teks sebenar yang lebih kuat (cadangan, belum dibekukan)

- **Kawalan negatif:**
  - `S_init`, iaitu parameter belum dilatih;
  - konteks dikocok, iaitu cue diambil secara rawak daripada window perkataan lain;
  - penugasan sense rawak (gaya Dubossarsky).
- **Kawalan positif:** model yang diketahui memisahkan sense, contohnya baseline gaya MSSG (clustering konteks + vector per sense), dijalankan pada window yang sama. Jika kawalan positif pun tidak lulus, ujian kita yang perlu dibaiki, bukan model.
- **Selektiviti tanpa SemCor:** bandingkan `S` pada perkataan yang mempunyai banyak sense dalam leksikon luaran (contohnya bilangan synset WordNet) dengan perkataan monosemi. Ini bukan label korpus, jadi SemCor kekal tertutup. Kesahihannya perlu dibincangkan dahulu.
- **Kriteria:** model mesti mengatasi `S_init` **dan** kawalan dikocok, dengan selektiviti polisemi > monosemi. Bukan sekadar ≥ .10.
- **Baseline setara parameter:** sentiasa ada (V1u = 42 dimensi), mengikut Li & Jurafsky 2015.

## 4. Bajet dan disiplin

- Maksimum **3 arm bagi setiap hipotesis mekanisme**. Selepas itu peraturan tersekat terpakai.
- Satu pemboleh ubah bagi setiap arm. Pradaftar dahulu, commit, kemudian jalankan.
- Setiap claim matematik yang menjadi asas keputusan direkod sebagai claim card. Claim itu dibuktikan dengan Lean, atau dinyatakan mengapa ia tidak boleh dibuktikan.
- MLflow kekal sistem rekod. Setiap critic dan keputusan pengguna direkod sebagai run atau nota.
- Ringkasan bahasa mudah kepada pengguna dibuat pada setiap titik keputusan.

## 5. Pengajaran daripada critic punca Du (wajib mulai sekarang)

Critic `b6ac455adb4a47c98966002b750a6fe0` mendapati tiga perkara.

1. **Tiada baseline unigram.** Model yang hanya mengetahui kekerapan perkataan memberi loss 5.827.
   - Du (5.80–5.82) hampir sama dengan unigram.
   - D (6.3) lebih **teruk** daripada unigram.
   - Kita tidak nampak perkara ini kerana kita hanya membandingkan arm sesama sendiri.
   - **Peraturan baharu:** setiap eksperimen teks sebenar melaporkan baseline unigram dan pecahan gain, iaitu kekerapan, medan purata dan khusus-window.
2. **Frequency hijack.** Prior kekerapan yang lemah memaksa saluran konteks mempelajari kekerapan. Lihat §4 nota literatur: word2vec mengelakkan ini melalui negative unigram^(3/4) dan struktur PMI.
   - **Peraturan baharu:** sebelum menguji mekanisme konteks, pastikan isyarat yang lebih mudah (kekerapan) diserap oleh komponen tersendiri.
3. **`S_init` ialah hingar, bukan rujukan.** Gerakan posterior oleh parameter rawak bukan kepekaan konteks.
   - **Peraturan baharu:** null gate ialah konteks dikocok (shuffled-context), bukan parameter init.

**Bukti Lean** (`theory/SenseGateRootCause.lean`, kernel-checked, tiada `sorry`, axiom standard):
- Bila satu state dominan dalam semua window, point mass optimum.
- Optimum dengan dua state memerlukan window yang bersilang.
- Point mass optimum **jika dan hanya jika** setiap nisbah mesej purata ≤ 1.
- Data menunjukkan syarat dominan tidak berlaku (0% target). Jadi Lean **menolak** penjelasan "sense dominan", dan punca sebenar ialah frequency hijack.
- Skop: numerator sahaja, dengan parameter lain beku. Ia tidak meliputi dinamik latihan.

## 6. Pilihan arah (keputusan pengguna)

| Pilihan | Apa | Kos | Apa yang kita belajar |
|---|---|---|---|
| **A. Du-f** (cadangan critic) | Sama dengan Du, kecuali prior penuh 1.0·log(count+1). Lapor baseline unigram, pecahan gain, null konteks dikocok, dan V1u dengan prior yang sama | ~1 jam CPU | Memisahkan "frequency hijack" daripada "had kapasiti star Ising6". Jika gain khusus-window kekal ≈.04 berbanding vector ≈.7, masalahnya kapasiti dan kita ke B atau C. |
| B. Pemboleh ubah sense eksplisit | K sense per perkataan dengan penugasan gaya MSSG/AdaGram, dipetakan ke Ising (p-dit / one-hot) | Besar: R0–R3 dahulu | Mekanisme yang terbukti dalam literatur. Reka bentuk baharu. |
| C. Rekod negative result | Tulis bahawa star Ising6 + ramalan center tidak memberi anjakan sense pada WikiText | Kecil | Menutup cabang ini dengan jujur, kemudian pilih soalan baharu |

**Cadangan:** A dahulu, kerana ia murah dan diagnostik. Ia tidak menukar ambang lama. Ini pembaikan pengukuran atau kawalan yang dinyatakan, bukan lelaran parameter, jadi ia tidak melanggar had 3 arm. Pilihan B atau C ditentukan oleh keputusan A, mengikut peraturan yang dibekukan **sebelum** A dijalankan.
