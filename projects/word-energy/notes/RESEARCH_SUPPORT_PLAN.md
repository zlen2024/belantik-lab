# Research Support Plan v2: supaya penyelidikan Word Energy tidak tersekat

22 November 2026. **v2** dikemas kini selepas membaca penuh 13 rujukan ([LITERATURE_READING_NOTES.md](LITERATURE_READING_NOTES.md)). v1 ada dalam commit `6ea5f62`. Ini rancangan **proses** untuk memutuskan eksperimen seterusnya. Ia bukan eksperimen, dan belum dibekukan. Kritik bebas daripada Astra (GPT-6.2, prompt dalam [ASTRA_LITERATURE_PROMPT.md](ASTRA_LITERATURE_PROMPT.md)) akan dibandingkan apabila tiba.

---

## Bahagian I: kritik terhadap v1

| # | Masalah dalam v1 | Bukti daripada bacaan | Pembetulan dalam v2 |
|---|---|---|---|
| K1 | Tiada langkah untuk mengaudit **apa yang dikodkan oleh optimum objective**. Kita terus melatih | Levy & Goldberg #13: optimum softmax `p(w|ctx)` mengandungi `log p(w)`. Ini meramalkan frequency hijack (cerun .75, diukur .68–.76) sebelum sebarang latihan | Rung baharu **R1a: audit objective** |
| K2 | Kawalan positif yang dicadangkan, baseline gaya MSSG, sendiri **belum disahkan** | Dubossarsky #11: keuntungan MSSG/Li & Jurafsky muncul juga dengan sense **rawak** | Kawalan positif utama ditukar kepada **pseudoword** (Arora #7, Dubossarsky #11), iaitu jawapan diketahui pada teks sebenar. MSSG/AdaGram hanya pembanding sekunder |
| K3 | "Selektiviti melalui bilangan synset WordNet" lemah | Synset WordNet sangat halus dan taburannya condong (McCarthy #8). Pseudoword memberi kebenaran-dasar yang bersih | Pseudoword menggantikan proksi WordNet |
| K4 | v1 tidak mengesan bahawa **statistik G2 sendiri cacat secara struktur** | Bagi dua sense, P(pasangan sense-sama) = 1 − 2p(1−p) ≥ ½. Simulasi model sempurna: median TV ≈ .12 pada p = .7 dan 0 pada p = .9 (nota #8) | Mana-mana statistik gate mesti melalui **pengesahan tugas** (R4a) sebelum dipakai |
| K5 | Ambang tetap (≥ .10) tanpa null | `S_init` ≈ .15 lulus (Dubossarsky #11: artifak pensampelan) | Ambang dikalibrasi terhadap **null konteks dikocok**, bukan nombor tetap |
| K6 | Hanya baseline unigram. Tiada tangga model ringkas | Bowman #9 (decoder tanpa input ≈ unigram); Levy & Goldberg #13 (PMI/SVD setanding SGNS) | Tangga baseline: unigram → PMI/co-occurrence → vector setara parameter → model kita |
| K7 | Tiada tafsiran pra-daftar untuk hasil "runtuh" | Bowman #9: laten diabaikan apabila saluran murah wujud. A boleh menyebabkan λ benar-benar runtuh | Templat pradaftar mesti menyenaraikan semua hasil, termasuk runtuh |
| K8 | "≥ 3 paper analog" tanpa syarat teks penuh | Kita hampir membina pelan atas abstrak sahaja. Banyak butiran kritikal hanya ada dalam teks penuh, contohnya Eq. 8 Levy & Goldberg dan Tab. 3 Dubossarsky | Teks penuh wajib, dengan nota [P]/[T] dan lokasi, sebelum rujukan menyokong reka bentuk |
| K9 | "Lean untuk setiap claim" terlalu berat | — | Lean hanya untuk claim yang **menentukan keputusan** (R1b) |
| K10 | Tiada semakan sama ada kejayaan Stage 1 bergantung pada sense yang seimbang | K4 | Semak keseimbangan sense dalam generator v2 dan uji varian condong (R3) |
| K11 | Had skala tidak dinyatakan | Mikolov #12 (6B berbanding 33B token memberi 66% berbanding 72%) | Setiap kesimpulan menyatakan skala (200k window) |
| K12 | "Maks 3 arm bagi setiap hipotesis" tanpa definisi | — | Definisi diberi dalam §6. Pembaikan pengukuran tidak dikira |

---

## Bahagian II: pelan v2

### 1. Peraturan "tersekat" (pencetus wajib)

Tersekat diisytiharkan apabila salah satu berlaku:
- **(a)** Dua arm dipradaftar berturut-turut, bagi soalan mekanisme yang sama, tidak lulus.
- **(b)** Keputusan "ambiguous" selepas lelaran pemboleh ubah tunggal.
- **(c)** Baseline ringkas terus menang tanpa sebab yang dijangka.
- **(d)** Gate lulus dengan parameter rawak atau null.

Apabila tersekat:
1. Berhenti melaras.
2. Jalankan critic dengan Lean ke atas claim mekanisme (AGENT.md).
3. Baca **teks penuh** ≥ 3 kerja analog dan tulis nota [P]/[T] berserta lokasi.
4. Beri laporan bahasa mudah dengan 2–3 pilihan. **Pengguna memilih.**
5. Pradaftar eksperimen seterusnya.

### 2. Tangga bukti v2 (setiap rung mesti lulus sebelum rung seterusnya)

| Rung | Soalan | Wajib untuk projek ini |
|---|---|---|
| **R0 Literatur** | Siapa pernah menyelesaikan masalah analog, dan dengan mekanisme apa? | Teks penuh; nota [P]/[T]; jadual perangkap (sintesis §A) |
| **R1a Audit objective** | Pada optimum, apa yang dikodkan oleh objective? Adakah ia memberi ganjaran untuk anjakan sense? | Terbitkan optimum, contohnya `log p(w|ctx)` berbanding PMI. Ramal kuantiti yang akan "merampas" kapasiti |
| **R1b Matematik penentu** | Bila mekanisme boleh dan tidak boleh beralih? Adakah statistik gate mengukur perkara yang betul? | Lean hanya bagi claim yang menentukan keputusan |
| **R2 Fixture tepat** | Pada model kecil yang boleh dienumerasi, adakah ramalan R1 berlaku? | 2 perkataan × 2 sense, dengan kekerapan dan kecondongan dikawal |
| **R3 Synthetic** | Generator dengan sense ditanam, kawalan monosemi | **Juga** varian sense condong (p = .7, .9) |
| **R4a Pengesahan tugas** | Adakah statistik gate membezakan polisemi sebenar daripada monosemi pada teks sebenar? | Pseudoword WikiText (pasangan rawak dan sedar-semantik), posterior "oracle", null dikocok. Statistik lulus hanya jika ia memisahkan pseudoword daripada perkataan biasa **dan** ≈ null pada kawalan |
| **R4b Model pada teks sebenar** | Adakah model mengatasi semua baseline dan null pada statistik yang disahkan? | §3 (baseline dan kawalan wajib) |
| **R5 Label (SemCor)** | Sekali sahaja, dengan keputusan pengguna | Balanced accuracy (MFS = .5 dinetralkan); 70 fail outer kekal tertutup |

### 3. Baseline dan kawalan wajib (setiap run teks sebenar)

1. **Tangga baseline:** unigram (5.827 pada TRAIN), kemudian PMI/co-occurrence, kemudian vector setara parameter (V1u = 42-d), kemudian model kita.
2. **Pecahan gain:** kekerapan / medan purata / khusus-window (kaedah critic 2).
3. **Null:** konteks dikocok antara window target yang berbeza. Ambang diukur relatif kepada null, dengan bootstrap.
4. **Kawalan positif:** pseudoword dengan nisbah sense diketahui, termasuk nisbah condong.
5. **Laporan skala:** bilangan window dan artikel, dan amaran ekstrapolasi.

### 4. Syarat statistik gate

- Sudah disahkan pada R4a.
- **Tahan kecondongan sense.** Contoh calon yang perlu diuji, bukan dipilih sekarang: kuantil tinggi TV pasangan, TV antara dua cluster posterior, atau maklumat bersama antara posterior dan label pseudoword.
- Dibandingkan dengan null, bukan ambang mutlak.
- Bebas daripada parameter rawak, iaitu `S` pada init mesti ≈ null.

### 5. Templat pradaftar (setiap eksperimen)

- Hipotesis dan **satu** pemboleh ubah.
- Ramalan bagi **setiap** hasil: lulus, gagal, ambigu, dan **runtuh** (contohnya λ → kecil).
- Data, seed, bajet dan peraturan berhenti.
- Baseline dan kawalan (§3).
- Apa yang **tidak** boleh disimpulkan.

### 6. Bajet dan disiplin

- **Hipotesis mekanisme** = satu dakwaan sebab-akibat, contohnya "frequency hijack menghalang anjakan".
- Maksimum 3 arm bagi setiap hipotesis. Pembaikan pengukuran atau kawalan yang dinyatakan tidak dikira.
- Satu pemboleh ubah bagi setiap arm. Pradaftar dan commit sebelum dijalankan. MLflow ialah sistem rekod.
- Lean hanya untuk claim penentu (R1b). Claim lain dinyatakan dengan status bukti.

### 7. Langkah seterusnya (dicadangkan, menunggu keputusan pengguna)

1. **R1 (murah, tanpa latihan):**
   - Formalkan dan semak dengan Lean dua claim: (i) optimum softmax = log kebarangkalian bersyarat, yang menerangkan cerun `(1 − a)`; (ii) bound median G2 bagi dua sense.
   - Semak keseimbangan sense dalam generator v2 Stage 1.
2. **R4a: bina set data pseudoword** daripada artikel fit sahaja, dengan pasangan rawak dan sedar-semantik serta nisbah berbeza.
   - Sahkan calon statistik gate menggunakan posterior oracle dan null dikocok.
   - SemCor kekal tertutup.
3. **A (Du-f)** dipradaftar dengan statistik yang disahkan, null, pseudoword, baseline unigram/PMI/V1u, dan tafsiran "runtuh".
4. **B (sense eksplisit, arah sense → konteks, prior DP/Dirichlet, pakej kekerapan word2vec)** melalui R0–R3 dahulu.
5. Banding dengan laporan Astra apabila tiba, dan kemas kini pelan sekali lagi sebelum membekukannya.

**Had pelan:**
- Semua bukti setakat ini ialah simulasi CPU klasik.
- Tiada THRML, Torx atau hardware.
- Rujukan dibaca daripada ekstrak teks PDF. Sebahagian jadual sukar dibaca dan ditanda [?] dalam nota.
