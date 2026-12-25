# Kritikan 1: graf scalable untuk SGNS

25 Disember 2026. Critic: Claude Opus 5.6. Disemak: [matlamat](W2E_SCALE_GOAL.md), [protokol v2 draf](W2E_SCALE_PROTOCOL.md), `experiments/w2e/sgns_scale_v1/`.

Label: [Ukur-C] = diukur oleh critic, sintetik atau DEV lama sahaja. [Inferens] = tafsiran. TEST, holdout, GATE, PW-EVAL dan SemCor tidak dibuka. Tiada run THRML atau chip dalam semakan ini.

## Ringkasan

1. **Jangan bekukan protokol lagi.** Matematik blok betul, tetapi matching dan prism hanyalah D/c graf kecil yang tidak bersambung. Ujian "scale" pada graf seperti itu lulus secara automatik.
2. **Pusingan 1 menolak ring wheel terlalu awal.** Ia menuntut semua salinan `y` sepakat seperti satu `y`. Tuntutan itu tidak perlu: K terhingga boleh menjadi **model itu sendiri**, dengan setiap wheel membaca `y` tempatan.
3. Reka bentuk itu belajar dengan gradient tepat pada D = 32: gain .0599 (K = .5) dan .0637 (K = 1), lawan Word2Vec .0642. Tau pada K = .5 tidak naik dari D = 16 ke 64. Host tidak menjumlah skor semasa latihan.
4. Latihan daripada sampel **masih belum diuji** bagi mana-mana reka bentuk.

## 1. Adakah kesimpulan Pusingan 1 betul?

**Separuh.** Betul: satu `y` global yang hampir tepat tidak memenuhi G4. Salah: "graf yang lulus mesti membuang spin y".

### Masalah dalam `compare.py`

| # | Tahap | Penemuan | Bukti |
|---|---|---|---|
| R1 | Tinggi | Wheel c = 7, D = 64 sebenarnya D = 63 dengan 9 salinan. Ring ganjil **tidak dua warna**, dan simulasi mengemas kini salinan 0 dan 8 serentak walaupun berjiran. Baris itu gagal G1 dan taunya tidak sah. | `structure(ring_of_y(63,7))`: `two_colour` False |
| R2 | Sederhana | Bagi 2 salinan, simulasi mengira edge ring dua kali, tetapi `ring_exact` dan graf mempunyai satu edge. | K = 1: tepat .585 (satu edge), .599 (dua edge), simulasi .595 |
| R3 | Sederhana | "Simulasi belum sepadan" pada K = 2 dijangka: 1,500 sweep dengan tau ratusan. Nilai tau itu sendiri tidak boleh dipercayai. | `compare_result.json` |
| R4 | Sederhana | Tau diukur pada satu pasangan sahaja, dan tanpa offset −log 5. | `H[0]`, `ring_sim` |
| R5 | Sederhana | `structure` menyemak c = 4, tetapi `consensus` menguji c = 7. | `structures()`, `consensus()` |

### Halangan yang tidak dilaporkan: J tetap

Walaupun `y` sempurna tanpa ring, tau naik dengan D, kerana bukti yang dipegang oleh `s·t` semakin memisahkan dua nilai `y`. Rantai ideal y → (s,t) → y, median 60 pasangan sintetik [Ukur-C]:

| D | J = .5 | J = .5·√(8/D) |
|---|---|---|
| 8 | 1.6 | 1.6 |
| 32 | 5.2 | 1.6 |
| 64 | 14.1 | 1.7 |
| 256 | 423 | 1.8 |

Jadi hub pun gagal G4 pada J tetap. Mengecilkan J ikut 1/√D membuang halangan ini. Ia tidak membuang halangan ring.

### Alternatif terbaik: ring wheel dengan K terhingga, dilatih secara native

- Setiap wheel ada satu spin `y_b`, c = 4 dimensi dan 3 spin pembantu setiap dimensi. Wheel disambung melalui `y_b` dalam ring, coupling K. Bilangan wheel mesti genap.
- Model: P(y₁…y_M) ∝ Π_b R_b^[y_b=+] · e^(f·[y_b=+]) · exp(K Σ y_b y_{b+1}). Loss = −log P(semua y_b = label).
- Gradient blok b = **(P(y_b = +) − label) × (momen_on − momen_off)**. Host hanya mengira kekerapan `y_b` tempatan. Tiada log, sigmoid atau jumlah merentas blok.
- f dipilih supaya P(y_b = +) = 1/6 apabila tiada bukti: −.647 (K = .5), −.285 (K = 1), M = 8.
- D = 64: 336 spin, 528 edge, degree 10, dua warna. Satu wheel c = 4 (21 spin, 32 edge) berjaya disusun pada grid Z1 ideal. **Ring penuh belum disusun.**

Latihan gradient tepat, DEV lama, 600k positif, D = 32, 3 seed, lr terbaik daripada grid kecil [Ukur-C]:

| Lengan | Gain | Nisbah kepada Word2Vec |
|---|---|---|
| Word2Vec (lr .15) | .0642 | 1 |
| matching J = .5 | .0644 | 1.00 |
| matching J = .25 (= .5·√(8/32)) | .0640 | 1.00 |
| ring wheel K = 0 (wheel terputus) | .0535 | .83 |
| ring wheel K = .5 | .0599 | .93 |
| ring wheel K = 1 | .0637 | .99 |

K = 0 → .5 → 1 menaikkan gain. Ini bukti coupling **antara** wheel berguna, sesuatu yang matching tidak boleh tunjukkan.

Pencampuran, simulasi gadget penuh, satu pasangan sintetik setiap D [Ukur-C]:

| K | tau D = 16 | 32 | 64 |
|---|---|---|---|
| .5 | 8.8 | 7.1 | 6.9 |
| 1 | 60 | 56 | 39 |

**K = .5 ialah pilihan pertama.** K = 1 belajar lebih baik tetapi terlalu perlahan. Pada embedding terlatih (300 pasangan), slope P(y_b) merentas pasangan:

| K | warm-up/sampel 16/32 | 64/128 |
|---|---|---|
| .5 | 1.00 ± .06 | .98 ± .03 |
| 1 | .74 ± .15 | .79 ± .08 |

Risiko: pada K = .5 dan 32 sampel, noise P ialah .140, lawan sebaran sebenar .064. Latihan sampel mungkin memerlukan lebih banyak data atau sampel.

Pilihan lain:

- **Pilih hanya sampel yang semua `y_b` sama:** odds kedua-dua sektor sama dengan odds SGNS tepat bagi sebarang K (Lean, bawah). Bahagian sampel yang diterima .42 (K = .5) dan .74 (K = 1) pada M = 8, tetapi ia jatuh secara eksponen dengan M. Berguna sebagai semakan, bukan jalan scale.
- **Tree atau rantai terbuka, parallel tempering:** tidak diuji. Maklumat satu `y` global tetap perlu merentas graf, jadi masa bercampur tidak boleh malar bagi graf degree terhad [Inferens].
- **Host mengambil `y`:** host mengira J·Σ s·t dan membuat satu undian. Tiada bias log, dan tau malar jika J dikecilkan. Tetapi `y` bukan lagi spin, dan host berada dalam setiap sweep.

## 2. Adakah reka bentuk blok jujur?

- **Skor dan gradient prism betul.** Enumeration 2¹⁶ keadaan pada D = 8: skor lawan log-odds joint 2e-13, gradient lawan finite difference 1e-9 [Ukur-C]. Sampel mesti turut membaca `s·s` dan `t·t` untuk k dan m.
- **Matching ialah model klasik yang disampel.** Skornya mempunyai formula tertutup, Σ log(1 + tanh J·tanh h·tanh g). Setiap komponen ialah dua spin. Coupling memang digunakan, kerana J = 0 tidak belajar, tetapi sampling tidak diperlukan.
- **Prism c = 4** hanya 256 keadaan setiap blok, dan juga boleh dikira tepat. Ini tidak salah, tetapi jangan bayangkan kelebihan pengiraan.
- **Rim belum menunjukkan manfaat.** D = 8, seed 0, DEV: prism (16 parameter setiap vektor) .0577, matching D = 8 (8 parameter) .0577, matching D = 16 (16 parameter) .0624, Word2Vec 16 .0631. Rim terlatih tidak kecil (rms .66), tetapi gain tidak naik.
- **Baseline parameter adil** untuk prism lawan Word2Vec 2D. Tambah dua lagi: matching 2D, dan matching D sebagai prism tanpa rim.
- **"Scalable" hanya sah untuk graf spin.** Host masih menjumlah D/c log-ratio setiap pasangan. Ayat yang dibenarkan: "D/c graf kecil bebas, dijumlah oleh CPU". Itu belum memenuhi "satu graf scalable" yang diminta pengguna.

## 3. Estimator untuk σ(jumlah skor blok)

Matching, 32 sampel off dan 32 sampel on, sampel bebas, 40 pasangan [Ukur-C]. Ralat ialah ralat σ(skor):

| D, J | log-purata satu sisi: bias / rms | BAR: bias / rms | sd skor (BAR) |
|---|---|---|---|
| 8, .5 | .0018 / .032 | .0013 / .024 | .17 |
| 32, .5 | .0108 / .076 | .0042 / .058 | .33 |
| 64, .5 | .0230 / .103 | .0059 / .075 | .47 |
| 64, .5·√(8/64) | .0033 / .042 | .0019 / .030 | .17 |

- Pada sampel tetap, varians skor naik ∝ D, dan bias log satu sisi juga naik ∝ D. Prism c = 4 memberi corak yang sama.
- **Syor:** BAR (bridge) setiap blok, guna sampel on dan off yang memang sudah ada, dengan J = .5·√(8/D). Noise skor kemudian malar dengan D.
- Pembetulan delta tertib kedua mengecilkan bias log satu sisi (.0230 → .0044) tetapi bukan rms. Bagi BAR kesannya kecil.
- Guna sampel **bebas** untuk σ dan untuk beza momen. Jika sampel dikongsi, hasil darab itu bias.
- Angka ini menganggap sampel bebas. Ulang dengan THRML pada embedding terlatih.

## 4. Protokol v2

| # | Tahap | Mesti dibaiki |
|---|---|---|
| P1 | **Tinggi** | G4 lulus automatik bagi komponen yang tidak bersambung. Tambah syarat: graf bersambung merentas D, dan coupling antara blok dimatikan (K = 0) mesti lebih teruk pada TEST. Jika matching dikekalkan, namakan ia kawalan. |
| P2 | **Tinggi** | G8 lemah. Word2Vec D = 8 sudah mendapat .0607 daripada .0642 pada D = 32 (95%). Model yang hanya berfungsi seperti D = 8 boleh lulus. Pada DEV baharu, cari dahulu tugas (vocabulary atau data lebih besar) di mana Word2Vec D = 32 jelas lebih baik daripada D = 8, dan syaratkan graf turut mendapat kenaikan itu. |
| P3 | **Tinggi** | Slope G5 menyembunyikan kegagalan. Label menguasai (P − label): pada K = 1 slope pekali 1.00 walaupun slope P merentas pasangan .79. Laporkan slope P merentas pasangan, bias, noise rms, dan slope momen. |
| P4 | **Tinggi** | Estimator tidak ditulis dalam draf. Bekukan jenis, warm-up, sampel, sampel bebas dan peraturan J(D). |
| P5 | Sederhana | Dua graf co-primary tanpa peraturan. Pilih satu graf utama. Jika dua, kedua-duanya mesti lulus, atau guna selang 97.5% setiap satu. |
| P6 | Sederhana | TEST dibuka pada G6, G7 dan G8. Buat semua latihan dahulu dan skor sekali, atau bahagikan 200 artikel kepada set berasingan sebelum bermula. |
| P7 | Sederhana | lr gandaan dua melangkau optimum Word2Vec D = 32 (.15 antara .1 dan .2). Tambah satu pusingan titik tengah bagi **semua** lengan. Pilih lr berasingan bagi setiap D dan K. NaN = gagal. |
| P8 | Sederhana | G7 boleh lulus walaupun G6 gagal, kerana penyebutnya lengan tepat. Laporkan juga sampel / Word2Vec, dan hentikan jika G6 gagal. |
| P9 | Sederhana | Bootstrap artikel tidak mengira seed. Laporkan setiap seed dan syaratkan setiap seed ≥ .80. |
| P10 | Rendah | Padankan tajuk selepas normalisasi (huruf, ruang), simpan hash tajuk, dan semak artikel hampir sama. Bina vocabulary daripada FIT sahaja. Kekalkan ayat bahawa WikiText-103 pernah melatih v1. |

Kawalan konteks dikocok baik. Tambah K = 0 pada latihan bagi ring wheel. Kawalan "coupling dimatikan" dalam GOAL (J = 0) mempunyai gradient sifar, jadi ia tidak membawa bukti bebas.

GOAL sudah dibekukan. Syarat P1 hingga P3 patut ditambah sebagai pindaan bertarikh, bukan menukar ambang lama.

## 5. Kritikan hipotesis

"SGNS boleh dilatih melalui spin bersambung yang scalable" **belum disangkal dan belum disahkan**. Pusingan 1 menyangkal versi sempit: ring tetap yang meniru satu `y` global. Hipotesis pesaing terkecil: *persetujuan tempatan sudah cukup*. Ia akan disangkal jika, pada TEST baharu, ring K = .5 tidak melebihi K = 0, atau gain sampel / tepat < .90.

## 6. Semakan Lean 4

`.tmp/critic_scale/SectorOdds.lean` (SHA-256 `ecee73a4…f5392`), Lean 4.36.0, dari `theory/`: `lake env lean ../.tmp/critic_scale/SectorOdds.lean`. Exit 0, tiada `sorry`, dua amaran deprecation. Axiom: `propext`, `Classical.choice`, `Quot.sound`.

`sector_odds`: bagi ring M salinan dengan bukti R_m dan sebarang K, berat(semua +)/berat(semua −) = Π R_m. Ia tidak membuktikan pencampuran, pembelajaran, atau apa-apa tentang chip.

## 7. Had kritikan ini

- DEV lama sudah banyak kali dilihat. Angka latihan ialah diagnosis, bukan pengesahan.
- lr dipilih pada seed 0 DEV yang sama. Lengan prism satu seed sahaja, dan prism D = 32 tidak dijalankan kerana lambat.
- Tau ring diukur pada satu pasangan sintetik tanpa field f. D = 8 dengan c = 4 hanya 2 wheel, jadi asas tau di sini ialah D = 16, bukan D = 8 seperti G4.
- Penilaian ring menggunakan Σ log R_b yang dikira tepat oleh CPU. Hanya latihan yang bebas daripada jumlah host.
- Skrip: `.tmp/critic_scale/`. Belum dilog ke MLflow.

## Tindakan seterusnya (satu)

**Jadikan ring wheel c = 4, K = .5 graf utama, matching sebagai kawalan, dan jalankan semakan pra-beku tanpa TEST:** (a) susun ring penuh pada Z1 ideal; (b) sampel THRML lawan enumeration pada kes kecil; (c) tau pada sekurang-kurangnya 50 pasangan terlatih, D = 16, 32, 64; (d) satu latihan sampel pendek pada DEV. Bekukan v2 dengan P1 hingga P9 hanya jika keempat-empatnya lulus.
