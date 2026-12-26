# Track F: kritikan bebas terhadap rancangan distill dan tiga keputusan terkini

26 Disember 2026. Label: **tepat** = formula/enumerasi; **THRML** = sampel simulator; **inferens** = tafsiran. DEV = `pipe.dev_set`, part "dev" (101 artikel). Tiada fail TEST, benchmark manusia atau data simpanan dibuka; angka TEST diambil daripada nota dan `model_record.json`. Skrip: `.tmp/tracks3/F/`.

**Verdict: distill berbaloi diuji sebagai *kaedah latihan*, bukan sebagai cara terbaik mendapatkan vektor. Program baca spin mengira dot product tanh, jadi vektor PCA boleh dimasukkan terus dan dibaca oleh spin yang sama. PCA ialah lawan utama. Tiga keputusan lama tidak menunjukkan kebocoran atau ralat angka, tetapi beberapa ayat perlu dibetulkan.**

## 1. Serangan terhadap rancangan distill

Tepat, V = 5,000, DEV; "fidelity" = Spearman / recall@10 lawan cosine teacher (500 carian, 200,000 pasangan).

| Teacher | Gain DEV teacher | PCA-48 cosine: gain; fidelity | PCA-48 → field, dibaca tanh·tanh: gain; fidelity |
|---|---|---|---|
| Google News | .0694 | .0688; .836 / .560 | .0657; .804 / .515 |
| v3 (RoBERTa2Static + Qwen) | .0527 | .0358; .924 / .471 | .0348; .903 / .421 |
| sgns300 (WikiText-103) | .1025 | .1046; .810 / .554 | .0994; .778 / .507 |

Bandingan, DEV sama: spin THRML dari kosong .0895; Word2Vec .1036.

- **Gain corpus tidak boleh menjadi ukuran utama.** Google News sendiri (.069) di bawah model spin dari kosong (.090). Student yang meniru teacher dengan baik dijangka *turun* pada ukuran ini.
- **sgns300 bocor:** ia dilatih pada 27,548 artikel WikiText-103 (`word2vec300_standard`), iaitu hampir seluruh corpus, termasuk artikel DEV, TEST dan rujukan usage. Gain .1025 bukan bukti kualiti. Jangan guna sgns300 sebagai teacher bagi mana-mana ujian WikiText.
- **v3 tercemar dua kali:** dipilih selepas panel WordNet 60 perkataan dan carian leksikal dilihat; RoBERTa/Qwen juga berkemungkinan besar pernah melihat Wikipedia (inferens). Artikel WikiText "baharu" tidak baharu baginya.
- **Google News paling bersih** (berita, bukan Wikipedia). Tetapi projek sudah tahu skor manusianya (v5: MEN 76), jadi pemilihan teacher itu sendiri dipandu oleh benchmark.

| Keputusan | Kenapa tidak membuktikan apa-apa yang baharu |
|---|---|
| Student > spin dari kosong pada MEN | Remeh: teacher membawa maklumat luar yang sangat besar |
| Student hampir dengan teacher pada pasangan latihan | Berpusing: teacher ialah label dan hakim |
| Student hampir dengan teacher pada pasangan simpanan | Fidelity sahaja, bukan makna |
| J = 0 gagal | Dijamin oleh peraturan: tanpa J, jangkaan beza kiraan ialah 0. Semakan kod, bukan bukti coupling berguna |
| Student > Word2Vec dari corpus | Tidak adil; Word2Vec mesti menerima pasangan teacher yang sama |
| Warm start PCA kemudian "belajar" | Mungkin hanya menyimpan PCA; laporkan skor langkah 0 |
| "Boleh dibaca oleh spin" | PCA juga boleh |

**Dakwaan yang boleh disokong, dan PCA tidak boleh:** (a) gradient daripada sampel THRML cukup untuk memindahkan struktur teacher; (b) rantai membantu latihan itu berbanding K = 0. **Dakwaan kualiti** hanya sah jika student mengalahkan PCA-48 pada hakim yang bukan teacher.
PCA optimum bagi ralat kuasa dua Gram pada rank D (Eckart–Young), tetapi tidak semestinya bagi susunan jiran. Ruang untuk menang ada pada recall jiran (.56), bukan pada ralat Gram.

**Ayat jujur:** "Model Ising 48 dimensi yang dilatih dengan kiraan spin daripada simulator, menggunakan jiran Google News sebagai label. Pengetahuan makna datang daripada Google News." **Jangan tulis:** "belajar makna sendiri", "mengalahkan Word2Vec" (tanpa menyebut teacher), "setanding RoBERTa/Qwen", atau sebarang dakwaan laju, tenaga atau chip.

Tidak diukur: taburan jiran softmax(cos/τ) dan kesan hub bagi pelbagai τ (`tau.py` ditulis, tetapi slot pengiraan penuh, jadi dihentikan).

## 2. Audit tiga keputusan

**Identiti bacaan: betul.** Dengan A = J = .9 dan coupling c dipilih supaya s dan t bebas, bagi setiap sweep:
E[kiraan b − kiraan a] = Dα + β Σ tanh(h)tanh(g), α = −(S/4)(1/P + 1/Q) = −.42683, β = (S/4)(1/Q − 1/P) = .28947, dengan S = sinh 2A, P = cosh(2J+A)cosh(2J−A), Q = cosh²A.
- Enumerasi 32,768 keadaan pada senarai edge sebenar `program(3)`, 12 set field: ralat maksimum 2.1e-8 (float32).
- THRML, D = 48, 4,096 pasangan × 1,024 sweep: beza purata −.0020 ± .0025, slope .998. Sisihan .163 lawan .109 jika setiap sweep bebas: varians kira-kira 2.2× (autocorrelation).
- **Lean:** `readout_identity` dalam `.tmp/tracks3/F/ReadoutIdentity.lean` diterima oleh kernel (Lean 4.36.0, Mathlib dipin; hanya `propext`, `Classical.choice`, `Quot.sound`). Ia meliputi satu kumpulan lima spin bagi semua h, g, A, J, e yang memenuhi syarat e. Jumlah D kumpulan mengikut linearity (bukan dalam Lean). Ia tidak membuktikan kod, sampler atau chip.

**Rantai: kesan latihan sebenar, tetapi pembandingnya lemah.** Checkpoint beku, DEV, 3 seed:

| Latihan | P(y), K = 1.25 | P(y), K = 0 | tanh·tanh | dot biasa |
|---|---|---|---|---|
| THRML K = 1.25 | .0895 | .0907 | .0905 | .0795 |
| THRML K = 0 | .0613 | .0612 | .0591 | .0553 |
| Tepat K = 1.25 | .0959 | .0971 | .0954 | .0855 |
| Tepat K = 0 | .0624 | .0622 | .0600 | .0562 |

THRML K = 1.25 − K = 0 = +.0283 [.0244, .0323]. Tiada cara membaca yang menyelamatkan K = 0, dan rantai tidak diperlukan semasa membaca. Tetapi K = 0 memaksa setiap wheel (3 dimensi) meneka label sendirian, jadi ia pembanding yang lemah.
**Kawalan yang tiada pada V = 5,000, kini diukur** (tepat, K = 0, tetapi host mempuratakan P(y) 16 hub semasa latihan; seed 0, DEV): **.0858** (lr .28; .0857 pada lr .2), lawan .0598 bagi K = 0 biasa dan .0956 bagi rantai. Jadi purata mudah oleh host memulihkan kira-kira **73%** kesan rantai. Rantai masih +.010 lebih baik, tetapi hanya 1 seed dan gradient tepat; versi sampel belum diuji.

**Pembetulan yang dicadangkan**

| # | Tahap | Isu | Tindakan |
|---|---|---|---|
| 1 | sederhana | MEANING5K: "rantai memberi sebahagian besar kelebihannya berbanding tanpa rantai" mudah disalah baca. Tanpa rantai, usage sudah .528 daripada .674 (78%) | Tulis "rantai menambah .145 berbanding K = 0" |
| 2 | sederhana | VOCAB5K: J = 0 dan konteks dikocok ialah semakan sifar, bukan bukti coupling lebih baik daripada alternatif | Nyatakan; tambah lengan purata-host |
| 3 | sederhana | SPIN_READ membandingkan bacaan dengan formula P(y). Skor yang dibaca sebenarnya dot product tanh | Tulis terus: ia bacaan vektor biasa oleh spin, bukan model tenaga rantai |
| 4 | kecil | "Kos bacaan 3%" kemungkinan besar noise persampelan: pada DEV, had tanpa noise (.0905) tidak lebih rendah daripada formula (.0895) | Tulis "pada 1,024 sweep" |
| 5 | kecil | CI hanya meliputi artikel atau perkataan, bukan seed; 3 seed, kawalan 1 seed | Kekalkan dalam had |
| 6 | kecil | R1 "baharu" hanya pada tahap pasangan; artikelnya ada dalam rujukan usage | Sudah didedahkan |

Tidak ditemui: pertindihan TRAIN/DEV/TEST (assert dalam `titles.py`), vocabulary daripada TEST, atau ralat pada nisbah dalam nota VOCAB5K. lr tepat .2 berada di hujung grid, tetapi lr .14 lebih rendah (.0932 lawan .0956, seed 0), jadi V1/V3 tidak terjejas. Tidak disemak: `result.json` dan `test_result.json` (dielakkan kerana larangan brief), jadi angka MEANING5K dan SPIN_READ hanya disemak melalui kod dan nota.

## 3. Draf protokol ujian akhir (belum dibekukan)

**Soalan utama:** adakah rantai spin yang dilatih daripada sampel THRML memindahkan makna Google News sekurang-kurangnya setanding PCA pada D yang sama?

**Lengan** (V, D, bilangan pasangan, permulaan rawak dan seed 0–2 sama):
1. Sampel THRML K = 1.25 (utama). 2. Sampel K = 0. 3. Tepat K = 1.25. 4. Word2Vec pada pasangan teacher yang sama. 5. PCA-D teacher, dibaca dengan cosine dan juga dengan program spin yang sama; kuasa nilai eigen {0, .5, 1} dipilih pada DEV. 6. SVD bagi matriks log p(v|w)/q(v), iaitu sasaran sebenar loss itu. 7. K = 0 dengan purata hub oleh host. 8. Teacher penuh (siling). 9. Spin dari kosong. 10. Semakan 1 seed: J = 0, dan **teacher dikocok** (baris teacher ditukar antara perkataan).
Permulaan mesti rawak. Warm start PCA hanya lengan berlabel, bersama skor langkah 0.

**Data dan hakim**

| Hakim | Status | Kegunaan yang sah |
|---|---|---|
| A. Pasangan teacher simpanan: 10% pasangan tidak berarah, dipilih dengan hash, dibuang daripada positif **dan** negatif | Baharu, tetapi berpusing | Fidelity sahaja. PCA melihat vektor penuh, jadi ia ada kelebihan |
| B. WordNet 3.0 (ada di disk): sinonim dalam V bagi perkataan carian yang tiada dalam panel lama (`r0/panel.json`, `vocabcov/panel.json`, senarai pengesahan leksikal) | Sumber pernah digunakan, perkataan carian baharu; bebas daripada Google News | **Utama** |
| C. Usage PPMI bagi perkataan rank 5,001–20,000, daripada artikel TRAIN 12,000 ke atas tanpa 300 terakhir | Artikel pernah dijumlahkan dalam rujukan V = 5,000; baris perkataan ini belum pernah diskor | Sekunder; memihak kepada lengan corpus |
| D. MEN, SimLex, WordSim dan lain-lain | Semua sudah dilihat | Perbandingan berpasangan sekali, deskriptif, bukan pengesahan |

Tiada artikel dalam pool WikiText-103 yang belum disentuh: 12,000 latihan, 13,051 rujukan, 400 DEV/TEST, 2,000 kumpulan lama, 680 WikiText-2. "Perkataan simpanan" sebagai input juga tidak sah: jadual embedding tidak mempunyai vektor bagi perkataan yang tidak dilatih.

**Ukuran utama:** B, purata AUC sinonim lawan 100 pengalih yang dipadankan kekerapan, setiap perkataan carian. Semua lengan memakai pembacaan yang sama (tengah + konteks, purata ditolak, cosine). Bacaan spin dilaporkan berasingan.

**Syarat** (gain = AUC − .5; bootstrap perkataan carian 4,000, berpasangan; lengan = purata 3 seed):
- G0 sah: gain teacher ≥ .10; |J = 0| dan |teacher dikocok| ≤ .02. Jika gagal, tiada verdict.
- G1 pemindahan: sampel − spin dari kosong, had bawah > 0.
- G2 rantai: sampel K = 1.25 − sampel K = 0, had bawah > 0, setiap seed > 0.
- G3 sampel: sampel / tepat ≥ .90, had bawah ≥ .85.
- G4 PCA: sampel / PCA terbaik ≥ .95, had bawah ≥ .90 → "setanding". "Menang" hanya jika had bawah beza > 0. Jika had atas beza < 0, tajuk keputusan mesti berkata **PCA menang**.
- G5 Word2Vec student: dilaporkan dengan peraturan sama, bukan syarat.
Semua G0–G4 mesti lulus untuk "PASS"; jadi tiada pembetulan berganda bagi syarat. Jika G1–G3 lulus dan G4 gagal: "kaedah berfungsi, tetapi PCA lebih baik". Margin ini ialah cadangan; semak kuasa statistik dengan bilangan perkataan carian sahaja, tanpa skor.

**Urutan:** (1) semak bilangan perkataan carian B dan bina senarai tanpa membaca embedding; (2) pilih τ, top-k, K, LSB dan kuasa PCA pada DEV dan fidelity DEV; (3) commit protokol dan skrip, uji `--dry` pada DEV; (4) latih semua lengan; (5) tulis lock dengan SHA-256 semua checkpoint; (6) satu larian membuka A, B, C dan akhir sekali D; (7) laporkan semua, tanpa penalaan semula.

**Kos:** kira-kira USD .27 bagi setiap run rantai 4.8M pasangan (daripada brief). Lapan run sampel ≈ USD 2; jika pasangan dinaikkan 4× untuk V = 20,000, ≈ USD 9 (inferens). Perlu anggaran dan kelulusan pengguna.

**Risiko:** hub (perkataan yang menjadi jiran kepada ramai) boleh menguasai negatif; sinonim WordNet tidak sama dengan perkaitan yang diajar Google News; lesen pengedaran vektor Google News belum disemak.
**Yang memalsukan hipotesis:** G2 gagal, atau PCA menang pada B **dan** C.

## Satu tindakan seterusnya
Sebelum sebarang run berbayar, jalankan satu ujian DEV dengan lengan "surr"/tepat (V = 5,000, D = 48, seed 0, pasangan Google News): student K = 1.25 lawan PCA-48, SVD log p/q, Word2Vec dan K = 0 purata-host, pada fidelity pasangan simpanan. Jika student tepat tidak mencapai 90% recall@10 PCA-48, jangan bayar latihan THRML; ubah dakwaan kepada kaedah sahaja.
