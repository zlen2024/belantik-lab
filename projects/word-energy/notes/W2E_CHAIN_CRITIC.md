# Kritikan: rantai spin kuat (sgns_chain_v1)

26 Disember 2026. Critic: Claude Opus 5.6. Disemak: [keputusan rantai](W2E_CHAIN_RESULT.md), [keputusan skala](W2E_SCALE_RESULT.md), [kritikan 3](W2E_SCALE_CRITIC3.md), protokol, kod dan rekod dalam `experiments/w2e/sgns_chain_v1/`.

[Ukur-C] = diukur oleh critic pada CPU dengan FIT dan DEV v1 lama. [Inferens] = tafsiran. Tiada TEST, SemCor, holdout, GATE atau PW-EVAL dibuka. Simulator, bukan chip. Belum dilog ke MLflow.

## Verdict

| Dakwaan | Penilaian |
|---|---|
| (a) Sampel mencapai ~97% gain gradient tepat | **Disokong.** Tiada kebocoran formula tepat dalam gradient sampel. Had: 3 seed, dan CI hanya meliputi variasi artikel |
| (b) Rantai K = 1 berkongsi bukti antara wheel semasa latihan | **Disokong**, dan kini diasingkan dengan kawalan baharu (bahagian 2). "Menggantikan purata CPU" hanya disokong untuk gradient tepat pada DEV lama |
| (c) Graf scalable | **Separa.** Susunan ideal hingga D = 258; latihan sampel hingga D = 48 sahaja |

Tiada ralat yang membatalkan keputusan. Satu semakan (slope gradient) tidak menguji perkara yang dianggapnya, dan beberapa ayat perlu dikecilkan.

## 1. Adakah CPU berkongsi bukti antara wheel semasa latihan?

**Tidak, setakat bacaan kod.**
- `chain.py:24`: ralat ialah P(y_b) milik wheel itu sendiri tolak label, diulang pada c dimensinya sahaja. Tiada purata hub.
- `rw_fast.py:130–138`: fasa terkunci bebas bagi setiap dimensi.
- `field_f`: satu pemalar bagi (M, K). Ia tidak melihat perkataan atau label.
- Embedding: setiap wheel mempunyai dimensi sendiri; kemas kini tidak bercampur.
- Yang memang dikongsi ialah **label** dan minibatch. Ini sama bagi K = 0 dan K = 1, jadi tidak menerangkan H2. Pada K = 0, D = 48 ialah 16 model kecil yang dilatih berasingan.

## 2. Adakah K = 0 pembanding yang adil?

**Kesannya datang daripada latihan, bukan readout** [Ukur-C, lengan sampel, lr yang dipilih, purata 3 seed]:

| Dilatih | Baca K = 1 | Baca K = 0 | Jumlah log R (tanpa hub) |
|---|---|---|---|
| D = 24, K = 1 | .0573 | .0575 | .0567 |
| D = 24, K = 0 | .0478 | .0477 | .0478 |
| D = 48, K = 1 | .0597 | .0598 | .0591 |
| D = 48, K = 0 | .0484 | .0484 | .0486 |

Akibatnya, rantai tidak diperlukan untuk menilai model yang sudah dilatih.

**Kawalan bukti salah** [Ukur-C, gradient tepat]: K kekal 1, tetapi wheel lain dalam rantai menerima bukti daripada pasangan lain yang rawak.

| Gradient tepat, DEV lama | D = 24 | D = 48 | D = 96 |
|---|---|---|---|
| K = 1, ralat sendiri | .0589 | .0614 | .0633 |
| K = 1, bukti wheel lain dikocok (terbaik) | .0465 | .0463 | – |
| K = 0, ralat sendiri | .0486 | .0485 | .0485 |
| K = 0, purata oleh CPU (terbaik daripada lr .2/.28/.4) | .0570 | .0586 | – |
| K = 1, purata oleh CPU (terbaik daripada .28/.4) | .0622 | – | – |

- Faedah K = 1 hilang apabila bukti jiran salah. Jadi ia bukan kesan lr, field f atau K semata-mata.
- Rantai sekurang-kurangnya sebaik purata CPU pada K = 0. Rantai **dan** purata CPU bersama lebih baik lagi (.0622). Jadi "menggantikan" bermaksud "boleh mengambil alih", bukan "purata CPU tidak lagi berguna".
- Purata CPU dengan c = 3 belum dilatih daripada sampel dan tiada pada TEST-2.

**lr:** lengan sampel K = 0 memakai .4, iaitu hujung atas grid dua titik, pada kedua-dua D. Baseline H2 yang kurang ditala boleh **membesarkan** H2. Risikonya kecil: pada gradient tepat, lr .56 tidak lebih baik daripada .4 (`old_dev_scores.json`).

## 3. Warm-up, slope dan tau

D = 48, embedding sampel terlatih, 384 pasangan, jadual latihan 512/256 [Ukur-C]:

| | Seed 0 | Seed 1 |
|---|---|---|
| Slope gradient | 1.004 ± .003 | 1.003 ± .003 |
| Bias P(y) | −.0002 ± .0007 | +.0003 ± .0009 |
| Slope P(y) lawan nilai tepat | .989 ± .010 | 1.023 ± .022 |
| Noise / signal gradient | .40 | .41 |

**Warm-up 256 mencukupi pada D = 48** dalam ketepatan ini. Slope P(y) seed 0: .85 ± .03 tanpa warm-up, .94 ± .03 dengan 64.

**Slope gradient hampir buta terhadap hub.** Dengan warm-up 0, slope gradient masih .996 walaupun slope P(y) hanya .85. Jika hub langsung tidak dibaca (P = 1/6), slopenya .999; dengan gradient K = 0, 1.000 (D = 24 dan 48, tanpa sampling). Jadi 1.006 ± .004 (`check.py:13`) menyokong momen terkunci dan tanda, **bukan** rantai. Semakan yang betul ialah slope dan bias P(y).

tau daripada program THRML projek sendiri (12,000 sweep, warm-up 1,000, 64–96 pasangan):

| | tau satu hub | tau purata hub |
|---|---|---|
| D = 24 | 72 | 122 |
| D = 48, seed 0 / 1 | 82 / 79 | 156 / 149 |
| D = 96, embedding gradient tepat | 88 | 184 |

- tau 58 dalam nota ialah sampler dan pasangan lain; guna 72 bagi program sebenar.
- 512 sampel bebas hanya bernilai kira-kira 7 sampel tak bersandar setiap hub pada D = 48.
- tau satu hub naik perlahan (+22% bagi 4 × D). Purata hub, yang perlu untuk membaca skor daripada spin, naik 51%.
- Bias pada D = 96 dengan warm-up 256 tidak diukur.

## 4. Pembekuan dan TEST

- Urutan betul: kod 03:14 (1cfd0fd), protokol 03:28:33 (1832379), model D = 48 pertama 03:29:34, kunci TEST 04:05, keputusan 04:07.
- `chain.py` dan `test_final.py` tidak berubah selepas beku. SHA-256 semasa bagi TEST-2, kod dan protokol sepadan dengan `test_opened.lock`.
- Kunci tidak merekod hash `rw.py`, `rw_fast.py` dan `evaluate.py`. Git menunjukkan ketiga-tiganya tidak berubah.
- `data2.py:12` memastikan TEST-2 berasingan daripada DEV/TEST sgns_scale_v1. WikiText-103 dipakai oleh kajian lain dalam projek; pertindihan dengan kajian itu tidak disemak.

## 5. Perkataan yang perlu diubah

| Tempat | Sekarang | Cadangan |
|---|---|---|
| `W2E_CHAIN_RESULT.md:1` | "menggantikan perkongsian hub oleh CPU" | "membolehkan wheel berkongsi bukti semasa latihan tanpa purata hub oleh CPU" |
| `:5` | "dilatih dengan sampel THRML sahaja" | "gradient dianggar daripada sampel THRML sahaja; lr dipilih dan skor dikira dengan P(y) tepat" |
| `:7` | "belum pernah digunakan" | "tidak digunakan dalam sgns_spin/scale/chain" |
| `:23` | "Dengan rantai ia naik" | Tambah: tiada CI bagi beza antara D; Word2Vec juga naik .0013 |
| `:31` | tau 58; belum diukur | Ganti dengan jadual bahagian 3 |
| `:32` | slope 1.006 sebagai semakan | Nyatakan ia tidak peka kepada hub; laporkan slope dan bias P(y) |
| `:33` | "merendahkan …, bukan menaikkannya" | Benar untuk H1 sahaja; bagi H2, lr K = 0 di hujung grid boleh membesarkan beza |
| `W2E_SCALE_RESULT.md:5` | "degree maksimumnya 10 dari D = 16 hingga 256" | Tambah "latihan diuji hingga D = 64 sahaja" |
| `W2E_SCALE_RESULT.md:53` | "telah dilatih dan disahkan" | Tambah "pada D = 24 dan 48, TEST lain, wheel c = 3" |

"Scalable" boleh ditulis sebagai: "degree tetap 8 dan susunan Z1 ideal hingga D = 258; latihan sampel diuji hingga D = 48; tau diukur hingga D = 96".

## 6. Semakan Lean 4

`.tmp/critic_chain/HubShare.lean` (SHA-256 `a9c003ad…12696d`), Lean 4.36.0, dari `theory/`: `lake env lean ../.tmp/critic_chain/HubShare.lean`. Exit 0, tiada `sorry`. Axiom: `propext`, `Classical.choice`, `Quot.sound`. Bagi **dua hub** dengan odds bukti A, B > 0:
- `hubOdds_from_weights`: formula odds hub 1 datang daripada berat Ising dengan coupling K;
- `no_sharing`: pada K = 0, odds hub 1 ialah A, tanpa kesan B;
- `sharing`: apabila exp(2K) > 1, B yang lebih besar menaikkan odds hub 1 secara ketat.

Ini mengesahkan mekanisme bagi dua hub sahaja, bukan rantai panjang, relay, sampling atau gain.

## 7. Eksperimen dan hipotesis

- **Eksperimen:** sah dalam skop simulator, V = 1000 dan bajet 600k pasangan. Tiada kebocoran, ralat tanda atau penyalahgunaan split ditemui.
- **Hipotesis** "wheel berkongsi bukti melalui spin": disokong. Ramalan yang boleh menyangkalnya, iaitu bukti jiran yang dikocok masih memberi faedah, tidak berlaku.
- **Hipotesis pesaing yang tinggal:** dengan sampel, purata CPU pada K = 0 (c = 3) sama baik atau lebih baik kerana noisenya lebih rendah.

## Tindakan seterusnya (satu)

Betulkan perkataan dalam bahagian 5, tanpa membuka semula TEST. Uji hipotesis pesaing hanya jika "menggantikan purata CPU" mahu dikekalkan sebagai dakwaan: satu lengan sampel, D = 24, c = 3, K = 0 dengan purata CPU, lr .28, 3 seed, DEV lama. Run itu berbayar jika di Modal, jadi perlukan anggaran kos dan persetujuan.

Skrip: `.tmp/critic_chain/` (`cross.py`, `share.py`, `bias.py`, `slope_power.py`, `tau.py`).
