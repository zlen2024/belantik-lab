# Track A: apa yang menaikkan v2–v5, dan apa yang boleh dipindah ke spin bersambung

26 Disember 2026. Simulator/klasik sahaja, bukan chip. Tiada benchmark manusia baharu diskor. Kod: `.tmp/tracks3/A/{t.py,ref.py,results.jsonl}`.

**Verdict: hard negatives dengan label 0 merosakkan distillation. Yang berkesan ialah label lembut: guru memberi sasaran integer 0–8 untuk 8 bacaan hub. Tetapi PCA 48D daripada guru masih mengalahkan semua student.**

## 1. Bagaimana v2–v5 mencapai 149,459 perkataan [Ukur, daripada nota lama]
149,459 = vocab yang wujud dalam ketiga-tiga Word2Vec (541 daripada 150,000 tiada). Semua versi: 900 spin, J = 0, 134.5 juta field tersimpan, skor closed-form, tiada latihan daripada sampel. Skala jadi mudah kerana setiap baris sudah ada vektor pretrained; tiada versi belajar 149k perkataan melalui spin.

| Versi | Sumber signal | Loss / optimiser | Yang dilatih | Gain | Kawalan yang mengehadkannya |
|---|---|---|---|---|---|
| E1 (asas v2) | 3 Word2Vec 300D, WikiText-103 | tiada; `h = atanh(sin(x/2))` | tiada | MRR@10 .1811 (Word2Vec terbaik .1816) | cosine ensemble: ranking sama 60/60 |
| v2-wide | konteks lebar daripada corpus | KL atas top-64, τ .005; langkah bernorma ≤ .015 | field terus | .1827 | loss kuadratik: .1827, sama |
| v2 default (Wikilex) | sinonim Wiktionary, 56,038 positif aktif | multi-positive + contrastive, 32 negatif; AdamW .001 | map residual PCA192 | .1912 → .2008, CI [−.020, +.032] | kuadratik .2008; label dikocok .1912 |
| v3 | mula RoBERTa2Static; ranking Qwen2.5-7B untuk 4,096 kata | CE, 10 positif berberat 1/log2(r+1), 32 hard + 16 rawak, τ .005; Adam .001, 12 epoch | map rank-128 (~197k) | dev .1974 → .2472; historical .2699 → .2855, CI [−.046, +.097] | RoBERTa2Static tanpa latihan sudah .2699 |
| v4 base | gabung v3 (450) + v2-wide (450) | tiada; k, λ dipilih pada dev | tiada | purata final 44.62 lawan v2-wide 41.71 | cosine klasik 44.21; random projection 44.44 |
| v5 (= v4 default) | tambah Google News (300) | tiada; ridge untuk kata yang tiada | tiada | MEN 78.0, WordSim 72.8 (exploratory) | cosine Google News 76.2 / 69.5 |

## 2. Guru mana membawa signal
- **Lompatan terbesar datang daripada menukar sumber, bukan loss:** RoBERTa2Static .059 → .197 pada dev leksikal; Google News menaikkan relatedness. Qwen (RRF) guru sinonim terbaik (.424), tetapi student hanya dapat .286.
- **Gagal:** D1 (KL daripada campuran guru: .1549, turun daripada .1603); X2Static 24-layer (.235/.259 lawan .270); lebih banyak update pada sasaran lama (E1-scale: .1757); dynamic hard negatives (.0586 lawan rawak .0591, CI merangkumi 0).
- **Ukuran baharu (exact, corpus DEV subset 20,000 pasangan, cosine):** sgns300 .101; gnews+sgns300 .098; gnews+v3 .072; gnews .070; v3 .049. v3 bagus untuk sinonim, lemah untuk jiran corpus. `sgns300` dilatih pada WikiText-103 dan mungkin pernah melihat artikel DEV ini; belum disemak.

## 3. Ujian: hard lawan noise negatives
V = 5,000 (4,997 ada dalam gnews), D = 48, guru Google News ditolak purata, 1.64M positif, 5 negatif, K = 1.25, J = 1. 20% pasangan perkataan tidak pernah masuk latihan: 10% untuk memilih lr, 10% untuk nombor di bawah. 400 kata query.
Lajur: A = top-10 guru lawan kata jauh (AUC − .5); B = top-10 lawan rank 11–100; ρ = Spearman dengan cosine guru; R = top-10 overlap dalam calon held-out; Corpus = gain DEV (subset).

| Lengan (skor model) | Jenis | Seed | A | B | ρ | R | Corpus |
|---|---|---|---|---|---|---|---|
| **PCA 48D guru** (melihat semua pasangan) | exact | – | .498 | .377 | .825 | .639 | .067 |
| Word2Vec, noise, label 0/1 | exact | 3 | .459 | .231 | .497 | .354 | .034 |
| Word2Vec, 1 hard, label 0/1 | exact | 3 | .292 | .150 | .275 | .102 | .011 |
| Word2Vec, noise, label 0–8 | exact | 3 | .495 | .367 | .633 | .541 | .063 |
| Word2Vec, 2 hard, label 0–8 | exact | 3 | .494 | .382 | .558 | .508 | .056 |
| Spin, noise, label 0/1 | exact | 3 | .459 | .222 | .521 | .355 | .032 |
| Spin, 1 hard, label 0/1 | exact | 1 | .324 | .166 | .321 | .128 | .010 |
| **Spin, noise, label 0–8** | exact | 3 | .486 | .308 | .604 | .479 | .058 |
| Spin, 2 hard, label 0–8 | exact | 1 | .493 | .359 | .554 | .475 | .050 |
| Spin, noise, label 0–8 | **surrogate** | 1 | .479 | .274 | .567 | .430 | .053 |
| Spin K = 0 (tiada rantai), label 0–8 | exact | 1 | .382 | .110 | .412 | .209 | .024 |
| Spin dari kosong (corpus, exact) | exact | 1 | .354 | .152 | .277 | .153 | .114 |

Tiada lengan THRML dijalankan. J = 0: gradient exact ialah sifar kerana `log R = 0`, jadi ia tidak boleh belajar [terbitan, tidak dijalankan].

**Bacaan**
- [Ukur] Hard negatives berlabel 0 menurunkan semua ukuran bagi kedua-dua model.
- [Inferens] Puncanya: skor optimum SGNS ialah log(P positif / P negatif). Kata rank 11–100 kerap menjadi negatif, jadi ia ditolak ke bawah kata rawak.
- [Ukur] Dengan label lembut, hard negatives tidak lagi merosakkan. B naik (Word2Vec +.015, 3 seed; spin +.05, 1 seed) tetapi ρ turun ~.05–.08 dan Corpus turun. Ini pertukaran, bukan kemenangan.
- [Ukur] Rantai penting: K = 1.25 lawan K = 0 pada lr sama, R .473 lawan .209 (seed 0). lr K = 0 tidak ditala.
- [Ukur] Spin / Word2Vec dengan pasangan sama: ρ .95, R .89, B .84. Word2Vec masih menang.
- [Ukur] Label lembut satu bit (0/1 rawak) tidak lebih baik daripada noise biasa pada ρ dan R (Word2Vec, lr .1, 1 seed). Sasaran 0–8 yang membawa gain, sebab kurang noise.
- [Ukur] Guru gnews sahaja merosakkan tugasan corpus: .058 lawan .114 dari kosong.

## 4. Signal yang boleh dipindah, mengikut keutamaan
1. **Label lembut 0–8 daripada guru** (diuji di atas). Host: `ralat = kiraan hub − sasaran`, masih integer tambah/tolak.
2. **Positif daripada softmax(cos/τ)** atas seluruh vocab, τ = .1. Lebih baik daripada top-10 sahaja pada ρ (Word2Vec, lr .1: .434 lawan .158), tetapi R lebih rendah (.283 lawan .323).
3. **Guru gabungan gnews + sgns300, atau campur pasangan corpus.** Belum dilatih; disokong oleh skor guru di §2.
4. **2 hard daripada 5 (rank 11–100), hanya dengan label lembut,** jika sasaran ialah jiran dekat. Pilihan.
5. **Ranking Qwen** sebagai label untuk kata yang ada. Belum diuji pada spin; hanya 4,096 kata.
6. **Warm start projection.** Tidak diuji; mesti dilabel (§5).

## 5. Yang mengulang aduan "sama je macam vector" (kawalan berlabel sahaja)
- Menyalin, memproject atau ridge vektor guru ke dalam field (E1, v4, v5); warm start daripada PCA; map residual atas vektor pretrained (v3); menggabungkan blok field; sebarang model J = 0.
- Resipi §6 juga berakhir sebagai jadual field. Bezanya ialah field itu dipelajari dari rawak melalui coupling, dan gagal tanpanya. Ia tetap distillation, bukan makna baharu.

## 6. Resipi yang dicadangkan
- Guru: gnews, tolak purata, normalkan. Untuk run sebenar uji dahulu gnews+sgns300 selepas semakan bertindih artikel DEV.
- Kata tengah w: ½ uniform + ½ count^.75. Calon: 1 daripada softmax(cos/.1), 5 daripada taburan yang sama dengan w.
- `p = sigmoid((cos(w,v) − θ_w)/.1 + δ)`, θ_w = cosine jiran ke-10; δ = 1.17, dikira supaya purata p = 1/6 (kadar asas field hub).
- Sasaran `n* = floor(8p + u)`, u rawak 0–1. Bagi setiap wheel, tambah `−(kiraan hub − n*) × (kiraan on − kiraan off)`.
- D = 48, K = 1.25, J = 1, 8 bacaan, S 512 → 32, 1.64M positif, 3 seed. LSB 2^-13 (diuji surrogate); lr 1.1 bagi exact.
- Kawalan wajib: Word2Vec lr .4 pasangan sama, PCA 48D, K = 0, J = 0, label 0/1.

**Kerja host bertambah:** p dan n* dikira sekali daripada cosine guru oleh CPU. Itu mesti dinyatakan.
**Kos:** kira-kira USD .09 setiap run berantai, diskala linear daripada USD .27 / 4.8M positif [Inferens]. Exact ~25–45 s setiap seed di laptop.

## 7. Risiko dan had
- PCA menang pada ρ dan R, dan jauh lebih murah. Ia melihat pasangan held-out; student tidak. PCA dengan pasangan disorok belum diuji.
- lr terbaik spin ialah hujung grid (1.1); label 0/1 spin hanya diuji hingga .56. Grid tidak sama saiz, jadi jurang label lembut mungkin sedikit terlebih anggar bagi spin. Bagi Word2Vec, label 0/1 merosot pada lr .4, label lembut tidak.
- Surrogate 1 seed: R ~.90 daripada exact. LSB lain tidak dicuba; THRML belum disahkan pada sasaran 0–8.
- Hanya satu guru, V = 5,000. V = 20,000 tidak diuji. θ_w dan T = .1 hampir tidak ditala (T = .2 lebih teruk).
- Sekali dua job Track A berjalan serentak, melanggar had satu job setiap track; had dua slot keseluruhan kekal dipatuhi.

## 8. Apa yang akan menolak cadangan ini
- THRML dengan sasaran 0–8 < .85 daripada exact pada R; atau
- label 0–8 tidak mengalahkan label 0/1 dalam THRML pada 3 seed; atau
- K = 0 yang ditala menyamai K = 1.25.
Jika matlamat hanya fidelity kepada guru, PCA sudah cukup dan model spin tidak diperlukan.
