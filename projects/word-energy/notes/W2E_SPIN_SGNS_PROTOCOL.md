# Protokol beku: SGNS dilatih oleh spin bersambung (Langkah 0 hingga 2)

Tarikh beku: 24 Disember 2026, sebelum mana-mana skor DEV atau TEST dilihat. Titik mula: [W2E_BALIK_KE_COUPLING.md](W2E_BALIK_KE_COUPLING.md). Kod: `experiments/w2e/sgns_spin_v1/`.

**Soalan:** bolehkah embedding skip-gram dilatih dari nombor rawak dengan gradient yang datang daripada sampel spin bersambung (simulator THRML), dan berapa banyak yang hilang berbanding gradient tepat dan Word2Vec biasa?

**Bukan dakwaan:** kelajuan, tenaga, kelebihan chip, atau makna perkataan. Tiada run pada chip sebenar.

## Model

`E(s,t,y) = −h_w·s − g_c·t − b·y − Σ J(1+y)/2 · s_i t_i`, β = 1, spin {−1,+1}, D = 8, **J = 0.5 tetap dan dikongsi** (tidak dilatih), `b = −(D/2) log cosh J` tetap. Parameter dilatih: `h` dan `g` sahaja, 2 × 1,000 × 8 = 16,000.

Graf satu pasangan: 1 spin `y`, 8 `s`, 8 `t`, 24 spin pembantu (3 setiap dimensi) = 41 spin, 64 edge, degree maksimum 16, dua warna. **Belum disusun pada Z1.**

**Pindaan kepada nota asal**, dibuat atas alasan pensampelan dan sebelum ada skor:
- 3 spin pembantu setiap dimensi, bukan 4. `y` ada 2 jiran setiap dimensi, bukan 3.
- Estimator "split": `P̂(y≠label) × (Ê[·|y≠label] − Ê[·|y=label])`. Jangkaannya sama dengan "dikunci tolak bebas". Ketiga-tiga purata datang daripada chain THRML berasingan.
- Penerokaan `α, c`, J ∈ {.5, 1} dan jadual sampel dibuat pada pasangan sintetik sahaja, menggunakan noise dan bias gradient.

Sampler: block Gibbs dua blok (pembantu, kemudian perkataan + `y`), 1 chain setiap fasa, warm-up 16, 32 sampel, 3 fasa. Chain bermula daripada field sendiri untuk `s,t` dan syiling adil untuk `y`.

## Data

WikiText-2 (CC-BY-SA-3.0/GFDL), 270 artikel PW-TRAIN daripada 540 artikel FIT. Holdout dan PW-EVAL ditapis sebelum tokenisasi. SemCor dan fail window GATE tidak dibuka. Nota: window GATE lama disampel daripada 540 artikel yang sama, jadi teks asalnya mungkin bertindih; labelnya tiada dan failnya tidak dibaca. Artikel dibahagi ikut hash tajuk: 190 FIT / 30 DEV / 50 TEST. Vocabulary 1,000 daripada FIT, window ±5 selepas buang OOV, subsampling 1e-3, 5 negatif daripada unigram^.75.

Kesemua artikel ini pernah digunakan dalam projek. TEST di sini baharu sebagai pecahan, bukan data yang tidak pernah dilihat.

## Lengan

Seed {0,1,2}; 600,000 pasangan positif; batch 256; SGD dengan lr menurun linear. Permulaan N(0, .1²), pasangan, negatif dan bilangan update sama bagi semua lengan pada seed yang sama.

1. `w2v`: Word2Vec SGNS biasa, D = 8.
2. `exact`: Ising, gradient tepat.
3. `exact J=0`: coupling dimatikan.
4. `random`: tidak dilatih.
5. `sampled`: gradient daripada THRML sahaja (Langkah 2).
6. `sampled J=0` (Langkah 2).

**Learning rate:** grid {.025,.05,.1,.2,.4,.8}, seed 0, DEV sahaja, berasingan untuk `w2v` dan `exact`. Pilih lr **terkecil** yang AUC DEV-nya dalam .005 daripada yang terbaik. `sampled` dan J=0 mewarisi lr `exact`; tiada tuning untuk `sampled`. Jika lr terpilih ialah .8, tambah 1.6 dan 3.2 bagi model itu.

## Ukuran

**Utama: AUC TEST.** Kebarangkalian `skor(w,c) > skor(w,c′)`, dengan 20 `c′` daripada taburan konteks TEST yang sama. Kekerapan perkataan sahaja memberi .5. **Gain** = AUC − .5. Selang 95%: bootstrap 2,000 kali atas 50 artikel, purata 3 seed.

Lengan J=0 dinilai dengan formula J=.5 pada embedding yang dilatih (dengan J=0, skornya malar dan AUC tepat .5).

Sokongan: loss SGNS, AUC lawan negatif unigram^.75, jiran terdekat, ralat gradient, masa. Tiada benchmark similarity.

## Syarat lulus

**Langkah 0:** semua semakan dalam `step0.py`:
- identiti ≤ 1e-12 (posterior), ≤ 1e-7 (finite difference), graf pembantu ≤ 1e-10 relatif;
- THRML lawan enumeration: |z| < 4.5 dan ralat < .02, dengan dan tanpa pembantu, J = .5 dan 0;
- gadget yang sengaja dirosakkan mesti dikesan;
- slope estimator latihan dalam 1 ± .03.

**Langkah 1** (R1 = gain `exact` / gain `w2v`):
- Ujian sah: gain `w2v` ≥ .03. Jika tidak, tidak konklusif dan berhenti.
- Lulus: R1 ≥ .90, had bawah ≥ .85, dan |gain| `exact J=0` ≤ .01.
- Selain itu: gagal, berhenti dan terangkan.

**Langkah 2** (R2 = gain `sampled` / gain `exact`):
- Lulus: R2 ≥ .90, had bawah ≥ .85, setiap seed ≥ .80, dan |gain| `sampled J=0` ≤ .01.
- Belajar tetapi tidak lulus: R2 ≥ .50 tanpa memenuhi syarat di atas.
- Selain itu: gagal.

TEST dinilai sekali untuk Langkah 1 dan sekali untuk Langkah 2. Selepas itu boleh ada exploratory berlabel (estimator dua fasa, bilangan sampel lain); ia tidak mengubah verdict. Lepas Langkah 2, berhenti dan lapor.
