# Track B: guru dan taburan pasangan mana paling baik pada V = 5,000, D = 48

26 Disember 2026. Tiada run THRML dalam track ini: nombor student ialah **exact** (gradient tepat) atau **surrogate** (moment tepat + noise kiraan). Tiada benchmark manusia, tiada fail TEST dibuka. Kod dan semua hasil: `.tmp/tracks3/B/{b.py,ref.py,*.jsonl}`.

**Verdict: guna Google News, label lembut, separuh corpus, dan SATU jadual bagi kedua-dua perkataan. Kesetiaan kepada guru naik dari .16 ke .56, dan gain corpus kekal. Tetapi PCA-48 guru (.84) masih jauh lebih setia, dan gain corpus datang daripada jadual tunggal, bukan daripada guru.**

## Ukuran
- **AA**: 500 kata; semua 124,750 pasangan antara mereka tidak pernah menjadi positif guru. Spearman dengan cosine guru. **R10**: recall@10 dalam 500 kata itu (rawak ≈ .02).
- **C**: 250 kata yang tidak pernah muncul dalam pasangan guru; Spearman C × semua kata lain. Hanya corpus boleh mengajarnya.
- **v3**: AA terhadap guru v3, sebagai semakan guru lain.
- **Gain**: AUC − .5 model pada corpus DEV, 30,000 positif pertama × 5 negatif (bukan angka penuh dalam brief). PCA dan guru menggunakan cosine, jadi lajur itu bukan skor yang sama.
- Vektor = tengah + konteks (atau jadual tunggal). **Semua cosine, guru dan student, ditolak purata** (4,997 kata). Tanpa tolak purata, rujukan berubah ≤ .01.
- Set AA dan DEV yang sama dipakai untuk memilih resipi, jadi angka sedikit optimistik.

## Rujukan
| Model | Gain | AA gnews | R10 | C | AA v3 |
|---|---|---|---|---|---|
| Guru gnews penuh | .070 (cos) | 1 | 1 | 1 | .218 |
| **PCA-48 gnews** (melihat semua kata) | .068 (cos) | **.837** | **.637** | .839 | .195 |
| PCA-48 v3 / sgns300 | .033 / .100* (cos) | .191 / .462 | .197 / .390 | .186 / .453 | .921 / .186 |
| Spin dari kosong, THRML, 4.8M, seed 0 | .0907 | .272 | .165 | .263 | .065 |
| Word2Vec dari kosong, 4.8M, seed 0 | .1039 | .290 | .188 | .282 | .074 |

## Resipi akhir, 1.2M kumpulan positif
| Lengan | Label | Seed | Gain | AA | R10 | C | AA v3 |
|---|---|---|---|---|---|---|---|
| Spin K = 1.25 | exact | 3 | .0933 | .567 | .478 | .238 | .153 |
| **Spin K = 1.25** | **surrogate** | 3 | **.0901** (.0879–.0932) | **.560** | **.455** | .217 | .152 |
| Word2Vec, lr .2 | exact | 3 | .0932 | .540 | .466 | .210 | .147 |
| Word2Vec, lr .1 | exact | 1 | .0971 | .541 | .480 | .229 | .147 |
| Spin K = 0 (tiada rantai) | surrogate | 1 | .0347 | .423 | .263 | .126 | .122 |
| Spin J = 0 (0.8M) | exact | 1 | .0000 | .003 | .021 | .000 | .002 |
| Corpus sahaja, jadual tunggal | surrogate | 1 | .0881 | .162 | .092 | .144 | .040 |
| Guru sahaja | exact | 1 | .0508 | .616 | .491 | −.011 | .161 |
| Spin, 4.8M | exact | 1 | .1003 | .606 | .517 | .287 | .162 |
| Word2Vec, 4.8M, lr .2 | exact | 1 | .1059 | .617 | .559 | .283 | .171 |

Lawan Word2Vec: spin sedikit lebih tinggi pada AA dengan 1.2M; Word2Vec menang gain (lr .1) dan hampir semua ukuran dengan 4.8M. Data 4× ganda hanya menaikkan AA .57 → .61, jadi data sahaja tidak menutup jurang kepada PCA.

## Imbasan (exact, 1 seed, 0.8M; beza bawah ~.01 dianggap seri)
| Soalan | Keputusan |
|---|---|
| Jadual | Corpus sahaja: berasingan .049 → tunggal **.092**. Campuran softmax: .070 → **.093**; AA .424 → .450. Word2Vec juga mendapat manfaat ini. |
| Jenis label (tunggal, guru sahaja) | Softmax/0–1: AA .497. Label lembut b = 2: .568; b = 1: **.618** tetapi R10 lokal turun .490 → .461. |
| Bahagian corpus | Label lembut 25% / 50%: gain .075 / .089, AA .577 / .551. Softmax 75%: gain .102, AA .374. |
| Suhu, softmax (jadual berasingan) | τ .5 / 1 / 2: AA .202 / .453 / .505; gain .009 / .036 / .044. Terlalu tajam gagal. |
| k | Label lembut 100 lawan 300: AA .530 / .551, R10 .474 / .462, seri. Softmax 1000 lawan 300: AA .505 / .453, R10 .341 / .368. |
| Guru (campuran 50%, lembut) | gnews: gain .089, AA gnews .551. gnews+sgns300*: .100, .487. Tiga guru*: .099, .458, AA v3 .300. |
| Guru sahaja (softmax) | gnews .046; v3 .028; sgns300* .063; gnews+v3 .043 (gain). |
| Hubness | Negatif ikut marginal positif lawan noise corpus: AA .453 / .448; lawan uniform (lembut): .551 / .552. CSLS softmax: .432 lawan .453. Tiada manfaat. |
| Pusat seragam lawan count^.75 | AA .479 / .453, R10 .428 / .368: seragam lebih baik. |

CSLS dengan label lembut (AA .034) **bukan ujian sah**: CSLS menganjak skor tetapi b tidak dilaras semula.

**\* Kebocoran: `sgns300` tidak patut dipakai.** 97 daripada 101 petikan 7–9 kata daripada artikel DEV ditemui dalam teks latihannya. TEST dipilih daripada kumpulan artikel yang sama, jadi berkemungkinan bocor juga (inferens; tidak disemak). Gain mana-mana campuran dengan sgns300 tidak sah sebagai bukti.

## Resipi disyorkan
1. Guru: Google News 300D; unit, tolak purata, unit semula. s = cos / .0883 (.0883 = SD semua cosine).
2. Satu jadual int32 V × 48 (240,000 parameter) untuk kedua-dua perkataan. K = 1.25, J = 1, c = 3.
3. Setiap positif diganti satu kumpulan 6 pasangan; 50% kumpulan corpus (1 positif + 5 noise count^.75, label 1/0), 50% guru.
4. Kumpulan guru: w seragam; v daripada 300 jiran teratas, softmax(s / 1), kemudian tukar w dan v dengan peluang ½. 4 pasangan daripada senarai (satu berkongsi w dengan dua negatif), 2 negatif rawak ikut marginal positif.
5. Label bit = 1 dengan kebarangkalian p = sigmoid((s − 1.5) / .7), untuk senarai **dan** negatif. Bagi 8 bacaan hub, Track A mencadangkan sasaran integer 0–8; itu versi kurang noise bagi idea yang sama, tetapi tidak diuji di sini.
6. LSB 2^-13 bagi 1.2M, S 512 → 32, 8 bacaan, batch 1024. Bagi 4.8M guna 2^-14 (belum diuji dengan resipi ini).

Host: membina cosine dan senarai jiran sekali, memilih pasangan, melontar bit label, menulis field, membilang spin, menambah integer.
Kos: surrogate 35 s setiap seed 1.2M di laptop. THRML sebenar: anggaran USD .07 setiap seed 1.2M, .27 setiap seed 4.8M (diskala daripada run lama, belum dijalankan).

## Risiko
- Surrogate mengandaikan hub bebas dan moment tepat; THRML mungkin lebih rendah. Jadual tunggal dan bit label belum diuji pada THRML.
- Jadual tunggal mungkin membantu kerana pasangan DEV simetri; kesannya pada makna perkataan tidak diuji.
- Kata tanpa vektor guru hanya belajar daripada corpus (C ≈ .22).
- PCA-48 lebih murah dan lebih setia. Nilai model ini ialah latihan melalui spin dan gain corpus, bukan salinan guru terbaik.

## Apa yang membatalkan resipi ini
- THRML 1.2M, 3 seed: AA < .50 atau gain < .080.
- Corpus sahaja dengan jadual tunggal menyamai resipi pada benchmark beku: guru tidak menambah apa-apa.
- K = 0 menyamai K = 1.25 pada THRML.
