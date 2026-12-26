# Track C: vocabulary dan teks yang lebih besar

26 Disember 2026. Skrip, manifest dan log: `.tmp/tracks2/C/`. DEV baharu sahaja; TEST baharu disimpan, tidak pernah di-tokenise atau diskor. Tiada latihan sampel THRML dijalankan di sini. Simulator, bukan chip.

**Verdict: boleh skala ke V = 5,000 dan 10,000, tetapi bukan dengan resipi sekarang. Pada K = 1 gradient tepat hanya 85–91% Word2Vec apabila data cukup, jadi syarat ≥ 90% tidak selamat. K = 1.25 memberi 92% (2 seed) dan K = 1.5 memberi 92–95%, tetapi K = 1.5 terlalu lambat disampel (Track D). Resipi praktikal ialah K = 1.25, dan latihan sampelnya belum diuji.**

Istilah: *positif* = satu pasangan jiran sebenar yang dilatih (bersama 5 negatif). *Gain* = AUC − .5. *Nisbah* = gain lengan tepat (ralat hub sendiri) dibahagi gain Word2Vec, kedua-duanya pada lr terbaik yang dicuba. *K* = kekuatan coupling antara hub.

## 1. Data
- Kumpulan: WikiText-103 train, artikel ≥ 5 baris. Dibuang mengikut tajuk: 680 tajuk WikiText-2 dan **semua 2,000** tajuk kumpulan lama (rank 0–1999). Jadi tiada pertindihan dengan DEV/TEST/TEST-2 atau rujukan makna. Empat hash tajuk lama dihasilkan semula dengan tepat.
- Pembahagian mengikut hash tajuk: 100 DEV, 300 TEST, 25,051 TRAIN. 12,000 TRAIN pertama di-tokenise (35.6 juta token). `manifest_split.json`, `manifest_tokens.json`.
- `pipe.py`: token uint16 di disk; pasangan dicabut semasa latihan, tidak disenaraikan. Taburannya sama dengan senarai penuh (chi2/df 1.03 dan 1.02). Pada pasangan yang sama, `fit.py` memberi embedding **serupa tepat** dengan `chain.train` (beza maksimum 0) bagi w2v dan own.

| V | Liputan token | Kiraan perkataan terakhir | MEN /3000 | SimLex /999 | WordSim /353 | Median kemas kini tengah setiap 1M positif |
|---|---|---|---|---|---|---|
| 1,000 lama | – | – | 118 | 44 | 37 | – |
| 1,000 | .658 | 4,014 | 139 | 56 | 39 | 526 |
| 5,000 | .837 | 703 | 899 | 398 | 181 | 76 |
| 10,000 | .897 | 269 | 1,661 | 691 | 267 | 30 |
| 30,000 | .960 | 47 | 2,662 | 975 | 337 | 5.7 |

Liputan ialah kiraan sahaja; tiada skor persamaan dikira.

## 2. Gain pada DEV baharu [exact]
Seed 0 (kecuali dinyatakan); selang 95% ialah bootstrap atas artikel, jadi ia tidak meliputi seed. Batch 256, kecuali K = 1.25, 1.5, 2 dan semua seed 1 pada D = 48 memakai 1024.

| V | D | Positif | Word2Vec (lr) | Tepat K = 1 (lr) | Nisbah K = 1 | Nisbah K = 1.5 (lr .28) |
|---|---|---|---|---|---|---|
| 1,000 | 24 | .6M | .0597 (.14) | .0524 (.4) | .878 [.844, .913] | |
| 5,000 | 24 | .6M | .0415 (.28) | .0338 (.56) | .815 [.749, .878] | |
| 5,000 | 24 | 2.4M | .0836 (.2) | .0763 (.28) | .912 [.893, .930] | |
| 5,000 | 24 | 4.8M | .1000 (.1) | .0891 (.4) | .891 [.875, .907] | **.941** [.924, .956] |
| 5,000 | 24 | 9.6M | .1091 (.07) | .0940 (.2) | .861 [.848, .875] | |
| 5,000 | 48 | 2.4M | .0871 (.14) | .0774 (.2) | .889 [.867, .911] | |
| 5,000 | 48 | 4.8M | .1028 (.1) | .0934 (.28) | .909 [.896, .921] | .947 [.935, .957] |
| 5,000 | 48 | 9.6M | .1133 (.07) | .0988 (.2) | .872 [.861, .884] | |
| 10,000 | 24 | 2.4M | .0787 (.2) | .0708 (.4) | .900 [.880, .920] | |
| 10,000 | 24 | 9.6M | .1115 (.14) | .0946 (.2) | .848 [.833, .863] | **.916** [.906, .926] |
| 10,000 | 48 | 9.6M | .1128 (.14) | .1001 (.28) | .887 [.875, .900] | **.941** [.929, .953] |

Titik utama dengan **2 seed** (V = 5,000, D = 48, 4.8M, lr .28; Word2Vec .1036 pada lr .1):

| K | Gain tepat | Nisbah |
|---|---|---|
| 1 | .0931 | .899 [.888, .911] |
| **1.25** | **.0955** | **.922** [.913, .932] |
| 1.5 | .0973 | .939 [.929, .949] |

- **Jurang membesar dengan data pada K = 1.** V = 5,000, 4.8M → 9.6M: D = 24 .891 → .861; D = 48 .909 → .872.
- **Jurang tertumpu pada perkataan kerap.** V = 5,000, D = 48, 4.8M: nisbah kira-kira .88 bagi pusat rank 0–999 dan .96 bagi rank 1,000–4,999.
- **K ialah tuil yang berkesan.** V = 5,000, D = 24, 4.8M: K = .5 / 1 / 1.5 / 2 memberi .0746 / .0891 / .0941 / .0961. K = 2 (.961) lebih tinggi lagi, tetapi lebih sukar disampel.
- **D:** 24 → 48 menambah kira-kira 5% gain tepat pada K = 1 dan 3% pada K = 1.5 (V = 5,000, 4.8M).
- Seed 1 mengulang seed 0 dalam .0002 bagi tepat dan .0001 bagi Word2Vec (V = 5,000, D = 24, 4.8M), dan dalam .0006 bagi tepat D = 48. Word2Vec D = 48 berbeza .0015 (.1028, .1043), jadi nisbah satu seed boleh berubah kira-kira .01–.02.

## 3. Berapa banyak positif, artikel, lr dan batch
- .6M (resipi lama) terlalu sedikit pada V = 5,000: median 46 kemas kini setiap perkataan tengah, dan gain separuh. Pada 2.4M (182) ia .076; pada 4.8M (365) .089; pada 9.6M (730) .094. Sasaran munasabah ialah **≈ 300–400 kemas kini median**: ~4.8M bagi V = 5,000, ~10M bagi V = 10,000.
- Lebih banyak artikel membantu pada bilangan positif yang sama (4.8M): 500 / 2,000 / 12,000 artikel memberi tepat .0815 / .0853 / .0891 dan Word2Vec .0927 / .0974 / .1000.
- **lr terbaik turun apabila positif bertambah**, bagi kedua-dua model: Word2Vec .28 → .2 → .1 → .07; tepat ~.56 → .28 → .28–.4 → ~.2. Grid kasar: beberapa titik terbaik berada di hujung grid (Word2Vec .28 dan .07; tepat .56 dan .4), dan tepat pada 9.6M serta D = 48 2.4M hanya satu lr. Nisbah di situ mungkin terlalu rendah.
- Batch 1024 sama dengan 256 (tepat lr .28 .0892 lawan .0887; Word2Vec .1000 lawan .1001), walaupun satu baris konteks boleh muncul ~160 kali dalam satu batch. Jadi bilangan update boleh dikurangkan 4×. Kerja sampler bagi setiap positif tidak berubah.
- Perlanggaran dalam batch 256 berkurang dengan V: bahagian positif yang berkongsi perkataan tengah ialah .42 / .27 / .23 pada V = 1,000 / 5,000 / 10,000. Yang kerap berlanggar ialah perkataan kerap, bukan yang jarang.
- Perkataan jarang tidak runtuh jika positif cukup: V = 10,000, 9.6M, D = 48, K = 1.5: rank 5,000–9,999 mendapat .139 lawan .141 bagi Word2Vec. Pada 2.4M ia .073 lawan .076 (D = 24, K = 1).

## 4. Resipi disyorkan untuk larian beku seterusnya
**V = 5,000; 12,000 artikel; 4.8M positif; D = 48; c = 3; L = 2; ralat hub sendiri; batch 1024; K = 1.25; lr tepat dan sampel {.2, .28, .4}; lr Word2Vec {.07, .1, .14}; warm-up bebas 512, S_free 1024.** Word2Vec dan lengan tepat menerima data, batch dan bilangan lr yang sama. V = 10,000 dengan 9.6M selepas itu berjaya.

- Jadual bebas itu datang daripada Track D (D = 96, V = 1,000): pada warm-up 512, slope P(y) .95 ± .07 bagi K = 1.25 tetapi .64 bagi K = 1.5. Ulang semakan itu pada embedding V = 5,000 yang lebih besar normnya sebelum membayar latihan.
- **Jangkaan jujur (inference):** jika sampel kekal ~97% gradient tepat, sampel / Word2Vec ≈ .92 × .97 ≈ .89. Syarat beku patut menuntut tepat / Word2Vec ≥ .90 dan sampel / tepat ≥ .90, bukan sampel / Word2Vec ≥ .90.
- Kerja host: tiada langkah baharu. Update 4× lebih sedikit tetapi 4× lebih besar. Jadual embedding membesar 5–10×.
- Kos (inference, berkadar dengan larian T4 lama pada jadual sekarang, K = 1): D = 48 ≈ USD .08 setiap seed bagi .6M, jadi ≈ .65 bagi 4.8M dan ≈ 1.3 bagi 9.6M. Jadual K = 1.25 di atas menambah jumlah sweep kira-kira 1.3×, jadi ≈ .85 setiap seed dan lr bagi V = 5,000.
- Graf: V tidak mengubah graf setiap pasangan; degree 8, dua warna dan susunan Z1 kekal. K hanya menukar nilai coupling relay (atanh √tanh K). Julat J sebenar Z1: tidak diketahui.
- **V = 30,000 (pelan sahaja):** pipeline sudah menyokongnya, 247 juta pasangan. Untuk ~300 kemas kini median perlu ~50M positif, kira-kira 10× kos V = 5,000. Tokenise semua 25,051 artikel dahulu, kerana perkataan terakhir hanya muncul 47 kali.

## 5. Risiko dan apa yang akan menolaknya
- Semua lr, K dan V dipilih pada DEV yang sama; kebanyakan titik satu seed. semua K > 1 hanya gradient tepat.
- Gain merentas V tidak boleh dibanding terus, kerana pasangan DEV berubah dengan V. Nisbah boleh.
- Punca jurang pada perkataan kerap tidak diuji. Perbandingan dengan purata hub oleh host (pooled) dirancang tetapi tidak dijalankan kerana had masa.
- Ditolak jika: pada V = 5,000 dan K = 1.25, tepat mendapat < .90 Word2Vec pada TEST atau sampel < .90 tepat, atau bias P(y) hub pada warm-up yang mampu dibayar melebihi had Track D.

Skrip: `titles.py` → `tokens.py` → `first.py` (parity, coverage) → `fit.py` / `fitk.py` → `ana.py`. Nota: `tokens.py` pernah berhenti semasa memadam fail sementara selepas output ditulis; `first.py` mengesahkan bilangan token dan menulis manifest. Skrip itu dibetulkan tetapi tidak dijalankan semula. Cache `stream_*.npy` dipadam dan dijana semula secara automatik.
