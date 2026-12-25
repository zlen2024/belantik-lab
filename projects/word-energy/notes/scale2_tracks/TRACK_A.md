# Track A: peraturan pembelajaran setempat, kiraan sahaja

26 Disember 2026. Simulator, bukan chip. Semua skor ialah DEV v1 lama (exploratory). Skrip dan log: `.tmp/tracks2/A/`.

**Verdict: calon utama (contrastive dua fasa) tepat dari segi matematik tetapi terlalu bising: noise 2.5× (terlatih) hingga 5× (awal) berbanding peraturan sekarang, dan gain surrogate jatuh ke 84–89% gradient tepat. Pilihan yang lebih baik ialah "gate satu bit": host baca SATU sampel hub, bandingkan dengan label, dan jika tidak sama, tambah atau tolak beza kiraan spin. Tiada ralat pecahan dan tiada darab. Ia perlu 4× lebih banyak pasangan. Latihan THRML penuh belum dijalankan.**

## Istilah
- **N/S (noise/signal):** rms(anggaran − tepat) / rms(tepat). Kecil lebih baik.
- **Surrogate:** latihan dengan momen tepat + noise sebesar yang diukur dalam THRML; bit hub diambil daripada rantai hub tepat. Bukan latihan THRML.
- **Fasa on / off:** hub dikunci +1 / −1. **Gate:** syarat ya/tidak yang membenarkan kemas kini.

## 1. Identiti [tepat, enumerasi pada graf sebenar, M = 2, termasuk a, b, c, relay, field_f]
| Bentuk | Beza maksimum daripada `rw.own_grad` |
|---|---|
| E_bebas[s] − E_kunci(y=label)[s] | 8e-8 (had float32 pemberat) |
| E_bebas[ (y_b ≠ label) · (s − E_kunci[s]) ] | 8e-8 |

- Fasa terkunci pada gadget dan fasa terkunci pada edge terus s-a / t-b memberi min yang sama (beza min ≤ .0003, THRML).
- Jadi satu Hamiltonian cukup; hanya bias hub berubah. Tetapi spin s, t pada gadget lambat: tau ≈ 6, manakala edge terus dengan dua replika ≈ .65 (setara).

## 2. Noise [THRML, 256 pasangan, 12 ulangan (D = 24) / 8 (D = 48)]
Terlatih = embedding sampel lr .28 seed 0. Awal = N(0, .1).

| Peraturan | Sweep | D24 terlatih | D24 awal | D48 terlatih | D48 awal |
|---|---|---|---|---|---|
| **Sekarang** (ralat × beza momen) | 2048 | **.38** | **.80** | **.41** | **.83** |
| Contrastive, gadget | 2048 | .97 | 3.99 | 1.06 | 4.06 |
| Contrastive, kunci pada s-a/t-b | 2048 | .74 | 2.92 | .80 | 2.97 |
| Contrastive, nombor rawak sama | 2048 | .64 | 2.63 | .70 | 2.67 |
| Gate setiap sweep, berpasangan | 2048 | .65 | 2.68 | .72 | 2.72 |
| Gate setiap sweep, min terkunci | 2048 | .50 | 1.87 | .54 | 1.92 |
| 8 bit hub, setiap satu gate blok 128/64 (10 ulangan) | 2336 | .47 | 1.05 | .50 | 1.08 |
| 1 bit hub, 512/256 | 1057 | 1.06 | 1.68 | 1.06 | 1.72 |
| 1 bit hub, 128/64 | 481 | 1.19 | 2.90 | 1.22 | 2.99 |

Sweep dalam enam baris pertama tidak termasuk warm-up; baris lain termasuk.

- Slope semua peraturan .98–1.03, kecuali satu: **nombor rawak sama + gate setiap sweep bias** (slope .96–.97, bias relatif −.06 hingga −.08). Rantai terkunci menjadi berkorelasi dengan hub bebas, jadi identiti gate tidak lagi sah. Jangan guna. Contrastive biasa dengan nombor rawak sama tidak bias.
- Punca noise: peraturan sekarang mendarab noise momen dengan ralat, jadi noise kecil apabila ralat kecil. Contrastive mengekalkan noise penuh; bagi negatif terlatih N/S 1.84 lawan .75.
- Nombor rawak sama antara dua fasa ialah ciri simulator. Sama ada Z1 boleh melakukannya: tidak diketahui.

**Gate satu bit, S_on = S_off = S [THRML, 24 ulangan, D24 terlatih; D48 serupa]:**
| S | Warm bebas | Sweep | Slope gradient | Bias P(y) | Slope P(y) | N/S |
|---|---|---|---|---|---|---|
| 128 | 256 | 545 | 1.013 ± .009 | .000 ± .003 | 1.03 ± .07 | 1.17 |
| 8 | 256 | 305 | 1.023 ± .011 | (sama) | (sama) | 2.34 |
| 128 | 128 | 417 | .993 ± .007 | −.013 ± .003 | .82 ± .05 | 1.15 |
| 128 | 64 | 353 | 1.003 ± .006 | −.033 ± .004 | .60 ± .06 | 1.10 |

- **Warm-up 256 tidak boleh dipotong.** Slope gradient tidak menunjukkan masalah ini; slope P(y) menunjukkannya (D48 warm 64: .46). Warm 256 pada D48 memberi slope P(y) .89 ± .04, bias −.004 ± .002: sedikit rendah.
- Hanya ~26% kenaikan bukan sifar; selebihnya wheel dilangkau.

## 3. Gain [surrogate]
**600k positif, D = 24, lr .28, seed 0, 1.** Tepat .0573.

| Peraturan | Gain | / tepat |
|---|---|---|
| Sekarang 1024/512/512 | .0559 | .98 |
| 8 bit hub bergate blok (dimodelkan 6 bit bebas) | .0552 | .96 |
| Sama, integer sahaja (lr .25) | .0546 | .95 |
| Gate setiap sweep, min terkunci | .0540 | .94 |
| Contrastive, nombor rawak sama | .0522 | .91 |
| Contrastive, s-a/t-b | .0511 | .89 |
| Contrastive, gadget | .0479 | .84 |
| 1 bit hub 128/128 | .0465 | .81 |
| 1 bit hub, S = 16 | .0381 | .67 |
| Sign sahaja (kenaikan −1/0/+1) | .0284 | .50 |

lr lebih rendah (.14, .2) tidak membantu contrastive s-a/t-b (.0432, .0494) atau 1 bit (.0413, .0453). Sign diuji pada satu lr sahaja. D = 48, seed 0: tepat .0610, sekarang .0593, 8 bit .0577, contrastive s-a/t-b .0554.

Semakan surrogate: ia memberi "sekarang / tepat" = .98; THRML sebenar .97 (TEST-2).

**2.4M positif (4×), rantai pendek.** FIT ada 2,116,196 pasangan, jadi ~1.1 pusingan.

| Lengan | D = 24 | D = 48 (seed 0) |
|---|---|---|
| Tepat, lr .14 | .0670 (seed 0, 1) | .0704 |
| **1 bit hub 128/128, lr .14** | **.0637** (seed 0, 1) | **.0664** |
| **1 bit hub, integer sahaja, lr .125** | **.0631** (seed 0, 1) | tidak dijalankan |
| Word2Vec (lr terbaik daripada .07/.14; D48: .14 sahaja) | .0755 | .0755 |

- Pada jumlah sweep yang hampir sama, 4× pasangan dengan 1 bit (.0637) mengatasi 1× pasangan dengan jadual sekarang (.0559). **Sebabnya ialah data lebih banyak**, bukan peraturan yang lebih baik: 95% daripada tepat pada data yang sama.
- Word2Vec mendapat faedah lebih besar daripada data tambahan. Nisbah kepada Word2Vec: 1 bit .84 (D24), .88 (D48); gradient tepat .89, .93.
- Peraturan sekarang pada 4× pasangan (4× sweep) tidak selesai diukur.

## 4. Resipi
**Gate satu bit, integer sahaja.** Setiap pasangan:
1. Fasa bebas: warm-up 256, baca hub **sekali** (M bit).
2. Fasa on dan off pada edge s-a / t-b, S sweep setiap satu, warm-up on 32. Kira spin +1 (dua replika).
3. Bagi setiap wheel: y = label → langkau. y = 1, label 0 → jadual −= (kiraan on − kiraan off). y = 0, label 1 → jadual += beza itu.

Parameter: K = 1, J = 1, c = 3, L = 2. Jadual embedding int16 dengan LSB 2^-10 (lr .125 / 128). **lr menurun dengan memendekkan S**: 128, 64, 32, 16, 8, mengikut kuasa dua terdekat kepada (1 − t). Jadi tiada darab lr. 2.4M positif, batch 256 + 5 negatif, seed 0–2, D = 24 dan 48.
Purata 424 sweep sepasang; jumlah run .73× jadual sekarang (2336 × 600k).

Jika 4× pasangan terlalu mahal bagi I/O: 8 bit hub setiap 64 sweep, setiap bit gate blok 128/64. Sweep sama seperti sekarang, tiada darab, ~96% daripada tepat.

## 5. Lejar kerja host, sepasang latihan, D = 24 (M = 8)
"Mentah" = 1 bit setiap spin yang dibaca. "Kiraan" = jika pembilang ada di sebelah chip (int16). Sama ada Z1 ada pembilang: tidak diketahui.

| Peraturan | Operasi host | Mentah | Kiraan | Program |
|---|---|---|---|---|
| Sekarang | 8 tolak label, 48 tolak momen, **48 darab ralat**, **48 darab lr**, 48 tambah | 18,944 B | 208 B | 3 |
| Contrastive, gadget | 48 tolak, 48 shift, 48 tambah; hub tidak dibaca | 12,288 B | 192 B | 1 Hamiltonian, bias hub berubah |
| Gate setiap sweep | baca hub dan spin bersama setiap sweep; AND, kira | 13,312 B | perlu logik gate | 1 |
| 8 bit bergate blok | 64 banding bit, 384 tolak, tambah jika gate terbuka, shift lr | 18,440 B | 1,544 B | 3 |
| **1 bit, integer** | **8 banding bit; ~13 tolak dan ~13 tambah integer (26% daripada 48)** | ~1,620 B | 193 B | 3 |

Setiap run, resipi 1 bit memakai 4× pasangan: mentah ~6.5 kB lawan 18.9 kB; kemas kini ~50 lawan 48; tetapi **tulisan field h, g menjadi 4×**.

Dibuang: tolak label pecahan, darab ralat, darab lr, purata float.
Kekal: pilih pasangan dan negatif, baca jadual, tulis h dan g, tukar program tiga fasa, tambah integer pada jadual, skor. Contrastive gadget ialah satu-satunya yang juga membuang tukar coupling, dengan harga noise di atas.

## 6. Graf
Tiada perubahan: degree maksimum 8, dua warna, placement sama. Contrastive gadget lebih mudah kerana coupling tidak berubah.

## 7. Risiko
- Surrogate menganggap noise Gaussian dan bebas antara elemen; tau diselaraskan pada D = 24.
- 1–2 seed; DEV lama; lr hampir tidak ditala pada 4× data.
- S = 8 pada hujung jadual: warm-up menguasai kos (289 daripada 305 sweep).
- Host masih melakukan satu perbandingan bit. Ini bukan latihan tanpa host.
- **Rantai kekal (persistent) tidak diukur.** Setiap pasangan menukar semua field, jadi manfaatnya belum diketahui.

## 8. Yang akan menyangkalnya
Latihan THRML 1 bit integer (4×, 3 seed) mendapat < .90 daripada gradient tepat pada data yang sama; atau kawalan J = 0 / label dikocok memberi gain > .002; atau K = 0 menyamai K = 1.
