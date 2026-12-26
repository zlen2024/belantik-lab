# Track E: berapa banyak kualiti teacher yang graf spin boleh simpan (D, K, graf)

26 Disember 2026. Claude Opus 5.6. Garis DISTILL. Simulator, bukan chip. V = 4,997 (3 perkataan tiada dalam gnews). Tiada penanda aras manusia, TEST atau Modal dibuka/digunakan. **Tiada latihan THRML penuh**: latihan ialah exact atau surrogate; THRML hanya untuk mixing fasa bebas.

**Verdict: PCA teacher mengatasi model spin pada setiap D dan setiap ukuran, dan jaraknya membesar dengan D. Rantai masih perlu: ia menggandakan recall berbanding K = 0. Antara tetapan yang ada susunan Z1 bersijil, D = 96, K = 1.25 ialah pilihan kos–kualiti yang munasabah. Hub yang membawa 6 dimensi memberi lebih banyak daripada menggandakan D, tetapi susunan Z1-nya tidak dijumpai.**

## Tetapan
- Teacher: gnews, dinormalkan, purata ditolak, dinormalkan semula. Positif: w seragam, v ~ softmax(cos/.1) atas 100 jiran teratas (perplexity latihan 45). Negatif: 5, daripada marginal v.
- 10% edge jiran (tanpa arah) disimpan daripada positif: separuh `val` (memilih lr), separuh `rep` (dilaporkan). Ia masih boleh muncul sebagai negatif rawak.
- 4.8M positif, batch 1,024. lr spin .8, Word2Vec .2 (D ≤ 48) dan .1 (D ≥ 96). lr spin ditala pada D = 48 (.4/.8/1.6) dan dipakai semula pada D lain; lr Word2Vec tidak diuji bawah .2 pada D ≤ 48. Pada D = 48, K = 1.25, lr .4 dan .8 seri (.292 / .288).
- **hold10** (ukuran utama): recall@10 jiran `rep` selepas jiran latihan/val dibuang. **rsa**: Spearman cosine pelajar lawan teacher atas 300k pasangan rawak. **corp**: gain corpus DEV (AUC − .5), bacaan cosine. Cosine = vektor tengah + konteks, purata ditolak.

## 1. D dan K [exact; seed 0; † = purata seed 0, 1]
hold10:
| D | K = 0 | K = 1 | K = 1.25 | K = 1.5 | c = 6, K = 1.25 | Word2Vec | PCA |
|---|---|---|---|---|---|---|---|
| 24 | .118 | .211 | .210 | .216 | – | .318 | .261 |
| 48 | .133 | .240 | .288 | .315 | .320 | .382 | **.408** |
| 96 | .152† | .276 | .308† | .342† | .352† | .410† | **.574** |
| 192 | – | .284 | .323† | .363 | .373† | .434† | **.809** |

rsa / corp (teacher sendiri: 1 / .071):
| D | K = 0 | K = 1.25 | c = 6, K = 1.25 | Word2Vec | PCA |
|---|---|---|---|---|---|
| 24 | .40 / .030 | .44 / .045 | – | .49 / .055 | .77 / .068 |
| 48 | .39 / .029 | .50 / .050 | .52 / .054 | .52 / .059 | .84 / .069 |
| 96 | .42 / .032 | .54 / .056 | .56 / .059 | .52 / .059 | .90 / .070 |
| 192 | – | .55 / .057 | .58 / .060 | .54 / .060 | .97 / .070 |

- Beza seed ≤ .005 dalam hold10 bagi enam konfigurasi yang diulang. Hanya dua seed, tiada selang keyakinan.
- Pada D = 24 Word2Vec mengatasi PCA dalam hold10 (.318 lawan .261), tetapi PCA menang dalam rsa dan corp pada semua D.
- **Kesan rantai kekal dengan data teacher:** K = 0 → 1.25 pada D = 96: .152 → .308. K = 1.5 menambah .034 lagi.
- D 96 → 192 pada K = 1.25 hanya +.015. Had pada pelajar bukan D sahaja: Word2Vec 14.4M positif pada D = 192 mendapat .445 (1 seed), masih jauh di bawah PCA. Punca yang mungkin [inference]: top-100 membuang maklumat tentang pasangan jauh, sedangkan PCA melihat vektor penuh.
- Gain corpus teacher sendiri .071; jadi pasangan teacher ini bukan cara untuk menaikkan gain corpus.

## 2. Graf lain, D = 96, seed 0 [hold10 exact; tau dan slope THRML]
Slope = slope P(y) selepas warm-up 512 (1 = sempurna). n8 = bilangan bacaan bebas setara daripada 8 bacaan, jarak 128, selepas warm-up 256 (bias termasuk).
| Graf | hold10 | tau | slope 512 | n8 | degree maks |
|---|---|---|---|---|---|
| rantai K = 0 | .151 | 3 | 1.00 | 8.0 | 8 |
| rantai K = 1 | .276 | 55 | .99 | 7.4 | 8 |
| **rantai K = 1.25** | .310 | 111 | .98 | 4.9 | 8 |
| rantai K = 1.5 | .342 | 177 | .96 | 3.1 | 8 |
| K = 1.5, dua relay selari | sama (exact) | 231 | .82 | 1.7 | 10 |
| K = 2, dua relay selari | .372 | > 800 | .50 | .4 | 10 |
| skip 1, .4 | .367 | > 340 | .66 | .9 | 10 |
| ladder 1, 1 | .378 | > 700 | .43 | .4 | 9 |
| wheel c = 4, K = 1.25 | .325 | 126 | .96 | 3.9 | 10 |
| **wheel c = 6, K = 1.25** | .350 | 145 | .97 | 4.1 | 14 |
| satu hub untuk semua (had atas, tidak boleh dibina) | .383 | – | – | – | – |

- Semua graf yang disampel dua warna dan degree ≤ 16.
- **Dua relay selari ditolak:** gradient exact sama, tetapi mixing lebih perlahan. Ladder dan skip ditolak: gain naik, tetapi sampler belum hampir seimbang selepas 512 sweep.
- **Ring (D = 48):** .300 lawan .288, satu seed; terlalu kecil untuk didakwa. Mixing dan susunannya tidak diuji.
- c = 6 berkongsi bukti atas lebih banyak dimensi bagi setiap hub. Pada K = 0 pun ia naik (.189 lawan .151).

## 3. Mixing pada D = 96 dan 192 [THRML, seed 0, 256–512 pasangan]
Bias / slope P(y) selepas warm-up:
| Tetapan | tau | 256 | 512 | 1,024 |
|---|---|---|---|---|
| D 96, K 1.25 | 111 | −.009 / .95 | −.004 / .98 | +.005 / .99 |
| D 192, K 1.25 | 114 | −.007 / .95 | −.002 / .99 | −.000 / 1.00 |
| D 96, K 1.5 | 177 | −.022 / .87 | −.010 / .96 | −.004 / .99 |
| D 192, K 1.5 | 198 | −.029 / .78 | −.012 / .91 | −.004 / .99 |
| D 96, c 6, K 1.25 | 145 | −.020 / .91 | −.009 / .97 | −.004 / 1.01 |
| D 192, c 6, K 1.25 | 156 | −.027 / .83 | −.016 / .92 | −.007 / .97 |

Ralat piawai slope .01–.05. Warm-up 512 memadai bagi K = 1.25, c = 3 sehingga D = 192; K = 1.5 dan c = 6 memerlukan kira-kira 1,024.

## 4. Surrogate dan kos
Surrogate = momen exact + noise kiraan S = 512; hub dicabut bersama n kali. lr .4, seed 0. Ia tidak memasukkan bias warm-up atau pembundaran integer. n diambil daripada mc, dibundarkan.
| Tetapan | n | hold10 surrogate | exact | Kos sweep setiap pasangan |
|---|---|---|---|---|
| D 96, K 0 | 8 | .164 | .152 | .41 |
| D 96, K 1 | 5 | .277 | .276 | 1.2 |
| **D 96, K 1.25** | 5 | .309 | .308 | **2.0** |
| D 96, K 1.5 | 3 | .338 | .342 | 2.6 |
| D 96, c 6, K 1.25 | 4 | .348 | .352 | 2.4 |
| D 192, c 6, K 1.25 | 4 (diukur 3.3) | .368 | .373 | ~4.9 |

Kos = kemas kini spin [kiraan], 1 = D 48, K 1.25 sekarang. Warm-up 256 (K 1, jarak 64), 512 (K 1.25), 1,024 (K 1.5 dan c 6); jarak 128. D 48 = 1, D 192 K 1.25 = 4.0, D 24 = .5. lr surrogate (.4) dan exact (.8) berbeza, jadi beza kecil bukan kos noise yang tulen.

**Kualiti setiap kos (K = 1.25):** D 48 → 96: +.020 untuk 2×. D 96 → 192: +.015 untuk 2× lagi. K 1.25 → 1.5 pada D 96: +.034 untuk 1.28×. Jadi K lebih kuat atau c lebih besar ialah pembelian yang lebih baik daripada D = 192.

## 5. Susunan Z1 ideal (`certificate`; bukan run chip)
- Rantai c = 3, susunan padat (Track D, disemak semula): D 48 = 40 × 38, 289 site; **D 96 = 44 × 66, 561 site, 848 edge**; D 192 = 80 × 70, 1,129 site. Semua lulus, degree 8. K tidak mengubah site.
- c = 4, 5 dan 6 dengan L = 2: **tiada susunan dijumpai**, walaupun sebagai jalur tunggal (120 kombinasi pautan setiap c, bajet carian terhad). Carian yang sama menjumpai c = 3 serta-merta. c = 6 juga gagal dalam susunan berbaris sehingga luas 134 (c = 4: 104). Carian c = 6 dengan L = 4 tamat masa tanpa keputusan. Ini bukan bukti mustahil.
- c = 4, L = 3 mempunyai sijil lama (`periodic_c4_L3.json`), tetapi mixing L = 3 tidak diukur.
- Selekoh panjang pada susunan padat memperlahankan hub (Track D, K = 1). Mixing di bahagian 3 ialah bagi rantai lurus; **K = 1.25 pada susunan padat belum diukur**.

## 6. Resipi
**D = 96, rantai c = 3, L = 2, K = 1.25, J = 1**, 543 spin dan 830 edge pada rantai lurus; 561 dan 848 pada susunan padat 44 × 66; degree 8. gnews top-100, tau .1; 4.8M positif, batch 1,024, 5 negatif daripada marginal v. Warm-up 512, 8 bacaan jarak 128, S = 512 menurun. lr .4 (skala gradient exact); LSB untuk peraturan integer belum ditala.
- Calon kedua: K = 1.5 dengan warm-up 1,024. Uji THRML dahulu.
- Jika kos lebih penting: D = 48, K = 1.25 (separuh kos, −.020).
- Host: memilih pasangan, menulis field, menukar program fasa, membilang spin, mengemas kini jadual. Tidak berubah.

## 7. Risiko
- PCA lebih mudah dan lebih baik. Model spin tidak boleh dibenarkan atas kualiti distillation sahaja.
- rec10 dan hold10 diukur terhadap gnews sendiri; ia bukan bukti makna yang lebih baik bagi manusia.
- Satu teacher, satu tau, satu k. Perbandingan dengan model spin dari kosong pada ukuran fidelity ini tidak dibuat; J = 0 tidak dilatih di sini.
- Mixing diukur pada embedding exact yang sudah terlatih, bukan sepanjang latihan.
- Saiz, julat J/h dan ketepatan Z1: tidak diketahui.

## 8. Apa yang menyangkal
1. Latihan THRML D = 96, K = 1.25 memberi < .90 hold10 exact (< .28) pada 3 seed.
2. K = 0 dengan sampel THRML yang sama menyamai K = 1.25: rantai tidak perlu.
3. Data soft penuh atau tau lain mengubah susunan D/K/c di atas.

Kod: `.tmp/tracks3/E/` (`lib.py`, `go.py`, `mc.py`, `place.py`, `lone.py`); data: `res.jsonl`, `mc.jsonl`, `seq.log`, `seq5.log`.
