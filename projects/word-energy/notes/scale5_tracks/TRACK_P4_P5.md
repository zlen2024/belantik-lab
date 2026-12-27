# Track P4 dan P5 (27 Disember 2026)
Simulator dan laptop sahaja, bukan chip. DEV sahaja; tiada set akhir atau sembilan set dibuka. Kos USD 0. Skrip: `.tmp/tracks7/P4/`, `.tmp/tracks7/P5/`.

**Keputusan**
- **P5 gagal: tutup laluan rantai pada asas per sweep.** Pada bilangan sweep yang sama, setiap K > 0 memberi noise setara 14–139% **lebih tinggi** daripada K = 0 + lookup, dalam semua sel.
- Pada bilangan **bacaan** yang sama, rantai masih menang: noise kira-kira 60% lebih rendah dengan 8 bacaan jarang.
- **P4 lulus pada 56M pasangan:** +3.32, +2.31, +2.77 mata persetujuan guru, setiap CI > 0. Skor manusia tidak berubah dengan jelas (+.40 [−.81, 1.57]).

**Istilah.** *Sweep* = satu kemas kini semua spin. *Bacaan* = satu kali membaca 32 hub. *Burn-in* = sweep awal yang dibuang. *Lookup* = jadual satu input di CPU. *Noise setara* = noise selepas semua pembaca diletakkan pada skala respons yang sama. *Persetujuan guru* = Spearman cosine student lawan cosine guru.
## 1. P5: kaedah
- Peraturan ditulis sebelum run: `P5/RULES.md`. Kiraan hub THRML sebenar, dibaca setiap 4 sweep hingga 1,408; 256 pasangan × 8 rantai bebas bagi setiap sel.
- Setiap K melalui lookup sendiri ke skala K = 1.25 (respons kepada bukti yang sama pada setiap hub). K = 1.25 tidak diubah.
- Noise setara = SD antara rantai ÷ cerun terhadap nilai tepat. Bias = purata bacaan − nilai tepat.
- Burn-in dipilih bagi setiap K, bajet dan jadual pada set pasangan berasingan (chunk 99) mengikut RMS terendah; diuji pada chunk 100, 101, 102.
- Jadual: `soft_K1.25…_s1` (× 2^-17) dan `final_K1.25…_s0` (× 2^-18). Kedua-duanya dilatih dengan rantai.
- Lulus: noise ≥ 20% lebih rendah daripada K = 0 dalam semua 6 sel satu bajet, dan RMS tidak lebih tinggi.
## 2. P5: sweep yang sama
Nisbah = noise setara ÷ K = 0, julat tiga set pasangan. Lulus memerlukan ≤ .80. RMS dan bias = purata tiga set.

| Jadual, bajet | K | Burn-in | Bacaan | Nisbah noise | RMS | Bias |
|---|---|---|---|---|---|---|
| soft, 256 | 0 | 4 | 64 | 1 | .076 | −.003 |
| | .5 | 8 | 63 | 1.14–1.18 | .089 | −.013 |
| | .75 | 32 | 57 | 1.38–1.50 | .109 | −.017 |
| | 1 | 96 | 41 | 1.59–1.77 | .130 | −.028 |
| | 1.25 | 192 | 17 | 1.73–2.11 | .155 | −.052 |
| soft, 1,408 | 0 | 4 | 352 | 1 | .033 | −.001 |
| | .5 | 4 | 352 | 1.16–1.19 | .039 | −.003 |
| | .75 | 16 | 349 | 1.32–1.39 | .045 | −.004 |
| | 1 | 64 | 337 | 1.50–1.62 | .052 | −.006 |
| | 1.25 | 192 | 305 | 1.80–2.09 | .066 | −.008 |
| final, 256 | 0 | 4 | 64 | 1 | .061 | −.002 |
| | .5 / .75 | 8 / 32 | 63 / 57 | 1.22–1.31 / 1.47–1.52 | .077 / .092 | −.010 / −.012 |
| | 1 / 1.25 | 96 / 192 | 41 / 17 | 1.82–1.83 / 2.04–2.39 | .114 / .143 | −.023 / −.043 |
| final, 1,408 | 0 | 4 | 352 | 1 | .026 | −.000 |
| | .5 / .75 | 16 / 32 | 349 / 345 | 1.17–1.28 / 1.41–1.57 | .032 / .038 | −.001 / −.001 |
| | 1 / 1.25 | 64 / 192 | 337 / 305 | 1.73–1.84 / 2.11–2.38 | .046 / .059 | −.006 / −.006 |

- **Semakan yang memihak kepada rantai:** burn-in terbaik selepas melihat set ujian masih memberi nisbah purata 1.14–2.24. Skala linear tanpa lookup memberi 1.21–2.89. Kesimpulan tidak berubah.
- **Sebab:** varians kiraan hub naik dengan K (tanpa bukti: 4.4 → 33.1), tetapi masa autokorelasi (sweep bagi setiap sampel bebas) naik lebih cepat: kira-kira 5, 22, 52, 115, 245 sweep bagi K 0, .5, .75, 1, 1.25.
- K = 0 menyamai RMS rantai K 1.25 pada 1,408 sweep dengan kira-kira 256–384 sweep, iaitu 4–5× kurang.
## 3. P5: bacaan yang sama (8 bacaan)
| Jadual | Jadual bacaan | K 0 | .5 | .75 | 1 | 1.25 |
|---|---|---|---|---|---|---|
| soft | 256 sweep (burn-in 32, gap 32) | .185 | .118 | **.112** | .124 | .155 |
| soft | 1,408 sweep (burn-in 512, gap 128) | .187 | .112 | .084 | **.069** | .072 |
| final | 256 sweep | .153 | .101 | **.095** | .106 | .142 |
| final | 1,408 sweep | .155 | .095 | .070 | **.061** | .065 |

- Jika bacaan mahal, K = 1 setara atau sedikit lebih baik daripada K = 1.25; dengan bajet pendek, K = .75 terbaik. Pada 256 sweep, K 1 dan 1.25 mempunyai bias −.05 hingga −.12.
- Kos bacaan lawan sweep di chip belum diukur. Itu satu-satunya sebab yang tinggal untuk rantai.
## 4. P4: latihan lebih banyak dan D lebih besar
Lookup momen tepat, s 1.2, lr .8, 30,168 perkataan, guru lama (`teacher_default`), kelas `Dev`, bootstrap pasangan 4,000. Beza lawan 28M D 96 bagi seed yang sama.

| Lengan | Persetujuan guru, seed 1 / 2 / 3 | Purata | Beza purata [CI] | Beza manusia, seed 1 / 2 / 3 | Purata [CI] |
|---|---|---|---|---|---|
| 28M, D 96 | 81.98 / 85.01 / 83.43 | 83.5 | – | – | – |
| **56M, D 96** | 85.30 / 87.33 / 86.20 | 86.3 | +2.80 [1.80, 3.92] | +.62 / +.98 / −.41 | +.40 [−.81, 1.57] |
| 112M, D 96 | 86.80 / 88.20 / 87.60 | 87.5 | +4.06 [2.66, 5.64] | +.34 / +1.03 / −1.50 | −.04 [−2.01, 1.83] |
| 56M, D 192 | 88.97 / 88.87 / 89.73 | 89.2 | +5.72 [4.38, 7.38] | −1.10 / +.58 / +2.16 | +.55 [−1.39, 2.32] |

- **Kill tidak tercetus:** 56M menambah 3.32 [1.72, 5.06] pada seed 1.
- **56M lulus** syarat beku, sama ada syarat manusia dibaca pada setiap seed atau pada purata.
- **112M dan D 192** lulus syarat guru pada setiap seed. Syarat manusia lulus pada purata (cara `sim9_v2` A2) tetapi gagal jika dibaca pada setiap seed. Peraturan beku tidak menyatakan yang mana.
- Pulangan mengecil: 56M → 112M hanya +1.50, +.88, +1.40; CI seed 2 merangkumi 0. D 96 → 192 pada 56M: +3.67, +1.54, +3.54; CI seed 2 merangkumi 0.
- Jurang ke 100 mengecil 17% (56M), 25% (112M) dan 35% (D 192).
- **Tafsiran:** student lebih setia kepada guru, tetapi tiada bukti ia lebih baik menurut manusia. Skor manusia DEV kekal 54–55.
- **Cadangan:** 56M D 96 sebagai resipi asas. D 192 hanya jika fidelity penting, kerana ia menggandakan field dan hub (64).
## 5. Had
- P5: satu topologi, 32 hub, satu cara baca (purata hub). Gap terkecil 4 sweep. Tiada CI formal pada nisbah; setiap sel 256 × 8. Bias mutlak masih boleh memberi kesan pada latihan, yang tidak diuji di sini.
- P4: momen tepat, tiada noise sampel. Kos THRML pada 56M belum dibayar. D 192 memakai lookup yang dikira daripada rantai 32 hub, tidak dikira semula untuk 64 hub. Saiz DEV hanya mengesan beza manusia kira-kira 1–2 mata.
- P4 memakai guru lama; guru baharu daripada P2 tidak diuji.
- **Tidak dibuat:** graf model sebelum latihan dan log MLflow. Metadata ringkas ada dalam `P4/model_record.json`.
