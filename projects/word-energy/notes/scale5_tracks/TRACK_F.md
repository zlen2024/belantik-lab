# Track F: hakim sembilan set dan kritik pelan (27 Disember 2026)
**Keputusan: `judge9.py` sedia digunakan (beza terbesar daripada nombor terbitan .030). Set ini mempunyai kuasa rendah: model yang benar-benar setanding v4 menang 9/9 hanya kira-kira 0.7%. Rantai boleh diganti dengan satu jadual lookup di host tanpa kehilangan yang jelas pada DEV, jadi "spin bersambung yang melakukan pembelajaran" tidak boleh didakwa.**

**Istilah.** *CI* = selang 95%. *Bootstrap* = ulang kira pada sampel semula. *LUT* = jadual lookup satu input. *Dyad* = SE yang mengira pasangan berkongsi perkataan sebagai berkait.
## 0. Pelanggaran saya, perlu didedahkan
Dry run pertama menilai baseline sebenar melebihi yang dibenarkan: v4, Google News dan Word2Vec dengan purata ditolak, serta subset tanpa pasangan terdedah dan 30k. **Tiada guru, PCA atau student diskor.** Log disimpan: `dry_v1_baselines_scored.log`. Yang terlihat: menolak purata menaikkan Google News 67.84 → 68.79 dan v4 69.08 → 69.76. Lajur centred sudah ada dalam kod sebelum itu. Angka ini tidak boleh dipakai untuk memilih tetapan. Dry mode kini memakai vektor rawak untuk baseline juga.
## 1. Hakim
| Semakan | Hasil |
|---|---|
| v4, Google News, Word2Vec 300, 27 nombor | beza terbesar .030 (YP, float16); had .05: **LULUS** |
| Spearman berpemberat lawan scipy pada sampel berulang, termasuk ties | sama < 1e-8 |
| Dry run penuh; run kedua | siap; lock menolak |
| Pasangan dipakai | SimLex 996, WordSim 353, S 203, R 252, MEN 3,000, MC 30, RG 65, YP 126, Rel-122 100 |
| Tanpa positif Qwen v3 (kaedah audit 23 Dis: `Q.lists`, 10 calon pertama) | 950, 349, 199, 252, 2,953, 29, 61, 124, 99 |
- Seed: skor lengan = purata Spearman. Bootstrap pasangan memakai pasangan unik yang sama merentas set, jadi purata sembilan mengambil kira pertindihan. Bootstrap perkataan bersifat konservatif (≈ 1.7× terlalu lebar jika perkataan tidak berulang), jadi `se_dyad` dilaporkan juga.
- **Cara guna:** salin `judge9.py` dan `exposure.json` ke `sim9_v1/` dan commit; lock ditulis di sebelah skrip. Jangan jalankan salinan kedua. Jalankan di luar had 300 s: B 10,000 dengan semua lengan **belum diukur masanya** (14 jadual, B 500: 14 s).
- `--pca` dikira atas guru yang **sudah** diratakan (p .5). `96:1` ≈ p .5 dan `96:1.5` ≈ p .75 (kawalan terbaik Track A). Jangan guna `96:.5`.
- Fail integer tidak perlu didarab LSB, kerana cosine tidak bergantung pada skala.
## 2. Kuasa [model terbitan sahaja; bootstrap 10,000]
Lebar CI bagi beza v4 − model lain. Student yang mirip Word2Vec: lajur kedua; mirip Google News: lajur ketiga.

| Set | SE satu skor | lebar lawan Word2Vec, pasangan / dyad | lebar lawan Google News, pasangan / dyad |
|---|---|---|---|
| SimLex | 2.9 | 4.6 / 4.9 | 3.1 / 3.6 |
| WordSim | 2.7 | 6.3 / 6.7 | 4.9 / 5.5 |
| WordSim-S | 2.7 | 6.7 / 7.0 | 5.0 / 5.0 |
| WordSim-R | 4.1 | 8.8 / 8.4 | 7.0 / 7.4 |
| MEN | .7 | 2.1 / **3.6** | 1.3 / **2.4** |
| MC | 10.0 | 19.1 / 18.5 | 16.0 / 14.8 |
| RG | 5.8 | 12.7 / 5.4 (tidak stabil) | 10.6 / 8.7 |
| YP | 6.4 | 15.9 / 14.4 | 9.4 / 11.3 |
| Rel-122 | 6.1 | 15.1 / 15.0 | 8.7 / 8.4 |
| purata 9 | – | 4.5 / – | 3.5 / – |

| Soalan [inferens] | Kebarangkalian |
|---|---|
| Benar-benar sama dengan v4, menang 9/9 atas v4 | **.6–.8%** (bebas: .2%) |
| Lebih baik daripada v4 sebanyak 2 / 3 / 5 mata pada setiap set | 20–33% / 36–57% / 66–85% |
| Sebaik v4, 9/9 atas Word2Vec tempatan | 50% (tanpa MC 88%) |
| Sebaik v4, 9/9 atas titik Gaussian / kedua-duanya (L1) | 46% / **27%** |

L1 ialah sebahagiannya undian MC; L3 hampir mustahil dibuktikan. SE satu skor DEV: MTurk 3.9, SimVerb 5.0, purata 3.2.
## 3. Peraturan pooled: adakah spin yang belajar?
DEV, exact, V 5,000, D 96, pasangan dan lr sama (.4), seed 0 / 1; tiada CI:

| Ralat pooled datang daripada | DEV | purata |
|---|---|---|
| Rantai K 1.25 | 54.6 / 53.9 | 54.3 |
| **Tanpa rantai: purata hub K = 0 → LUT host** | 54.2 / 53.0 | **53.6** |
| Sama, dengan noise 32 hub × 8 bacaan | 54.1 / 53.4 | 53.8 |
| Hub tidak dibaca (ralat = purata sasaran − sasaran) | 42.0 / 44.8 | 43.4 |
- LUT tidak ditala: ia ialah respons rantai apabila semua hub menerima bukti sama. Rantai menguatkan bukti 7.4× (cerun 1.03 lawan .14). Itulah sebab K = 0 lalai kalah 10–18 mata.
- Fidelity: rantai .614, LUT .610, LUT dengan noise .576 (rho pasangan rawak). Rantai mungkin lebih tahan noise; belum diuji cukup.
- Selari dengan Track D: K = 0 ditala mengecilkan jurang kepada +1.9 [−.3, +4.0].
- **Boleh didakwa:** kiraan spin THRML membekalkan isyarat (hub dibaca lawan tidak dibaca: ≈ +11, exact; THRML sepadan dengan exact dalam Track C), dan coupling J dalam wheel memberi perubahan on − off. **Host** memilih pasangan, mengira sasaran, menjumlah hub, mendarab ralat dengan kiraan dan menyimpan jadual. **Tidak boleh:** "rantai perlu" atau "spin sahaja belajar".
- **Kawalan yang menunjukkannya:** tambah `lut` exact, 3 seed, di laptop (percuma; kod `F/pool_ctl.py`), dibandingkan dengan rantai exact.
## 4. Kritik PLAN.md
1. **Gate yang tidak boleh gagal:** J = 0 memberi on = off, jadi tiada isyarat secara algebra; guru dikocok juga ~0. Guru ≥ 70 pada MEN hampir pasti, kerana v4 daripada bahan sama sudah 78. Kekalkan sebagai semakan pepijat sahaja, bukan bukti.
2. **L1–L3 menguji guru, bukan spin.** Guru, v4 dan baseline berkongsi Google News dan v2-wide (daripada Word2Vec tempatan). Word2Vec-pasangan-sama, K = 0 dan PCA-96 mesti melalui L1–L3 yang sama.
3. **Readout tidak adil:** student ditolak purata, baseline tidak. Pada DEV: v4 +1.1, Google News +1.3. Gate L2 dan L3 patut memakai versi baseline yang lebih kuat bagi setiap baseline.
4. **"Setanding" jika CI merangkumi 0 adalah salah.** Itu "tidak dapat ditentukan". MEN: gunakan juga dyad.
5. **G2 nisbah purata** boleh lulus walaupun satu set jatuh; laporkan setiap set.
6. **Kebocoran:** skor manusia tidak masuk latihan; semua pasangan sembilan set ada dalam senarai larangan (disemak). Tinggal: 171 perkataan ditambah kerana ujian/DEV, pasangan Qwen dalam v3, dan projek yang sudah tahu skor. Jadi exploratory.
7. **MEN ialah edisi lemma** (`men3000.json`); `MEN.txt` ialah edisi bentuk asal, 2,179 pasangan sama. Nyatakan edisi. Gaussian: 50D dan corpus lain, mungkin edisi lain.
8. **DEV dipakai puluhan kali.** Kelebihan 1–2 mata pada DEV bukan bukti.
9. Lean tidak dijalankan: tuntutan di sini berangka. Bahawa pooled bukan gradient satu loss hanya disemak dengan tangan.
## 5. Ayat gate yang disyorkan (bekukan sebelum skor)
- **G0 semakan pepijat:** |J = 0| dan |dikocok| ≤ 10 pada MEN. Bukan bukti.
- **G1a rantai:** purata 9, spin THRML K 1.25 − K = 0 **ditala** THRML: CI pasangan > 0 dan seed terendah spin > seed tertinggi K = 0. Lulus: "rantai menolong resipi ini". Gagal: "kelebihan rantai tidak ditunjukkan".
- **G1b rantai lawan LUT:** rantai exact − LUT exact, CI > 0. Jika tidak lulus, tajuk mesti berkata satu lookup host boleh menggantikan rantai.
- **G2 sampel:** THRML / exact, purata 9: titik ≥ .95 dan had bawah CI ≥ .90; setiap set ditulis.
- **L1:** titik > Word2Vec tempatan dan > Gaussian pada 9/9. Tulis bilangan menang CI dan "MC tidak dapat ditentukan". Tulis juga siapa antara Word2Vec-pasangan-sama, K = 0 dan PCA-96 yang lulus.
- **L2:** purata 9 − v4 (lebih kuat antara terbitan dan centred): menang jika CI > 0; kalah jika CI < 0; selain itu tidak dapat ditentukan.
- **L3:** titik > v4 dan > Google News (peraturan sama) pada 9/9.
- **Set:** "menang" = CI pasangan > 0 **dan** |beza| > 1.96 × `se_dyad` (medan `robust`).
## 6. Halangan
1. **Perlu keputusan:** syarat berhenti PLAN seksyen 6 (K 1.25 − K 0 < 3 mata DEV selepas penalaan) **sudah tercetus** jika sasaran K = 0 juga ditala (+1.9). Meneruskan run berbayar ialah penyelewengan; catat sebabnya sebelum skor.
2. Bekukan arahan, contrast dan gate dalam commit sebelum lock. Tiada halangan teknikal lain pada hakim.
`power.py` memakai fungsi hakim versi awal dan tidak lagi berjalan dengan versi akhir; `power.log` ialah rekodnya. sha256 `judge9.py`: `942606d5f5d14b3f…`.
