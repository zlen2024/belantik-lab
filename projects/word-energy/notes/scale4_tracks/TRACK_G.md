# Track G: sasaran guru (teacher target) untuk mencari blok makna

26 Disember 2026. CPU, gradient dan skor **exact** kecuali dilabel; **tiada sampling THRML, bukan chip**. Semua nombor [measured] kecuali dilabel.

**Verdict.** Ya, separuh: field pseudo-word yang bermula **rawak** belajar blok makna tanpa label (SENSE .565, 3/3 seed; tanpa konteks .500). Tetapi ladder **tidak melebihi sasaran gurunya sendiri** (M .698 lawan .724), dan guru tanpa konteks langsung pun lebih baik (M .734). Rantai menaikkan M +.017 atas hub dikongsi K = 0, **melalui TOPIC sahaja, bukan SENSE**. Peraturan integer 0..8 kehilangan kelebihan itu.

## 1. Sasaran
Vector guru w = satu campuran sahaja: `m_w = unit(f_A X_A + f_B X_B)`, f = kekerapan latihan, X = Google News (gnews, purata ditolak). A dan B dibuang daripada konteks dan calon; vector berasingan tidak pernah masuk sasaran. `q_c` = konteks dipurata berpemberat idf.

| Sasaran | Formula | Sifat |
|---|---|---|
| add | cos(v, m + .5q) | penambahan vector |
| att | cos(v, m + 2r), r = purata 60 jiran m, softmax mengikut padanan dengan q (β = 2) | bukan penambahan |
| **and (dipilih)** | p = σ((cos(v,m)/SD − 2)/.7) × σ((cos(v,q)/SD − 1)/.7), SD = .088 | v mesti dekat w **dan** padan konteks |

Calon setiap kemunculan: 8 daripada 60 jiran teratas m_w, 4 jiran perkataan konteks, 4 rawak. Student melatih field w sahaja (48 nombor, mula N(0, .1)); jadual lain beku (warm start distilled `gnews+v3`, sampel seed 0–2). Konteks ×3 dan K = 1.25 diambil daripada pelan.
Loss = BCE(σ(a·S(v|w,c) + b), p), a dan b dua scalar global dipelajari di host. Adam .05, 500 langkah, 4 kemunculan setiap perkataan setiap langkah.

**Pilihan dan data.** Bentuk sasaran, pemalar dan lr dipilih pada panel lama (150 pasangan, label digunakan untuk menskor). Panel C ialah semakan resipi yang sudah tetap, tetapi 20/200 perkataannya ada dalam panel lama dan ia juga DEV. Baris λ di bawah ditunjukkan semua, bukan dipilih.

## 2. Keputusan utama: panel bersih Track C (100 pasangan, 3,200 kemunculan)
Bootstrap atas pasangan. Baris terlatih = purata seed 0, 1, 2.

| Kaedah | SENSE | TOPIC | M |
|---|---|---|---|
| **Ladder K = 1.25, dilatih** | **.565** | .831 | **.698** (.701 / .695 / .698) |
| ladder sama, konteks dikocok semasa skor | .498 | .844 | .671 |
| ladder sama, tanpa konteks | .500 | .863 | .681 |
| Ladder dilatih dengan konteks dikocok (seed 0 sahaja) | .515 | .836 | .676 |
| Hub dikongsi K = 0, resipi sama | .569 | .794 | .681 (.681 / .682 / .681) |
| Penambahan vector **dilatih**, resipi sama | .553 | .777 | .665; tanpa konteks .686 |
| Ladder, peraturan integer (surrogate) | .557 | .784 | .670 (.673 / .668 / .669) |
| **Sasaran guru `and`, diskor terus** | .636 | .812 | **.724** |
| Sasaran `and`, konteks dikocok | .494 | .894 | .694 |
| Sasaran `att` | .598 | .840 | .719 |
| Guru: campuran sahaja (tanpa konteks) | .500 | .968 | **.734** |
| Guru: campuran + .25 / .5 / 1 konteks | .526 / .548 / .582 | .934 / .868 / .691 | .730 / .708 / .636 |
| Jadual spin sama: campuran + 0 / .25 / .5 / 1 konteks | .500 / .530 / .554 / .589 | .859 / .820 / .766 / .635 | .679 / .675 / .660 / .612 |
| PCA-48: campuran + 0 / .25 / .5 / 1 konteks | .500 / .530 / .557 / .596 | .930 / .892 / .832 / .676 | .715 / .711 / .694 / .636 |
| PCA-48, peraturan `and` di host, tanpa latihan | .648 | .742 | .695 |

Beza berpasangan, ladder (purata 3 seed) tolak lawan, CI 95%:

| Lawan | ΔM | ΔSENSE |
|---|---|---|
| Hub dikongsi K = 0 dilatih | **+.017 [+.012, +.021]**, 3/3 seed > 0 | −.003 [−.008, +.001] |
| Penambahan dilatih | +.033 [+.028, +.039] | +.013 [+.005, +.020] |
| Penambahan jadual sama, λ = .25 / λ = 0 | +.023 [+.012, +.034] / +.019 [+.006, +.032] | +.035 / +.065 |
| PCA-48, λ = .25 / tanpa konteks | **−.013 [−.023, −.003]** / **−.017 [−.030, −.004]** | +.035 / +.065 |
| Sasaran guru `and` | **−.026 [−.035, −.016]** | **−.071 [−.080, −.061]** |
| Ladder dilatih dengan konteks dikocok (seed 0) | +.026 [+.016, +.036] | +.057 [+.042, +.072] |

## 3. Jawapan kepada soalan
1. **Adakah ladder melebihi gurunya? Tidak.** Ia mewarisi sebahagian isyarat sasaran; tiada bukti ia mengumpul maklumat merentas kemunculan.
2. **Adakah ia hanya menyalin penambahan vector?** Tidak tepat. Sasaran `and` bukan penambahan, dan ladder mengalahkan penambahan pada jadual spin yang sama. Tetapi peraturan `and` boleh dikira di host dengan PCA-48 tanpa latihan, dan M-nya setara (ΔM +.003 [−.009, +.014]) dengan SENSE lebih tinggi (.648).
3. **Adakah konteks membantu landscape?** Dalam ladder ya: M .681 tanpa konteks → .698. Dalam ruang guru, konteks tidak menaikkan M (.734 → .724).
4. **Adakah wheel mengkhusus? Ya, secara sederhana.** Kecenderungan wheel b = log R kepada jiran A tolak jiran B.

| | Wheel bersebelahan sama tanda (kebetulan ≈ .5) | Korelasi sisi calon lawan sisi konteks | Saiz kecenderungan |
|---|---|---|---|
| Ladder (3 seed) | **.651 / .637 / .648** | .499 / .464 / .497 | .50 |
| Hub dikongsi K = 0 | .489 / .521 / .523 | .502 / .525 / .515 | .54 |
| Ladder, latihan dikocok | .521 | .388 | .29 |

Rantai membentuk blok bersebelahan; K = 0 mengkhusus setiap wheel tetapi tanpa blok. Korelasi mempunyai garis dasar tinggi (.39 walaupun dikocok) kerana kedua-dua sisi guna field w yang sama; jangan baca .50 sebagai ketulenan.

## 4. Siling (panel lama, seed 0, 700 langkah)
| | SENSE | TOPIC | M |
|---|---|---|---|
| Sasaran `and` | .647 | .800 | .724 |
| Ladder `and` | .582 | .834 | .708 |
| **ORACLE**: sasaran daripada vector perkataan benar bagi setiap kemunculan | .626 | .830 | .728 |

Walaupun dengan label benar, resipi ini hanya sampai M .728. Jadi had utama bukan sasaran sahaja: 48 nombor setiap perkataan, jadual spin beku dan konteks yang dipurata turut mengehadkan [inferred]. Pada panel lama, 200 → 700 langkah menaikkan M .676 → .708, jadi 500 langkah pada panel C **mungkin belum tepu**.

## 5. Peraturan kiraan integer 0..8
    y = floor(8p + u), u ~ U(0,1)                      sasaran guru, 0..8
    n = bilangan hub calon bernilai +1 dalam 8 bacaan   ramalan model, 0..8
    Δh = lr · (y − n) · [ (on − off) dengan v  −  (on − off) tanpa v ]

Kurungan ialah ∇S dalam dua fasa; satu integer (y − n) dikongsi semua wheel, jadi wheel yang tidak setuju tidak ditolak ke label seperti peraturan lama. Clip |h| ≤ 4.
- **Surrogate:** n ~ Binomial(8, purata P(d_b = +1)) exact, dan dua fasa guna moment exact. Hingar kiraan sebenar dan bias sampler tidak dimasukkan.
- lr ∈ {.002, .008, .03} pada panel lama, 300 langkah: M .643 / .666 / .674. Yang terbaik ialah hujung grid, jadi lr belum optimum.
- Panel C: ladder exact tolak integer = +.028 M [+.020, +.037]. Peraturan ini **lebih rendah daripada K = 0 exact (.681)** dan daripada ladder BCE. K = 0 dengan peraturan integer tidak dijalankan.

## 6. Lawan syarat pelan
| Syarat | Keputusan |
|---|---|
| H1 / kill S2 (SENSE ≥ .55) | lulus tipis: .572 / .561 / .563 |
| C1 (SENSE ≥ .58) | **gagal** (.565) |
| C2 rantai | lulus untuk M; tiada kelebihan SENSE |
| C3 bukan penambahan (≥ .02) | **gagal tipis** jika λ terbaik = 0 (+.019); kalah kepada PCA-48 |

**Cadangan: jangan bawa resipi ini ke Modal.** Jika diteruskan, satu langkah sahaja: ulang exact hingga tepu dengan kawalan hub dikongsi **K = 1.25**, dan teruskan hanya jika M melepasi PCA-48 tanpa konteks (.715).

## 7. Belum disahkan
- Kelebihan rantai bercampur dengan saiz: ladder 32 hub, hub dikongsi 16 hub. Hub dikongsi K = 1.25 terlatih tidak dijalankan.
- Tiada sampling THRML, certificate Z1, atau polisemi sebenar. Latihan dikocok satu seed sahaja.
- Guru yang sama (Google News) membina pasangan, calon panel dan sasaran; ini memihak kepada sasaran guru dan PCA. Jiran m_w yang dilatih bertindih dengan calon skor, tetapi tanpa label makna.
- Satu job awal melebihi had memori (~1 GB) dan dihentikan; tiada keputusan daripadanya digunakan.

Fail: `.tmp/tracks4/G/{common,student,runs,tg,st}.py`, log `tg, c1, c2, c3` (panel C, `PANEL=C`), `s1, runs, t1` (panel lama), field `h_*.npy`, skor `sc_*.npy`.
