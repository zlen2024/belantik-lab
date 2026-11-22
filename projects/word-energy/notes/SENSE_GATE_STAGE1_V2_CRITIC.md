# Kritik bebas: Stage 1 v2 gate mekanisme sense (planted-polysemy-v2-shared)

22 November 2026. Critic bebas (Claude Opus 5.5), mengikut checkpoint critic dalam AGENT.md.

**Objek yang disemak:**
- Stage 1 v2 dalam [SENSE_MECHANISM_GATE_PROTOCOL.md](SENSE_MECHANISM_GATE_PROTOCOL.md): §5, Pindaan 1–3. Critic terdahulu: [SENSE_MECHANISM_GATE_PROTOCOL_CRITIC.md](SENSE_MECHANISM_GATE_PROTOCOL_CRITIC.md), [SENSE_GATE_STAGE1_CRITIC.md](SENSE_GATE_STAGE1_CRITIC.md).
- Branch `sense-mechanism-gate`, commit pembekuan v2 `4a7e9bb`.
- MLflow `word-energy-sense-mechanism-gate`:
  - semakan pra-latihan `bf81a580c5314d439bbe85b5e79a8225`;
  - 15 run `stage1v2-{H,A,B,C,D}-seed{17,29,43}`;
  - ringkasan `081f8dce544948ddbd473c8c9c56bb2a`.

**Batasan semakan:**
- Tiada model dilatih dan tiada fail sedia ada diubah. Nota ini satu-satunya fail baharu dalam repo. Ia **belum** dilog ke MLflow, kerana itu akan menulis ke `tracking/mlflow.db`; agen utama perlu melognya sebagai artifact.
- Split test synthetic tidak dibaca. `make_corpus_v2()` menjana split itu dalam memori, tetapi kod saya hanya mengindeks `train` (loss) dan `validation` (gate).
- SemCor tidak disentuh. Tiada cloud atau hardware.
- Semua angka ialah simulasi CPU klasik (enumerasi tepat 64 state).

**Label:**
- **[Ukur]**: saya mengira atau memeriksanya sendiri.
- **[Lean]**: kernel-checked di bawah hipotesis yang dinyatakan.
- **[Inferens]**: tafsiran.

Skrip scratch (di luar repo) berada dalam `C:\Users\MUHAMA~1\AppData\Local\Temp\claude\f923afe8f7ff3cb5\e10ef8fd-21f3-4ebc-8f76-b0d511baf489\scratchpad\v2critic\`:
- `list_runs.py`, `summary.py`;
- `critlib.py` + `indep.py` (loss NumPy bebas);
- `ckstruct.py`, `cross.py`, `knife.py`;
- output JSON;
- `lean\SenseGateV2Critic.lean`.

## Ringkasan keputusan

1. **Run sah dari segi prosedur dan reka bentuk** [Ukur]:
   - snapshot kod sepadan dengan `4a7e9bb`;
   - rung pra-latihan lulus;
   - test tidak dibaca;
   - syarat kesahan Pindaan 3 (keutamaan pada λ=5.5) lulus;
   - H dan A gagal.

   Kegagalan C/D **bukan** design-invalid seperti v1.
2. **Diagnosis agen utama disahkan dengan kod bebas** [Ukur]:
   - Checkpoint C mempunyai loss train **lebih tinggi** daripada Bi dan juga U_merge3.
   - Checkpoint D terletak di antara Bi dan U_merge3.
   - Loss C/D masih menurun dan λ masih naik pada update 600.

   Jadi C/D belum menumpu. Bukti paling kuat menunjuk kepada **bajet optimisasi**. Kebergantungan laluan λ (λ bermula di bawah ambang crossover) ialah calon kedua yang belum diuji.
3. **Ambang λ\* bukan sifat dalaman pemisahan sense** [Lean + Ukur]:
   - Dalam model ideal tiga-center (w, A0, A1), Bi mengalahkan U_merge3 untuk **setiap** λ>0 (kernel-checked).
   - Pada data sebenar, crossover λ\*≈2.56 (O1) dan ≈3.58 (O0) datang daripada persaingan dengan center **lain** (kesesakan kod).
   - Ini diukur dengan menguraikan loss kepada bahagian dalam-triple dan luar-triple.
4. **Statistik `S_poly` beku sensitif pada pensampel pasangan** [Ukur]:
   - C-seed17 memberi `S_poly`=.0953 (gagal) pada seed beku 20261122.
   - Pada 100 seed pensampel pasangan lain, nilainya ≥.10 dalam 68% kes.
   - Keputusan per-arm tetap teguh: C ≤1/3 dan D 1/3 dalam hampir semua seed pensampel.
   - Ini perlu dilapor secara deskriptif, bukan dengan menukar gate.
5. **Hipotesis W:**
   - Corak v2 *konsisten* dengan W perlu, tetapi lemah sebagai bukti. Kegagalan λ≤1.5 memang diramalkan oleh semakan keutamaan, jadi ia pengesahan reka bentuk, bukan ujian bebas.
   - W belum ditunjukkan cukup.
   - O tidak dapat dibezakan.
6. **Satu tindakan seterusnya:** lanjutan bajet yang dipra-daftar (6,000 update, kelima-lima arm termasuk H, seed sama, semua lain beku), dengan rung reproduksi update-600 dan peraturan berhenti yang keras (§3).

## 1. Kritik eksperimen

### 1.1 Kesahan prosedur [Ukur]

**Snapshot kod.** `source_snapshot/` dalam 16 run (semakan + 15 latihan) sepadan bait-demi-bait dengan `git show 4a7e9bb:…` selepas normalisasi CRLF. Ini termasuk `SENSE_MECHANISM_GATE_PROTOCOL.md`. Semua run ditag commit `4a7e9bb…`. Tiada percanggahan ditemui.

**`config.json` setiap run:**
- `test_split_read=False`.
- Baris latihan: 1,920 window (A–D) dan 5,787 pasangan (H). N_POLY=8.
- `init_param_hash` sama merentas H/A/B/C/D bagi setiap seed:
  - seed 17: `a8c91403…`;
  - seed 29: `52f23d99…`;
  - seed 43: `0a2ed803…`.
- Parity posterior ≤1.4e-16.
- sha256 `checkpoint.npz` sepadan dengan `results.json` dalam 15/15 run.

**Semakan keutamaan `bf81a580…`:**
- N_POLY 8, 6 dan 4 semuanya lulus pada λ=5.5. Calon terbesar dipilih (8), mengikut peraturan.
- N=8, O0: Bi .209 berbanding U_merge3 .236, CI [−.030, −.024].
- N=8, O1: Bi 1.161 berbanding 1.364, CI [−.218, −.187].
- Oracle NB dan ridge: .981.
- Witness Bi: G1 1.0, `S_poly` .597, `S_mono` 1e-11, sense .981.
- Pada λ=1.4, unimodal menang bagi N=8 dalam kedua-dua objective (CI di atas 0), seperti yang diramalkan.
- Nota kecil: bagi N=4 pada λ=1.4, Bi menang pada O1 (CI [−.045, −.013]). Ramalan "unimodal menang pada λ≤1.5" itu hanya benar untuk calon terpilih. Ia tidak menjejaskan kesahan, kerana λ=1.4 hanya deskriptif.

**Ringkasan `081f8dce…`** mengira bilangan pass H0 A0 B0 C0 D1. Syarat kesahan "H dan A gagal" dipenuhi.

### 1.2 Pengesahan bebas loss checkpoint [Ukur]

Saya menulis semula skor center dan loss dalam NumPy (`critlib.py`) dengan tertib state yang berlainan:
- **O0:** jangkaan tepat atas 23 negative seragam. Ini sama dengan jangkaan pensampelan 5 negative seragam dalam trainer.
- **O1:** ternormal tepat atas 24 center.
- **Data:** seluruh split train v2 (N_POLY=8). Setiap checkpoint dinilai pada λ dan `g` (tidak seragam) miliknya sendiri. Parameter dibina tangan (`build()` beku) dinilai pada `g` yang sama.

| Run | λ akhir | objective | learned | Bi | U_merge3 | U_merge | U_own |
|---|---:|---|---:|---:|---:|---:|---:|
| A-17/29/43 | 1.459/1.458/1.461 | O0 | .769/.756/.750 | .787/.801/.803 | .709/.777/.785 | .88–.92 | 1.02–1.03 |
| B-17/29/43 | 1.462/1.463/1.464 | O1 | 2.400/2.400/2.387 | 2.438/2.425/2.447 | 2.390/2.392/2.419 | 2.56–2.58 | 2.74–2.79 |
| C-17/29/43 | 5.255/5.260/5.266 | O0 | **.284/.291/.276** | .227/.230/.234 | .252/.258/.264 | .75–.76 | .98–1.01 |
| D-17/29/43 | 5.475/5.474/5.495 | O1 | **1.315/1.354/1.294** | 1.212/1.196/1.166 | 1.413/1.395/1.369 | 2.13–2.17 | 2.76–2.85 |

Pada `g` seragam (rujukan agen utama), Bi O0@5.26 = .2205 dan Bi O1@5.47 = 1.1650. Ini sepadan dengan angka agen utama (.220 dan 1.16).

**Kesimpulan [Ukur]:**
- C learned > U_merge3 > Bi.
- U_merge3 > D learned > Bi.
- Bagi A/B, learned lebih baik daripada Bi, dan setanding atau lebih baik daripada U_merge3 (A-29/43 dan B-17/29 lebih rendah daripada U_merge3).

Susunan A/B konsisten dengan ramalan berdaftar "unimodal menang pada λ≤1.5". Ia juga menunjukkan bahawa senarai U dibina tangan bukan optimum: learned A boleh mengalahkannya.

### 1.3 Adakah latihan C/D sudah menumpu? [Ukur, `history.json`]

| Arm | min loss batch u400–500 → u500–600 | λ @ u100 / u300 / u600 | median norm gradient (50 update akhir) | pecahan clip aktif (50 akhir) |
|---|---|---|---|---|
| H | .785–.810 → .774–.798 | 1.17 / 1.40 / 1.461 | .07–.08 | 0 |
| A | .759–.778 → .753–.773 | 1.16 / 1.39 / 1.46 | .03–.04 | 0 |
| B | 2.407–2.432 → 2.398–2.413 | 1.16 / 1.40 / 1.46 | .04–.06 | 0 |
| C | .306–.324 → .287–.300 | 2.0 / 4.2 / 5.26 | .08–.09 | 0 |
| D | 1.392–1.447 → 1.333–1.392 | 2.0 / 4.5 / 5.48 | .21–.27 | 0 |

**Pemerhatian:**
- **C/D belum menumpu.** Loss turun ≈.02 (C) dan ≈.05–.06 (D) setiap 100 update dalam segmen terakhir. λ masih naik dan belum tepu: C 5.26/6, D 5.48/6.
- **A/B/H hampir plateau.** Penurunannya ≈.005–.01 setiap 100 update, dan λ sudah ≈97% daripada had 1.5. Ini konsisten dengan had W yang aktif.
- **Clipping tidak pernah aktif di hujung latihan** (norm ≪ 5). Clip 5 bukan punca.
- **Adam .01 dan pergerakan besar [Inferens].** Untuk menukar kod center atau cue kepada point mass, parameter pre-tanh perlu bergerak ≈3–4 unit, iaitu ≥300–400 update pada kadar penuh Adam. Bajet 600 update (≈40 epoch atas 1,920 window) adalah ketat untuk penyusunan semula kod yang berkoordinasi.

### 1.4 Struktur checkpoint C/D [Ukur, `ckstruct.py`]

Ini ialah bilangan center poly (daripada 8) dengan mod kedua `q_w` > .2:
- C: 4/3/1;
- D: 5/3/3;
- A/B/H: 0–2.

Bilangan target poly dengan TV median **antara sense** ≥.1 (validation) pula ialah:
- C: 4/3/1;
- D: 5/3/3;
- A/B/H: 0–2 (min 0, maks 2).

Jadi pemisahan sense **separa** memang muncul dalam C/D. Ia tidak cukup untuk median 8 target (median = purata target ke-4 dan ke-5).

Kod cue dalam checkpoint masih kabur: jisim teratas purata kluster .23–.99, kebanyakannya .3–.75. Mod center yang bimodal sering hanya sejajar dengan **satu** daripada dua kod kluster (contoh: C-17 w0 mempunyai mod 31/15, sedangkan kluster berada pada 15/63).

**Ujian binaan setempat.** Saya menggantikan setiap center poly dengan two-mode tajam pada kod top kluster learned miliknya sendiri, dan mengekalkan semua parameter lain. Loss **naik** dalam 15/15 run (contoh: C-17 .284 → .310, D-17 1.315 → 1.350).

[Inferens] Lembangan Bi tidak boleh dicapai dengan mengubah center sahaja. Ia memerlukan penajaman kod cue dan center secara serentak. Ini konsisten dengan optimisasi yang perlahan atau berkoordinasi. Ia **bukan** bukti minimum setempat.

### 1.5 Kebergantungan laluan λ [Ukur + Inferens]

Crossover Bi = U_merge3 dikira dengan bisection, `g` seragam, train N=8:
- **λ\*_O0 = 3.577**;
- **λ\*_O1 = 2.561**.

Masa trajektori λ learned melepasi ambang objective sendiri:
- C (O0, ambang 3.6): pada update 225, 226 dan 221;
- D (O1, ambang 2.6): pada update 137, 137 dan 134.

Jadi C menghabiskan ≈37% bajet, dan D ≈23%, dalam rejim di mana objective (bagi keluarga dibina tangan) lebih memilih kod yang dicantum.

[Inferens] Ini mencadangkan hipotesis bersaing yang boleh diuji: kod yang terbentuk semasa λ<λ\* mengunci sebahagian center ke susunan cantum (histeresis). Bajet tambahan menguji "masa tidak cukup", tetapi tidak membezakan histeresis yang kuat daripada optimum buta-sense lain di luar senarai. Lihat peraturan tafsiran dalam §3.

### 1.6 Kesahan pengukuran `S_poly` [Ukur, `knife.py`, validation sahaja]

`S_poly` ialah median (atas 8 target) bagi median TV atas 200 pasangan window rawak untuk target yang sama. Bagi target poly, kebarangkalian satu pasangan berbeza sense ialah 20/39 ≈ .513.

Akibatnya:
- Median per-target terletak betul-betul di sempadan antara jisim pasangan sama-sense (TV≈0) dan pasangan beza-sense.
- Bilangan pasangan beza-sense dalam 200 sampel turun naik ≈±7 (sisihan piawai binomial).
- Jadi median per-target hampir binari dan sensitif pada seed pensampel.

| Run | `S_poly` beku | 100 seed pensampel: min / median / maks | pecahan ≥.10 |
|---|---:|---|---:|
| C-17 | .0953 | .067 / .110 / .140 | .68 |
| C-29 | .0004 | .0004 / .0004 / .0004 | 0 |
| C-43 | .0006 | .0004 / .0005 / .0006 | 0 |
| D-17 | .2144 | .163 / .206 / .252 | 1.00 |
| D-29 | .0004 | .0004 / .0004 / .0005 | 0 |
| D-43 | .0188 | .014 / .020 / .026 | 0 |
| A/B/H (9) | ≤4e-4 | ≤5e-4 | 0 |

C-29 mempunyai 3 target dengan TV antara sense .57–.86, tetapi `S_poly` per-target ≈0.

**Implikasi:**
- Keputusan per-arm teguh: C mencapai paling banyak 1/3 (C-17 dalam 68% seed), dan D tepat 1/3. Tiada arm mencapai 2/3 dalam mana-mana seed pensampel.
- Tetapi gate ini mengukur campuran "pemisahan sense" dan "nasib bilangan pasangan beza-sense".
- **Jangan ubah gate.** Laporkan secara deskriptif dalam setiap run seterusnya:
  - taburan resampel pensampel;
  - TV median antara sense per target;
  - bilangan target dengan TV antara sense ≥.1.
- Gate sense ≥.80 juga hampir tidak mendiskriminasi. U_own dan U_merge memberi sense .83–.98 dengan `S_poly` ≈1e-10 (deskriptif `bf81a580…`), dan semua 15 checkpoint mempunyai sense .81–.94. Gate yang benar-benar mengikat ialah G1 dan G2.

### 1.7 Tafsiran ringkasan beku

Ringkasan menulis "all arms fail; witness passes: training/objective does not find an existing solution". Teks ini menyatukan dua keadaan yang berbeza:
- **A/B/H:** objective pada λ≤1.5 **lebih memilih** unimodal, seperti yang diramalkan. Kegagalan ini bukan kegagalan latihan, tetapi had W yang dijangka. Loss learned A/B ≤ Bi.
- **C/D:** latihan tidak mencapai penyelesaian yang dipilih oleh objective berbanding senarai U. Ini benar-benar kegagalan latihan atau optimisasi: loss C > U_merge3 > Bi.

Rekod pindaan seterusnya perlu menyatakan pemisahan ini. Ringkasan `081f8dce…` dikekalkan tanpa suntingan.

### 1.8 Penilaian punca

| Calon | Penilaian |
|---|---|
| Bajet 600 update | **Punca paling mungkin untuk C/D** [Ukur]. Loss masih turun, λ belum tepu, dan loss C/D > Bi (C juga > U_merge3). |
| LR / clip | Clip tidak aktif. LR .01 bersama bajet pendek mengehadkan pergerakan berkoordinasi [Inferens]. LR tidak perlu diubah dulu: satu pemboleh ubah pada satu masa. |
| Init hampir seragam / minimum setempat | Belum dikecualikan. Binaan setempat (center sahaja) menaikkan loss, jadi lembangan Bi memerlukan pergerakan serentak [Ukur + Inferens]. |
| Trajektori λ beku (mula 0.8, melepasi λ\* lewat) | Calon kedua. 23–37% bajet dihabiskan di bawah λ\* [Ukur]. Histeresis belum diuji [Inferens]. |
| Optimum buta-sense di luar senarai U | Mungkin. Learned A sudah mengalahkan U_merge3, jadi senarai U tidak lengkap [Ukur]. Ini boleh dikesan selepas lanjutan (§3, tafsiran ii). |
| Bug | Tiada bukti. Loss bebas sepadan, dan parity serta FD lulus. |
| Pengukuran `S_poly` | Tidak mengubah keputusan arm, tetapi C-17 berada di pinggir (§1.6). |

## 2. Kritik hipotesis

### 2.1 Apa yang v2 katakan tentang W dan O

**[Ukur]** Pada λ≤1.5, objective dalam kedua-dua keluarga O lebih memilih penyelesaian unimodal berbanding Bi. Ini benar dalam semakan pra-latihan, dan juga pada checkpoint: learned A/B ≤ Bi.

**[Ukur]** Pada λ_max=6, objective lebih memilih Bi, tetapi latihan 600 update belum sampai ke situ. C/D menunjukkan pemisahan separa: 1–5 daripada 8 target dengan TV antara sense ≥.1, berbanding 0–2 dalam A/B/H.

**Adakah ini bukti bahawa W perlu?**

Ia konsisten dengan W perlu, tetapi lemah. Sebabnya:
1. **Ramalan "unimodal menang pada λ≤1.5" diketahui sebelum latihan** daripada semakan keutamaan. Kegagalan A/B/H hanya mengesahkan bahawa trainer mengikut objective. Ia bukan ujian bebas bahawa *mekanisme* memerlukan W.
2. **Kontras 3/6 berbanding 0/9 (`S_poly`>.01) dibuat secara post hoc.** Ambang .01 tidak didaftarkan. Seed dan init dikongsi merentas arm. Fisher satu-hujung yang naif memberi p=20/455≈.044, tetapi ia tidak sah sebagai ujian berdaftar.
3. **W belum ditunjukkan cukup.** C dan D gagal.
4. **Kekeliruan dalam faktor W [Inferens].** λ_max juga mengubah laju trajektori λ. Dengan `λ=λ_max·sigmoid(a)`, dλ/da lebih besar, jadi W "budget" dan W "kelajuan curriculum" bergerak bersama. Ini memang sebahagian daripada manipulasi yang didaftarkan, tetapi perlu dinyatakan.

**O.** D (O1) lebih baik sedikit daripada C (O0): 5/3/3 berbanding 4/3/1 target terpisah, dan 1 pass berbanding 0. Dengan n=3 dan kebergantungan antara seed, O tidak dapat dibezakan [Inferens].

**Had luaran [Inferens, bersama handover §3].** Walaupun C/D lulus nanti, ia hanya menunjukkan bahawa kelas model *boleh* mempelajari pemisahan sense pada tatabahasa synthetic yang direka supaya objective memilihnya. Itu bukan bukti polysemy bahasa.

### 2.2 Claim matematik: ambang λ\* bukan sifat dalaman triple [Lean + Ukur]

**Claim card**
- **Jenis:** ketaksamaan tepat bagi loss O1 dalam model ideal.
- **Sumber:** Pindaan 3 (Bi berbanding U_merge3) dan `check_sense_gate_v2_preference.py::build`.
- **Model:**
  - Satu center poly `w` (log prior `pw`) dan anchor `A0`/`A1` (log prior `pA`).
  - Window bebas noise, dan cue point mass tepat.
  - Kod dua sense ortogon: kod yang tidak sepadan memberi faktor `exp 0 = 1`, kod yang sepadan memberi `exp λ`.
  - Tiada center lain bersaing.
- **Skor window sense-0:**
  - Bi: `w: pw+log((e^λ+1)/2)`, `A0: pA+λ`, `A1: pA`.
  - M3: semua `+λ`.
- **Pernyataan:**
  1. `poly_eq`: loss window poly Bi = M3 bagi setiap λ, pw dan pA.
  2. `anchor_lt`: λ>0 ⇒ loss window anchor Bi < M3.
  3. `total_lt`: dengan bilangan window poly = anchor (v2: 60 bagi setiap (center, sense)), λ>0 ⇒ Bi < M3. **Tiada ambang λ dalam triple.**
  4. `anchor_eq_zero`: kesamaan pada λ=0.
  5. `m3_poly_closed`: loss poly M3 = `log(1+2e^{pA−pw})`.
- **Fixture bebas [Ukur, `cross.py`]:** loss O1 dihadkan kepada softmax atas triple sahaja, pada data train sebenar.
  - Untuk M3, nilainya ialah **1.0731** pada setiap λ. Formula tertutup memberi `½[log(1+2r)+log(2+1/r)]` dengan `r=2^{-1/4}`, iaitu 1.0731 tepat.
  - Untuk Bi, formula ideal meramalkan .912 (λ=.8) dan .728 (λ=5.5). Pengukuran memberi .918 dan .746; perbezaan kecil datang daripada cue noise.

| λ | O1 penuh Bi / M3 | triple sahaja Bi / M3 | luar-triple Bi / M3 |
|---:|---|---|---|
| 0.8 | 2.741 / **2.674** | **.918** / 1.073 | 2.639 / **2.529** |
| 1.4 | 2.432 / **2.363** | **.852** / 1.073 | 2.305 / **2.155** |
| 2.0 | 2.141 / **2.100** | **.812** / 1.073 | 1.978 / **1.812** |
| 3.0 | **1.733** / 1.769 | **.775** / 1.073 | 1.488 / **1.326** |
| 5.5 | **1.161** / 1.364 | **.746** / 1.073 | .694 / **.599** |

("Luar-triple" ialah loss center sebenar berbanding center di luar triple sahaja.)

**[Inferens]** Dalam triple, pemisahan sense sentiasa menang. Kos Bi datang sepenuhnya daripada kesesakan kod terhadap center lain: Bi memakai 16 kod anchor, M3 hanya 8. Pada codebook beku, jarak Hamming minimum ialah 2 antara kod anchor, dan 3–6 antara pasangan anchor (2w, 2w+1). Crossover λ\* ialah titik di mana faedah dalam-triple mengatasi kos kesesakan. Jadi λ\* bergantung pada N_POLY, saiz codebook dan noise, bukan pada mekanisme sense itu sendiri.

Akibatnya, "W perlu" dalam Stage 1 bermaksud "W perlu **untuk generator dengan 24 center dalam 64 state ini**". Ia bukan sifat umum model.

**Lean:**
- Fail: `…\scratchpad\v2critic\lean\SenseGateV2Critic.lean`, sha256 `85ec1867c8d25b82e51d9aaa56c4c0eca3e48828c9a6e06b300b038707fd0d66`, 0 `sorry`.
- Environment:
  - Lake root `projects/word-energy/theory`, `leanprover/lean4:v4.36.0`;
  - Mathlib dipin oleh `lake-manifest.json`, sama seperti critic terdahulu;
  - commit terakhir yang menyentuh `theory/`: `8c71834c`.
- Import `WordEnergy.Boltzmann`. Sebabnya, `Mathlib.olean` penuh tidak dibina secara lokal (penemuan critic terdahulu). Tiada muat turun dibuat.
- Arahan: `cd projects/word-energy/theory && lake env lean <fail>`.
  - Percubaan pertama: EXIT 1. Ralatnya `Real.one_lt_exp` tidak wujud dalam versi pin. Ia digantikan dengan `Real.add_one_lt_exp`; pernyataan tidak berubah.
  - Percubaan kedua: **EXIT 0**, tanpa ralat atau amaran.
- `#print axioms` bagi `poly_eq`, `anchor_lt`, `total_lt`, `anchor_eq_zero` dan `m3_poly_closed`: `[propext, Classical.choice, Quot.sound]` sahaja. Ini standard; tiada `sorryAx`.
- Contoh non-vacuity: `anchor_lt 0 0 1`.
- **Status:** kernel-checked di bawah hipotesis model ideal yang dinyatakan.

**Yang tidak dibuktikan:**
- bahawa kod NumPy/JAX atau data sebenar memenuhi idealisasi (disokong secara berangka sahaja, melalui jadual di atas);
- nilai λ\* sebenar;
- sebarang dakwaan tentang tingkah laku optimizer.

### 2.3 Hipotesis bersaing terkecil

**P (kebergantungan laluan / histeresis λ):** kegagalan C/D bukan kekurangan masa semata-mata. Kod center dan cue yang terbentuk semasa λ<λ\* (23–37% awal) mengunci sebahagian target ke susunan cantum atau sesak. Fasa λ tinggi selepas itu hanya membuka pemisahan secara separa. Jika P benar, 6,000 update akan menurunkan loss tetapi `S_poly` akan plateau dengan bilangan target terpisah yang lebih kurang sama.

**Hipotesis bersaing kedua, Q:** objective pada λ≈5.5–6 lebih memilih penyelesaian buta-sense yang berada di luar senarai U. Ini dikesan jika loss learned < Bi tetapi `S_poly` < .10.

## 3. Satu tindakan seterusnya (terhad)

**Repair the measurement: lanjutan bajet yang dipra-daftar sebagai Pindaan 4, sebelum sebarang larian.**

Saya menyokong cadangan agen utama, dengan empat pembetulan:
1. **Masukkan H.** Ringkasan beku dan syarat kesahan "H dan A gagal" memerlukannya. Kos tambahannya kecil.
2. **Gate kekal gate §5.4 yang beku.** Jangan perkenalkan kriteria `S_poly`-sahaja yang baharu.
3. **Tambah rung reproduksi.**
4. **Tambah peraturan berhenti yang keras.**

### Parameter beku

**Data dan arm:**
- Generator `planted-polysemy-v2-shared`, N_POLY=8 (tiada perubahan).
- Arm H, A, B, C, D; seed 17, 29, 43; 15 run `stage1v2x6k-{arm}-seed{seed}`.

**Satu-satunya perubahan: `UPDATES = 6000`.**
- Semua lain kekal: batch 128, Adam .01, clip 5, λ awal 0.8, `λ_max` ∈ {1.5, 6.0}, prior .25·log count, O0 dengan 5 negative, O1 ternormal tepat, init, readout, threshold, ≥2/3 seed, dan gate pada **checkpoint akhir sahaja** (update 6,000).
- Pemilihan checkpoint pertengahan dilarang.

**Rung reproduksi (baharu, wajib):**
- Aliran batch dan negative mempunyai sifat prefix. Saya mengesahkannya: `batches()` dan `negatives()` untuk 6,000 update mengandungi tepat aliran 600 update sebagai prefix, bagi ketiga-tiga seed.
- Oleh itu, parameter pada update 600 mesti sepadan dengan checkpoint `stage1v2-*` sedia ada (max abs ≤1e-10, atau hash sama).
- Jika tidak sepadan, run ditanda tidak sah dan dihentikan.

**Diagnostik deskriptif (bukan gate):**
- Setiap 600 update: loss O0/O1 penuh train pada λ dan `g` sendiri, berbanding Bi dan U_merge3 pada `g` yang sama.
- `S_poly` beku, bersama taburan 100 seed pensampel pasangan.
- Bilangan target dengan TV antara sense ≥.1.
- Bilangan center poly bimodal.
- Trajektori λ.

**Bajet pengiraan:**
- Pada ≈27 s setiap 600 update (termasuk JIT dan penilaian), 6,000 update dijangka ≈200–300 s setiap run. Ini di bawah had 900 s dan 2 GiB yang sedia ada.
- Diagnostik setiap 600 update menambah ≈10 penilaian loss penuh (≈1–3 s setiap satu).
- Run yang melebihi 900 s menjadi FAILED dan dikekalkan.

**Ramalan berdaftar:**
- C dan/atau D lulus gate §5.4 (G1, G2 dengan selektiviti, dan sense pada seed yang sama, ≥2/3 seed).
- A, B dan H gagal.
- Deskriptif: loss akhir C/D < U_merge3 pada `g` sendiri.

**Tafsiran yang dibekukan sebelum larian:**
- **(i) C/D lulus, A/B/H gagal:** gunakan jadual §5.4, contohnya "D sahaja lulus: W dan O diperlukan".
  - Kenyataan wajib: "W perlu bagi generator ini; λ\* ditentukan oleh kesesakan kod (§2.2), bukan sifat umum."
  - Buka test synthetic sekali sahaja untuk arm yang lulus.
- **(ii) C/D gagal dengan loss < Bi:** objective lebih memilih penyelesaian buta-sense di luar senarai U (Q). Semakan keutamaan Pindaan 3 tidak mencukupi.
- **(iii) C/D gagal dengan loss ≥ Bi dan loss masih menurun:** keputusan tidak konklusif pada bajet ini. Hipotesis P atau optimisasi kekal.
- **(iv) A, B atau H lulus:** ramalan semakan keutamaan pada λ=1.4 salah bagi trainer. Laporkan "O cukup" atau "INVALID" mengikut §5.4.

**Peraturan berhenti (keras):**
- Ini ialah **lelaran latihan synthetic Stage 1 yang terakhir** di bawah pertimbangan agen.
- Jika keputusan (ii), (iii) atau (iv) berlaku, atau rung reproduksi gagal:
  - hentikan semua latihan synthetic: tiada generator v3, tiada perubahan LR, init, λ awal, bajet atau N_POLY;
  - rekod Stage 1 sebagai **tidak lulus**, dengan sebab yang sepadan;
  - Stage 2 tidak dimulakan (§6);
  - kembalikan keputusan kepada pengguna.
- Ujian hipotesis P (contohnya λ awal = 5.5) hanya dibenarkan dengan keputusan eksplisit pengguna. Arahan "teruskan tanpa bertanya" tidak meliputi lelaran synthetic baharu selepas peraturan ini.
- Jika keputusan (i) berlaku: buka test sekali, kemudian berhenti untuk keputusan pengguna sebelum Stage 2.

**Risiko lelaran synthetic tanpa henti:**
- Generator synthetic boleh dijana semula, jadi risiko utamanya bukan kebocoran data. Risikonya ialah garden of forking paths: v1 → v2 → v2-6k.
- Peraturan berhenti di atas mengehadkan risiko itu kepada satu langkah lagi.
- Test synthetic masih belum dibuka dan hanya dibuka sekali.
- SemCor inner-dev (yang sudah digunakan berulang kali) tidak terlibat.

**Had yang mesti dinyatakan:**
- N_POLY=8 memberi kuasa statistik yang rendah. `S_poly` sensitif pada pensampel pasangan (§1.6).
- Gate sense hampir tidak mendiskriminasi.
- Semuanya simulasi CPU klasik, tanpa THRML atau hardware.
