# Pelan: model spin bersambung lawan v4 pada sembilan set

26 Disember 2026, perancang Opus 5.6. Simulator sahaja, bukan chip. Probe: `.tmp/tracks5/plan/` (`tch.py`, `stu.py`, `sur.py`, `retro.py`, `*.log`).
Label: **exact** = momen formula; **surrogate** = exact + model noise kiraan; **THRML** = sampel simulator; **inferens** = anggaran. Tiada run THRML baharu dalam pelan ini. Sembilan set, final_* dan Rare Word **tidak diskor**; senarai perkataannya dibaca untuk kiraan coverage dan untuk membuang pasangan daripada edge leksikal.

**Istilah.** *Guru* = vektor pretrained yang memberi sasaran. *Hub* = spin yang merumuskan satu wheel (3 dimensi). *Peraturan own* = setiap hub memakai ralatnya sendiri. *Peraturan pooled* = semua wheel memakai jumlah ralat semua hub. *Ratakan spektrum* = PCA guru, setiap arah diberi berat s^p dengan p < 1, supaya arah kecil turut dikira. *DEV* = MTurk-287 (236 pasangan) dan SimVerb-dev (376).
## 1. Boleh dicapai atau tidak? [inferens]
| Tahap | Anggaran | Sebab |
|---|---|---|
| **L1** semua 9 atas Word2Vec tempatan dan Gaussian, point estimate | **kira-kira 50%** | Pada DEV, resipi baharu melepasi v4. Penghalang utama MC (v4 sendiri hanya +.24), kemudian WordSim-S dan RG |
| **L2** purata atas 69.08 | **40–50%** | Perlu student hampir tiada kehilangan pada V = 30,000; belum diuji |
| **L3** menang v4 dan Google News pada semua 9 | **≤ 10%** | Perlu menang serentak di SimLex, MC, YP dan Rel-122, tempat v4 sendiri kalah atau hampir seri dengan Google News |

- Peratus di atas ialah pertimbangan, bukan kiraan. L1 dengan CI menang pada semua 9 **tidak realistik**: MC hanya 30 pasangan.
- Student biasanya dibatasi guru. Guru gabungan mentah v4 tidak cukup untuk L3. Yang mungkin melepasi v4: Google News + v3 + 0.7 × v2-wide, purata ditolak, spektrum diratakan.

| DEV, 5,000 perkataan probe [exact] | MTurk | SimVerb | Purata |
|---|---|---|---|
| v4 (fields, cosine) | 66.8 | 36.0 | 51.4 |
| Google News, purata ditolak | 63.6 | 38.9 | 51.3 |
| v3 / v2-wide / sgns300, purata ditolak | 52.8 / 61.5 / 60.9 | 39.8 / 27.3 / 26.7 | 46.3 / 44.4 / 43.8 |
| **g + v3 + .7 wide** | 65.6 | 42.5 | 54.1 |
| guru itu, PCA-300 kuasa .5 | 62.4 | 43.7 | 53.0 |
| + sinonim Wiktionary (retrofit β .25 / 1) | 65.4 / 64.7 | 42.7 / 41.4 | 54.0 / 53.0 |

**Ralat piawai satu skor ≈ 5–6 mata [inferens].** Beza 1–2 mata tidak bermakna.
- **SimLex, YP** (persamaan ketat, kata kerja): perlu v3; Google News sahaja tidak cukup. **WordSim, MEN**: perlu Google News + wide.
- **Wiktionary tidak menolong guru** (kawalan dikocok 53.2 pada β .25). Tutup laluan ini. Ranking Qwen sudah berada dalam v3; jangan guna dua kali. sgns300 berlebihan dengan wide. Tiada fail RoBERTa2Static berasingan; ia masuk melalui v3.

**Pencemaran, mesti dilaporkan:**
- **v3**: pasangan benchmark muncul sebagai positif Qwen: MEN 47, SimLex 46, WordSim 4, RG 4, YP 2, MC 1, Rel-122 1 (audit 23 Dis). v3 juga dipilih selepas melihat panel sinonim WordNet.
- **Google News dan campuran v4**: dipilih oleh projek yang sudah tahu skor sembilan set. λ v4 dipilih pada MTurk-287, iaitu DEV kita juga, jadi DEV memihak sedikit kepada v4.
- **v2-wide**: daripada WikiText-103; tiada data benchmark diketahui.
- Lengan sensitiviti wajib: guru tanpa v3 (exact), dan skor tanpa pasangan yang terdedah.
## 2. Apa yang mengehadkan kita
**Peraturan latihan dan sasaran lebih penting daripada D.** V = 5,000 (4,500 kerap + perkataan DEV), 4.67M pasangan, tau 2, K = 1.25, seed 0:

| Student | Sasaran | MTurk / SimVerb / purata | r10 guru |
|---|---|---|---|
| own D 48 (resipi sekarang), exact | guru biasa | 62.7 / 28.0 / 45.3 | .520 |
| own D 96, exact | biasa | 64.7 / 30.4 / 47.5 | .566 |
| pooled D 48, exact | biasa | 63.6 / 34.5 / 49.1 | .568 |
| pooled D 96 / D 192, exact | biasa | 49.6 / 50.2 (purata) | .605 / .634 |
| pooled D 96, 2× pasangan, exact | biasa | 64.6 / 34.8 / 49.7 | .634 |
| own D 96, exact | **diratakan** | 68.1 / 39.6 / 53.8 | – |
| **pooled D 96, exact, seed 0 / 1** | **diratakan** | 66.6 / 42.7 / **54.6**; 67.1 / 40.8 / 53.9 | – |
| **pooled D 96, surrogate** | diratakan | 69.3 / 41.4 / **55.3** | – |
| pooled D 192, exact | diratakan | 69.0 / 41.1 / 55.1 | – |
| pooled D 96, **K = 0**, exact, lr .4 | biasa | 50.5 / 13.5 / **32.0** | .326 |
| pooled D 96, K = 0, exact, lr 1.6 | diratakan | 60.4 / 29.1 / 44.8 | – |
| Word2Vec D 96, exact | biasa (lr .4) / diratakan (lr .2) | 50.7 / 52.9 (purata) | .629 / – |
| PCA-96 kuasa .5 | – | 62.9 / 43.2 / 53.1 | .696 |

(r10 tidak ditulis bagi sasaran diratakan kerana ia diukur terhadap guru biasa.)
1. **Spektrum guru**: meratakan sasaran menaikkan SimVerb 34 → 41–43 tanpa menjatuhkan MTurk. Kesan terbesar. Ia dipilih pada DEV yang sama, jadi angka DEV sedikit optimistik.
2. **Peraturan**: own memaksa setiap wheel 3D meneka seluruh pasangan sendiri; pooled membiarkan wheel berkongsi. +3.8 pada D 48 (sasaran biasa); hanya kira-kira +.5 (dalam noise) pada sasaran diratakan. **Rantai masih perlu**: K = 0 kalah 10–18 mata walaupun CPU menjumlah hub (lr K = 0 belum ditala penuh).
   Kos kejujuran: CPU menjumlah kiraan hub (integer). Pooled ialah peraturan setempat, bukan gradient tepat satu loss; lengan rujukannya dinamakan "momen tepat".
3. **D**: 48 → 96 berguna; 96 → 192 +.5 sahaja. **Pilih D = 96.** PCA pula terus naik dengan D.
4. **Bentuk sasaran**: s = 1.5, b = 1 menaikkan fidelity pasangan rawak (.745 → .786), DEV seri. Kekal b = 2, s = .7, tau 2, separuh jiran, melainkan Track D menunjukkan sebaliknya. K = 1.5 seri: kekal 1.25.
5. **Noise**: surrogate ≈ exact (49.8 lawan 49.6; 55.3 lawan 54.6). Bukan had utama. THRML untuk peraturan pooled **belum diuji**.
6. **Vocabulary** (perkataan benchmark dalam V pertama; coverage sahaja):

| V | perkataan / 2,123 | SimLex | MEN | MC | RG | YP | Rel-122 |
|---|---|---|---|---|---|---|---|
| 20,000 | 1,844 | 922 | 2,332 | 26 | 46 | 75 | 71 |
| 30,000 | 1,979 | 975 | 2,641 | 29 | 62 | 95 | 83 |
| 50,000 | 2,066 | 992 | 2,914 | 29 | 62 | 111 | 95 |
| 65,534 (had pipeline) | 2,078 | 993 | 2,960 | 30 | 64 | 114 | 95 |

**Peraturan V:** 30,000 perkataan paling kerap + setiap perkataan dalam senarai sembilan set dan dua DEV yang ada dalam vocab v4 (2,099 daripada 2,123; bakinya kebanyakannya frasa, dan dibuang untuk **semua** model). Senarai perkataan sahaja dipakai, bukan skor manusia; ini didedahkan sebagai "vocabulary tahu ujian". Subset 30,000 tulen dilaporkan juga. Baris Google News yang hilang diisi ridge daripada wide, seperti v4.
**Pasangan benchmark dan DEV tidak pernah dilatih** (tambah kepada topeng `held`), supaya skor bukan hafalan.
## 3. Kos [inferens daripada masa T4 diukur]
Diukur: D 48, 4.67M pasangan: K 1.25 = 250 s, K 0 = 100 s; USD .000185/s. Masa dianggap linear dalam D dan pasangan; V tidak menukar sampler. Spin = 5D + 2M − 1, edge = 8D + 2(M − 1), M = D/3, degree maksimum 8. Jadual int32, V ≈ 30,150.

| D | hub / spin / edge | MB | 14M pasangan, K 1.25 | 28M, K 1.25 | 28M, K 0 |
|---|---|---|---|---|---|
| 48 | 16 / 271 / 414 | 5.8 | 749 s, .14 | 1,499 s, .28 | .11 |
| **96** | 32 / 543 / 830 | 11.6 | 1,499 s, .28 | **2,998 s, .55** | .22 |
| 144 | 48 / 815 / 1,246 | 17.4 | 2,248 s, .42 | 4,497 s, .83 | .33 |
| 192 | 64 / 1,087 / 1,662 | 23.2 | 2,998 s, .55 | 5,996 s, 1.11 | .44 |
| 300 | 100 / 1,699 / 2,598 | 36.2 | 4,684 s, .87 | 9,368 s, 1.73 | .69 |

- 28M menyamai pasangan setiap perkataan run 5,000 dahulu (~930). Track B menentukan jika 14M cukup.
- **Set akhir D 96, 28M:** 3 × K 1.25 (1.65) + 3 × K 0 (.66) + J = 0 dan guru dikocok, 1 seed, 4.67M (.17) + pilot (.10) = **USD 2.6**; dengan satu ulangan .55 = 3.2. Pada 14M ≈ 1.5. D 192 dengan set sama ≈ 5.0: **ditolak**.
- Had keras USD 5 seluruh fasa, maksimum 8 container, checkpoint setiap 4 chunk, tiada retry automatik. Jumlah (timeout × kadar) mesti < USD 5 sebelum dilancar. Pelan ini tidak meluluskan pembayaran.
## 4. Track (selari; exact/surrogate kecuali C)
Semua baca GOAL.md dan pelan ini. Titik mula A, B, D: `.tmp/tracks5/plan/{stu,sur,tch}.py`. Tiada track menyentuh sembilan set kecuali F (baseline lama sahaja).

| Track | Satu soalan | Baca | Output terukur | Berhenti jika |
|---|---|---|---|---|
| **A Guru** | Berat (g, v3, wide) dan ratakan (rank 200–500, p .25–1) mana untuk ~30,150 perkataan? Berapa hilang tanpa v3? | `teacher.py`, `scripts/w2e_v5_gnews.py`, `plan/{ext,tch}.py` | Satu guru rank ≤ 300 (float16, ~18 MB) + sha256; DEV dengan bootstrap berpasangan; varian tanpa v3 | Tiada campuran > 1 SE atas (1, 1, .7; rank 300, p .5): kekalkan yang itu |
| **B Skala** | Berapa pasangan setiap perkataan diperlukan bila V 5,000 → 10,000 → 30,000? | `distill.py`, `scale3_tracks/TRACK_D.md` | DEV dan fidelity lawan pasangan/perkataan (230, 470, 930) pada D 48/96; pilih 14M atau 28M | 14M dalam 1 mata DEV dan .01 fidelity daripada 28M: pilih 14M |
| **C Sampel** | Adakah peraturan pooled daripada sampel THRML tidak bias, dan berapa bacaan minimum? | `big.py`, `sgns_scale_v1/{rw,rw_fast}.py`, `sgns_count_v1/eng.py`, `scale3_tracks/TRACK_E.md` | `pool.py` (integer sahaja); slope lawan momen tepat pada D 96, field terlatih; bacaan 8/4/2, warm-up 512/256; J = 0 memberi ~0 | Slope luar .95–1.05 pada tetapan penuh: lapor gagal, jangan tukar peraturan |
| **D Resipi** | Pada V 5,000 dan guru tetap (1, 1, .7; 300, .5): lr, b, s, tau, separuh, K untuk D 96 dan 144, 3 seed? | `stu.py`, `dev.jsonl` | Satu resipi; **lr K = 0 dan Word2Vec ditala dengan bajet sama**; D 144 lawan 96 | Tiada > 1 mata DEV purata 3 seed: kekal lalai |
| **E Pelancaran** | Bolehkah run ini selamat di bawah USD 5? | `modal_distill.py`, `arms.py`, `scripts/w2e_z1_layout.py`, `shared/templates/model_record.template.json` | Driver dengan checkpoint/sambung, dry run tanpa bayar, jadual kos, graf D 96 PNG + JSON, sijil susunan Z1 ideal, model record | Kos terburuk > USD 5, atau sambungan tidak bit-sama |
| **F Hakim** | Adakah skrip hakim betul dan apa kuasanya? | `bench9.py`, `scripts/audit_gaussian_comparison.py`, `v5_gnews/bootstrap.json` | `judge9.py` menghasilkan semula jadual v4, Google News dan Word2Vec ± .05; lebar CI setiap set; semakan bebas pelan ini | Tidak dapat menghasilkan semula v4: berhenti dan lapor |

Selepas track: gabung → pilot THRML D 96 (≤ USD .10, V 5,000, DEV sahaja) → beku protokol dan commit → bayar → skor sekali.
## 5. Draf protokol akhir
**Model:** satu jadual field V ≈ 30,150 × D 96, mula rawak; J = 1, K = 1.25 tetap; field dilatih dengan peraturan pooled integer daripada kiraan THRML. Skor = cosine field, purata ditolak, dikira CPU.

| Lengan | Seed | Jenis |
|---|---|---|
| **Spin K = 1.25 (utama)** | 0, 1, 2 | THRML |
| Tanpa rantai K = 0, pooled | 0, 1, 2 | THRML |
| Coupling mati J = 0; guru dikocok | 0 | THRML, 4.67M pasangan |
| Spin K = 1.25 dan own K = 1.25 | 0, 1, 2 | momen tepat / exact |
| Word2Vec dot product, pasangan sama | 0, 1, 2 | exact |
| Spin dengan guru tanpa v3 | 0 | momen tepat |
| PCA-96 guru, p dipilih pada DEV; guru penuh diratakan dan tidak diratakan | – | rujukan |
| v4, Google News, Word2Vec tempatan 300; Gaussian (nombor paper) | – | baseline |

**Perbandingan:** pasangan sepunya yang ada dalam semua model; bilangan ditulis bagi setiap set. Gaussian tidak boleh dibandingkan secara berpasangan. Skor spin = **purata Spearman 3 seed**, bukan purata vektor. Bootstrap berpasangan 10,000 atas pasangan; tambahan bootstrap atas perkataan, kerana pasangan berkongsi perkataan.

**Setiap set:** *menang* = beza > 0 dan CI95 > 0; *kalah* = CI95 < 0; selain itu *seri*, dengan tanda arah. WordSim, -S dan -R bertindih dan MC ialah sebahagian RG, jadi sembilan set bukan sembilan bukti bebas.
**MC (30 pasangan):** SE ≈ 8 mata, jadi hampir pasti seri. Lulus L1 jika point estimate lebih tinggi, tetapi mesti ditulis "MC seri". Jika lebih rendah, L1 gagal; jangan buang MC selepas melihat skor.

| Gate | Lulus jika |
|---|---|
| G0 sah | \|J = 0\| dan \|dikocok\| ≤ 10 pada MEN; guru ≥ 70 pada MEN |
| G1 rantai | purata 9 set, K 1.25 − K 0: CI95 > 0 dan setiap seed > 0 |
| G2 sampel | THRML / momen tepat ≥ .95 pada purata 9 set |
| **L1** | point estimate > Word2Vec tempatan **dan** > Gaussian pada 9/9 (standard yang sama dipakai v4); laporkan juga berapa menang CI |
| **L2** | purata 9 set > v4 pada pasangan sama; "menang" hanya jika CI95 > 0, jika tidak "setanding" |
| **L3** | point estimate > v4 dan > Google News pada 9/9; laporkan juga berapa menang CI |

**Tajuk dibenarkan:** "Model spin bersambung, diajar oleh guru pretrained, lebih tinggi daripada Word2Vec tempatan pada 9/9 set (n menang CI, MC seri); exploratory, simulator." Jika guru, PCA-96 atau Word2Vec-pasangan-sama lebih tinggi, ayat itu mesti ada dalam tajuk atau baris pertama.
**Tidak dibenarkan:** "spin menemui makna", "mengalahkan guru" tanpa CI, "ujian bebas", "berjalan di chip", atau perbandingan corpus adil dengan Word2Vec tempatan (Google News dilatih pada ~100 bilion perkataan).
## 6. Syarat berhenti dan fallback
- **Sebelum bayar:** hentikan jika Track C gagal; pilot THRML < 95% momen tepat pada DEV; pada V 30,000 student momen tepat < v4 pada DEV purata; atau K = 1.25 − K = 0 < 3 mata DEV selepas lr K = 0 ditala.
- **Semasa run:** hentikan jika masa pilot meramal jumlah > USD 4.5, atau field melebihi 4.
- **Selepas skor:** tiada tetapan diubah, tiada run kedua pada sembilan set. Semua lengan diterbitkan, termasuk yang kalah.
- **Jika L1 gagal:** laporkan "n/9" dengan set yang kalah. Dakwaan yang masih sah ialah G1 dan G2: sampel spin bersambung boleh memindahkan makna guru, dan rantai diperlukan.
  Langkah seterusnya hanya satu: hub yang membawa 6 dimensi (Track E lama: lebih baik daripada menggandakan D, tetapi susunan Z1 belum dijumpai), dinilai pada **set baharu yang belum pernah dilihat**. Warm start daripada PCA hanya sebagai kawalan berlabel, kerana itu kembali kepada "just a vector".

**Risiko terbesar:** semua probe ialah V = 5,000, satu atau dua seed, exact/surrogate. Skala 30,000 (Track B) dan sampel pooled (Track C) mesti lulus dahulu.
