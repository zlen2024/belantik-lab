# Pelan 2: dua lembah setiap perkataan, ayat memilih yang mana lebih dalam

26 Disember 2026. Menggantikan `W2E_CONTEXT_PLAN.md`; ladder satu baris **ditolak** (Track A, D–H). **Belum beku.** Tiada TEST, Modal, commit atau kos.
[Ukur] = probe pelan ini: tepat (transfer matrix), CPU, panel DEV Track C (100 pasangan). [Bukti], [Inferens] seperti biasa. Simulator, bukan chip.
Skrip: `.tmp/tracks4/plan/{rows,ro,val,em,em2}.py`.

**Keputusan.** Teruskan dengan **dua baris field setiap perkataan**, dilatih oleh peraturan kiraan distill sedia ada. Dakwaan yang diuji ialah tentang **landscape**, bukan "embedding konteks terbaik": dua vector PCA menang dalam mutu, dan tajuk mesti berkata begitu selagi benar.

## 1. Model
    E_{w|c}(t) = −log Σ_k p(k|c) · exp L(h_{w,k}, t),   k = 1, 2
    L(h, t) = log Z_K(f + log R(h, t)) − log Z_K(f)               rantai 16 hub sedia ada
    p(k|c) ∝ exp[ a_{w,k} + L(m_{w,k}, 2·g_c) ]

h = baris calon, m = baris konteks, g_c = purata idf field jiran (host), a = bias selector yang menyamakan kedalaman dua lembah (tanpa label, dikira host).

**Lembah sebenar.** Satu baris: tepat satu minimum, sign(h_w), bagi setiap ayat (Track E). Dua baris: boleh dua, dekat sign(h_1) dan sign(h_2). [Ukur] descent satu spin, 50 permulaan, K = 1.25, seed 0: **≥ 2 minimum dalam 99% kemunculan, maksimum 2**; dua corak berbeza pada 26/48 spin. K = 0: 56%. Semakan ini boleh gagal: jika dua baris terlalu rapat, lembah bergabung.
Ayat tidak menggerakkan kedudukan lembah; ia menukar **lembah mana paling dalam**. Itulah "bank jatuh ke lembah lain".

**Ingatan.** 4 × 48 = 192 nombor setiap perkataan (int32: 768 B), sama seperti lawan dua prototaip. 5,000 perkataan: 3.84 MB.

**Graf: dua peringkat, jangan dicampur dalam dakwaan**
| | Apa dijalankan | Status |
|---|---|---|
| **G1 (asas)** | Graf 271 spin / 414 edge yang sudah disahkan. Host mengira p(k\|c) dan memprogram baris. Spin melatih baris dan mensampel landscape setiap baris | sedia ada, degree maks 8 |
| **G2 (tambahan)** | Selector sebagai spin: s_i mendapat field (h_1+h_2)/2 dan **coupling (h_1−h_2)/2** kepada salinan z_b. Satu salinan setiap wheel (degree 3 + 2), salinan dirantai melalui relay. Dua rantai (konteks, calon) | dikira ~605 spin, ~986 edge; **placement, warna dan mixing belum disemak** |

Selector tidak boleh disambung terus kepada 96 spin (had degree 16); sebab itu ada salinan. z_b perlu bias tempatan −½ log[Π cosh h_1 / Π cosh h_2]. Salinan boleh pecah pendapat, dan flip seluruh rantai mungkin perlahan. Jika G2 gagal, tulis: "**host memilih baris; spin menyediakan landscape**".

## 2. Siapa menemui makna?
**Host.** k-means konteks tanpa label dalam PCA-200, k = 2 diberi.
| Pencari makna | Ketulenan seimbang (.5 = rawak) |
|---|---|
| k-means host, PCA-200 / PCA-48 | ~.76 / .74 |
| k-means host, jadual spin K = 1.25 | .62 |
| **Hard EM oleh evidence spin**, jadual K = 1.25, model K = 1.25 / K = 0 | **.61–.63 / .61–.62** |
| Hard EM, jadual K = 0, model K = 1.25 / K = 0 | .56 / .56 |

Jadi spin **boleh** melakukannya sebaik host *dalam jadual yang sama*, tetapi masih memerlukan host menolak purata evidence setiap baris supaya kluster seimbang. Hadnya ialah jadual 48-D. Keputusan: k-means host untuk fasa ini, dilabel begitu. EM spin ialah lengan deskriptif sahaja.

## 3. Apa yang coupling buat?
| Peranan | Bukti |
|---|---|
| Melatih jadual (terbukti, fasa lepas, TEST) | .369 lawan .278 tanpa rantai |
| Melatih baris makna | [Ukur] saluran penuh K = 1.25 lawan K = 0: M .723 lawan .593 (+.130 [.114, .146]) |
| Lembah yang betul | [Ukur] §4: +.115 [.088, .141] |
| Mencari makna | **tiada** selepas jadual ditetapkan |
| Memilih dan membaca pada baris yang sama | **tiada; rugi sedikit** (−.005 hingga −.007) |

"Saluran penuh" bermaksud jadual, latihan dan bacaan memakai K yang sama. Manfaat rantai ialah **manfaat latihan**. Kaveat: lawan K = 0 terkuat, **purata hub oleh host** (.313 tepat pada TEST lama), belum diuji di sini dan mungkin mengecilkan jurang.

## 4. Bukti DEV yang menyokong satu dakwaan
Baris dilatih dari **nombor rawak**, gradient tepat, 1,920 pasangan setiap baris, jadual lain beku (distilled). Sasaran = prototaip guru tanpa label kemunculan. "Purata diberi" = vector campuran dua perkataan diberi, seperti perkataan sebenar yang hanya ada satu vector guru.

**Nama lembah spin terdalam** (calon terdekat antara 10 + 10; .5 = kebetulan; seed 0 sahaja):
| | Ayat | 5 kocokan | Beza |
|---|---|---|---|
| **K = 1.25, kedalaman disamakan** | **.694** | .505 | **+.188 [.161, .215]** |
| K = 1.25, tanpa bias a | .599 | .504 | +.095 [.072, .117] |
| K = 0, kedalaman disamakan | .572 | .498 | +.074 [.054, .095] |
| Satu baris, sebarang K | – | – | 0 [Bukti] |

**Mutu (M), purata diberi**
| Kaedah | M |
|---|---|
| Baris terlatih, bacaan K = 1.25 (skala .35) / K = 0 | .730 / .737 |
| Baris dipetakan host, Track H | .751 |
| Jadual spin sama: penambahan / shortlist Track F | .697–.705 / .716 |
| PCA-48: penambahan / **shortlist** | .734 / **.763** |
| **Dua vector PCA / dua vector guru penuh** | **.809 / .813** |

Latihan 4× lebih lama tidak menaikkan M (.726–.730): resipi sudah tepu. Dalam keadaan "kemunculan sahaja" M = .678. Jangan tala mutu lagi.

## 5. Dakwaan dan syarat beku
**Dakwaan.** "Selepas dilatih melalui sampel THRML, landscape satu perkataan mempunyai dua lembah spin, dan ayat menentukan mana lebih dalam dengan betul, lebih kerap daripada ayat dikocok; tanpa rantai semasa latihan ia lebih lemah."
Utama: purata diberi, k = 2, kluster PCA-200, skala konteks 2, bias a, TEST 300 pasangan, 3 seed, bootstrap 95% atas pasangan.

| Syarat | Lulus jika | DEV |
|---|---|---|
| V1 dua lembah | ≥ 2 minimum dalam ≥ 90% kemunculan, dan dua nama berbeza dalam ≥ 75% | .99 / .90 |
| V2 ayat | betul − purata 5 kocokan ≥ .10, had bawah > .05, setiap seed > 0 | +.188 |
| V3 rantai | V2 saluran K = 1.25 − saluran K = 0 **terkuat** (sampel, dan hostavg tepat), had bawah > 0 | +.115 (hostavg belum) |
| V4 bukan topik artikel | tetingkap − tetingkap jauh (≥ 100 token, artikel sama), had bawah > 0 | belum |
| V5 sampling | beza V2 sampel / tepat ≥ .90, had bawah ≥ .80 | belum |
| V6 mutu, jadual sama | M − penambahan **dan** M − shortlist, had bawah > 0 | +.03 / +.01; berisiko |

V1–V5 = LULUS dakwaan landscape. **V6 dilaporkan berasingan**: jika gagal, "tidak lebih berguna daripada satu vector pada jadual sama".
Wajib dalam jadual utama: PCA + konteks, shortlist PCA, dua vector PCA, dua vector jadual spin; M dan ketepatan nama makna. **Jika dua vector PCA menang, ia masuk tajuk.** Kawalan kluster rawak dan satu baris disertakan.
Semakan kod, bukan bukti: tanpa konteks = .5; satu baris = satu minimum.

## 6. Satu semakan DEV yang mesti lulus dahulu (USD 0, tepat)
**D1:** ulang `rows.py` + `val.py` dengan seed 0–2 (jadual, k-means dan permulaan), resipi beku, tambah (i) saluran K = 0 hostavg, (ii) tetingkap jauh, (iii) nama makna bagi lawan vector.
Teruskan hanya jika V1, V2, V3, V4 lulus pada DEV. **Tiada resipi kedua.** Jika V3 gagal terhadap hostavg: berhenti sebelum Modal, laporkan "dua lembah wujud; rantai tidak diperlukan".
Serentak, tanpa menahan D1: G2 pada graf kecil (enumerasi dahulu, kemudian `certificate`).

## 7. Modal
Peraturan `sampled()` **tidak berubah**; baris = w, perkataan beku = v, kemas kini v dibuang. Warm-up 512 pernah memadai bagi M = 16 (Track B §4). Gate atau margin tidak digunakan, jadi masalah bacaan berkongsi tidak timbul.
| Lengan (300 pasangan TEST = 600 baris × 1,920 ≈ 1.15 juta pasangan) | Seed |
|---|---|
| Dua baris, K = 1.25, jadual K = 1.25 | 0, 1, 2 |
| Dua baris, K = 0, jadual K = 0 | 0, 1, 2 |
| Satu baris, K = 1.25; kluster rawak, K = 1.25 | 0 |

Kos [Inferens]: 4.67 juta pasangan mengambil ~251 s pada T4, jadi ~1–3 minit setiap lengan termasuk kompilasi. 8 lengan ≈ **USD 0.10–0.30**; timeout 720 s, siling ~USD 1.1. Had fasa USD 5, ≤ 9 container. Di laptop dijangka melebihi 30 minit setiap lengan. Sebelum run: rajah graf, model record, protokol di-commit, `panel.py` disalin dan TEST dibina sekali.
**Kill:** D1 gagal; lengan DEV sampel pertama (seed 0) memberi V5 < .80 (satu pembaikan sampler, kemudian berhenti); kos terkumpul > USD 2; NaN atau field pada had > 1%. TEST dibuka sekali, tiada penalaan selepasnya.

## 8. Selepas itu
- **Lulus →** perkataan sebenar: dua baris bagi perkataan kandungan dalam V = 5,000, mulakan dengan 12 perkataan dan 24 ayat `prereg.json` Track E (sudah dilihat, diagnostik sahaja; asas 0/12). Kemudian protokol baharu pada CoInCo dev: ≤ 3,642 target, bootstrap ikut 20 fail sumber; **labelnya pernah dipakai E1-L, jadi bukan set baharu**. Perlu peraturan bila satu baris sudah cukup.
- **Lulus dan G2 lulus →** selector spin menggantikan pilihan host; barulah boleh berkata "spin memilih makna".
- **V6 gagal tetapi V1–V5 lulus →** satu soalan sahaja: D = 96, kerana cosine jadual ialah had. Bukan resipi konteks baharu.
- **Gagal →** tutup garisan konteks; tulis keputusan negatif, kembali kepada mutu jadual statik.

## 9. Tidak boleh didakwa; belum disahkan
- Tidak boleh: spin menemui makna; lebih baik daripada PCA, BERT atau CPU; rantai membantu memilih; chip; kelajuan; joule; polisemi sebenar.
- Lembah dan bias a: satu seed, tepat, dilihat pada DEV yang sama. a direka **selepas** melihat hasil tanpa bias. Skala konteks 2 dipilih daripada jadual H/rows.
- Kluster dan calon berasal daripada guru yang sama; pseudo-word lebih mudah daripada `bank`. Nisbah 90:10 tidak diuji.
- Bilangan lembah K = 0 diukur sebelum bias a.
