# Critic: dua lembah setiap perkataan (context_rows_v1) dan langkah seterusnya
26 Disember 2026, critic Opus. Tiada commit, Modal, muat turun atau judgment manusia dibuka. [Ukur] = dikira semula di sini; [Ukur-post] = diagnostik **selepas** TEST dibuka, bukan gate; [Bukti] = Lean; [Inferens] = tafsiran.
Skrip dan log: `.tmp/tracks4/critic2/{a,b,c}.py`, `*.log`, `TwoRows.lean`.
## Keputusan
**Nombor sah, V1–V5 kekal lulus. Dakwaan perlu dikecilkan dalam tiga perkara:** (1) dua lembah wujud walaupun kluster rawak; (2) manfaat rantai hampir semuanya datang daripada **jadual fasa lepas**, bukan daripada latihan baris konteks; (3) penambahan PCA dengan λ lebih besar, malah **konteks sahaja tanpa perkataan**, menang atas model spin dalam ujian nama.
## 1. Kira semula
Kod bebas (NumPy, transfer matrix sendiri, tanpa import `core.py` atau `evaluate.py`).

| Gate | Dilapor | Dari `eval_test_s*.npz`, bootstrap baharu | Resample seed juga |
|---|---|---|---|
| V2 | +.184 [.169, .199] | +.1842 [.169, .199] | [.169, .200] |
| V3 lawan K = 0 sampel | +.115 [.102, .129] | +.1153 [.101, .129] | [.100, .131] |
| V3 lawan purata hub | +.080 [.069, .091] | +.0801 [.069, .092] | [.068, .093] |
| V5 | .994 [.981, 1.006] | .9938 [.981, 1.006] | – |

**V2 dari baris mentah** (`rows_test_rows_K1.25_s*.npy`): .1807 / .1873 / .1846, sama dengan laporan bagi setiap seed. K = 0: .0708 / .0709 / .0650, juga sama.
V4 dan V6 tidak dikira semula; kodnya dibaca sahaja.
## 2. Audit
| Soalan | Jawapan |
|---|---|
| Leakage | Tiada ditemui dalam kod. Tetingkap menyembunyikan semua perkataan panel; artikel latihan dan skor berasingan; tetingkap berulang dibuang. Dedahan guru dan `meaning_v2` kepada artikel sudah dinyatakan |
| Identiti sebenar di luar skor | Ya, dan sebahagiannya sudah dinyatakan: (i) sasaran asas = purata dua vector guru; (ii) perkataan panel dikeluarkan daripada pasangan latihan dan ridge. (ii) konservatif. Kluster tidak memakai identiti: ketulenan seimbang .742 (seed 2) |
| Bias kedalaman | Tanpa label, jadi bukan leakage. Tetapi ia direka selepas melihat DEV. Tanpa bias V2 = .110, bukan .181 (seed 0) [Ukur-post]. Pembetulan setara untuk penambahan memberi 0 hingga +.007 sahaja, jadi ia tidak menipu lawan |
| Nama = calon terdekat | Tidak memihak kepada spin: calon yang sama untuk semua. 11.7% kemunculan mempunyai calon makna sebenar dalam tetingkap; membuangnya menurunkan penambahan ≤ .005. **Kelemahan sebenar:** ujian ini tidak memerlukan perkataan w (lihat §3.3) |
| K = 0 adil? | Skala konteks 1–8 dan step size 0.25×–4× tidak mengubahnya: K = 0 kekal .070–.074, purata hub .098–.105 (seed 0; skala pada TEST, step size pada DEV). Bukan masalah tala atau tepu. Tetapi ia menukar jadual **dan** baris serentak (§3.2) |
| Purata hub tepat lawan sampel | Memihak kepada lawan, jadi konservatif |
| Unit bootstrap | Pasangan ialah unit betul. Ia bersyarat pada satu guru dan satu panel; tiga seed bukan tiga dataset |
| Tetingkap jauh | Betul: artikel sama, 100–400 token, subset sama. Ia mengukur "konteks dekat lebih baik daripada topik", bukan "bebas daripada topik": **+.098 daripada .184 kekal** dengan ayat jauh |
## 3. Pembetulan yang mesti masuk ke tajuk atau jadual
**3.1 V1 bukan bukti makna.** Lengan **kluster rawak** juga memberi ≥ 2 minimum dalam **100%** kemunculan (nama berbeza 71%). K = 0 memberi 59–62%. Angka ini ada dalam log tetapi tiada dalam nota keputusan. V1 menguji bahawa dua baris berbeza dan rantai menajamkan landscape. Bahagian yang boleh gagal ialah nama berbeza (91–93%) dan V2.

**3.2 V3 ialah kesan jadual.** [Ukur-post] TEST, latihan tepat, 3 seed, jadual K = 1.25 yang sama:

| Latihan baris | V2 | Penuh − ini |
|---|---|---|
| K = 1.25 | .185 | – |
| K = 0, dibaca pada K = 0 | .175 | **+.010 [.005, .017]** |
| K = 0 purata hub, dibaca pada K = 0 | .175 | +.010 [.004, .016] |

Jadi rantai dalam latihan **baris** menyumbang ~.01, bukan .115. Bakinya ialah jadual 5,000 perkataan yang dilatih dengan rantai dalam fasa lepas. Baris K = 1.25 yang dibaca pada K = 0 memberi .184 (seed 0): rantai tidak diperlukan semasa membaca.
Ganti bacaan 2 dengan: "Rantai membantu melatih **jadual perkataan**; dalam latihan baris konteks sumbangannya kira-kira .01."

**3.3 "Seri dengan penambahan PCA" hanya benar pada λ = 1**, iaitu hujung grid yang diuji. [Ukur-post]:

| PCA-48 | Nama betul | Lembah spin (.685) − ini |
|---|---|---|
| Penambahan ×1 | .675 | +.010 [−.004, .023] |
| Penambahan ×2 | .699 | −.014 [−.027, −.001] |
| Penambahan ×4 | .705 | −.021 [−.033, −.008] |
| **Konteks sahaja, tanpa perkataan** | **.702** | **−.017 [−.030, −.005]** |

Pada jadual spin yang sama, lembah masih menang: +.023 [.010, .037] atas ×4 dan +.028 [.015, .041] atas konteks sahaja.
Akibatnya, ujian nama tidak boleh menunjukkan bahawa model menggunakan perkataan itu. Ujian seterusnya mesti memerlukannya.

**3.4 Apa yang benar melalui pembinaan.** Ayat hanya masuk melalui p(k|c), dikira oleh host. Dengan bias a, "ayat menukar lembah terdalam" hampir dijamin. Yang diukur ialah sama ada pertukaran itu **betul**. Jurang antara dua lembah: median 1.1 nat; 25% kemunculan < .43 nat. Ketepatan naik dari ~.56 (jurang < .5) ke ~.87 (jurang > 4) [Ukur-post].

**3.5 "Sampel" merujuk latihan sahaja.** Kedalaman, minimum dan skor dibaca oleh formula tepat. Tiada sampler pernah menunjukkan spin melawat atau bertukar lembah.

**Tajuk dicadangkan:** "Pseudo-word: ayat memilih lembah yang betul (.685; kebetulan .50). Host yang memilih; dua vector PCA (.736) dan konteks PCA sahaja (.702) lebih tepat."
## 4. Lean
`TwoRows.lean`, dari `theory/`: `lake env lean ../.tmp/tracks4/critic2/TwoRows.lean`. Lean 4.36.0, Mathlib `fc4f59e5`, **exit 0**, tiada `sorry`, axiom hanya `propext, Classical.choice, Quot.sound`. SHA-256 `7bad0666…dab9b`.
| Teorem | Pernyataan (J > 0, p₁, p₂ > 0, t ∈ {−1,+1}; sebarang graf hub, K, f) |
|---|---|
| `valley_agrees` | Dalam **setiap** lembah dan bagi **setiap** ayat, spin yang kedua-dua barisnya bertanda sama mesti mengambil tanda itu |
| `one_valley` | Jika semua tanda sama, paling banyak satu lembah, dan ia sama bagi semua ayat |

Maksudnya: ayat hanya boleh menggerakkan spin yang dua barisnya tidak bersetuju. Itu had model ini.
Tidak dibuktikan: bahawa dua lembah wujud, ketepatan makna, sampler, floating point. `ContextLadder.lean` T1 (K = 0 bebas konteks) **tidak terpakai** di sini: ia untuk ladder satu baris, dan model ini masih berubah dengan konteks pada K = 0 (.069).
## 5. Langkah seterusnya: perkataan sebenar dahulu, selector spin kemudian
**Urutan:** (0) betulkan nota; (1) ujian perkataan sebenar **tanpa label** (c); (2) set manusia yang belum dilihat; (3) selector spin G2. G2 mengautomasikan pilihan host; ia tidak berbaloi sebelum pilihan itu terbukti berguna pada perkataan sebenar.
12 perkataan `prereg.json`: jalankan dalam (1), lapor semua 12 bersama penambahan dan konteks sahaja, **tanpa gate** (sudah dilihat).
### Protokol R (draf untuk dibekukan sebelum kod menyentuh data)
**Soalan.** Bagi perkataan sebenar, adakah lembah yang dipilih oleh **separuh kiri** ayat lebih sesuai dengan **separuh kanan** ayat itu?
- Perkataan: 100 DEV, 300 TEST daripada V, rank 300–4,999, ada guru, cukup kemunculan; buang semua perkataan panel pseudo-word dan 12 perkataan prereg. Pilih dengan hash, bukan rupa.
- Baris: resipi beku, k = 2, tiada identiti. Artikel latihan sama; skor pada artikel simpanan (DEV / TEST), ≤ 16 kemunculan setiap perkataan, artikel berbeza.
- Skor lembah: cos(tanda lembah terdalam \| kiri, purata konteks kanan). **U** = kebarangkalian kanan sebenar mengatasi kanan daripada kemunculan lain **perkataan yang sama**. Satu baris memberi .5 (semakan kod).
- Bootstrap atas perkataan, 3 seed.

| Gate | Lulus jika |
|---|---|
| R1 ayat | U − .5 ≥ .03, had bawah > 0, setiap seed > 0 |
| R2 bukan topik sahaja | U − U(kiri dari ≥ 100 token jauh, artikel sama), had bawah > 0 |
| R3 makna, bukan sebarang dua baris | U − U(kluster rawak, bias sama), had bawah > 0 |
| R4 landscape benar-benar bertukar | lembah minoriti paling dalam dalam ≥ 20% kemunculan bagi ≥ 50% perkataan |
| R5 berasingan | U − U(penambahan, jadual spin sama), had bawah > 0 |

LULUS = R1–R4. Ambang .03 dan 20% ialah pilihan critic, bukan hasil ukuran. Boleh diubah sebelum DEV sahaja.
**Lawan wajib:** dua vector PCA, penambahan PCA dan jadual spin ×1, ×2, ×4 (λ dipilih pada DEV), shortlist, dan **konteks sahaja** (kiri lawan kanan tanpa w). Jika mana-mana menang, ia masuk tajuk.
**Lengan atribusi:** baris K = 0 pada jadual K = 1.25. Jangan dakwa manfaat rantai jika bezanya tidak melebihi 0.
### Kos dan kill
- DEV tepat di CPU, USD 0. Jika R1–R4 gagal pada DEV: berhenti, **tiada resipi kedua**.
- TEST: 600 baris × 1,920 pasangan ≈ USD .026 setiap lengan (log Modal, anggaran). 3 seed + kluster rawak + K = 0 ≈ USD .15. Had R: USD 1; had keseluruhan: USD 4. Berhenti jika NaN atau sampel/tepat < .80.
- TEST dibuka sekali. Gagal: tulis "berfungsi pada pseudo-word, tidak pada perkataan sebenar" dan tutup garisan ini.
### Data
| Data | Status |
|---|---|
| Artikel simpanan TEST | Dibuka untuk 600 perkataan panel; perkataan lain belum diskor. Tulis "**perkataan baharu, artikel sama**" |
| CoInCo dev, SWORDS dev, WiC validation, TWSI train | Sudah digunakan: bukan set baharu |
| SemCor, holdout, GATE, PW-EVAL, `eval_*` lama | Terlarang |
| **RAW-C** (perkataan kabur dalam ayat, skor manusia), kemudian **CoSimLex** (pasangan sama, dua konteks) | Tiada dalam `data/`. Calon set manusia. **Lesen, saiz, liputan V dan pertindihan belum disahkan; muat turun perlu "ya" pengguna** |
| SCWS | Tidak digalakkan: nota literatur projek menunjukkan model tanpa konteks hampir menang |

Selepas R lulus: bekukan protokol manusia (Spearman, bootstrap atas perkataan; dua baris − satu baris > 0; lawan sama) **sebelum** membuka judgment.
**G2 selepas itu:** enumerasi graf kecil, `certificate`, kemudian p(z) sampel lawan host (|beza| ≤ .02) dan kadar flip rantai. Kill: salinan tidak bersetuju > 5% atau R1 jatuh > 10%.
## 6. Belum disahkan
V4 dan V6 tidak dikira semula; bil Modal; kesan ayat pada polisemi sebenar; lawatan lembah oleh sampler; semua angka [Ukur-post] dilihat selepas TEST, dan sapuan step size hanya pada DEV seed 0.
