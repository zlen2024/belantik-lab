# Kritik bebas: Stage 1 gate mekanisme sense (planted-polysemy v1)

22 November 2026. Critic bebas (Claude Opus 5.5), mengikut checkpoint critic dalam AGENT.md.

**Objek yang disemak:**
- Stage 1 dalam [SENSE_MECHANISM_GATE_PROTOCOL.md](SENSE_MECHANISM_GATE_PROTOCOL.md): §5, Pindaan 1 dan Pindaan 2.
- Commit `8efbcde`, `09be72d` dan `d5dd4b0` pada branch `sense-mechanism-gate`.
- MLflow `word-energy-sense-mechanism-gate`:
  - run pra-latihan `625db83cad404377b51cfaf038fd7429`;
  - 15 run `stage1-{H,A,B,C,D}-seed{17,29,43}`;
  - ringkasan `0400e5e6791443b6b3b78dcf5e5e44d5`.

**Batasan semakan:**
- Tiada model dilatih dan tiada fail sedia ada diubah.
- Split test synthetic tidak dibaca. `make_corpus()` menjana split itu dalam memori secara deterministik, tetapi baik kod saya mahupun trainer tidak mengaksesnya.
- SemCor tidak disentuh. Tiada cloud atau hardware.
- Semua angka ialah simulasi CPU klasik (enumerasi tepat 64 state).

**Label:**
- **[Ukur]**: saya mengira atau memeriksanya sendiri.
- **[Lean]**: kernel-checked di bawah hipotesis yang dinyatakan.
- **[Inferens]**: tafsiran.

Skrip scratch (di luar repo) berada dalam `C:\Users\MUHAMA~1\AppData\Local\Temp\claude\f923afe8f7ff3cb5\e10ef8fd-21f3-4ebc-8f76-b0d511baf489\scratchpad\s1critic\`:
- `analyse.py`, `v2_probe.py`, `snapcheck.py`;
- output JSON;
- `lean\SenseGateStage1Critic.lean`.

## Ringkasan keputusan

1. **Run ini sah dari segi prosedur, tetapi tidak sah dari segi reka bentuk untuk atribusi W/O.**
   - Rung pra-latihan, snapshot kod dan split test semuanya bersih.
   - Generator v1 mempunyai optimum leksikal yang **buta-sense**. Sebabnya, setiap kluster cue eksklusif kepada satu center.
   - Akibatnya, tiada arm dalam keluarga O0/O1, pada mana-mana λ, boleh dijangka lulus.
2. **Hipotesis agen utama disokong** [Ukur + Lean]. Pada setiap λ dan objective yang diuji, susunan loss latihan ialah: unimodal dibina tangan < checkpoint learned < bimodal pemisah-sense dibina tangan < witness.
3. **Tafsiran beku §5.4 tidak tepat untuk keputusan ini.** Teks "witness lulus, jadi latihan tidak menemui penyelesaian yang wujud" mengelirukan. Latihan menemui penyelesaian yang **lebih baik** daripada witness, menurut objective-nya sendiri. Witness wujud, tetapi objective tidak memilihnya.
4. **W dan O belum diuji.** Sebuah probe reka bentuk (parameter dibina tangan, tanpa latihan) menunjukkan sesuatu yang lebih tajam. Walaupun kluster dikongsi, bimodality hanya lebih baik secara leksikal pada λ≈5.5. Pada λ≈1.4, keadaan unimodal yang dicantum (merge) menang.

## 1. Kritik eksperimen

### 1.1 Kesahan prosedur [Ukur]

**Snapshot kod.** Snapshot `source_snapshot/` dalam 15 run latihan sepadan bait-demi-bait (selepas normalisasi CRLF) dengan fail di commit `d5dd4b0`.

**Run witness `625db83…`:**
- Kod snapshotnya sepadan dengan `09be72d`.
- Hanya protokol `.md` yang berbeza. Ini dijangka, kerana Pindaan 1 ditulis selepas run itu.
- Nota provenance kecil: run itu ditag dengan commit `8efbcde` dalam keadaan dirty tree. Kod yang dipakai sama dengan kod yang kemudiannya dibekukan.

**Rung pra-latihan** (`config.json` setiap run):
- Assertion finite difference lulus. Run akan gagal jika tidak.
- `init_param_hash` sama merentas H/A/B/C/D bagi setiap seed:
  - seed 17: `c440d046…`;
  - seed 29: `fccc516d…`;
  - seed 43: `b7dfd3d4…`.
- Parity posterior JAX dengan `StarPosterior` ≤1.1e-16.
- `test_split_read=False`. Baris latihan: 3,600 window (A–D) dan 10,860 pasangan (H).

**Pelaksanaan loss:**
- Saya menulis semula skor center dan O1 dalam NumPy dengan tertib state `itertools` yang berlainan.
- Hasilnya sepadan dengan `make_functions(...)['O1']` yang dibekukan, dengan beza 7e-16 pada 256 window (B-seed17).
- Tiada bukti bug dalam objective.

**Syarat kesahan H/A:** dipenuhi secara nominal. H dan A gagal dalam 3/3 seed.
- **Tetapi fenotip kegagalannya berbeza daripada sejarah** [Ukur]:
  - Di sini, entropy median center ialah 0.002–0.006 nat dan jisim teratas ≈0.9996.
  - Dalam checkpoint sejarah, entropy ≈0.40–0.46 nat dan jisim teratas ≈0.92.
- Jadi synthetic v1 tidak mereplikasi *mekanisme* kegagalan sejarah. Ia hanya mereplikasi *fakta* bahawa gate gagal [Inferens].

### 1.2 Diagnosis checkpoint [Ukur]

Pengiraan bebas pada semua 15 checkpoint. sha256 `checkpoint.npz` disemak terhadap `results.json`.

| Arm | λ akhir | H center poly (median, nat) | cos kod kluster s0/s1 (median; min) | cos kluster dengan state top center | state top center berbeza (/40) |
|---|---:|---:|---|---:|---:|
| H | 1.462 | .0053–.0058 | .989–.991; ≥.918 | .992 | 28–30 |
| A | 1.460 | .0036–.0046 | .983–.988; ≥.890 | .992 | 30–32 |
| B | 1.464 | .0027–.0031 | .988; ≥.939 | .994–.995 | 27–33 |
| C | 5.197–5.200 | .0042–.0045 | .992–.995; ≥.926 | .995 | 30–32 |
| D | 5.519–5.545 | .0019–.0020 | .995; ≥.966 | .995 | 27–33 |

Ini mengesahkan diagnosis agen utama:
- center ialah point mass;
- kedua-dua kluster sense dipetakan ke kod center yang sama.

Tambahan: hanya 27–33 daripada 40 center mempunyai state top yang berbeza. Jadi sebahagian center berlanggar kod.

### 1.3 Ujian utama: adakah penyelesaian bimodal memperbaiki objective? [Ukur]

Loss dikira pada **seluruh split train** dengan pelaksanaan bebas saya. O0 diberi sebagai jangkaan tepat atas 39 negative seragam. Ini sama dengan jangkaan pensampelan 5 negative seragam.

Parameter dibina tangan (near point mass, `tanh = 0.999`, `g` seragam):
- **U** (unimodal leksikal): 40 kod center berbeza (32 berat-genap + 8 ganjil). Kedua-dua kluster center itu diletakkan pada kod center. Noise seragam.
- **Bi** (bimodal pemisah-sense): center poly ialah ferromagnet gauge dengan mod ±a_w. Kluster s0 pada +a_w dan s1 pada −a_w. Center mono pada kod berbeza.
- **Witness**: `witness_params` yang dibekukan.

| Perbandingan (window `g/k`) | learned (3 seed) | U | Bi | witness |
|---|---|---:|---:|---:|
| O0, λ≈1.46 (arm A) | .681–.691 | **.678** | .881 | 1.170 |
| O1, λ≈1.46 (arm B) | 2.734–2.744 | **2.712** | 3.064 | 3.535 |
| O0, λ≈5.2 (arm C) | .183–.193 | **.176** | .258 | 1.106 |
| O1, λ≈5.5 (arm D) | 1.200–1.301 | **1.093** | 1.463 | 3.487 |
| O0 pasangan k=1, λ≈1.46 (arm H) | .722–.725 | **.712** | .869 | 1.175 |

Rujukan: O1 seragam ialah log 40 = 3.689. Witness hanya memberi top-1 center 3.3%, jadi ia hampir tidak berguna secara leksikal.

**Gate bagi parameter dibina tangan** (frozen `evaluate()`, validation):

| Parameter | λ | `S_poly` | sense |
|---|---:|---:|---:|
| U | 1.4 | 7e-12 | .489 |
| U | 5.5 | 1e-11 | .489 |
| Bi | 1.4 | .385 | .993 |
| Bi | 5.5 | .500 | .989 |

**Kesimpulan [Ukur]:** dalam **setiap** arm, objective lebih memilih U berbanding Bi. Checkpoint learned terletak di antara kedua-duanya, lebih dekat kepada U. Latihan bergerak ke arah yang betul menurut objective-nya sendiri.

**Ujian pertukaran kluster [Ukur]:** pada checkpoint learned seed 17 (A/B/C/D), saya menyalin parameter cue kluster s0 ke kluster s1, bagi setiap center poly.
- Loss train **turun sedikit**:
  - A: O0 .6865 → .6838;
  - B: O1 2.7407 → 2.7389;
  - C: O0 .1863 → .1845;
  - D: O1 1.2892 → 1.2889.
- Sense readout jatuh ke paras chance (.50–.52), dan TV antara kluster ≈0.
- Jadi baki sense .59–.66 dalam run asal datang daripada asimetri kecil sampel terhingga dalam kod cue. Ridge yang di-standardize membacanya, tetapi objective tidak memerlukannya.

### 1.4 Hujah matematik dan Lean

**Claim card 1: had positif dicapai hanya oleh `q` unimodal.**
- **Jenis:** ketaksamaan tepat, berdimensi terhingga.
- **Pernyataan:** `q ≥ 0`, `Σq = 1`, `M ≤ B` dan `Σ q·M = B` ⇒ `q(s) > 0 → M(s) = B`.
  - Akibat: jika argmax `M_A = {a}`, argmax `M_B = {b}` dan `a ≠ b`, tiada `q` yang mencapai `B` bagi kedua-dua konteks.
- **Kaitan dengan model:**
  - Dengan `h ≥ 0`, bahagian konteks positif `log Σ_s q_w(s) Π_c m_c(s) ≤ λ`, kerana `m_c(s) ≤ e^{Σh}`.
  - Nilai λ dicapai hanya apabila `q_w` dan semua cue ialah point mass pada state yang sama.
  - Bound `m_c ≤ e^{Σ|h|}` ialah fakta mudah. Bahagian ini tidak diformalkan; lema `message_le` yang serupa sudah ada dalam audit Lean terdahulu.

**Claim card 2: pertukaran kluster (populasi).**
- **Jenis:** ketaksamaan tepat bagi loss bertambah atas window. Hipotesis pemodelan disenaraikan secara eksplisit.
- **Pernyataan:** window dibahagi kepada A, B dan selebihnya, dengan bijeksi berat `e: XA ≃ XB`. Andaikan salinan `cA` (parameter cue A ke B) tidak mengubah loss window A dan window lain, dan menjadikan setiap window B berkelakuan seperti pasangan A-nya (begitu juga bagi `cB`). Maka salah satu daripada `cA θ` atau `cB θ` mempunyai jumlah loss ≤ θ, dan dalamnya loss per window kedua-dua sense adalah sama.
- **Pemetaan ke v1 [Inferens, tidak dibuktikan]:**
  - Hipotesis ini dipenuhi oleh **taburan populasi** generator v1, kerana:
    - kluster cue eksklusif kepada satu center;
    - saiz kluster sama (8) dan cue diambil seragam dalam kluster;
    - mask noise dan k bebas daripada sense;
    - bilangan window sama (60/60), jadi prior center tidak berubah.
  - Syarat ini berlaku untuk O0 (dalam jangkaan atas negative seragam) dan untuk O1, pada **sebarang** λ.
  - Pada sampel terhingga, ia hanya berlaku secara anggaran. §1.3 mengukurnya: salinan s0 menurunkan loss dalam 4/4 kes.

**Fail dan persekitaran Lean:**
- Fail: `C:\Users\MUHAMA~1\AppData\Local\Temp\claude\f923afe8f7ff3cb5\e10ef8fd-21f3-4ebc-8f76-b0d511baf489\scratchpad\s1critic\lean\SenseGateStage1Critic.lean`, sha256 `57b596ea53ea9727d174ab7c82e189daae4553e7ec48085b73848b0ff51ad2cb`, 0 `sorry`.
- Environment: Lake root `projects/word-energy/theory`, `leanprover/lean4:v4.36.0` (Lake 5.0.0), Mathlib `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`.
- Fail mengimport `WordEnergy.Boltzmann`. Sebabnya, `Mathlib.olean` penuh tidak dibina secara lokal: percubaan pertama dengan `import Mathlib` gagal dengan "object file … Mathlib.olean does not exist". Tiada muat turun dibuat.

**Arahan dan keputusan:**
- `cd projects/word-energy/theory && lake env lean <fail>` memberi **EXIT 0**, tanpa error atau warning.
  - Percubaan sebelumnya gagal kerana satu `simp` yang tidak perlu dan amaran `push_neg` yang deprecated. Kedua-duanya dibaiki tanpa mengubah pernyataan.
- Deklarasi:
  - `WordEnergy.SenseGateStage1Critic.support_of_attain`;
  - `no_two_context_attain`;
  - `exists_pos_of_sum_one`;
  - `exchange_le` (dengan definisi `total`).
- `#print axioms` bagi `support_of_attain`, `no_two_context_attain` dan `exchange_le`: `[propext, Classical.choice, Quot.sound]`. Ini standard Mathlib, tiada `sorryAx`.
- Contoh non-vacuity:
  - (1) `q = (½, ½)` dengan dua konteks berargmax berbeza;
  - (2) hipotesis `exchange_le` boleh dipenuhi dengan penurunan ketat.

**Status:** kernel-checked di bawah hipotesis yang dinyatakan.

**Yang tidak dibuktikan:**
- bahawa generator v1 dan kod NumPy/JAX memenuhi hipotesis `exchange_le` (ini claim pemodelan peringkat populasi, disokong secara berangka sahaja);
- bahawa U ialah optimum global;
- sebarang dakwaan tentang tingkah laku optimizer.

`exchange_le` secara sengaja ringkas. Kandungan saintifiknya terletak pada pemetaan hipotesis, bukan pada bukti algebra.

### 1.5 Punca kegagalan

| Calon | Penilaian |
|---|---|
| Reka bentuk generator | **Punca utama** [Ukur + Lean + Inferens]. Kluster eksklusif bermaksud wujud penyelesaian buta-sense yang sekurang-kurangnya sama baik (populasi), dan dalam ujian ia lebih baik dengan ketat. |
| Protokol | Jurang reka bentuk: oracle dan witness menguji *kebolehpisahan* dan *kewujudan*, tetapi tidak menguji sama ada objective **lebih memilih** penyelesaian pemisah-sense. Baris "witness lulus" dalam §5.4 tidak memeriksa ini. |
| Bajet 600 update | Bukan punca. Learned hampir dengan U, dan latihan tambahan dijangka bergerak lebih jauh ke arah U, bukan ke arah Bi [Inferens daripada susunan loss]. |
| Inisialisasi | Tidak dapat dikecualikan sepenuhnya, kerana hanya senarai terhingga parameter dibina tangan yang dibandingkan. Tetapi ia tidak relevan kepada keputusan: optimum buta-sense wujud dalam populasi bagi sebarang θ. |
| Bug objective | Tiada bukti. Parity 7e-16, dan rung FD lulus. |
| Readout | Ridge yang di-standardize membaca anjakan 1e-5 (sense .59–.66 tanpa pemisahan sebenar). Ini tidak mengubah keputusan, kerana G2 gagal dengan jelas. Ia menyokong Pindaan 1. |

## 2. Kritik hipotesis

**Apa yang diuji:** v1 tidak menguji W mahupun O. Ramalan "C lulus jika W cukup" dan "B lulus jika O cukup" tidak boleh gagal secara bermakna, kerana objective dalam kedua-dua keluarga tidak memberi ganjaran kepada pemisahan sense pada generator ini [Ukur + Lean]. Kegagalan ini **tidak** bercanggah dengan W atau O. Ia menyatakan bahawa ujian itu kosong.

**Hipotesis bersaing terkecil, L (keperluan leksikal):** objective ramalan center tanpa label hanya mendorong `q_w` bimodal apabila (a) kod pemisah-sense memperbaiki ramalan center, iaitu kluster sense dikongsi dengan center lain, **dan** (b) λ cukup besar supaya faedah diskriminasi (≈ berskala dengan λ) mengatasi kos campuran ≈log 2 dan kesesakan kod dalam 64 state.

**Probe reka bentuk** [Ukur pada generator scratch, parameter dibina tangan, tanpa latihan; `v2_probe.py`]. Reka bentuk "both": setiap sense center poly dikongsi dengan anchor monosemous tersendiri. Nilai ialah (O0 jangkaan, O1):

| N_POLY (anchor) | noise | λ | Bi | U_merge3 (w+2 anchor satu kod) | U_merge | U_own |
|---|---:|---:|---|---|---|---|
| 4 (8) | .25 | 1.4 | (.806, 1.822) | **(.719, 1.730)** | (.920, 1.964) | – |
| 4 (8) | .25 | 5.5 | **(.253, .954)** | (.311, 1.177) | (.844, 2.034) | – |
| 6 (12) | .25 | 1.4 | (.808, 2.191) | **(.679, 2.005)** | (.930, 2.343) | (.989, 2.461) |
| 6 (12) | .25 | 5.5 | **(.223, 1.070)** | (.232, 1.222) | (.865, 2.198) | (.848, 2.562) |
| 8 (16) | .25 | 5.5 | **(.204, 1.155)** | (.213, 1.311) | (.754, 2.164) | – |
| 20 (40) | .25 | 5.2 | (.255, 1.967) | **(.197, 1.776)** | (.540, 2.534) | (1.051, 3.580) |

Bi pada N_POLY=6 dan λ=5.5 memberi `S_poly` ≈.32 dan `S_mono` ≈1e-11, mengikut TV antara window saya sendiri.

Reka bentuk "one" (satu sense eksklusif, satu dikongsi) dengan N_POLY=20 gagal. Merge menang pada kedua-dua λ.

**[Inferens]** daripada probe ini:
1. Pada λ≤1.5, keadaan unimodal yang dicantum mengalahkan bimodal walaupun kluster dikongsi. Ini meramalkan bahawa H/A/B gagal atas sebab yang betul: had W.
2. Pada λ≈5.5, bimodal menang hanya jika kod tidak terlalu sesak (N_POLY ≤8).
3. Senarai alternatif unimodal ini terhingga dan dibina tangan, jadi ia bukan bukti optimum.

Probe ini sudah dilihat sebelum sebarang pra-pendaftaran v2. Ia mesti diisytiharkan supaya pemilihan v2 tidak menyembunyikannya.

**Bukti yang akan mengubah kesimpulan:**
- **Menentang L:** pada generator berkongsi yang lulus semakan keutamaan leksikal pada λ=5.5, C/D juga gagal. Ini mengarah kepada optimisasi atau inisialisasi.
- **Menentang L:** A/B lulus pada λ≤1.5. Ini mengarah kepada had dibina tangan yang lemah.
- **Menyokong W secara langsung:** C/D lulus dan A/B gagal pada v2.

## 3. Satu tindakan seterusnya (terhad)

**Repair the measurement: daftar pindaan bertarikh (Pindaan 3) yang merekod Stage 1 v1 sebagai *design-invalid untuk atribusi W/O*, dan pra-daftar generator `planted-polysemy-v2-shared` bersama semakan pra-latihan baharu. Jalankan semakan pra-latihan sahaja (oracle, witness, keutamaan leksikal). Jangan latih mana-mana model sebelum pengguna menerima keputusan semakan itu.**

### Rekod v1 (tanpa post-hoc tuning)

- Semua 15 run dan ringkasan `0400e5e6…` dikekalkan tanpa suntingan.
- Pindaan 3 menyatakan bahawa tafsiran ringkasan ("training/objective does not find an existing solution") digantikan dengan "design-invalid: generator mempunyai optimum leksikal buta-sense". Ia memetik nota ini dan §1.3.
- Log nota ini sebagai artifact dalam satu run rekod baharu yang memaut kepada 15 run itu.
- Pemalar v1 tidak diubah. v2 ialah versi baharu dengan perubahan struktur yang dinyatakan *sebelum* keputusan semakannya.

### Spesifikasi v2 (untuk pra-pendaftaran)

- **Struktur:**
  - `N_POLY` center poly, setiap satu dengan dua kluster sense (8 cue).
  - Kluster sense s bagi center w ialah **juga satu-satunya kluster** anchor monosemous `m_{w,s}`, jadi terdapat 2·N_POLY anchor.
  - Tiada kluster eksklusif untuk poly.
  - Noise pool 40, NOISE .25, k∈{2,3,4}, peraturan ≥2 cue unik.
  - 60/20/20 window bagi setiap (center, sense), termasuk anchor.
  - Seed 20261122 dengan stream SeedSequence baharu.
  - `GENERATOR_VERSION='planted-polysemy-v2-shared'`.
  - `S_mono` dikira atas anchor.
- **Pemilihan N_POLY, dengan peraturan beku:** ambil N_POLY terbesar dalam {8, 6, 4} yang lulus semakan keutamaan leksikal di bawah. Laporkan semua calon.
- **Semakan keutamaan leksikal (baharu, prasyarat):**
  - Pada λ=5.5 (had 6.0), parameter pemisah-sense dibina tangan (Bi: `q_w` dua mod pada kod dua anchor, cue pada kod anchor masing-masing) mesti mempunyai loss train **lebih rendah** daripada setiap alternatif unimodal dalam senarai beku: U_own, U_merge dan U_merge3.
  - Ini berlaku bagi kedua-dua O0 (jangkaan tepat) dan O1. Kriterianya: batas atas 95% bootstrap berpasangan atas window (2,000 resample) bagi `loss_Bi − min_U loss_U` < 0.
  - Pada λ=1.4, perbandingan yang sama dilapor secara deskriptif, dengan ramalan eksplisit bahawa unimodal menang.
- **Oracle:** NB dan ridge cue-bag ≥0.90 pada window poly. Ini dijangka lulus, kerana kluster dua sense masih berbeza.
- **Witness:** Bi mesti lulus G1, G2 (dengan selektiviti) dan sense ≥0.80 pada λ=5.5.
  - Pada λ=1.4, keputusan witness dilapor. Jika witness gagal di situ, itu keputusan tentang W (§5.1).
- **Kekal tidak berubah:**
  - arm H/A/B/C/D;
  - threshold G1 .50, G2 .10/2×, sense .80 dan ≥2/3 seed;
  - 600 update, batch 128, Adam .01;
  - prior dan negatives;
  - readout dan kawalan §5.3.
- **Ditambah:**
  - Syarat kesahan baharu dalam §5.4, sebelum tafsiran: "semakan keutamaan leksikal lulus pada λ=5.5". Jika tidak, run itu design-invalid.
  - Ramalan yang didaftarkan: A/B/H gagal; C dan/atau D boleh lulus.
  - Syarat "H dan A mesti gagal" dikekalkan.
- **Had yang mesti dinyatakan:**
  - N_POLY ≤8 memberi kuasa statistik yang rendah untuk median gate.
  - Senarai unimodal terhingga ialah syarat perlu, bukan bukti optimum.
  - Probe critic ini (§2) sudah dilihat.
  - Semuanya simulasi CPU klasik.
