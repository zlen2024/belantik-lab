Status: DRAF — hasil akhir (G4) belum siap. HEAD: d03b12b. Dikemas kini: 2026-12-01

# Word Energy: model makna perkataan IB2 sebagai landskap tenaga Ising, dan laluannya ke cip Extropic Z1

**Laporan teknikal (rangka hidup).** Branch `sense-mechanism-gate`. Bahasa Melayu dengan istilah teknikal English.

**Konvensyen.**
- Tag: **[Ukur]** diukur dalam artifak atau run; **[Lean]** dibuktikan dalam Lean 4 (hanya pernyataan yang dikodkan, bukan kod JAX, pensampelan atau data); **[Inferens]** tafsiran.
- Tier pelaksanaan:
  - **classical reference** — enumerasi exact / JAX / NumPy di CPU;
  - **THRML simulator (laptop)** — block Gibbs THRML di CPU tempatan;
  - **THRML simulator (Modal)** — kod yang sama di Modal CPU (`remote_simulator`), disahkan sama dengan lokal;
  - **cip fizikal** — **tiada run setakat ini**.
- Angka tanpa sumber ditulis **TBD**. Sumber setiap dakwaan: [SOURCES.md](SOURCES.md). Kronologi penuh: [TIMELINE.md](TIMELINE.md). Istilah: [GLOSSARY.md](GLOSSARY.md).

<!-- §1 -->
## 1. Ringkasan

**Versi teknikal.** IB2 ialah model makna perkataan berbentuk Ising: satu spin selector `h ∈ {±1}` bagi setiap perkataan center memilih antara dua "sense", dan setiap perkataan cue diwakili oleh blok 6 spin daun. Setakat HEAD `d03b12b`:

- **Yang diukur dan lulus:**
  - pemetaan IB2 (k ≤ 2 cue) ke graf gadget yang boleh ditempatkan secara kombinatorik pada offset Z1 yang diterbitkan mengekalkan taburan logik dengan tepat (TV ≤ 4.7e-15, Z1G) [Ukur];
  - gradien latihan IB2 boleh dikira daripada dua posterior `h` sahaja, dan posterior gadget memberi gradien yang sama dengan autodiff (G1, 1.6e-15) [Ukur][Lean];
  - dalam THRML simulator di Modal, latihan hibrid "host + sampler gadget" mengikut trajektori latihan exact: 5 langkah pada data sintetik (G3) dan, selepas menambah cluster-flip (CF), 8 langkah pada WikiText-2 FIT (P44: 1,152/1,152 posterior converged, max |z| 3.58) [Ukur].
- **Yang belum terbukti atau negatif:**
  - **tiada kelebihan semantik** berbanding baseline klasik: S1 `ib_b2_inconclusive` (IB2 .559 lawan B2 .574), S1b `h_cap_rejected` [Ukur];
  - pada CE WikiText-2, IB2 (6.991) lebih buruk daripada B2 (6.883) dan bahkan baseline cue-blind B1w (6.925) (P38, deskriptif) [Ukur];
  - **tiada run cip fizikal**, tiada extro-sim, tiada ukuran kelajuan atau tenaga;
  - latihan penuh dan ujian akhir (G4) **belum dijalankan** ⏳.

Ringkasnya [Inferens]: kerja ini menunjukkan bahawa IB2 *boleh dilatih dengan betul* menggunakan sampler yang berbentuk Z1 dalam simulasi, bukan bahawa IB2 *lebih baik* daripada model klasik.

**Versi layman.** Kami cuba mewakili makna perkataan sebagai sistem magnet kecil yang boleh dijalankan pada cip "termodinamik" Extropic. Kami sudah tunjukkan, dalam simulasi komputer, bahawa susunan magnet itu boleh dimuatkan pada pola wayar cip tersebut tanpa mengubah jawapannya, dan bahawa model boleh belajar dengan bantuan pensampel itu sama seperti dengan kiraan tepat. Tetapi model magnet ini **belum lebih pandai** daripada model biasa dalam memahami makna perkataan, dan ia **belum pernah dijalankan pada cip sebenar**.

<!-- §2 -->
## 2. Motivasi

**Idea teras.** Dalam Energy-Based Model (EBM), setiap konfigurasi pembolehubah diberi "tenaga" `E`; konfigurasi bertenaga rendah lebih serasi dan lebih berkemungkinan, `p ∝ exp(−E)` dengan β = 1 diserap. Bagi perkataan berbilang makna (cth. *bank*: kewangan lawan tebing sungai), landskap tenaga boleh mempunyai **dua lembah**, dan konteks memiringkan landskap supaya satu lembah lebih dalam. Pelan asal projek ([WORD_ENERGY_Z1_FIRST_PLAN.md](../plans/word2energy/WORD_ENERGY_Z1_FIRST_PLAN.md), 11 November 2026) menjadikan Ising/p-bit sebagai laluan utama dan Gaussian continuous sebagai baseline.

**Kenapa Ising, kenapa Z1.** Extropic menerangkan Z1 sebagai pensampel Ising boleh-program dengan graf fizikal tetap, darjah 16 dan chromatic (block) Gibbs sampling; THRML ialah simulator JAX bagi program jenis ini (sumber: pelan Z1; `notes/Z1_CLAIMS_CHECK.md` §1, kertas arXiv 2608.01615v2 §II.2). Jika model makna ditulis terus sebagai Ising berpasangan, langkah pensampelannya boleh — **secara prinsip** — dipindahkan ke cip [Inferens]. Pelan itu membezakan empat tahap: (1) Ising secara matematik, (2) disimulasi dalam THRML, (3) dipetakan pada graf dan parameter hardware sebenar, (4) dijalankan dan diukur pada cip. **Laporan ini meliputi tahap 1–2 dan sebahagian tahap 3 (penempatan kombinatorik); tahap 4 belum berlaku.**

**Versi layman (analogi).** Bayangkan setiap perkataan sebagai papan berbukit dengan dua lembah, satu untuk setiap makna. Ayat di sekeliling perkataan itu menyengetkan papan, jadi sebiji guli lebih mudah bergolek ke satu lembah. Cip Extropic pada dasarnya ialah mesin yang menggolekkan berjuta "guli" (bit rawak) secara fizikal dan cepat. Jika makna perkataan ditulis dalam bahasa lembah-dan-guli, cip itu mungkin boleh "berfikir" tentang makna dengan menggunakan hingar fizikal, bukan pengiraan biasa. Itu harapannya; buktinya belum ada.

<!-- §3 -->
## 3. Model IB2

Sumber: `notes/SENSE_MECHANISM_GATE_PROTOCOL.md` Pindaan 10 §10.2 (pradaftar `b5155ac`), `word_energy/ising_selector_b.py`. Spin {−1, +1}, β = 1.

### 3.1 Input dan output

- **Input:** satu perkataan center `w` dan set cue konteks `X` yang diklamp (**k ≤ 2** cue dalam laluan Z1).
- **Output:**
  1. posterior selector `r(h | w, X) ∝ ρ_w(h) Π_{c∈X} p(c | w, h)` — "sense mana";
  2. kebarangkalian cue tersorok `p(c | w, X∖c)` (campuran atas h) — yang dioptimumkan semasa latihan.

### 3.2 Parameter

| Kepunyaan | Parameter | Makna |
|---|---|---|
| setiap center `w` | `a_w ∈ ℝ⁶` | medan pada 6 spin daun |
| | `κ_w ∈ ℝ⁶` | gandingan selector–daun (J logik h–u) |
| | `π_w` | bias selector; `ρ_w(h) = σ(h·π_w)` |
| setiap cue `c` | `biases_c`, `internal_c` (21) | code Ising6: `q_c(u) = softmax_u L_c(u)` atas 64 keadaan 6 spin (medan + 15 gandingan dalaman) |
| | `b_c` | bias cue |

Kiraan: kira-kira 35 parameter bagi setiap perkataan (Pindaan 10 §10.2); **≈ 70k** bagi IB2 pada vocabulary S1/P38 [Ukur] (`notes/ISING_B_RESULTS.md` S1 critic, S1b, P38).

### 3.3 Tenaga dan emisi

- Tenaga satu cue j: `E_j(h, u_j) = −Σ_i (a_{w,i} + h κ_{w,i}) u_{j,i} − L_{c_j}(u_j)` (tenaga rendah = lebih serasi).
- Emisi: `score(c | w, h) = b_c + logsumexp_u [L̃_c(u) + (a_w + h κ_w)·u]`, dan `p(c | w, h) = softmax_c score` — dinormalkan atas **semua V cue**.
- **Normalizer emisi `Z_w(h)`** ialah jumlah atas seluruh vocabulary cue. Ia **dikira di host (classical)** dan dilipat ke dalam medan `h` sebagai `log ρ(h) − k log Z_w(h)` (Pindaan 10 §10.2; R5 `e64a41f`). Tanpa normalizer ini posterior beralih sehingga .78 (R5, `397235a`) [Ukur].
- Dengan k cue diklamp, taburan bersama `(h, u_1..u_k)` ialah **star Ising**: satu `h`, k blok daun 6 spin. Marginal `h` = `r(h | X)` — teorem Lean `star_marginal`/`star_posterior` (R1, `3d87f91`) [Lean].

### 3.4 Objektif

Leave-one-out held-out-cue cross-entropy: bagi setiap window, setiap cue disorok bergilir dan diramal daripada cue yang tinggal (Pindaan 10 §10.2, merujuk Pindaan 9 §9.2). Untuk k = 2 ini memerlukan posterior `h` bagi konteks penuh `S` dan bagi `S∖j` (lihat §5).

### 3.5 Perbandingan dengan baseline klasik

| Arm | Bentuk | Parameter (S1/P38) | Sumber |
|---|---|---|---|
| **IB2** | selector spin `h`, kontras center = κ 6-dim, cue = code Ising6 | 70k | S1b, P38 |
| **B2** | campuran klasik K = 2, kontras center `t₁ − t₀` 21-dim, cue vector `e_c` | 132k | S1 critic, P38 |
| **B2-d6** | B2 dengan d = 6 (kontras sama dimensi dengan IB2) | 42k | S1b (Pindaan 31) |
| **B1w** | baseline klasik "cue-blind" (tidak memakai cue konteks lain); butiran bentuk — TBD dalam laporan ini | 132k | P38 |

[Ukur] IB2 boleh dibaca sebagai campuran B dua komponen dengan `t_{w,±} = a_w ± κ_w`, tetapi ciri cue ialah tenaga bebas code Ising6, bukan hasil darab `e_c·t` (Pindaan 10 §10.2).

### 3.6 Beza dengan word2vec dan Gaussian embedding [Inferens]

- **word2vec / SGNS:** satu vector titik bagi setiap perkataan; satu makna. IB2 menyimpan **dua komponen** (h = ±1) dan memberi posterior sense bergantung konteks. Tiada perbandingan berpasangan IB2 lawan SGNS dalam laporan ini — **TBD**.
- **Gaussian embedding:** taburan continuous (campuran Gaussian) dalam ruang embedding; menjadi baseline projek. Pada toy sintetik M2, Gaussian joint tidak menunjukkan kelebihan berbanding vector kontekstual SGNS (kedua-dua 1.0; README projek) [Ukur, toy sahaja].
- **IB2:** keadaan **diskret** {±1} yang boleh disampel oleh block Gibbs — sifat yang membolehkan laluan ke pensampel Ising seperti Z1. Kelebihan ini ialah **keserasian hardware**, bukan ketepatan semantik yang telah diukur.

<!-- §4 -->
## 4. Pemetaan ke Z1

Sumber utama: `notes/Z1_CLAIMS_CHECK.md` (semakan post hoc, 30 Nov), `notes/TERRA_Z1_TOPOLOGY_REVIEW.md`, keputusan Z1G (`1326c44`, MLflow `8dfa92aae00d428e9119fdb862bd9ffd`). Tier: classical reference (enumerasi, carian penempatan) dan THRML simulator. **Tiada pengesahan pada backend atau cip.**

### 4.1 Kenapa graf IB2 asal tidak muat terus

- [Ukur] Dalam graf R5, `h` disambung ke 6 daun bagi setiap cue, dan setiap daun ke 5 daun lain dalam cue yang sama (15 tepi dalaman). Jadi `h` + 6 daun membentuk **K7** apabila semua gandingan bukan sifar.
- [Ukur, sumber] Z1 diterangkan sebagai graf "mostly regular with degree 16" dan **dua-warna** (bipartite), dengan peraturan sambungan offset (1,0), (2,1), (2,3), (4,1) berserta putaran (arXiv 2608.01615v2 §II.2–II.2.1, dibaca verbatim).
- [Lean/Inferens] K7 mengandungi **segi tiga**, jadi bukan dua-warna. Darjah `h` ialah **6k**: 12 / 18 / 24 bagi k = 2 / 3 / 4; k ≥ 3 melanggar darjah 16.

### 4.2 Gadget auxiliary

- [Ukur] Setiap tepi daun–daun dengan gandingan J diganti dengan **spin bantu t**, disambung ke kedua-dua daun x, y dengan gandingan `a` dan `sign(J)·a`, di mana `a = ½ arcosh(e^{2|J|})`. Identiti `Σ_t exp(a·x·t + sign(J)·a·t·y) = 2 e^{|J|} e^{J·x·y}` disahkan dengan ralat relatif ≤ 8.5e-16 atas 121 nilai J ∈ [−3, 3]; marginal bantu turut dibuktikan dalam `theory/Z1GptCritic.lean` [Lean].
- [Ukur] Enumerasi penuh K7 dengan 15 spin bantu: TV taburan logik asal lawan gadget **1.3e-15**.
- [Inferens] Gadget mengekalkan **taburan**, bukan **dinamik**: pencampuran per sapuan boleh berbeza (lihat Z1G-W, §6).

**Kos graf gadget setiap window:**

| k | spin | tepi | darjah `h` |
|---|---|---|---|
| 1 | 22 | 36 | 6 |
| 2 | 43 | 72 | 12 |
| 3 | 64 | 108 | 18 (> 16) |

Darjah daun 6, darjah bantu 2. Gandingan bantu boleh besar: `a ≈ 2.35` untuk |J| = 2.

### 4.3 Penempatan k ≤ 2 pada offset Z1

- [Ukur] Carian dengan `h` di (0, 0), daun dipilih antara 16 jiran `h`, dan setiap pasangan daun diberi tapak bantu berbeza (jiran sepunya), diselesaikan dengan padanan bipartit. Penempatan **wujud untuk k = 1 dan k = 2**.
- [Ukur] Sijil Z1G (k = 2): 43 tapak berbeza, 0 tepi di luar offset Z1, pariti dua warna betul, 72 tepi logik; **58 tepi fizikal tambahan** antara tapak yang dipakai mesti diprogram J = 0. Sijil k = 1 (G2): 22 tapak, 36 tepi logik, 15 tepi tambahan = 0.
- [Ukur] Taburan gadget lawan oracle IB2 pada 6 window: TV ≤ 4.7e-15, |ΔP(h)| ≤ 1.7e-15.
- [Ukur] Julat yang diperlukan (Z1G): max |a| gadget .74–.90 (toy), 2.06–2.25 (grid); max |bias| sehingga 4.88 (W\*); max |κ| logik sehingga 3.77.
- **Andaian penempatan [Inferens]:** grid dalaman tanpa sempadan; setiap tepi fizikal boleh diprogram bebas dan simetri (kertas menyebut J_v^u ≠ J_u^v dibenarkan); tepi tambahan boleh tepat sifar; tapak jiran yang tidak dipakai boleh diasingkan.

> "Penempatan k ≤ 2 wujud secara kombinatorik" **disokong**. "Muat Z1 secara fizikal" **belum**.

### 4.4 Soalan hardware terbuka

| Soalan | Status | Sumber |
|---|---|---|
| Adakah J boleh diprogram **setiap tepi**? | belum disahkan | Z1_CLAIMS_CHECK §4 |
| Angka **215,904 parameter gandingan** (nota blog dalam `torx/references/hardware-facts.md`) | tidak dijumpai dalam teks kertas yang dibaca; jika betul, jauh < bilangan tepi (≈ 2.0–2.16 juta), mungkin gandingan dikongsi | Z1_CLAIMS_CHECK §4 |
| Julat dan ketepatan J dan bias (perlu ≈ 2.35 untuk gadget, bias ≤ 4.88) | **TBD** | Z1G |
| Operasi **tulis state penuh** | tiada dalam teks yang dibaca | Z1_CLAIMS_CHECK §4 |
| **PT on-chip** | tiada dalam teks; laluan konsep "swap label tanpa state write" diuji dalam simulasi sahaja (Z1G-PT) | Z1_CLAIMS_CHECK §4, Z1G-PT |
| **CF (cluster-flip)** | langkah host; memerlukan host dalam gelung — belum diuji | P43, P44 |
| Kos bacaan / flashing | kertas menganggar bacaan ≈ 10²–10³ lelaran Gibbs; flashing lebih mahal — anggaran kertas, **bukan ukuran kita** | TERRA_Z1GPT_REVIEW (dalam ISING_B_RESULTS) |
| Normalizer emisi `Z_w(h)` | tetap dikira di host; gadget tidak mengubahnya | Z1_CLAIMS_CHECK §4 |

<!-- §5 -->
## 5. Kaedah latihan hibrid

### 5.1 Loss dan gradien dua-posterior

- Loss IB2 (leave-one-out) untuk satu window dengan set cue S ialah beza log-evidence campuran atas `h`, contohnya `A_{S∖j} − A_S` (G1).
- [Lean] `theory/G1Grad.lean`: derivatif `log(e^f + e^g) = r₊ f′ + r₋ g′`. Maka gradien loss hanya memerlukan **dua posterior `h`**: konteks penuh `r_S` dan leave-one-out `r_{S∖j}`.
- [Ukur] G1 (`733f840`, MLflow `78466bad5a364bb1b94a39816af1ec12`): formula dua-posterior lawan autodiff 1.6e-15; finite difference 1.5e-10; posterior gadget lawan `r_S`/`r_{S∖j}` 3.0e-15; gradien dengan posterior gadget lawan autodiff 8.9e-15; oracle IID max |z| 1.85.
- [Ukur] Singulariti `da/dJ` pada J = 0 tidak masuk gradien kerana latihan dibuat dalam J **logik** (FD licin merentasi J = 0).

### 5.2 Pembahagian host lawan sampler

| Host (classical) | Sampler (THRML simulator; sasaran masa depan: cip) |
|---|---|
| emisi `p(c \| w, h)`, normalizer `Z_w(h)` atas V | sampel `h` (dan daun, bantu) daripada graf gadget yang diklamp |
| pemetaan κ → gandingan gadget `a` | anggaran posterior `r_S`, `r_{S∖j}` |
| gradien, clip, Adam | — |
| langkah cluster-flip (CF) | — |

[Inferens] Laluan "host kira emisi/normalizer/Adam, sampler hanya ambil sampel `h`" sah secara matematik (G1); penganggar linear dengan sampel exact tidak bias (Lean `G3Linear`).

### 5.3 Parallel tempering (PT) dengan ladder κ

- [Ukur] R5 (`397235a`): block Gibbs biasa tidak bercampur pada toy κ kuat (R-hat 1.6–∞, ESS 31–73).
- [Ukur] R5b (`e866cb0`, MLflow `f0961d2a4df74a61bdee1220b3ddf53a`): replika dengan κ berskala ("ladder κ"), swap antara rung di host. 21/21 perbandingan ok, max |z| 1.96, R-hat ≤ 1.007, ESS ≥ 4,624; ≈ 50–300× ESS per sapuan replika berbanding baseline, tetapi ≈ 4–5× masa dinding per sapuan (overhead swap di host).
- [Ukur] Z1G-PT/Z1G-W: PT pada graf gadget (5 rung) bertumpu; pada W\* gadget ≈ 3–6× lebih perlahan per segmen (τ median ratio 5.4). Swap label suhu (tanpa tulis state penuh) bitwise sama dengan swap state dalam fixture pendek.

### 5.4 Cluster-flip Metropolis–Hastings (CF) — kenapa perlu

- [Ukur] P40 (`28bcb96`): pada data sebenar wujud window jarang dengan **basin kedua** apabila 6 daun satu cue diterbalikkan; jisim basin kecil (.0315, .0021) dan halangan ≈ 12–15 nats. Ladder κ **tidak** melembutkan halangan ini kerana ia tidak menyentuh gandingan daun (critic P40).
- [Ukur] P41–P42: kernel dan swap betul (184/184 ujian invarians), tetapi lintasan antara basin hampir tiada (0–4 daripada 50,000 keadaan setiap segmen); `hinton_init` terlebih isi basin B.
- **CF** (P43, `b4ac976`): selepas setiap segmen Gibbs, cadangan exact MH per cue yang **menterbalikkan 6 daun serta spin bantu dalamannya** (involusi); diterima dengan nisbah Metropolis. Lean `P43ClusterFlip`: aux invariant dan detailed balance [Lean].
  - [Ukur] 90/90 ujian invarians lulus; pertukaran basin 190–3,180 setiap 50,000 keadaan setiap langkah (lawan 0–4 tanpa CF); kalibrasi pada T1/T2/T3/C0: z̄ −.25/+.05/−.07/+.01, semua 20/20 converged; 5–18% lebih perlahan.
  - [Ukur] P44 (`5560785`): dalam latihan WikiText-2 sebenar, purata kadar terima CF 0.092; τ maks turun daripada 155 (P40) kepada 2.8.
- [Inferens] CF ialah **langkah host**, bukan Gibbs asli pada cip. Pada Z1 ia memerlukan host dalam gelung (baca state, cadang, tulis) — belum diuji, dan bergantung pada operasi yang belum disahkan (§4.4).

<!-- §6 -->
## 6. Garis masa eksperimen

Jadual penuh (semua Pindaan 10–46, termasuk yang gagal, dengan tier): [TIMELINE.md](TIMELINE.md). Di bawah: soalan dan angka utama bagi titik keputusan penting. Semua angka [Ukur] daripada `notes/ISING_B_RESULTS.md` dan subjek commit.

| Pindaan | Soalan | Verdict | Angka utama | Commit |
|---|---|---|---|---|
| P10 R3 | Bolehkah IB2 memulihkan sense yang diketahui (sintetik)? | `ib_cannot_recover_known_senses` ❌ | AUC_bal 50:50 .62–.66 lawan ambang .747 (0/3) | `84d4c92` |
| P11 | Adakah warm start mencukupi? | `ib_opt_not_sufficient` ❌ | loss turun, pemisahan lebih buruk | `2215d1c` |
| P12 | Code Ising6 disuling daripada guru B2? | `ib_codes_recover_senses` ✅* | *pemisahan diwarisi guru (critic) | `dab9c0a` |
| P15 (R4) | Pemindahan khusus guru pada pseudoword? | `transfer_not_specific` | IB2 dari kosong ≈ guru | `9d6e8eb` |
| P16–P21 | Kenapa IB2 gagal pada campuran 50:50? | `h_shared_supported` → `prior_runaway_supported` → `nonoracle_prior_works` | mixed .567 → .841 dengan warm-up prior | `d7ed66e`…`ceba82c` |
| P23 (R5) | IB2 ↔ THRML sama? | `sampler_not_converged` | pemetaan ≤ 8e-16; toy κ kuat R-hat 1.6–∞ | `397235a` |
| P24 (R5b) | PT membantu? | `pt_matches_exact` ✅ | 21/21, max \|z\| 1.96 | `e866cb0` |
| P25–P29 (R5c–g) | PT pada checkpoint terlatih; pengukuran | `pt_not_converged_realistic` → `pt_mostly_equivalent` → … → `r5d_intervals_reliable_on_subset` | liputan 90/90 run | `7212137`…`0c872e2` |
| P30 (S1) | IB2 lawan B2 pada benchmark semantik baharu | `ib_b2_inconclusive` | .559 lawan .574, Δ −.0146 [−.0292, −.0003] | `487577a` |
| P31 (S1b) | Kapasiti kontras punca? | `h_cap_rejected` | B2d6 − IB2 (mudah) +.041 [.021, .060] | `1423334` |
| P32 (Z1G) | Gadget Z1 tepat dan bercampur? | `gadget_exact_mixing_limited` | TV ≤ 4.7e-15; 2/6 window bertumpu | `1326c44` |
| P33–P34 | PT pada gadget | `gadget_pt_partial` → `wrep_h_slow` ✅ | W\* bertumpu, τ ratio median 5.4 | `fb7708b`, `70c5275` |
| P35–P37 (G1–G3) | Gradien hibrid tidak bias? | `g1_pass`, `g2_pass`, `g3_pass` ✅ | ΔL gadget −1.65476 lawan exact −1.65475 | `733f840`, `fc5ce38`, `5bb8566` |
| P38 | Pilot hibrid WikiText-2 | `p38_invalid` ❌ | kembar exact ΔL_dev +.011/+.021/+.019 | `6fac097` |
| P39 (P38b) | Kenapa P38 tidak sah? | `p38b_explained` | kesan batch +.0099…+.0130 > kesan reset | `f23158e` |
| P40 | Kesetiaan trajektori hibrid | `p40_mixing_fail` ❌ | 1,726/1,728; z 9.44 pada satu window | `28bcb96` |
| P41–P42 | Bug kernel atau mixing? | `p41_kernel_or_se`, `p42_invariant` | 184/184 invarians; lintasan basin ≈ 0 | `b9f0d12`, `4abd81f` |
| P43 | Cluster-flip exact | `p43_calibrated` ✅ | z̄ −.25/+.05/−.07/+.01 | `b4ac976` |
| P44 | P40 diulang dengan PT+CF | `p44_pass` ✅ | 1,152/1,152; max \|z\| 3.58; d_hib/median d_iid .33/.13/.16 | `5560785` |
| P45 | Erratum dan fail-closed | verdict sejarah tidak berubah | — | `32478bd` |
| P46 | Panjang minimum PT+CF | ⏳ sedang berjalan | — | `fa4d744`, `d03b12b` |
| **G4** | Latihan penuh, ≥ 3 seed, ujian beku | ⏳ **MENUNGGU G4** | — | — |

<!-- §7 -->
## 7. Keputusan semantik

> **Ringkas: tiada bukti bahawa IB2 memahami makna perkataan lebih baik daripada baseline klasik. Pada tier klasik, IB2 setakat ini berkelakuan seperti versi B2 yang dilemahkan.**

### 7.1 S1 — benchmark pseudoword V4 (Pindaan 30, `487577a`, MLflow `5b9230d902e244428a81889ff90ae045`)

Tier: classical; latihan di Modal CPU (kesetaraan lokal–Modal 7e-15). 35 pasangan pseudoword 50:50 dalam tertil kesukaran.

| Model | Macro AUC_bal | − null, CI95 |
|---|---|---|
| IB2 | .559 | [+.040, +.084] |
| B2 | .574 | [+.049, +.104] |
| B1w | .500 | [0, 0] |

- [Ukur] Δ = IB2 − B2 = **−.0146**, CI95 [−.0292, −.0003] → verdict beku **`ib_b2_inconclusive`**.
- [Ukur] Mengikut tertil: sukar +.014 [−.005, +.040]; sederhana −.012; **mudah −.044 [−.065, −.020]**.
- [Ukur, critic `notes/S1_CRITIC.md`] "CI mengecualikan 0" rapuh (bootstrap 10k: hujung atas +.0004; Wilcoxon p .062): B2 lebih baik **hanya secara lemah dan tidak teguh**. Tertil sukar berada pada lantai (B2 .515, IB2 .530), jadi S1 **tidak menguji** "Ising membantu pada pasangan sukar".
- [Ukur, Terra] Kaveat protokol: PW-EVAL dibaca semasa `build()` sebelum latihan (bukan penilaian buta sepenuhnya); `parse('train')` membaca teks fail train termasuk artikel holdout sebelum ditapis (tiada artikel holdout masuk window).

### 7.2 S1b — ujian kapasiti B2-d6 (Pindaan 31, eksploratori, `1423334`, MLflow `943e5e88ec024f31921b40be080374c7`)

| Tertil | IB2 | B2 | B2d6 | B2d6 − IB2 |
|---|---|---|---|---|
| mudah | — | — | — | **+.041 [.021, .060]** |
| sederhana | .562 | .575 | .576 | +.013 [−.004, .032] |
| sukar | .530 | .515 | .521 | −.009 [−.030, .010] |
| semua | .559 | .574 | .575 | +.016 [.004, .028] |

- [Ukur] B2d6 (42k parameter, kontras 6-dim seperti IB2) ≈ B2 pada setiap tertil.
- [Inferens] Jurang IB2 **tidak** dijelaskan oleh kapasiti kontras (**`h_cap_rejected`**); lebih mungkin daripada bentuk selector Ising itu sendiri (emisi, prior π, dinamik latihan). H_supp belum diuji. Eksploratori: sasaran sudah dilihat dalam S1.

### 7.3 CE pada WikiText-2 FIT pw2 (P38, deskriptif, `6fac097`)

| Arm | Dev CE (6,000 update, min ± sd, 3 seed) | Parameter |
|---|---|---|
| IB2 | 6.9910 ± .0009 | 70k |
| B2 | 6.8829 ± .0045 | 132k |
| B2-d6 | 6.8939 ± .0022 | 42k |
| B1w (cue-blind) | 6.9252 ± .0051 | 132k |

- [Ukur] **IB2 lebih buruk daripada B1w**, baseline yang tidak menggunakan konteks. Critic P38: defisit pada `p(c|w)`, bukan pada penggunaan konteks.
- FIT-dev **bukan penilaian bebas**; ini bukan dakwaan semantik.

### 7.4 Keputusan negatif lain (rujuk TIMELINE)

- R3 asal gagal 0/3 (P10); warm start gagal (P11); "kejayaan" P12–P14 kebanyakannya diwarisi daripada guru (critic).
- D23: isyarat R4 "sebahagian besarnya dikongsi" antara scorer (`783cb4c`).

<!-- §8 -->
## 8. Pengajaran metodologi

1. **Bias sampler boleh tersembunyi di sebalik R-hat/ESS yang lulus.** [Ukur] P40: posterior t6 lulus diagnostik tetapi z 4.90; critic P40: run N_SEG 16,000 lulus R-hat/ESS walaupun masih bias. P43: lengan OLD T3 "converged" 20/20 tetapi z̄ +3.38. [Inferens] Tanpa **oracle exact** (enumerasi) untuk dibandingkan, kegagalan ini tidak akan dikesan. Sebab itu setiap Pindaan sampler membawa oracle dan z.
2. **Gate yang lemah memberi verdict yang mengelirukan.**
   - R5c: gate tidak dapat mengesahkan posterior ekstrem; z 5.37 rupanya hingar (critic `a945891`).
   - P40: gate kesetiaan trajektori had 3× terlalu longgar (SE gadget ≈ 0.18× SE IID, jadi membenarkan ~16× hingar).
   - G3: had pembelajaran 0.168 jauh lebih longgar daripada beza yang diukur (7e-5).
3. **Fail-closed mesti diuji, bukan diandaikan.** Terra (Z1G-PT) menjumpai jurang: baris pendua dengan z = NaN boleh lulus; SE = 0 memberi z = 0; status Lean sebagai string. Dibaiki dalam Z1G-W (P34) dan P45 (`32478bd`) dengan ujian regresi; verdict sejarah dikira semula dan tidak berubah [Ukur].
4. **P38b: observable mesti mampu menguji hipotesis.** [Ukur] ΔL_dev 16 langkah dengan Adam yang di-reset dan B = 16 naik walaupun untuk latihan **exact**; faktor batch (+.0099…+.0130) lebih besar daripada faktor reset (+.0039…+.0077). Gelung latihan asal pun hanya memberi perubahan sebesar hingar. Jadi P38 `invalid` ialah kegagalan reka bentuk ujian, bukan bukti tentang sampler.
5. **Preregistration dan kritik bebas.**
   - Setiap Pindaan dibekukan (spec di-commit) **sebelum** kod dan run; verdict beku tidak diubah selepas data dilihat (contoh: P13 `ib_adds_beyond_teacher` kekal tetapi ditafsir semula oleh critic).
   - Critic Opus (dengan Lean bila boleh diformalkan) dipanggil apabila gate gagal atau samar; semakan Terra/Astra menyemak secara bebas dan beberapa kali membetulkan dakwaan yang terlalu kuat (cth. "bitwise dalam keenam-enam run penuh" → hanya fixture pendek; "holdout tidak dibaca" → dikecualikan sebelum tokenisasi).
   - [Lean] Bukti Lean menyemak **identiti yang dikodkan** (cth. G1Grad, P43ClusterFlip, S1Critic), bukan kod JAX, pensampelan atau data.
6. **Bajet panjang rantai mesti ikut τ.** [Ukur] Z1G-PT gagal pada W\* kerana τ gadget ≈ 106–119 berbanding gate setara τ ≲ 103; dengan run 4× lebih panjang (Z1G-W) ia lulus.

<!-- §9 -->
## 9. Had dan apa yang BUKAN didakwa

| Bukan didakwa | Sebab / status |
|---|---|
| **Run pada cip Z1 atau cip fizikal lain** | tiada sebarang run; semua pensampelan ialah THRML simulator (laptop atau Modal CPU `remote_simulator`). Simulator ≠ cip. |
| **extro-sim** | belum dibenarkan oleh pengguna (`add0acf`, `66c2623`). |
| **Kelebihan semantik IB2** | S1 inconclusive, S1b `h_cap_rejected`, CE P38 lebih buruk daripada B1w. |
| **Kelajuan atau kecekapan tenaga** | tiada ukuran. Nisbah τ ialah per segmen PT dalam simulator, bukan masa atau joule pada cip. |
| **k > 2 cue** | darjah `h` = 6k > 16 untuk k ≥ 3; penempatan hanya dijumpai untuk k ≤ 2. |
| **"Muat Z1 secara fizikal"** | hanya penempatan kombinatorik dengan andaian (§4.3); J per tepi, julat J, state write, PT dan CF on-chip belum disahkan. |
| **Latihan penuh dan generalisasi** | P44 hanya 8 langkah, B = 16, satu trajektori setiap seed. G4 ⏳. |
| **Bebas bias pada semua window** | P40 menyangkal "tiada bias pada setiap window" tanpa CF; CF hanya menangani basin berbentuk flip satu kluster cue. |
| **Penilaian buta sepenuhnya pada pseudoword** | lihat kaveat Terra S1 (§7.1). |

<!-- §10 -->
## 10. Kerja seterusnya

### 10.1 P46 — panjang minimum PT+CF ⏳

Pradaftar `fa4d744`, kod `d03b12b`; lokal, Modal USD 0. Arm R 200/1000, M1 100/300, M2 50/200, M3 50/100 (warm/N_SEG). Verdict: arm termurah yang lulus dengan semua arm lebih mahal turut lulus. **Sedang berjalan semasa laporan ini ditulis; verdict belum ada.** (Log separa tidak dilaporkan sebagai keputusan.)

### 10.2 G4 — latihan dan penilaian beku ⏳ MENUNGGU G4

Definisi cadangan (Terra, `notes/TERRA_TRAINING_APPROACH_REVIEW.md`): selepas gate lulus, latihan penuh dengan ≥ 3 seed dan baseline setara; laporkan objective, loss, AUC peringkat sasaran dengan bootstrap berpasangan, kegagalan seed, false split dan bilangan contoh; pilih model pada development sahaja; jalankan **locked test sekali** selepas peraturan keputusan dibekukan. S1/S1b kekal deskriptif.

| Item G4 | Nilai |
|---|---|
| Spec beku (commit) | ⏳ MENUNGGU G4 |
| Dataset / split / hash | WikiText-2 FIT, split train (keputusan `add0acf`); hash ⏳ |
| Seed | ⏳ |
| Loss dan CE akhir (IB2, B2, B2-d6, B1w) | ⏳ |
| AUC sasaran + CI | ⏳ |
| Kos Modal | ⏳ |
| MLflow run | ⏳ |

### 10.3 Pakej Hugging Face (`.eqx`) — selepas G4, private dahulu

Keputusan pengguna `399fe98` (bukan kelulusan upload):
- balut parameter IB2 sebagai `eqx.Module` (h, J, emisi), simpan dengan `eqx.tree_serialise_leaves`, ikut corak Extropic-AI/Z1T-0;
- loader **lengkap** (kelas model, `config.json`, requirements dipin jax/equinox/thrml) — tidak bergantung pada pakej yang tiada dalam repo;
- ujian round-trip: simpan → muat dalam folder bersih → output bitwise sama;
- `gadget_graph.json` (senarai tepi dan koordinat Z1); `.safetensors` pilihan;
- model card mesti memuatkan keputusan negatif S1b dan label **"simulator sahaja, bukan deploy Z1"** (`add0acf`).
- Status: ⏳ belum dibina. Upload memerlukan "ya" eksplisit pengguna.

### 10.4 API cadangan "word → energy landscape" [Inferens, cadangan sahaja]

Belum wujud dalam repo; lakaran untuk perbincangan:

| Fungsi | Input | Output |
|---|---|---|
| `landscape(word)` | center `w` | `π_w`, `a_w`, `κ_w`; tenaga dua komponen; graf star |
| `sense_posterior(word, cues)` | `w`, ≤ 2 cue | `r(h \| w, cues)` (exact) |
| `predict_cue(word, cues)` | `w`, cue diketahui | `p(c \| w, cues)` atas V |
| `gadget_program(word, cues)` | `w`, ≤ 2 cue | graf gadget Z1 (tapak, tepi, J, bias) + sijil penempatan |
| `sample(word, cues, backend)` | backend `exact` / `thrml` | sampel `h` + diagnostik (R-hat, ESS, z lawan exact) |

Backend cip **tidak** disenaraikan sehingga ada akses dan kelulusan.

### 10.5 Soalan untuk Extropic

1. Adakah setiap tepi fizikal Z1 mempunyai gandingan J yang boleh diprogram secara bebas? Apakah maksud angka 215,904 parameter gandingan?
2. Julat dan resolusi J dan bias? (Gadget memerlukan |a| ≈ 2.35 untuk |J| = 2; bias sehingga ≈ 4.9.)
3. Mod simetri: J_v^u = J_u^v boleh dipaksa?
4. Bolehkah tepi tambahan ditetapkan tepat 0 dan tapak jiran diasingkan?
5. Adakah operasi tulis state penuh tersedia? Atau, bolehkah gandingan/bias diprogram semula per replika tanpa menukar state (untuk PT swap label)?
6. Kos dan latency bacaan, flashing dan clamping?
7. Laluan host-dalam-gelung untuk langkah MH bukan-tempatan (cluster-flip)?
8. Akses extro-sim: kadar, dan sejauh mana ia mewakili cip?

## 11. Kos

Sumber: `notes/TRAINING_DECISIONS_2026-11-30.md`, `notes/ISING_B_RESULTS.md` (G2/G3, P38, P40, P44), commit `66c2623`. Kos dikira daripada saat dalam container, **bukan invois** [Ukur]. Kadar "3×" ialah kadar konservatif yang dipakai untuk siling.

| Run | Asas (USD) | Pada 3× (USD) | Kumulatif 3× | Commit |
|---|---|---|---|---|
| G2 | 0.03 | 0.10 | 0.10 | `fc5ce38` |
| G3 | 0.63 | 1.90 | 2.00 | `5bb8566` |
| P38 | TBD | 0.067 | 2.07 | `6fac097` |
| P38b, P41, P42, P43, P45 | 0 (lokal) | 0 | 2.07 | — |
| P40 | 0.47 | 1.41 | 3.48 | `28bcb96` |
| P44 | 0.32 | 0.95 | **4.43** | `5560785` |
| P46 | 0 (lokal) | 0 | 4.43 | `fa4d744` |

- **Siling:** USD 10 kumulatif pada 3× (dinaikkan daripada 5 pada 1 Dis, `66c2623`); **pengawal 9.50**; baki sebelum pengawal ≈ 5.07.
- **Run Modal sebelum G2** (P16, P17, P21, R5b–R5g, S1, Z1G, Z1G-PT, Z1G-W): **TBD** — tidak termasuk dalam kumulatif rasmi di atas (contoh: R5b dianggar < USD 0.05 dalam nota).
- **extro-sim:** tidak dibenarkan; USD 0.
- **Cip fizikal:** tiada; USD 0.
