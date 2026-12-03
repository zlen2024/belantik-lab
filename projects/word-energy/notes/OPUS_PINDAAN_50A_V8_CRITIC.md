# Kritik bebas DRAF v8 Pindaan 50a

Pengkritik: Opus 5.5. Tarikh: 3 Disember 2026. Branch `sense-mechanism-gate`. Draf: `notes/PINDAAN_50A_DRAF_V8.md` (tidak beku).

Tag: **[Ukur]** = dibaca, dikira atau dijalankan di sini. **[Inferens]** = tafsiran saya.

**Skop dipatuhi [Ukur].** Bahan yang dibaca: draf v7 dan v8 (termasuk `diff`), kritik v6, Pindaan 50 (protokol baris 3932–3977), `batch_harness.py`, `test_ladder_cache.py`, `BENCHMARKS.md`, `fast_pt.py`, `run_p48.py`, `modal_p48.py`, `run_r5b_pt.ladder`, `run_r5_thrml.classical` dan `run_z1gpt.gadget_ladder`. Dari `.p48_results.json` dan `.p48_rows.json.gz`, saya hanya membaca medan kos dan masa (`seconds`, `t`, panjang `cues`). Tiada SemCor, holdout, PW-EVAL atau `eval_*` dibuka. Tiada Modal, GPU, extro-sim atau kerja berbayar. Draf, kod dan protokol tidak diubah. Tiada commit.

Tiga semakan tempatan dijalankan, setiap satu dalam satu proses dan di bawah 30 s:
- `unittest gpu_port.tests.test_ladder_cache`: OK, 3.1 s.
- Skrip toy di scratchpad: `run_p48.pt_post_fast` dengan dan tanpa `cached_classical`.
- Bacaan saat P48 setiap posterior.

## Ringkasan

| | |
|---|---|
| Skor v8 | **9.2/10** (v6: 8.9). Skor ini menilai reka bentuk, bukan keputusan. |
| U1–U7 | Kesemua 7 diterapkan kata demi kata. Tetapi U4 bercanggah dengan butir terakhir §5 yang tidak dibuang (P3). |
| Cache dalam laluan CPU | **Berfungsi secara prinsip dan bitwise sama** pada fungsi yang sama dengan P48 [Ukur, toy]. **Belum disambung** dalam mana-mana driver. Skop, susun atur job dan imej tidak dinyatakan (P1). |
| Anggaran kos | 2.0 s setiap posterior di Modal disahkan. Anggaran v6 (≈ 1.0 / 3.1 / 3.8) **konservatif**. Angka "98 s → 6.1 s" tidak dipindahkan terus kepada susun atur P48 (P1). |
| Smoke dan had 4.0 | Arahnya betul dan fail-closed. Tetapi kriteria smoke tidak lengkap, maksud "masa langkah" tidak jelas, keputusan Rule A smoke boleh diintai, dan status had 4.0 kabur (P2, P5). |
| Sedia dibekukan? | **Belum.** Enam pembetulan teks (P1–P6) diperlukan. Pengguna juga perlu mengesahkan bahawa USD 4.0 ialah had beku. Lean tidak diperlukan kerana tiada tuntutan matematik baharu. |

## 1. Semakan U1–U7 [Ukur, `diff` v7↔v8 dan teks v8]

| U | Status |
|---|---|
| U1 `hybrid_reject` (§4 dan §7) | Betul |
| U2 trajektori hibrid dalam `traj` | Betul |
| U3 ID unik dengan lane/arm/M | Betul |
| U4 d_ref, checkpoint Lm, gate selepas t = 300 | Teks ditambah dengan betul. **Tetapi butir akhir §5 masih berbunyi "keputusan gate dibuat sebelum optimizer update pada langkah itu".** Ini bercanggah dengan "Gate D/G/Lm dinilai selepas t = 300". Teks beku juga merujuk "U1", iaitu label kritik, bukan seksyen draf (P3). |
| U5 pengawal kos | Betul |
| U6 kos tanpa cache | Betul. Tetapi ayat lama "DP selang dan parity: Modal CPU ≤ USD 0.05" kekal di sebelahnya. Ayat itu bercanggah dengan "`dp` dan `parity` dijalankan secara lokal (USD 0)" (P4). |
| U7 §11 | Dikemas kini dalam v8 dan konsisten dengan §9. Tetapi skop pindaan dinyatakan terlalu sempit (P6). |

Nota T8 daripada kritik v6 masih belum dikembalikan: jalur τ̂ (3, 4] tidak membezakan ρ = .4 daripada ρ = .7. Isu ini kecil.

## 2. Adakah cache berfungsi dalam laluan CPU Modal? [Ukur + Inferens]

**Mekanisme [Ukur, kod].** `cached_classical` menampal atribut modul `run_r5_thrml.classical`. Dua fungsi memanggil atribut itu: `run_r5b_pt.ladder`, iaitu 5 rung κ ∈ {1, .7, .5, .35, .25}, dan `run_p48.pt_post_fast`, iaitu oracle. Kedua-duanya menggunakan `from scripts import run_r5_thrml as R`, jadi tampalan itu sampai kepada kedua-duanya. Rung κ = 1 ialah salinan p dengan `kappa*1.0`, jadi kuncinya sama dengan kunci oracle. Ini bermakna setiap θ hanya memerlukan 5 panggilan `classical`, berbanding 6 setiap posterior tanpa cache. `mapping` dan `exact_posterior` hanya membaca `sc`, `logZ`, `f` dan `P`. Tiada mutasi ditemui.

**Ujian toy [Ukur].** Saya menjalankan `pt_post_fast` pada 4 posterior dengan kunci `(501, 4, 17, 0, i, 0)`, n = 4 dan warm = 2:
- 4/4 posterior sama bitwise pada `trace_sha256`, `oracle` dan `mean`.
- Memo mengandungi 5 entri, jadi oracle memang menggunakan semula rung κ = 1.

Ujian rasmi `test_ladder_cache` hanya merangkumi `inputs_for`, iaitu ladder sahaja. Ia tidak merangkumi oracle atau keluaran sampler.

**Yang belum wujud [Ukur].** Cache belum disambung ke laluan CPU:
- `modal_p48.remote_windows` dan `pt_post_fast` tidak menggunakannya.
- Imej Modal P48 tidak memasukkan `gpu_port/`.

Driver G4-0 mesti membalut setiap job dalam `with cached_classical():`. Saiz `sc` ialah 2,000 × 2 × 2,000 float64, iaitu ≈ 64 MB setiap entri dan ≈ 320 MB setiap θ. Jika skop cache meliputi seluruh hayat bekas, memo akan mengumpul 300 θ dan melebihi `memory=2048`. **Skop mesti satu job sahaja.**

**Anggaran 98 s → 6.1 s [Ukur + Inferens].**
- Angka itu diukur pada hos T4 (2 vCPU) untuk 144 posterior dengan **3 θ dalam satu proses**, iaitu 15 panggilan `classical`. Ia mengukur ladder sahaja, tanpa oracle.
- Jika G4-0 mengikut susun atur P48 (4 window = 12 posterior setiap job, 12 job setiap langkah), terdapat 60 panggilan setiap langkah. Ladder dengan cache dijangka ≈ 2× angka 6.1 s [Inferens].
- Angka 6.1 s hanya berlaku jika satu job memproses 48 posterior bagi satu seed.

**Kos [Ukur + Inferens].**
- Kadar 2.0 s setiap posterior disahkan [Ukur]: langkah P48 t < 27 di Modal, 3,888 baris, jumlah 7,787 s, min 2.003 s, p90 2.39 s. Baris t ≥ 27 ialah larian laptop (48c, min 10.7 s) dan tidak boleh dipakai sebagai kadar Modal.
- Nisbah laptop dalam `BENCHMARKS.md` ialah sampler 81.5 s berbanding `classical` ≈ 170 s. Jika nisbah ini dipakai, satu langkah dengan cache dan 12 posterior setiap job mengambil ≈ 110 s. Ini bersamaan ≈ 0.78 s setiap posterior.
- Jumlah kos ≈ USD 0.6 nominal / 1.8 had atas / 2.2 dengan kehilangan retry. Anggaran v6 (1.0 / 3.1 / 3.8) **konservatif ≈ 1.7×** [Inferens]. Pemisahan sampler/`classical` di Modal tidak pernah diukur; smoke yang akan menentukannya.

## 3. Smoke dan had USD 4.0

Bahagian yang betul: smoke berlaku sebelum `traj`, menggunakan kunci attempt 0 yang mengikat, merekod SHA cache, dan ditolak jika tidak sama.

Lubang yang tinggal:
1. **Kriteria smoke tidak lengkap.** Hanya bacaan sejuk dibandingkan, walhal cache juga membekalkan oracle r.
2. **"Masa langkah" tidak ditakrif.** Ia boleh bermaksud masa dinding atau jumlah saat fungsi yang dibilkan. Smoke juga tidak menyatakan sama ada larian itu hot atau cold.
3. **Keputusan Rule A smoke boleh diintai.** Hasil 48 ujian pada t = 0 kelihatan sebelum kelulusan `traj`.
4. **Kegagalan smoke dan unjuran yang melebihi had tiada dalam §7.**
5. **Status had 4.0 kabur.** Teks menyebutnya "dicadangkan … disahkan selepas smoke". Hubungannya dengan pengawal kumulatif 9.50 tidak dinyatakan. Tidak jelas sama ada smoke dan `control` termasuk dalam had itu.
6. **Bentuk bekas tidak dibekukan.** `RATE` ialah 1 CPU + 2 GiB. Jika bekas berbeza digunakan, kadar itu tidak lagi sah.

Kebolehlaksanaan [Inferens]: unjuran smoke ≈ 48 × 0.78 × 900 × 1.25 × 5.26e-5 ≈ USD 2.2, di bawah 4.0. Jika setiap langkah diulang, kos ≈ 3.6–4.3 dan `paused_cost` mungkin tercetus. Draf sudah menyatakan risiko ini.

## 4. Penghalang dan teks pengganti tepat

**P1 — Pendawaian cache (§9, tambah selepas perenggan "Pelaksana lengan hibrid").**
> "**Pelaksanaan cache:** setiap job Modal memproses posterior daripada satu (seed, t, attempt) sahaja dalam satu blok `with cached_classical():`. Skop cache ialah satu job; memo dibuang selepas job (≈ 5 × 64 MB setiap θ). Bentuk bekas beku: `cpu=1.0, memory=2048` (sepadan dengan `g23_common.RATE`), 4 window (12 posterior) setiap job, `max_containers=12`, seperti P48. Susun atur satu posterior setiap bekas dilarang kerana ia membatalkan cache. `gpu_port/src/batch_harness.py` ditambah ke imej dan SHA-nya direkod dalam `manifest`. Angka 98 s → 6.1 s (`BENCHMARKS.md`) diukur pada 144 posterior dengan 3 θ dalam satu proses; dengan 12 job setiap langkah, ladder dengan cache dijangka ≈ 2× angka itu [Inferens]. Smoke yang menentukan."

Dalam perenggan pertama §9, ganti "**Masa dinding:** … ≈ 10–50 min dengan 144 bekas, …" dengan:
> "**Masa dinding (dengan cache, 12 bekas):** ≈ 1–2 jam untuk 300 langkah [Inferens]; ≈ 11–16 jam lokal tanpa cache (Pindaan 48c)."

**P2 — Kriteria smoke (§9, ganti ayat "Kriteria: …" hingga "… `traj` tidak dimulakan.").**
> "Kriteria: bagi 48/48 posterior, `trace_sha256`, oracle r, K, τ̂, p dan label Rule A mesti sama bitwise antara larian dengan cache dan tanpa cache. Larian tanpa cache dijalankan dahulu; larian dengan cache dijalankan selepasnya dalam job yang sama. Masa unjuran = jumlah saat fungsi (yang dibilkan) bagi semua job seed 17 dengan cache. Unjuran kos penuh = masa itu × 300 × 3 × 1.25 × `RATE_UPPER`. Hasil Rule A smoke disegel: hanya hash dan masa dipaparkan sebelum `traj`. Hasil itu mengikat, iaitu baris `traj` (seed 17, t = 0, attempt 0) mesti sama hash. Jika kesamaan gagal: `g4_0_invalid`. Jika unjuran melebihi had: `paused_cost` (§7)."

Dalam §7, selepas "Jika `dp` atau `parity` gagal …", tambah:
> "Jika `smoke` gagal kesamaan: `g4_0_invalid`. Jika unjuran smoke melebihi had: `paused_cost`, dan `traj` tidak dimulakan."

**P3 — Percanggahan gate (§5).** Ganti butir terakhir §5 dengan:
> "Bekukan juga: keputusan langkah (§4: inconclusive, `hybrid_reject`) dibuat sebelum optimizer update pada langkah itu. Gate D/G/Lm hanya dinilai selepas t = 300."

Dalam butir Statistik §5, ganti "§4 dan U1" dengan:
> "§4 (termasuk penolakan hibrid)"

**P4 — Percanggahan dp/parity (§9).** Ganti "DP selang dan parity: Modal CPU ≤ USD 0.05." dengan:
> "Sijil DP §0 sudah dijalankan (Modal CPU, ≈ USD 0.01). Stage `dp`, `parity`, `power` dan L4b dijalankan secara lokal (USD 0). `control` dijalankan di Modal CPU dalam had §9."

**P5 — Status had (§9).** Ganti "**Had G4-0 yang dicadangkan: USD 4.0 …** … disahkan pengguna bersama anggaran selepas smoke." dengan:
> "**Had G4-0 beku: USD 4.0 had atas (`RATE_UPPER`) untuk semua stage Modal CPU 50a, termasuk `smoke` dan `control`, dikira bermula dari `manifest`.** Pengawal juga berhenti jika kumulatif Modal CPU melebihi 9.50. Selepas smoke, pengguna boleh menurunkan had ini, tetapi menaikkannya memerlukan pindaan."

Pengguna perlu mengesahkan angka 4.0 sebelum pembekuan.

**P6 — Skop dan rekod (§11).** Ganti ayat "50a meminda Pindaan 50 §6 …" dengan:
> "**50a meminda Pindaan 50 §6 (lokal, USD 0)** untuk: lengan hibrid, `smoke` dan `control` (Modal CPU, had §9), serta `mc` (Modal GPU, kelulusan berasingan). Tag MLflow lengan hibrid: `execution_tier=thrml_simulator`, `device_class=remote_simulator`, `host_move=cluster-flip` (seperti P48). Lengan klasik kekal `classical` / `cpu_gpu_simulator`."

**Kecil (bukan penghalang):**
- Pengepala menyebut "tiada kod G4-0 diubah", tetapi §7 menyatakan pembaikan `null_cell` belum dikomit. Ganti dengan: "kod G4-0 belum dikomit (lihat §7)".
- Kembalikan nota T8.

## 5. Skor

| Komponen | Markah | Asas |
|---|---:|---|
| Pengukuran / FWER | 2.9/3 | U1 dibaiki; Rule A smoke boleh diintai (P2) |
| Fail-closed / provenance | 1.8/2 | U2, U3, U5 dibaiki; smoke tiada dalam §7; skop cache dan imej (P1, P2) |
| Fidelity / hipotesis | 1.4/1.5 | Percanggahan gate (P3) |
| Data / skop | 1.4/1.5 | §11 terlalu sempit; tag MLflow (P6) |
| Operasi / rekod | 0.85/1 | Keputusan bajet dibuat; dp/parity bercanggah; masa dinding; status had (P4, P5) |
| Sampler / G4-1 | 0.85/1 | Sampler tidak berubah; cache sama bitwise |
| **Jumlah** | **9.2/10** | |

[Inferens] Jika P1–P6 diterapkan kata demi kata dan pengguna mengesahkan had 4.0, saya jangka skor **9.5–9.6**. Saya tidak menaikkan skor untuk mencapai sasaran.

## 6. Kritik eksperimen dan hipotesis

**Eksperimen.** Logik statistik tidak berubah sejak v6. Risiko yang tinggal ialah risiko operasi: pendawaian cache, kriteria smoke dan kejelasan bajet. Semuanya boleh dibaiki dalam teks.

**Hipotesis.** Tiada perubahan. Pesaing terkecil kekal: hibrid lulus kerana posteriornya mudah (τ ≈ 1).

## 7. SATU tindakan seterusnya

**Repair the measurement (teks):** tulis v9 dengan P1–P6, minta pengguna mengesahkan had beku USD 4.0, kemudian lakukan semakan akhir yang ringkas. Jangan jalankan smoke atau G4-0 sebelum 50a dibekukan dan dipradaftar.

**Rekod:**
- Modal USD 0.
- Lean tidak berkenaan.
- Tiga proses Python tempatan, setiap satu < 10 s.
- Skrip toy: `C:\Users\MUHAMA~1\AppData\Local\Temp\claude\f923afe8f7ff3cb5\e10ef8fd-21f3-4ebc-8f76-b0d511baf489\scratchpad\cache_ptpost.py`.
- Tiada proses tinggal.
