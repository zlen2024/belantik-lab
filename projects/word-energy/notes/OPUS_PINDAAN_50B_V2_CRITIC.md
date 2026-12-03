# Kritik Opus (semakan semula pendek): DRAF v2 Pindaan 50b (stage `control`, G4-0)

Tarikh: 4 Disember 2026. Pengkritik: Opus (bebas). Branch `sense-mechanism-gate`, HEAD `c3e3e17` (working tree kotor; v2 belum dikomit).
Skop: `notes/PINDAAN_50B_DRAF_V2.md`, disemak terhadap kritik v1 (`notes/OPUS_PINDAAN_50B_CRITIC.md`), Pindaan 50a (`notes/SENSE_MECHANISM_GATE_PROTOCOL.md` baris 3979–4069), `scripts/g4_0_core.py`, `scripts/run_g4_0a.py`, `scripts/modal_g4_0a.py`, `scripts/g4_vec.py`, `scripts/fast_pt.py`, `scripts/run_p41.py`, serta pakej `modal` 1.6.4 dalam `.venv`.

Tiada stage G4-0 dijalankan. Tiada kanari, tiada sampling, tiada kunci `[501, …]`. Tiada Modal, GPU atau extro-sim. Tiada SemCor, holdout, PW-EVAL atau `eval_*` dibuka. Pengiraan yang dibuat: SHA-256 fail, ringkasan JSON P41/P43/P46/P47 yang sudah direkod, dan satu ujian logik `make_id`/`decide_g4_0` pada rekod sintetik (beberapa saat, `OMP_NUM_THREADS=2`).

Tag: **[Ukur]** = dikira daripada fail/kod; **[Lean]** = disemak kernel Lean; **[Inferens]** = penaakulan atau anggaran dengan andaian yang dinyatakan.

---

## Ringkasan

- **Skor reka bentuk: 8/10** (v1: 6/10). B1, B3 dan B5 selesai. B2 dan B4 selesai pada intinya, tetapi masih ada tiga jurang spesifikasi kecil yang menjadikan kod tidak tunggal (ambiguous).
- **Blocker yang tinggal (3, semuanya teks sahaja):**
  - **C1**: pemetaan kegagalan job kepada kelas exception, had hantar semula, dan semakan kos sebelum setiap hantar semula.
  - **C2**: `paused_cost` untuk `control` tidak boleh ditulis sebagai rekod stage (ia akan mengunci stage dan `final`).
  - **C3**: skema rekod `control` (kunci JSON, semakan konsistensi, set ID, medan T3 berdaftar, F1, konsistensi label).
- **Boleh dibekukan?** Belum. Boleh dibekukan **selepas** teks pengganti C1–C3 (§4) dimasukkan secara verbatim. Tidak perlu kritik penuh lagi; semakan diff sudah cukup.

---

## 1. Status B1–B5

| Blocker v1 | Status v2 | Bukti |
|---|---|---|
| B1 tafsiran gate | **Selesai** | Perenggan "Tafsiran yang dibenarkan" sama verbatim dengan teks pengganti. Satu ketepatan kecil dalam N-a (§5). [Ukur `g4_0_core.py:59-70`] |
| B2 fail-closed | **Selesai pada intinya; jurang skema → C3** | `status='invalid'` memang memberi `g4_0_invalid` dalam kod sekarang (§2.1). |
| B3 provenance | **Selesai** | Kelima-lima hash dalam v2 sepadan dengan fail sekarang (§2.3). |
| B4 kos dan susun atur | **Selesai pada intinya; kegagalan job dan pause → C1, C2** | Susun atur dan formula kos betul (§2.4). |
| B5 pendedahan dan ramalan | **Selesai** | Angka P46 dan OLD disahkan semula (§2.5). |

---

## 2. Semakan terhadap kod dan 50a

### 2.1 `decide_g4_0` dan nilai status [Ukur]

Saya menjalankan `decide_g4_0` pada rekod sintetik lengkap (semua stage lain `ok`), dan hanya menukar rekod `control`:

| `control.status` | `passed` | Verdict |
|---|---|---|
| `ok` | True | `g4_0_pass` |
| `ok` | False | `g4_0_controls_fail` |
| `invalid` | True | `g4_0_invalid` |
| `fail` | True | `g4_0_controls_fail` |
| `paused_cost` | True | `paused_cost` |

- Dakwaan v2 bahawa `decide_g4_0` sedia ada memetakan `status='invalid'` kepada `g4_0_invalid` adalah **betul**. Sebabnya: status di luar `('ok', 'fail', 'paused_cost')` ditolak dalam gelung awal (`g4_0_core.py:164`).
- Tetapi `status='fail'` masih memberi `g4_0_controls_fail`. v2 tidak pernah menulis `fail`, jadi pindaan `decide_g4_0` patut menolaknya secara jelas (C3).
- `status='paused_cost'` memberi `paused_cost`. Tetapi `write_stage` tidak membenarkan rekod ditulis semula (`run_g4_0a.py:55-56`). Jadi rekod pause akan mengunci `control` selama-lamanya. `stage_final` juga akan menulis `final` dengan `verdict='paused_cost'` dan tidak boleh dijalankan semula. Ini jurang sebenar → **C2**. Lengan hibrid mengelak masalah ini dengan tidak menulis rekod semasa pause (`modal_g4_0a.py:195-196`, `run_g4_0a.py:245-246`). `control` perlu peraturan yang sama.

### 2.2 Pemetaan `make_id` [Ukur]

- `make_id('control', 'canary', arm=a, rep=k, posterior=t)` untuk t ∈ {0..3}, a ∈ {0, 1}, k ∈ {0..19} memberi 160 ID. Semuanya unik dan lulus `unique_ids` selepas pusingan JSON (tuple → list → tuple, seperti `stage_final`).
- Bentuk: `('control', 'canary', None, a, None, k, None, t, None)`. `control` ada dalam `STAGES` dan `canary` ada dalam `LANES`. Tiada pertembungan dengan stage lain kerana elemen pertama berbeza.
- Kurang: v2 tidak menyatakan jenis nilai (integer kod, bukan rentetan `'T1'`/`'cf'`). Ini dimasukkan dalam C3.

### 2.3 `HASHED` dan hash [Ukur]

- SHA-256 sekarang sepadan dengan v2 untuk kelima-lima fail: `.p40` `82ea87ee…08a4`, `.p41` `5dd3b472…0a7f`, `.p43` `299d461a…b823c`, `.p46` `e037cdae…c96`, `scripts/run_p41.py` `e155c33d…166c`.
- `sha()` membaca `ROOT/path`, dan kelima-lima fail berada di akar projek atau `scripts/`. Jadi penambahan ke `HASHED` boleh dilaksanakan terus.
- "`manifest` gagal jika hash berbeza" boleh dilaksanakan dengan menambah syarat dalam `ok` di `stage_manifest`. Manifest yang gagal memberi `g4_0_invalid` melalui `man['status'] != 'ok'`. Selepas `manifest`, sebarang perubahan fail membuat `manifest()` berhenti dengan `SystemExit`. Akibatnya `control` tiada rekod, dan `final` memberi `g4_0_invalid` (stage hilang). Ini konsisten dengan §1 v2.
- Nota: jika kod `control` ditulis dalam fail baharu (bukan `run_g4_0a.py` atau `modal_g4_0a.py`), fail itu juga mesti ditambah ke `HASHED`. Teks C3 menyatakannya.
- Bukan isu 50b, tetapi patut dicatat: modul yang dihantar ke imej Modal seperti `run_r5_thrml.py`, `run_z1gpt.py`, `run_r5b_pt.py`, `run_z1g.py`, `run_g1.py`, `run_p42.py` dan `run_p38b.py` (lokal) tiada dalam `HASHED`. Ini jurang provenance 50a yang sudah wujud. Tambahan kecil, tanpa kos (N-c).

### 2.4 Kos, susun atur dan `timeout=230`

- [Ukur] `RATE_UPPER` = 3 × (1.31×10⁻⁵ + 2 × 2.22×10⁻⁶) = 5.262×10⁻⁵ USD/s. 4 × 230 × `RATE_UPPER` = USD 0.0484. Angka v2 betul.
- [Ukur] Lengan tanpa CF memanggil `pt_cf_cached(cf_rng=None)`, yang sama dengan `run_p43.pt_cf` tanpa CF, iaitu sampler OLD P41/P43 (`fast_pt.py:2`, `run_p43.py:49`). Bezanya cuma warm 50 (bukan 200) dan 100 segmen. Jadi ramalan OLD dalam "Had" merujuk kepada sampler yang betul.
- **Adakah `timeout=230` realistik?** [Inferens daripada masa yang direkod]
  - P47 (laptop): `pt_cf_cached` M3 purata 0.80 s setiap bacaan; kompilasi pertama 0.88 s (k = 2) dan 1.44 s (k = 1).
  - 50a §9 (Modal, tanpa cache ladder): 2.0–2.45 s setiap bacaan.
  - Dalam kanari, θ, w dan S tetap dalam satu job, jadi `cached_classical` membina ladder sekali sahaja. CF ialah langkah hos, jadi kedua-dua lengan berkongsi satu struktur kompilasi.
  - Anggaran satu job: 40 × (0.8–2.45 s) + kompilasi + import ≈ **40–110 s**. Margin terhadap 230 s ialah ≈ 2–5×.
  - Kesimpulan: realistik, tetapi tidak longgar. Akibat tamat masa (v2: `g4_0_invalid` untuk seluruh G4-0, selepas hibrid ≈ USD 1–3) adalah besar. Lihat §3.
- [Inferens] "Kes terburuk 0.048" hanya meliputi masa fungsi. Saat mula bekas (sebelum kod fungsi bermula) dibilkan tetapi tidak dihadkan oleh `timeout`. Bekas yang selesai awal juga mungkin melahu sehingga app ditutup. Dengan `modal run` (app sementara), lebihan ini kecil (≈ ≤ 4 × 30 s ≈ USD 0.006), tetapi "kes terburuk" patut dinamakan "had masa fungsi". Bukan blocker, kerana had keras ialah semakan USD 4.0, bukan rizab 0.05 (N-b).
- **Jurang (→ C1):** v2 menyemak kos sekali sahaja, "sebelum dihantar". Tetapi v2 juga membenarkan sambungan semula selepas sambungan terputus. Setiap hantar semula boleh menelan sehingga 0.048 lagi. 50a §7 meminta saat yang hilang dikira dalam kos. v2 tidak menyatakan:
  - bahawa semakan kos diulang sebelum setiap hantar semula;
  - berapa saat dikira untuk job yang hilang (hasilnya tidak diterima, jadi saat sebenar tidak diketahui);
  - had bilangan hantar semula.
- **Jurang (→ C1): sumber "kos sejak `manifest`" tidak dinamakan.** Nilai yang betul ialah `traj['cost_upper_usd']` (yang sudah termasuk smoke, hibrid dan saat hilang, `modal_g4_0a.py:212`), ditambah saat `control` yang sudah dibilkan. "Kumulatif projek" = `manifest['project_prior_usd']` + nilai itu, sama seperti `cost_projection`.

### 2.5 Ramalan dan pendedahan (B5) [Ukur]

Saya mengira semula daripada JSON yang direkod:

- P46 set H lengan M3: 80 baris, τ̂ = max(1, 3200/ESS) maksimum **1.947**, 0 degenerat, |z_A| maks 1.78 (dengan τ_max = 4). Ini sepadan dengan "80/80 diuji, 0 penolakan, τ̂ maks 1.95".
- OLD (P43 OLD 20 + P41 D 5) pada N = 32,000:

| Sasaran | τ̂ | Bias (min − oracle) |
|---|---|---|
| T1 | 115–190 | +.140 hingga +.305 |
| T2 | 93–203 | +.083 hingga +.156 |
| T3 | 10.4–44.3 | +.021 hingga +.069 (purata +.042) |
| C0 | 1.0–1.8 | ≈ 0 |

Semua sepadan dengan "Had" v2. Pendedahan kini jujur, dan sifat kawalan (ujian regresi pelaksanaan + penapis τ̂, bukan ujian kuasa) dinyatakan dengan jelas.

### 2.6 Takrif "finit" dan konsistensi label [Ukur]

- Dalam `rule_A`, τ̂ = max(1, N/ESS) sentiasa finit. Untuk trace degenerat, `mvar = 0`, jadi ESS = N dan τ̂ = 1. Jadi syarat "τ̂ finit" tidak akan menukar bacaan yang sah ditandakan menjadi `invalid`. Ini baik.
- p ialah NaN secara reka bentuk untuk OOD/unresolved, dan `read_posterior` memulangkan `None`. Jadi "setiap p yang digunakan finit" hanya bermakna p bagi baris `tested`, dan p ini finit mengikut takrif (`tested = isfinite(p)`).
- **Laluan fail-open kecil:** `read_posterior` melabel `unresolved` bagi **mana-mana** p yang tidak finit dengan `cls != 3` (`g4_0_core.py:54-55`). Jika baris boleh-uji (`cls == 0`) menghasilkan p NaN akibat pepijat, ia akan menjadi "ditandakan" pada lengan OLD, bukan `invalid`. Dalam kod sekarang ini hampir mustahil (`erfc` dan `binom` finit pada input binari), tetapi v2 sendiri menyatakan "NaN tidak pernah dikira sebagai ditandakan". Semakan yang murah: label `unresolved` hanya sah jika `rule_A.cls == 2`, dan `ood` hanya jika `cls == 3` (→ C3).

### 2.7 Kegagalan job lawan sambungan terputus (pilihan sengaja v2)

- [Ukur] Dalam `modal` 1.6.4, `modal.exception.FunctionTimeoutError` mewarisi `modal.exception.TimeoutError(modal.exception.Error)`. Ia **bukan** `TimeoutError` terbina dalam Python. Jadi klausa `except (ConnectionError, TimeoutError, OSError, modal.exception.ConnectionError)` dalam lengan hibrid (`modal_g4_0a.py:155`) **tidak** menangkap tamat masa job. Pemisahan v2 boleh dilaksanakan.
- Tetapi v2 tidak menamakan kelas exception. Pelaksana yang menyalin corak hibrid, atau menangkap `modal.Error`, akan mendapat tingkah laku berbeza. → **C1.**
- 50a §7 menyenaraikan "sambungan Modal putus **atau bekas mati**" sebagai gangguan infrastruktur. Tamat masa Modal membunuh bekas. Jadi "tamat masa → `g4_0_invalid`" dalam v2 lebih ketat daripada 50a §7, bukan "mengikut" 50a §7. Ini dibenarkan (arah fail-closed), tetapi mesti dinyatakan sebagai penggantian untuk stage `control`. Begitu juga bekas yang dipreempt oleh Modal: v2 tidak menyebutnya.
- **Penilaian saya tentang pilihan itu:**
  - Untuk **ranap dalam kod**: betul. Kod yang deterministik akan ranap lagi, dan hantar semula hanyalah retry.
  - Untuk **tamat masa**: boleh dipertahankan, tetapi mahal. Kunci tetap dan tiada output dilihat, jadi hantar semula dengan kunci yang sama tidak boleh "memilih" hasil. Risikonya hanya kos, dan kos sudah dikawal oleh semakan USD 4.0. Menjadikan satu bekas yang perlahan sebagai `g4_0_invalid` untuk seluruh G4-0 ialah pertukaran yang buruk. Cadangan N-a: benarkan **satu** hantar semula selepas tamat masa, dengan kunci sama dan semakan kos. Ini keputusan pengguna. C1 di bawah ditulis mengikut pilihan v2 (tamat masa → invalid), supaya ia boleh dibekukan tanpa mengubah keputusan itu.

---

## 3. Kritik hipotesis (ringkas)

Tiada perubahan daripada v1 §2. Kawalan ini menguji (i) bahawa imej Modal dan `pt_cf_cached` + `read_posterior` menghasilkan semula P46, dan (ii) bahawa penapis τ̂ menangkap OLD pada T1/T2. Ia tidak menguji kuasa Rule A, dan tidak menguji gate langkah. v2 kini menyatakan semua ini, termasuk bacaan T3 berdaftar. Pesaing terkecil ("gate ini penapis mixing, bukan pengesan bias") kekal tidak dapat dibezakan oleh kanari. Itu dinyatakan dengan jujur, jadi ia bukan blocker.

---

## 4. Blocker yang tinggal dan teks pengganti tepat

**C1 (kegagalan job dan kos semasa hantar semula).** Gantikan butir "**Kos:**" dan "**Kegagalan job:**" dalam §3 dengan:

> - **Kos:** had masa fungsi bagi satu penghantaran = 4 × 230 s × `RATE_UPPER` = USD 0.048, dalam rizab USD 0.05. Saat mula bekas di luar `timeout` tidak dihadkan oleh kod dan direkod berasingan (anggaran [Inferens] ≤ USD 0.006). Anggaran [Inferens]: USD 0.02–0.04 had atas.
> - **Semakan kos sebelum setiap penghantaran (termasuk hantar semula):** S = `traj['cost_upper_usd']` + kos had atas `control` yang sudah dibilkan atau hilang. Jika S + 0.048 > 4.0, atau `manifest['project_prior_usd']` + S + 0.048 > 9.50: `paused_cost` (lihat C2).
> - **Kegagalan job** (dikelaskan di klien menggunakan `starmap(..., return_exceptions=True)`, supaya saat job yang selesai tidak hilang):
>   - `modal.exception.ConnectionError`, `ConnectionError` atau `OSError` terbina dalam Python, atau `modal.exception.InternalFailure`: gangguan infrastruktur (50a §7). Keempat-empat job dihantar semula dengan kunci yang sama, paling banyak 2 kali. Setiap job yang hasilnya tidak diterima dikira 230 s dalam kos.
>   - Input yang dipreempt dan dijalankan semula secara automatik oleh Modal dengan argumen yang sama: dibenarkan (kunci sama). Saatnya dikira.
>   - `modal.exception.FunctionTimeoutError` dan semua exception lain (termasuk exception kod yang dinaikkan semula di klien): `status='invalid'`. Bagi stage `control`, peraturan ini menggantikan "bekas mati" dalam 50a §7.
>   - Masih gagal selepas 2 hantar semula: `status='invalid'`.
> - Saat dibilkan setiap job (dalam fungsi), saat hilang dan bilangan hantar semula direkod.

**C2 (`paused_cost` tidak boleh menjadi rekod stage).** Tambah selepas butir semakan kos:

> - Jika semakan kos memberi `paused_cost`, **tiada** rekod `.g4_0a/control.json` ditulis (sama seperti lengan hibrid). Fail penanda `.g4_0a/control_paused.json` ditulis secara atomik, mengandungi S, saat yang sudah dibilkan dan sebab. `final` enggan memberi verdict selagi penanda wujud tanpa rekod `control`. `control` boleh disambung dengan kunci yang sama hanya selepas pindaan yang menaikkan had dan kelulusan pengguna. Jika tidak disambung: `g4_0_invalid` (50a §7).

**C3 (skema rekod dan semakan `decide_g4_0`).** Gantikan butir "Rekod mengandungi …" dan "`decide_g4_0` dipinda …" dalam §2 dengan:

> - Nilai ID ialah integer kod: `arm` ∈ {0, 1} (0 = tanpa CF), `rep` ∈ {0..19}, `posterior` ∈ {0, 1, 2, 3} (C0, T1, T2, T3).
> - Rekod mengandungi:
>   - `n_rows`;
>   - `rows`: satu entri bagi setiap ID, dengan `label`, `p`, `tau`, `K`, `mean`, `oracle`, `trace_sha256`, `rule_cls`;
>   - `counts[target][arm] = {flag, reject, flag_no_reject, err02, tested_no_reject_err02}` (integer), dengan kunci JSON rentetan `'0'..'3'` dan `'0'`, `'1'`;
>   - `f1 = {oracle_max_abs_diff, keys_read, ok}` daripada `run_p41.reconstruct`.
> - `status='ok'` juga memerlukan:
>   - `f1.ok` (beza ≤ 10⁻¹² pada t5/t6, dan `keys_read` = `['pw4_center', 'pw4_cues']`);
>   - setiap label `unresolved` mempunyai `rule_cls == 2`, setiap `ood` mempunyai `rule_cls == 3`, dan setiap `tested` mempunyai p finit.
>
>   Jika tidak: `status='invalid'`.
> - Bacaan T3 berdaftar = `counts['3']['0']['tested_no_reject_err02']`.
> - `decide_g4_0` dipinda sebelum `manifest`, dengan ujian negatif bagi setiap cabang. Keputusannya `g4_0_invalid` jika:
>   - `control.status` bukan `'ok'` atau `'invalid'`;
>   - set `control.ids` ≠ set 160 ID yang dijangka, atau `n_rows != 160`;
>   - set kunci `counts` bukan tepat {'0','1','2','3'} × {'0','1'};
>   - mana-mana kiraan bukan integer atau di luar [0, 20];
>   - `flag ≠ reject + flag_no_reject`;
>   - `passed` ≠ (`counts['1']['0'].flag` ≥ 18 dan `counts['2']['0'].flag` ≥ 18 dan Σ_t `counts[t]['1'].flag` ≤ 4).
>
>   `passed is False` → `g4_0_controls_fail`.
> - Jika kod `control` berada dalam fail baharu, fail itu ditambah ke `HASHED`.

---

## 5. Bukan blocker

- **N-a (tamat masa).** Pertimbangkan satu hantar semula selepas `FunctionTimeoutError` dengan kunci sama dan semakan kos (§2.7). Keputusan pengguna. Juga, ayat B1 "`step_decision` hanya berhenti jika … ≥ 3/48 posterior tidak teruji" kurang tepat: ≥ 3 tidak teruji, atau degenerat λ > 7, memberi `retry` pada attempt 0 dan berhenti hanya pada attempt 1. Hanya unresolved-by-design ≥ 3 berhenti terus (`g4_0_core.py:66-69`). Cadangan: "berhenti (selepas satu ulangan) jika …". Kesimpulan B1 tidak berubah.
- **N-b.** Namakan 0.048 sebagai "had masa fungsi", bukan "kes terburuk" (sudah dalam teks C1).
- **N-c.** Tambah modul yang dihantar ke imej (`run_r5_thrml.py`, `run_z1gpt.py`, `run_r5b_pt.py`, `run_z1g.py`, `run_g1.py`, `run_p42.py`) dan `run_p38b.py` ke `HASHED`. Ini jurang 50a yang sudah wujud, tanpa kos.
- **N-d.** Nyatakan bahawa `control` memerlukan rekod `traj` (apa-apa `stop_reason`) dan tiada `hybrid_state.pkl` yang dijeda. Jika hibrid dijeda kerana kos, `control` tidak dijalankan.
- N1 (had per sasaran CF) dan N3 (`control` sebelum `traj`) kekal sebagai keputusan pengguna. Tidak diperlukan untuk pembekuan.

---

## 6. Lean

Tidak berkenaan. v2 tidak menambah tuntutan matematik baharu yang boleh diformalkan. Perubahan v2 ialah spesifikasi pelaksanaan (status, skema, kos). Aritmetik kos (4 × 230 × 5.262×10⁻⁵ = 0.0484) disemak secara berangka [Ukur]. Sempadan union bagi lengan CF dan OLD kekal dalam `theory/P50bCritic.lean` (disemak dalam kritik v1). Tiada fail Lean baharu ditulis.

---

## 7. Skor

**8/10** untuk reka bentuk v2 (bukan untuk sebarang hasil).

- (+) B1, B3, B5 diselesaikan dengan tepat. Hash, ramalan dan angka P46 disahkan semula.
- (+) `status='invalid'` → `g4_0_invalid` berfungsi dengan kod sekarang. ID unik dan sah.
- (+) Pemisahan tamat masa lawan sambungan terputus boleh dilaksanakan dalam `modal` 1.6.4.
- (−) Kelas exception, had hantar semula dan semakan kos semasa sambungan semula tidak dinyatakan (C1).
- (−) `paused_cost` sebagai rekod akan mengunci `control` dan `final` (C2).
- (−) Skema rekod belum cukup untuk semakan semula yang tunggal, dan bacaan T3 berdaftar tiada medan (C3).

Selepas C1–C3 dimasukkan, saya jangka **9/10**. Hadnya kekal pada sifat kawalan: penapis mixing pada dua posterior yang dipilih post-hoc.

**Boleh dibekukan:** ya, selepas teks C1–C3 dimasukkan verbatim. Semakan diff sudah memadai; tidak perlu kritik penuh lagi.

---

## 8. Satu tindakan seterusnya (terhad)

**Baiki pengukuran (spesifikasi sahaja):** masukkan teks pengganti C1–C3 secara verbatim ke dalam `notes/PINDAAN_50B_DRAF_V2.md`, dan putuskan N-a (tamat masa: invalid atau satu hantar semula). Kemudian lakukan semakan diff pendek dan bekukan. Kod `control`, `decide_g4_0` dan `HASHED`, berserta ujian negatif bagi setiap cabang C3, ditulis dan dikomit sebelum `manifest`. Tiada stage G4-0, tiada kanari dan tiada Modal sehingga pengguna meluluskan kos `control` secara berasingan.
