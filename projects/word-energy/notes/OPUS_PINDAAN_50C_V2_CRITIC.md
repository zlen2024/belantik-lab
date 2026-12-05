# Kritik Opus: Draf v2 Pindaan 50c (versi yang akan dibekukan)

Tarikh: 5 Disember 2026. Pengkritik: Opus (subagent). Skop: `notes/PINDAAN_50C_PRADAFTAR_SEMULA_DRAF_V2.md`, dengan latar `notes/OPUS_PINDAAN_50C_RERUN_CRITIC.md` (v1, 6/10), `theory/P50cRerun.lean`, `scripts/modal_probe_g4_time.py`, `.p50c_probe.json`, `.p50c_probe.log`, Pindaan 50a/50b dan nota 50a.1 (`notes/SENSE_MECHANISM_GATE_PROTOCOL.md` baris 3979–4173), `scripts/g4_0_core.py`, `scripts/modal_g4_0a.py`, `scripts/run_g4_0a.py`, dan kod sumber Modal 1.6.4 / grpclib 0.4.9 dalam `.venv`.

**Skor: 8/10.** B1–B3 dan N1–N8 ditutup dari segi isi. Probe sah dan tidak melonggarkan apa-apa (H = 4.0 ialah nilai beku 50a). Tetapi tiga kekaburan teks masih boleh menyebabkan pelaksana menulis kod yang salah atau mematikan run 2 atas sebab bukan saintifik: (C1) senarai exception §3.4 tidak lengkap berbanding Modal 1.6.4 sebenar, dan stage `control` masih terdedah kepada B1; (C2) `min(step_s)` boleh dibaca sebagai minimum Python; (C3) julat `spec_sha` tidak meliputi badan 50c jika subseksyen draf (`## 0.` … `## 7.`) disalin ke protokol. Ketiga-tiganya dibaiki dengan teks pengganti pendek di bawah; tiada ciri baharu.

**Apa yang tidak dibuat:** tiada Modal/cloud, tiada stage G4-0, tiada fail sedia ada diubah, tiada commit. SemCor, holdout, PW-EVAL dan `eval_*` tidak dibuka. Daripada `.g4_0a_run1/` hanya senarai fail, atribut fail, `final.json` dan `final.log` dibaca (verdict `g4_0_invalid`, `abandoned: true`); tiada rekod Rule A, gate, `hybrid_state.pkl`, `smoke.json` atau `traj_*` dibuka. Pangkalan data MLflow dibaca dalam mod `ro` (tag sahaja).

**Fail baharu (tidak dikomit):** `theory/P50cV2Critic.lean` (SHA-256 `68dac555f8b9b2f82c10b8b01d402fca0f71c590a4dce4fed23a2b0f98097827`) dan nota ini.

---

## Fakta yang diukur [Ukur]

**Penutupan run 1.** `.g4_0a_run1/final.json`: `verdict = g4_0_invalid`, `abandoned = true`, run MLflow `0810f72494194238a2bcc6291ead713b`. Tag `close_reason = paused_cost_projection` dan `superseded_by = Pindaan 50c` wujud. Artifak `closure/hybrid.log`, `closure/smoke.log` dan `closure/.g4_0a_run1_SHA256SUMS.txt` (221 baris) dilog. `.g4_0a/` tidak wujud lagi; `.gitignore` projek mengandungi `.g4_0a*/`. **Fail dalam `.g4_0a_run1/` tidak bertanda baca sahaja** (`attrib` hanya `A`).

**Probe.** `.p50c_probe.json` (SHA-256 `dc26781ee2dc78c0f4d4f3edf77916e9a8853efa186a21e6c09a301648ef4e23`), skrip `scripts/modal_probe_g4_time.py` (SHA-256 `303a35e775cebb3d3a2cc1c4728a04cc28bd4f029d8c6dafcda7331f42c6c95d`, tidak dijejak git), run MLflow `b697c62f945b490c8d9d2e1cea2da0bf`.
- Pusingan (jumlah saat 4 job): 79.4, 44.7, 42.5, 42.8, 42.9, 42.7. Median pusingan 2–6 = 42.84 s. Job sejuk terbesar 21.4 s; job hangat 8.0–12.7 s.
- Tiada kegagalan; kos had atas USD 0.0155.
- Masa: peraturan H ditulis dalam kritik v1 (fail 21:14) dan dalam `choose_cap` skrip (fail 21:31) **sebelum** probe berjalan (log 21:33–21:35). Draf v2 disimpan 21:36.
- Skrip: fungsi jauh hanya memulangkan `{'seconds'}` (`assert set(r) == {'seconds'}`); `_work` membuang semua hasil; `assert attempt >= 2`.

**Modal 1.6.4 dalam `.venv` (Python 3.13.15, grpclib 0.4.9):**
- `modal/exception.py`: `ServiceError`, `InternalError`, `InvalidError`, `AuthError`, `NotFoundError`, `ResourceExhaustedError` dan lain-lain mewarisi `grpclib.GRPCError`. `FunctionTimeoutError` mewarisi `modal.exception.TimeoutError`, bukan `OSError`. `asyncio.TimeoutError` ialah subkelas `OSError` (lebihan dalam senarai v2, tidak berbahaya).
- `_utils/grpc_utils.py:589–603`: pada cubaan akhir, `OSError`/`asyncio.TimeoutError`/`h2 ProtocolError` → `modal.exception.ConnectionError`; `GRPCError` dan `StreamTerminatedError` dinaikkan seperti asal; **sebarang `AttributeError` yang mesejnya bukan `_write_appdata` dinaikkan serta-merta** (bukan hanya `_transport`); had masa keseluruhan → `RetryTimeoutError(modal.exception.TimeoutError)`.
- `_utils/function_utils.py:527` (`_process_result`): `TIMEOUT` → `FunctionTimeoutError`; `INTERNAL_FAILURE` → `InternalFailure`; status bukan sukses dengan data → exception jauh asal; **status bukan sukses tanpa data → `RemoteError`**. Status proto termasuk `TERMINATED`, `KERNEL_OOM_KILL`, `MEMORY_MANAGER_EVICTION`, `MEMORY_THRASHING_EVICTION`, `INIT_FAILURE`, `IDLE_TIMEOUT`. Dengan `retries=0`, `TERMINATED` terus menjadi `FAILED_COMPLETION` (`parallel_map.py:1463`).
- `parallel_map.py:542–550, 908–916`: dengan `return_exceptions=True`, hanya exception daripada `_process_result` masuk senarai hasil. Exception lain dinaikkan oleh iterator.
- Semakan `issubclass` terhadap senarai (a) v2: `RemoteError`, `RetryTimeoutError`, `ClientClosed`, `ExecutionError` **tidak** diliputi; `ServiceError`, `InvalidError`, `AuthError` diliputi (melalui `GRPCError`).
- Log projek: preemption Modal dijalankan semula secara automatik ("restarted with the same input", `.g3_log.txt`, `.p48_log.txt`), jadi preemption tidak muncul sebagai exception. Tiada `RemoteError` dalam log lama.

---

## Semakan Lean [Lean]

Fail `theory/P50cV2Critic.lean`. Toolchain Lean 4.36.0 (pin projek). `lake env lean P50cV2Critic.lean` dalam `theory/`: exit 0; setiap teorem hanya bergantung pada `propext`, `Classical.choice`, `Quot.sound`; tiada `sorry`.

- `mean_switch_r15`: peraturan v2 (purata × 1.10 × 880 (seed, t) berbaki, **R = 0.15**, H = 4.0) pulang modal antara **73.7 s dan 74.6 s** bagi S₂₀ ∈ [0.0543, 0.0943]. `P50cRerun.mean_switch` (≈ 76 s) yang dirujuk v2 §4 memakai R = 0.05, jadi rujukan itu tidak tepat.
- `mean_switch_r15_nolost`: dengan S₂₀ = 0.00796 + 20·m·rate (tiada saat hilang), titik pulang modal dalam (73.9, 74.0).
- `probe_tolerance`: pada purata 42.8 s, had keras membenarkan run siap dengan ≤ 27 pusingan gagal (28 gagal); pada 64 s (42.8 × 1.3 × 1.15, ekor dan beza sesi P48) dengan ≤ 11.
- `prior_and_project`: 5.07 + 0.0123 + 0.0155 ≤ 5.10; 5.10 + 4.0 ≤ 9.50; W = 0.063144.

Lean hanya menyemak aritmetik model ini. Ia tidak membuktikan pengelasan exception, kelakuan Modal, pengebilan atau angka masa.

---

## Jawapan kepada empat soalan

### (1) Adakah B1–B3 dan N1–N8 benar-benar ditutup?

| Item | Status | Bukti |
|---|---|---|
| B1 (ralat rangkaian → `code_error`) | **Ditutup bagi jenis yang pernah berlaku**, tetapi senarai tidak lengkap dan `control` tidak diliputi → C1 | [Ukur] kod `.venv` |
| B2 (timeout 1,800 s) | Ditutup: 300 s, W = 0.0631 | [Lean] `prior_and_project`; job terbesar diukur 21.4 s (14× margin) |
| B3 (p90 × 1.25 pada n = 20) | Ditutup: purata × 1.10 pada ≥ 20 entri, H daripada probe; kekaburan perkataan → C2 | [Lean] `mean_switch_r15` |
| N1 smoke tanpa rekod | Ditutup (§1: + 0.095 setiap cubaan ke dalam P) | teks |
| N2 R = 0.15 | Ditutup | teks |
| N3 penutupan, tag, artifak, `.gitignore`, sandaran | Ditutup sebahagian: tag, artifak, SHA, `.gitignore` [Ukur]; **baca sahaja belum ditetapkan** [Ukur `attrib`]; sandaran luar peranti direkod sebagai belum dibuat (jujur) | bukan blocker |
| N4 n = entri termasuk berganda/sejuk | Ditutup (§3.2) | teks |
| N5 masa §6 | Ditutup; kos hibrid §6 (2.1–3.3) belum dikemas kini kepada ≈ 2.0 (§0) | bukan blocker |
| N6 perkataan p90 | Tidak lagi relevan (butir dibuang) | teks |
| N7 P dibundar + probe + papan pemuka | Ditutup: P ≥ 5.098 → 5.10 | [Lean] `prior_and_project` |
| N8 perbandingan hash smoke | Ditutup (§2) | teks |

### (2) Boleh dibaca tanpa kekaburan oleh pelaksana?

- **Pengelasan §3.4 berbanding Modal 1.6.4: tidak.** [Ukur, kod `.venv`]
  - (a) ialah senarai benarkan. Modal 1.6.4 boleh menaikkan dari iterator `RetryTimeoutError`, `ClientClosed`, atau `AttributeError` grpclib dengan mesej selain `_transport`. Semuanya gangguan sambungan, tetapi v2 melabelnya ralat kod → `g4_0_invalid`.
  - (b) tidak menyebut `RemoteError`. Itulah bentuk bekas mati, eviction, OOM atau `TERMINATED` dalam Modal 1.6.4. v2 melabelnya ralat kod. Ini bercanggah dengan 50a §7 ("bekas mati … disambung") dan nota 50a.1 ("termasuk tamat masa atau bekas mati"). v2 menggantikan bahagian "pengawal kos" dan "hantar semula" sahaja, bukan butir "bekas mati" dalam 50a §7, jadi pelaksana menghadapi dua teks yang bercanggah.
  - (b) tidak menyatakan caj bagi job yang berjaya dalam pusingan yang gagal separa. Kod sekarang mencaj saat sebenar dan menghantar semula keempat-empat job. Teks v1 menyebut "layanan yang sama"; v2 membuangnya. Kesannya kecil, kerana kedua-dua tafsiran ≤ W.
  - `classify()` dikongsi oleh `control` dan hibrid. v2 tidak menyatakan sama ada `control` turut berubah.
- **Had keras: jelas.** Semakan sebelum setiap penghantaran, termasuk resume, dengan S yang termasuk caj `inflight`.
- **Mod unjuran: kabur pada satu perkataan.** "min(`step_s`)" dalam fon kod dibaca sebagai `min()` Python (minimum), sedangkan maksudnya purata. Dengan minimum, unjuran hampir tidak pernah berhenti. Had keras masih menjamin bajet, jadi verdict tidak terjejas, tetapi kod tidak lagi sepadan dengan niat. Definisi `step_s` (pusingan berjaya sahaja; saat gagal masuk `lost_s`) dan "berbaki termasuk yang semasa" juga patut dinyatakan.
- **Penanda jeda: jelas.** `final` sedia ada sudah menganggap hibrid tanpa `traj` sebagai jeda (`run_g4_0a.py:446`). Medan "min" dalam penanda perlu ditukar kepada "purata".
- **`final`: jelas.** Jeda, `code_error` dan penanda semuanya memerlukan `--abandon-paused` → `g4_0_invalid`.
- **`spec_sha`: tidak meliputi 50c jika draf disalin seperti ditulis.** Draf memakai `## 0.` … `## 7.`. Julat "hingga `\n## ` pertama selepas `## Pindaan 50c:`" akan berhenti pada `## 0. Probe…`, jadi hanya tajuk dan baris status 50c di-hash. H, R, W dan peraturan gangguan boleh berubah selepas `manifest` tanpa dikesan. Ayat "tiada `###` ditambah" juga mengelirukan, kerana **sebarang** suntingan dalam julat mengubah hash.

### (3) Lubang baharu yang boleh mematikan run 2 atau melonggarkan verdict

- **C1 (boleh mematikan run 2).**
  - Hibrid: 900 pusingan berturutan, 4–6 jam masa dinding, pada rangkaian yang dalam sejarah projek ini telah mengganggu sekurang-kurangnya empat run. Satu `RetryTimeoutError`, `AttributeError` grpclib lain atau `RemoteError` menamatkan run sebagai `g4_0_invalid`.
  - `control` (50b, beku): butir "Semua exception lain … `status='invalid'`" juga menangkap `StreamTerminatedError` atau `AttributeError('_transport')` yang dinaikkan oleh iterator. Ini B1 yang sama, dan ia berlaku **selepas** hibrid 4–6 jam selesai.
  - [Inferens] Kebarangkalian per run sukar dianggar. P48 mencatat 5 ralat `_transport` dalam ≈ 27 langkah pada satu sesi rangkaian buruk, jadi ia tidak boleh diabaikan.
- **Tiada pelonggaran verdict ditemui.** Mengelaskan sebarang exception yang dinaikkan oleh iterator sebagai infrastruktur tidak memilih hasil, kerana tiada output pusingan itu digunakan, kunci sama, dan hash resume disemak. Ralat klien deterministik akan berulang hingga had keras → jeda → `g4_0_invalid`, iaitu hasil yang sama dengan `code_error`, dengan kos sebenar ≈ 0 (tiada job berjalan).
- **Rujukan Lean §4 salah angka** (76 → ≈ 74 s). Ini bukan blocker kerana purata diukur 42.8 s.
- Lain-lain yang disemak dan tidak bermasalah:
  - kunci probe a = 2…7 tidak bertembung dengan G4-0 (cap = 1);
  - P + H = 9.10 ≤ 9.50, jadi pengawal projek tidak mengikat;
  - R = 0.15 ≥ 3 pusingan `control`;
  - jeda muktamad tidak bergantung pada hasil;
  - timeout 300 s ≥ 14× job terbesar diukur.

### (4) Adakah probe sah untuk memilih H?

**Ya.**
- [Ukur] Peraturan wujud sebelum data: kritik v1 21:14, `choose_cap` 21:31, probe 21:33–21:35.
- [Ukur] Probe buta: hanya `seconds` keluar dari bekas.
- [Ukur] Kunci berada di luar G4-0.
- [Ukur] Kerja yang diukur sama dengan langkah hibrid (17, 0): imej, `cpu`, `memory`, susun atur 4 × 4 window, sampler M3 dan cache yang sama. Kuantitinya juga sama dengan `step_s` (jumlah saat dalam fungsi bagi 4 job).
- [Inferens] Pusingan 1 (79.4 s) hampir sama dengan langkah pertama run 1 (82.0 s). Jadi jurang 44 s → 82 s dijelaskan oleh permulaan sejuk, bukan kelajuan hos.
- [Inferens] Margin besar. Dengan ekor P48 (× 1.3) dan beza sesi (× 1.15), m ≈ 64 s, masih ≤ 65 s. Tukar mod unjuran memerlukan purata > ≈ 74 s [Lean `mean_switch_r15`]. Had keras masih bertolak ansur dengan ≤ 11 kegagalan pada 64 s [Lean `probe_tolerance`].
- H yang terpilih (4.0) ialah nilai beku 50a, jadi probe tidak melonggarkan apa-apa.
- Had probe: satu sesi, satu seed, satu t. Kerja setiap (seed, t) ditetapkan oleh M3 (segmen tetap), jadi pergantungan pada θ dijangka kecil [Inferens].
- Rekod MLflow probe tidak mempunyai komit git kerana skrip tidak dijejak. Komit skrip bersama kod 50c, dan tulis SHA-nya dalam 50c (bukan blocker).

---

## Blocker berbanding bukan blocker

**Blocker (teks sahaja; dibaiki sebelum pembekuan):**
- **C1.** Pengelasan exception §3.4 tidak sepadan dengan Modal 1.6.4 (`RetryTimeoutError`, `ClientClosed`, `AttributeError` grpclib lain dan `RemoteError` dilabel ralat kod), bercanggah dengan 50a §7 "bekas mati", dan tidak meliputi laluan dinaikkan dalam `control`.
- **C2.** "min(`step_s`)" kabur (minimum atau purata); `step_s` tidak ditakrif dalam teks beku.
- **C3.** Julat `spec_sha` tidak meliputi badan 50c jika subseksyen bertajuk `## `; ayat "tiada `###`" mengelirukan; tiada klausa keutamaan 50c.

**Bukan blocker:**
- **M1.** §4: titik pulang modal ≈ 74 s (73.7–74.6) dengan R = 0.15 [Lean `P50cV2Critic.mean_switch_r15`]; bukan 76 s.
- **M2.** §6: kos hibrid jangkaan ≈ USD 2.0 pada 42.8 s (bukan 2.1–3.3 pada 44–70 s); masa dinding 4–6 jam kekal.
- **M3.** Tetapkan `.g4_0a_run1/` baca sahaja (`attrib +R /S`), seperti §1.3; sandaran luar peranti kekal "belum dibuat" sehingga dibuat.
- **M4.** §0: rekod SHA-256 `.p50c_probe.json` dan skrip probe, serta run MLflow `b697c62f…`; komit skrip probe bersama kod 50c.
- **M5.** `asyncio.TimeoutError` lebihan (subkelas `OSError` dalam Python 3.13); hilang secara automatik dengan teks C1.

---

## Teks pengganti

**C1. §3.4: gantikan tiga butir pertama (dinaikkan, senarai hasil, exception lain) dengan:**

> - **(a) Dinaikkan oleh iterator.** Sebarang `Exception` yang dinaikkan oleh `list(step_job.starmap(..., return_exceptions=True))` itu sendiri (bukan objek dalam senarai hasil) ialah gangguan infrastruktur. Tiada output pusingan itu digunakan; keempat-empat job dicaj 300 s; pusingan dihantar semula dengan kunci sama selepas semakan 1. (Dalam Modal 1.6.4 ini termasuk `GRPCError` dan subkelas Modal-nya, `StreamTerminatedError`, `modal.exception.ConnectionError`, `RetryTimeoutError`, `ClientClosed` dan `AttributeError` grpclib.) Ralat klien deterministik dalam laluan ini berulang hingga had keras (§3.1), kemudian `g4_0_invalid`.
> - **(b) Dalam senarai hasil.** `FunctionTimeoutError`, `InternalFailure`, `RemoteError` (status bukan sukses tanpa exception jauh: bekas mati, eviction, OOM, `TERMINATED`), `modal.exception.ConnectionError` dan `OSError` ialah gangguan infrastruktur. Job yang gagal dicaj 300 s; job yang berjaya dicaj saat sebenarnya; keempat-empat job dihantar semula dengan kunci sama selepas semakan 1. Objek lain (exception kod jauh, `ExecutionError`, `DeserializationError`) ialah ralat kod → `code_error` → `g4_0_invalid`.
> - **(c) `control` (50b).** Peraturan (a) juga terpakai: exception yang dinaikkan oleh iterator ialah gangguan infrastruktur 50b (keempat-empat dihantar semula, paling banyak 2 kali). Pengelasan senarai hasil `control` tidak berubah.

**§5, butir ujian negatif: gantikan klausa pengelasan dengan:**

> `StreamTerminatedError`, `AttributeError('x')` dan `ValueError` yang dinaikkan oleh iterator → infra (hibrid dan `control`); `RemoteError` dan `FunctionTimeoutError` dipulangkan → infra (hibrid); `ValueError` atau `AttributeError` dipulangkan → `code_error`;

**C2. §3.2: gantikan dengan:**

> 2. **Unjuran, sebelum setiap (seed, t), hanya apabila `step_s` mempunyai ≥ 20 entri.** `step_s` mempunyai satu entri bagi setiap (seed, t) yang selesai: jumlah saat dalam fungsi bagi pusingan yang berjaya (attempt 0 + attempt 1), termasuk entri berganda dan sejuk selepas resume. Saat pusingan gagal masuk `lost_s`, bukan `step_s`. Unjuran = S + **purata aritmetik** `step_s` (`statistics.fmean`, bukan minimum) × bilangan (seed, t) berbaki termasuk yang semasa × 1.10 × `RATE_UPPER` + R, terhadap H dan 9.50. Sebelum 20 entri, hanya had keras berkuat kuasa; unjuran smoke 50a §9 tidak dipakai.

Dalam §3.5, tukar "n, min, p90" kepada "n, purata, p90". Dalam §4 butir pertama, tukar "min > ≈ 76 s [Lean `mean_switch`, bagi H = 4.0]" kepada "purata > ≈ 74 s (73.7–74.6 s) [Lean `P50cV2Critic.mean_switch_r15`]".

**C3. §5 butir `run_g4_0a.py`: gantikan dengan:**

> - `run_g4_0a.py`: dalam protokol, 50c ialah satu bahagian `## Pindaan 50c: …` dan semua subseksyennya bertajuk `###` (tiada `## ` di dalamnya). `spec_sha` = SHA-256 teks dari `## Pindaan 50a:` hingga `\n## ` pertama selepas `## Pindaan 50c:` (atau hujung fail). `spec_sha` gagal jika `## Pindaan 50c:` tiada, atau jika teks itu tidak mengandungi tajuk `### 7. Had` 50c (ujian negatif: subseksyen `## ` dalam 50c → gagal). `final` mengambil penanda jeda hibrid. Selepas `manifest`, teks 50a–50c tidak disunting langsung; nota baharu hanya di bawah tajuk `## ` baharu selepas 50c.

**Tambah satu ayat selepas baris status 50c:**

> Jika teks 50a, 50b atau nota 50a.1 bercanggah dengan 50c tentang lengan hibrid, kos, gangguan atau `spec_sha`, 50c terpakai; selain §3.4(c), peraturan `control` 50b tidak berubah.

---

## Satu tindakan seterusnya

Masukkan teks C1–C3 (dan M1–M4 jika mahu) ke dalam v2. Kemudian bekukan 50c dalam protokol dengan subseksyen `###`, dengan kelulusan pengguna. Tiada pusingan kritik draf lagi diperlukan. Semakan kod Opus yang dirancang mesti menyemak ujian negatif C1 dan ujian `spec_sha` C3 sebelum `manifest`. Tiada run sebelum itu.
