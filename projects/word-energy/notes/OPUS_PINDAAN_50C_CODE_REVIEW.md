# Semakan kod Opus: pelaksanaan Pindaan 50c (komit `5dfe6ad`)

Tarikh: 5 Disember 2026. Penyemak: Opus (bermusuhan). Skop: `git show HEAD`, iaitu `scripts/g4_0_core.py`, `scripts/modal_g4_0a.py`, `scripts/run_g4_0a.py`, `tests/test_g4_0_core.py` dan `tests/test_run_g4_0a.py`, disemak terhadap teks beku 50a, 50b, nota 50a.1 dan 50c. Tiada Modal atau cloud run. Tiada stage G4-0 dijalankan. Tiada fail projek sedia ada diubah. `.g4_0a_run1/` hanya disenaraikan. Tiada SemCor, holdout, PW-EVAL atau `eval_*` dibaca.

## Skor: 9/10 (tiada blocker)

Skor ini menilai kod terhadap spec, bukan keputusan G4-0.

## Bukti yang diukur

- **Ujian** `OMP_NUM_THREADS=2 JAX_PLATFORMS=cpu .venv/Scripts/python -B -m unittest tests.test_g4_dp_bound tests.test_run_g4_0a tests.test_g4_0_core`: **49 lulus** (56 s).
- **Modal dalam `.venv` ialah 1.6.4.** Hierarki exception diperiksa dengan `inspect`:
  - `FunctionTimeoutError` → `modal.exception.TimeoutError` → `Error`. Ia **bukan** `OSError` terbina dalam.
  - `modal.exception.ConnectionError`, `InternalFailure`, `RemoteError`, `ExecutionError` dan `DeserializationError` → `Error`.
  - `ImageBuildError` ialah subkelas `RemoteError`.
- **Laluan senarai hasil Modal 1.6.4.** `parallel_map.fetch_output` (baris ≈ 542 dan ≈ 910) meletakkan exception daripada `_process_result` (`_utils/function_utils.py:527`) ke dalam senarai. Exception yang mungkin ialah:
  - `FunctionTimeoutError` (status TIMEOUT);
  - `InternalFailure` (INTERNAL_FAILURE);
  - exception jauh yang dinyahsiri **mentah**, tanpa `UserCodeException`, kerana `wrap_returned_exceptions` "no longer has any effect" (`parallel_map.py:1019`);
  - `ExecutionError` jika penyahsirian gagal;
  - `RemoteError` jika tiada data.

  Ini sepadan dengan andaian `classify_hybrid` (`modal_g4_0a.py:103-106`) dan `classify` (`:94-100`).
- **Harness lokal** (di luar projek, `STATE` sementara, `step_job` palsu, tanpa Modal): `C:\Users\MUHAMA~1\AppData\Local\Temp\claude\f923afe8f7ff3cb5\e10ef8fd-21f3-4ebc-8f76-b0d511baf489\scratchpad\harness_hybrid.py`. Ia memanggil `hybrid()` sebenar (`M.hybrid.info.raw_f`), dengan oracle, Rule A, `advance` dan ringkasan klasik digantikan stub.

  | Kes | Hasil |
  |---|---|
  | Run bersih, 900 (seed, t), 44 s setiap langkah | `traj.json` ditulis tanpa ralat JSON; `cost_upper_usd` 2.09; `step_s` 900 entri |
  | Purata 320 s | jeda `projection` tepat pada entri ke-20; penanda `next` = (43, 6, 0); `hybrid()` kedua enggan berjalan |
  | Attempt 0 memberi `retry`, kemudian had keras sebelum attempt 1 | `Paused`; penanda `next` = (17, 0, 1) |
  | Iterator naikkan `OSError`, kemudian `ValueError` dalam senarai | `code_error`; `lost_s` = 1200 + 300; resume ditolak |
  | 6 kegagalan infra berturut-turut | `SystemExit` boleh disambung; resume siap |
  | `KeyboardInterrupt` semasa seed 29 pada t = 2, kemudian resume | `inflight` dicaj 1200 s; seed 17 dibaca semula dengan hash yang sama; `step_s` = 901 (entri berganda, seperti §3.2); 43,407 ID unik; `traj_coverage_ok` = True |

## Semakan wajib

1. **Pengelasan §3.4 (hibrid).**
   - (a) `except Exception` di sekitar `list(step_job.starmap(...))` (`:221-225`): semua job dicaj 300 s, tiada output digunakan, dan hantar semula dibuat dengan kunci yang sama selepas had keras.
   - (b) `classify_hybrid` menyenaraikan tepat lima kelas spec. `ExecutionError`, `DeserializationError`, `ValueError` dan `AttributeError` yang dipulangkan menjadi `code` → `code_error`.
   - `KeyboardInterrupt`, `CancelledError` dan `InputCancellation` ialah `BaseException`. Ia tidak ditangkap, jadi `inflight` kekal dalam state dan dicaj semasa resume (`:284-286`).
   - Betul.
2. **§3.4(c) `control`.** `raised=True` memaksa `infra` bagi semua `todo` (`run_g4_0a.py:372-382`). `infra` membersihkan `done` dan menghantar semula keempat-empat job, paling banyak 2 kali. Pengelasan senarai hasil 50b tidak berubah. Betul.
3. **Had keras sebelum setiap penghantaran.** Semakan `C.hard_cap(spent_usd(S), round_worst(4), P)` ialah baris pertama gelung `send_step` (`:217`), jadi ia meliputi:
   - attempt 0 dan attempt 1;
   - setiap hantar semula, selepas `sleep`;
   - pusingan pertama selepas resume, selepas `inflight` dicaj.

   `smoke_cost` dimasukkan melalui `S['smoke_cost']` (`:280`). W = 0.0631 dan R = 0.15. Betul.
4. **Unjuran §3.2.** Unjuran dibuat sebelum setiap (seed, t), dengan baki `(T − t)·3 − si` termasuk langkah semasa. Ia hanya aktif apabila n ≥ 20, dan menggunakan × 1.10 + R terhadap H dan 9.50. `step_s` hanya mengandungi saat pusingan yang berjaya (attempt 0 + 1). Selepas resume, seed yang belum dikomit dijalankan semula dan menambah entri berganda, seperti teks beku. Betul. (Lihat N1 dan N2.)
5. **Penanda jeda dan `final`.**
   - Penanda ditulis secara atomik tanpa medan hasil, dan `hybrid()` enggan berjalan jika ia wujud.
   - `stage_final` menganggap penanda, atau `hybrid_state.pkl` tanpa `traj`, sebagai jeda. Dengan `--abandon-paused`, verdict ialah `g4_0_invalid`; tanpanya, `final` enggan memberi verdict.
   - `code_error` disimpan dan resume ditolak, jadi run ditutup sebagai `g4_0_invalid`.
   - **Manifest gagal:** `require` menghalang semua stage. `final` melangkau `manifest()`, dan `decide_g4_0` memulangkan `g4_0_invalid` pada semakan `man['status'] != 'ok'`.

   Betul.
6. **`spec_sha` §5.** Hash meliputi `## Pindaan 50a:` (baris 3979, kejadian pertama) hingga `\n## ` pertama selepas `\n## Pindaan 50c:` (baris 4175). Rujukan berbacktick pada baris 4223 tidak tersilap padan. Fungsi gagal jika 50c tiada (`index`) atau jika `### 7. Had` tiada. Ujian negatif `## ` dalam 50c dan ujian pindaan kemudian kedua-duanya lulus. CRLF dinormalkan. Betul.
7. **Risiko crash masa sebenar.** Tiada ditemui:
   - Nama pembolehubah (`paused`, `res`, `rows`, `action`) tidak dirujuk selepas `break` dalam laluan jeda.
   - `paused` (dict) hanya dicetak.
   - `G23.cost` wujud (`g23_common.py:99`).
   - JSON penanda dan `traj` hanya mengandungi jenis Python, dengan `default=float`.
   - `hard_cap` dan `cost_projection` menerima input sebenar.

## Bukan blocker (pembaikan pilihan, sebelum `manifest` jika mahu)

- **N1. `np.mean`, bukan `statistics.fmean`** (`g4_0_core.py:158`). Teks §3.2 menyebut `statistics.fmean`. Bezanya ≈ 1e-16 relatif dan tidak material, tetapi ia penyimpangan teks. Pembaikan: `import statistics; mean = statistics.fmean(step_seconds)`.
- **N2. Saat job yang berjaya dalam pusingan gagal masuk `billed_s`, bukan `lost_s`** (`modal_g4_0a.py:228`). §3.2 menyebut "Saat pusingan gagal masuk `lost_s`". Kos S tidak berubah kerana S menjumlahkan kedua-duanya, dan `step_s` sudah betul. Hanya semantik rekod berbeza. Pembaikan: dalam cabang `bad`, tambah saat job yang berjaya ke `lost_s`. Jika tidak, catat tafsiran ini dalam nota baharu selepas 50c.
- **N3. Penanda jeda `hard_cap` mempunyai `projection: None`** (`:302`), sedangkan §3.5 menyenaraikan "unjuran". Pembaikan: simpan `proj` terakhir (setiap (seed, t)) dan hantar ke `write_paused`.
- **N4. `round_worst(WIN_PER_JOB)` dalam `write_paused`** (`:205`). Nilainya betul hanya kerana bilangan job (4) sama dengan window setiap job (4). Gunakan `len(groups)` atau pemalar `N_JOBS = 4`.
- **N5. Jurang ujian.** Ujian unit belum meliputi:
  - had keras sebelum attempt 1 dan semasa resume (disahkan oleh harness, bukan oleh `tests/`);
  - `hybrid()` yang enggan berjalan apabila penanda wujud;
  - `final --abandon-paused`;
  - `StreamTerminatedError` dan `AttributeError` yang dinaikkan oleh iterator pada `control` (hanya `ValueError` diuji; laluan kodnya sama).

  §5 menyenaraikan "had keras sebelum … attempt 1 … dan resume" sebagai ujian negatif, jadi ini jurang yang patut ditutup jika masih ada masa.
- **N6. Kegagalan infra deterministik membakar bajet.** Contohnya `OSError` jauh yang deterministik (`FileNotFoundError`), `ImageBuildError` (`RemoteError`), atau sesi app ephemeral yang mati. Setiap proses menghantar 6 kali (0.063 USD perakaunan setiap hantaran) dan keluar dalam keadaan boleh disambung. Resume berulang berakhir pada had keras dan `g4_0_invalid`. Ini selaras dengan teks beku (§3.4(a)/(b)/(d)), tetapi ia boleh menghabiskan ≈ 27 pusingan toleransi. Semak mesej `INFRA` sebelum setiap resume.
- **N7. Kesamaan hash merentas bekas** (resume §3.4(e) dan pengikatan smoke ↔ traj t = 0) bergantung pada determinisme JAX CPU merentas jenis CPU Modal. Risiko ini sudah ada sebelum komit ini. Jika ia gagal, run ditutup sebagai `code_error`/`smoke_mismatch` → `g4_0_invalid` (fail-closed, bukan jawapan salah).
- **N8. `final` memanggil `manifest()` sebelum menyemak `--abandon-paused`** (`run_g4_0a.py:439-440`). Jika fail `HASHED` diubah selepas `manifest`, `invalid` tidak boleh direkod sehingga fail itu dipulihkan. Ini juga sedia ada dan fail-closed.
- **N9. Asimetri pengelasan.** `RemoteError` atau bekas OOM dalam `control` menjadi `invalid` (50b), sedangkan dalam hibrid ia menjadi infra (50c). Ini mengikut teks beku. Laporkan sahaja.

## Satu tindakan seterusnya

Kod sedia untuk `manifest` run 2. Sebelum `manifest`, buat pembaikan kecil N1 dan N5 (`statistics.fmean`, serta ujian unit had keras pada attempt 1/resume dan penolakan apabila penanda wujud) dalam satu komit, kemudian jalankan semula 49+ ujian. Jika pengguna memilih untuk tidak menyentuh kod lagi, teruskan ke `manifest` dengan `--project-prior-usd` yang disahkan daripada papan pemuka Modal.
