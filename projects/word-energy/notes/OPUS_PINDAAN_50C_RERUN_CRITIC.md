# Kritik Opus: Draf Pindaan 50c, pradaftar semula G4-0 (run 2)

Tarikh: 5 Disember 2026. Pengkritik: Opus (subagent). Skop: `notes/PINDAAN_50C_PRADAFTAR_SEMULA_DRAF.md`, dengan latar `notes/OPUS_PINDAAN_50C_CRITIC.md`, Pindaan 50a/50b dan nota 50a.1 (`notes/SENSE_MECHANISM_GATE_PROTOCOL.md` baris 3979–4173), `scripts/g4_0_core.py`, `scripts/modal_g4_0a.py`, `scripts/run_g4_0a.py`, `word_energy/tracking.py`, log Modal lama dalam projek, dan `.p48_rows.json.gz` (medan masa sahaja).

**Skor: 6/10.** Pilihan pradaftar semula adalah betul dan paling bersih. Semakan had keras sebelum *setiap* penghantaran menutup lubang B2 kritik lama. Teks run 1 jujur. Tetapi tiga perkara akan menyebabkan run 2 berakhir `g4_0_invalid` atas sebab bukan saintifik, dengan kebarangkalian yang tinggi: (B1) ralat rangkaian yang sudah berlaku dalam projek ini dikelaskan sebagai ralat kod; (B2) setiap pusingan gagal dicaj USD 0.379, jadi run hanya tahan 0–3 kegagalan; (B3) peraturan p90 × 1.25 pada 20 rekod boleh menghentikan run yang sebenarnya boleh siap, sedangkan masa langkah hangat masih tidak diketahui (antara 44 s dan 82 s). Ketiga-tiganya boleh dibaiki dengan teks dan kod kecil sebelum pembekuan.

**Apa yang tidak dibuat:** tiada run Modal atau cloud, tiada stage G4-0, tiada fail sedia ada diubah, tiada commit. SemCor, holdout, PW-EVAL dan `eval_*` tidak dibuka. `final` tidak dijalankan; laluannya disemak dengan membaca kod.

**Medan yang dibaca daripada `.g4_0a/`:** `manifest.json` (`hashes`, `spec_sha256`, `status`, `project_prior_usd`, `git_commit`, `git_dirty` (kosong atau tidak), `rate_upper`, `mc`); `smoke.json` (`status`, `billed_s`, `cost_upper_usd`, `step_seconds`, `over_cost_limit`, `jobs[*]` masa); `hybrid_state.pkl` (`t`, `stop`, `billed_s`, `lost_s`, `step_s`, `inflight`, `code_error`, `smoke_cost`, `project_prior`, dan `(seed, t, attempt)` setiap baris); log `*.log` dan masa fail. Medan `action`, `reads`, `trace`, `sha`, `seed[...]`, `hashes` smoke, `dp`/`parity` (selain log kemajuan) dan fail `traj_*/*.npz` tidak dibaca. Daripada `.p48_rows.json.gz` hanya `seed`, `t` dan `seconds` digunakan.

**Fail baharu (tidak dikomit):** `theory/P50cRerun.lean` (SHA-256 `54f524f9b1c8645a0e78be7615eb27ebda9e51e14ada6fe4da827854f1da9182`). Skrip baca sahaja berada dalam scratchpad sesi, bukan dalam projek.

---

## Fakta yang diukur [Ukur]

**Run 1 (masa dan kos):**
- Smoke: `billed_s` 151.2, kos had atas USD 0.00796, `step_seconds` 43.98. Setiap job: `plain_s` 21.0 / 27.4 / 28.5 / 30.4; `cached_s` 8.2 / 11.5 / 11.8 / 12.4. Nisbah plain/cached setiap job hampir tetap: 2.56 / 2.37 / 2.41 / 2.46.
- Hibrid: `step_s = [82.0]`, `lost_s = 0`, `inflight = 0`, `code_error = None`, satu baris `(17, 0, 0)`. Log: `PAUSED_COST {'projection_usd': 4.9109, 'project_usd': 9.9809}`.
- Kos run 1 = 0.00796 + 82.0 × 5.262×10⁻⁵ = USD 0.0123.
- Masa dinding (daripada masa fail): `dp` 11:33–11:46 (13 min); `parity` 15:05–15:41 (**36 min**, bukan ≈ 2 jam); smoke 2 min; klasik tiga seed berturutan 19:16–20:08 (**53 min**, ≈ 17.6 min setiap seed; bukan ≈ 40 min); sesi hibrid 98 s termasuk permulaan app, setup dan langkah (17, 0).
- `.g4_0a/` bersaiz 488 MB dan tidak di-ignore oleh git (`?? projects/word-energy/.g4_0a/`).

**Keadaan untuk penutupan run 1:** saya mengira semula semakan `run_g4_0a.manifest()` tanpa mengimport modul yang di-hash. Kesemua 77 fail dalam `manifest['hashes']` sama hash, `spec_sha` sama, `status = 'ok'`, `project_prior_usd = 5.07`, `git_commit = 6525bea`, dan `git_dirty` tidak kosong semasa `manifest` (fail tracked lain diubah; ia tidak di-hash). Tiada tajuk `## ` selepas bahagian 50b dalam protokol sekarang. Eksperimen MLflow `word-energy-sense-mechanism-gate` wujud (id 36, artifact location tetap), dan belum ada run `g4-0a%`.

**Ralat Modal dalam projek ini (log lama):**

| Log | Ralat klien | Bagaimana `classify()` beku melabelnya |
|---|---|---|
| `.p48_log.txt` (1 Dis) | `AttributeError: 'Connection' object has no attribute '_transport'` pada langkah 0, 1, 2 dan 26 (4 kali dalam ≈ 27 langkah); 1,026 baris "SSL connection is closed"; satu preemption bekas | `invalid` → `code_error` |
| `.p48_log_attempt2_network_ssl_closed.txt` | `AttributeError ... '_transport'` (run mati) | `invalid` |
| `.g2_log_attempt1_connection_lost.txt` | `grpclib StreamTerminatedError: Connection lost`, kemudian `CancelledError` | `invalid` (`CancelledError` ialah `BaseException`, jadi ia terlepas `except Exception`; itu laluan klien mati yang boleh disambung) |
| `.p38_log_attempt1_laptop_off.txt` | `modal.exception.ConnectionError` (getaddrinfo) | `infra` (betul) |
| `.g3_log.txt` | 2 preemption, heartbeat `ConnectionError('Deadline exceeded')` | tiada exception klien |

MRO dalam `.venv` (Modal 1.6.4): `grpclib.exceptions.StreamTerminatedError`, `GRPCError` dan `ProtocolError` mewarisi `Exception` sahaja, bukan `OSError`. `modal_p48.py:156-161` memakai corak `starmap(..., return_exceptions=True)` dalam `try` yang sama dengan `send_step`. Jadi ralat-ralat di atas **dinaikkan oleh iterator `starmap` di klien**, bukan dipulangkan sebagai hasil job. P48 mencuba semula dan berjaya meneruskan, jadi ralat itu sementara (gangguan rangkaian), bukan ralat kod.

**Masa P48 (Modal, tanpa cache ladder, 48 posterior setiap (seed, t)):** jumlah `seconds` setiap (seed, t):
- sesi 1 (t 0–6, n = 21): p50 104.3, p90 127.5, maks 137.1;
- sesi 2 (t 7–26, n = 60): p50 88.3, p90 116.6, min 72.0, maks 134.3.
- p90/p50 = 1.22–1.32. Langkah perlahan berkelompok dalam masa: t = 17, 18, 25 dan 26 perlahan bagi ketiga-tiga seed.
- (t ≥ 27 ialah sambungan lokal P48c dan tidak digunakan.)

---

## Semakan Lean [Lean]

Fail `theory/P50cRerun.lean`. Toolchain Lean 4.36.0, Mathlib `fc4f59e5` (pin projek). Arahan `lake env lean P50cRerun.lean` dalam `theory/`: exit 0. Setiap teorem hanya bergantung pada `propext`, `Classical.choice` dan `Quot.sound`. Tiada `sorry`.

Model: satu stage ialah senarai pusingan. Setiap pusingan berkos 0 ≤ c ≤ w, dan dihantar hanya jika s + w + r ≤ cap. Pusingan yang tidak kembali dicaj tepat w.

- `all_checked_bound`: belanja akhir ≤ max(s₀, cap − r). `good_take`: setiap prefix sah, jadi had kekal walaupun run berhenti di mana-mana (jeda, klien mati, ralat kod).
- `g4_0_total`, `frozen_total`: smoke 0.00796, kemudian hibrid (W, 0.05, 4.0), kemudian `control` (4 × 230 × rate, 0, 4.0) → jumlah ≤ **4.0**. Dengan P = 5.09, projek ≤ **9.09 ≤ 9.50**. Pusingan `control` pertama sentiasa muat, kerana 0.0484 ≤ 0.05.
- `frozen_rates`: `RATE_UPPER` = 5.262×10⁻⁵. W(1,800 s) = 0.378864. W(300 s) = 0.063144. Satu pusingan `control` = 0.0484104. Satu cubaan smoke = 0.094716.
- `unrecorded_smoke_hole`: satu cubaan smoke yang mati tanpa rekod (0.0947, tidak masuk mana-mana S), ditambah hibrid pada hadnya dan satu pusingan `control`, sudah melebihi 4.0.
- `tolerance_1800` / `tolerance_300`: syarat cukup supaya run boleh siap, iaitu smoke + 900·m·rate + 0.05 + (k + 1)·W ≤ 4.0, dengan m = purata saat setiap (seed, t) dan k = bilangan pusingan gagal:

  | m | W = 1,800 s | W = 300 s |
  |---|---|---|
  | 44 s | k ≤ 3 | k ≤ 28 |
  | 70 s | **k = 0** | k ≤ 8 |

- `completable_mean`: tanpa sebarang kegagalan, purata maksimum yang masih boleh siap di bawah had keras ialah 75.2 s (W 1,800) dan 81.9 s (W 300).
- `draft_switch`: peraturan draf §3.2 pada 20 rekod (880 berbaki) mempunyai titik pulang modal p90 di antara **66.6 s dan 67.4 s** bagi S₂₀ ∈ [0.0543, 0.0943].
- `p90_twenty`: p90 numpy bagi 20 nilai ialah x₁₇ + 0.1(x₁₈ − x₁₇). Dua rekod 82 s memberi p90 = 47.8; tiga rekod memberi 82.
- `mean_switch`: peraturan yang dicadangkan (min × 1.10) mempunyai titik pulang modal ≈ **76 s** (75.5 lulus, 77 gagal).
- `recommended_numbers`: R = 0.15 ≥ 3 pusingan `control`. Dengan W 300 dan R 0.15, purata yang boleh siap ialah ≤ 79.7 s pada had 4.0, dan ≤ 86.1 s pada had 4.3. Projek 5.09 + 0.03 + 4.3 = 9.42 ≤ 9.50.

Lean hanya menyemak aritmetik model ini. Ia tidak membuktikan bahawa kod Python yang akan ditulis menyemak setiap penghantaran, bahawa Modal membilkan ≤ saat dalam fungsi × `RATE_UPPER`, atau mana-mana angka masa.

---

## Jawapan kepada lima soalan

### (1) Adakah had keras menjamin belanja ≤ 4.0 dan projek ≤ 9.50 merentas semua laluan?

**Ya, bagi semua laluan yang mempunyai rekod kos, jika kod melaksanakan §3.1 tepat seperti ditulis.** [Lean `all_checked_bound`, `frozen_total`] Semakan laluan [Inferens, bacaan kod]:

| Laluan | Disemak? | Kos maksimum pusingan |
|---|---|---|
| Hibrid attempt 0 | Ya, §3.1 (baharu) | W |
| Hibrid attempt 1 | Ya, §3.1 (baharu; dahulu lubang B2) | W |
| Hantar semula dalam `send_step` | Ya (`resend_over_cap`, sama dengan W + R) | W |
| Klien mati semasa job keluar | `inflight × timeout` dicaj semasa resume, dan pusingan itu sudah disemak sebelum dihantar | W |
| Resume | Pusingan seterusnya disemak dengan S yang sudah termasuk caj itu | W |
| Preemption Modal | Input dijalankan semula oleh Modal; masa cubaan yang dipreempt **tidak** masuk `seconds` | Di luar model; dilindungi oleh margin 3× `RATE_UPPER` [Inferens] |
| `control` | Ya, `control_loop` (s + 0.0484 ≤ 4.0, tanpa rizab) | 0.0484 |
| **Smoke** | **Tidak.** `starmap` tanpa `return_exceptions`; smoke yang mati tidak menulis rekod, boleh dijalankan semula, dan kosnya tiada dalam S | ≤ 0.0947 setiap cubaan [Lean `unrecorded_smoke_hole`] |

**Aritmetik draf:**
- W = 0.379: betul.
- "Maksimum ≈ 4.4 di bawah pengawal projek": betul (9.50 − 5.09 = 4.41).
- P = 5.07 + 0.0123 = 5.0823. Nilai 5.09 diterima jika ditulis sebagai "dibundar ke atas". Kos probe masa (jika dijalankan) mesti ditambah.
- Pengawal projek tidak pernah mengikat sebelum had 4.0 apabila P = 5.09. Itu bukan kesilapan, tetapi ia patut dinyatakan.
- R = 0.05 hanya meliputi **satu** pusingan `control`. Jika hibrid tamat dekat 3.95, satu gangguan infra dalam `control` akan memberi `paused_cost`, iaitu `g4_0_invalid` (bukan blocker; lihat N2).

### (2) 20 rekod, p90, titik pulang modal dan kebarangkalian run 2 berhenti lagi

**Titik pulang modal draf ialah 66.6–67.4 s** [Lean `draft_switch`]. Draf menulis ≲ 67: betul.

**"Masa langkah hangat belum diukur": separuh betul.** [Inferens]
- Smoke `cached` (44 s) dan langkah hibrid (17, 0) (82 s) menjalankan **pengiraan yang sama**: kunci, window dan θ sama, dan hash sama.
- Bezanya hanya keadaan proses dan hos. Smoke `cached` berjalan selepas `plain` memanaskan import dan JIT dalam proses yang sama, jadi 44 s ialah ukuran hangat yang sebenar. Tetapi ia hanya satu sampel, pada hos sesi smoke.
- Nisbah plain/cached yang hampir tetap (2.37–2.56) menunjukkan bahawa overhead sejuk tetap bagi setiap job adalah kecil. Jika begitu, sebahagian daripada jurang 44 s → 82 s mungkin datang daripada kelajuan hos, bukan permulaan sejuk.
- P48 menunjukkan kelajuan hos berbeza mengikut sesi (p50 104 berbanding 88, ≈ 15%) dan ekor p90/p50 ≈ 1.22–1.32 [Ukur].
- Jadi masa hangat sebenar berada dalam julat **44–82 s**, dan titik pulang modal 67 s terletak di tengah julat itu.

**Senario pada titik tukar n = 20** [Inferens; formula disemak oleh Lean]:

| Median hangat | p90 (×1.25–1.3, P48) | Draf (p90 × 1.25) | Cadangan (min × 1.10, titik pulang ≈ 76) | Siap di bawah had keras 4.0? (W 300, R 0.15: ≤ 79.7) |
|---|---|---|---|---|
| 44 s | 55–57 | lulus (≈ 3.3) | lulus | ya (≈ 2.1 + kegagalan) |
| 55 s | 69–72 | **jeda** | lulus | ya (≈ 2.6) |
| 65 s | 81–85 | **jeda** | lulus | ya (≈ 3.1) |
| 82 s | ≈ 100 | jeda | jeda | **tidak**; perlu had ≈ 4.3 (≤ 86.1 s) |

- Kebarangkalian draf berhenti pada rekod ke-20 ialah **anggaran kasar 25–50%** [Inferens]. Ia tidak boleh diabaikan, dan `paused_cost` adalah muktamad.
- Kos kegagalan itu kecil (≈ USD 0.06–0.10). Tetapi kerja yang hilang besar: parity, klasik dan kitaran kelulusan.
- **Retry hampir tidak menjejaskan p90.** Penjaga langkah P48 tidak pernah tercetus dalam 14,400 bacaan (50a §4) [Ukur, teks spec].
- **Rekod sejuk:** setiap sesi `modal run` baharu menambah sekurang-kurangnya satu rekod sejuk. Resume juga mengulang (seed, t) bagi seed yang sudah siap pada t semasa, jadi entri berganda. Di bawah p90, dua resume sebelum rekod ke-20 sudah cukup untuk menghasilkan ≥ 3 rekod perlahan, lalu jeda. Di bawah peraturan min, kesannya kecil.

**Adakah reka bentuk patut diubah sekarang? Ya.**
1. Selepas ≥ 20 entri, unjuran ialah S + **min**(`step_s`) × (seed, t) berbaki × **1.10** × `RATE_UPPER` + R.
   - Had keras sudah menjamin bajet [Lean]. Jadi tugas unjuran hanyalah meramal sama ada run *boleh siap*, dan min ialah penganggar yang betul untuk jumlah.
   - Titik pulang modal ≈ 76 s [Lean `mean_switch`], dekat dengan had keras ≈ 80 s [Lean `recommended_numbers`]. Kedua-dua pengawal kini bersetuju.
2. `STEP_TIMEOUT_S` 1,800 → **300 s** (lihat B2).
3. Had: pilih **sebelum** pembekuan.
   - (a) Jalankan **probe masa buta** (cadangan utama): ≈ 6 pusingan × 4 job pada kunci di luar G4-0, contohnya attempt ∈ {2, …, 7} pada (seed, t = 0). Fungsi remote membuang trace dan memulangkan `seconds` sahaja, jadi tiada maklumat Rule A. Kos ≈ USD 0.02–0.03 had atas. Perlu kelulusan Modal sendiri. Jika median hangat ≤ 65 s, kekalkan 4.0. Jika tidak, naikkan had (≤ 4.3).
   - (b) Tanpa probe, pra-komit had **4.3** (projek 9.42 ≤ 9.50; siling Modal pengguna USD 10 tidak dilanggar).

### (3) Kunci sama, penutupan run 1, penamaan semula state

**Kunci sama: betul dan wajar.** Kunci hibrid `[501, 4, seed, t, posterior, attempt]` dan kunci klasik `[501, 2/3/5, …]` adalah deterministik. Run 2 ialah ulangan tepat bagi sambungan run 1 yang tidak pernah dilihat. Tiada cabutan semula, dan satu `update` yang sudah dilihat ialah ≈ 1 bit (seperti dinilai dalam kritik lama). Cadangan laporan (bukan gate):
- banding `smoke.json['hashes']` run 2 dengan `.g4_0a_run1/smoke.json['hashes']` (hash sahaja);
- secara pilihan, banding bait array `traj_*/*.npz` (tanpa `manifest_sha`) tanpa memaparkan nilainya.

**`final --abandon-paused` dengan kod semasa [Ukur untuk prasyarat; Inferens untuk laluan kod]:**
1. `man['status'] == 'ok'`, jadi `manifest()` dipanggil. Semakan itu **lulus sekarang**: 77/77 hash sama dan `spec_sha` sama [Ukur].
2. `paused = 'traj' not in rec and hybrid_state.pkl wujud` = True. Dengan `--abandon-paused`, verdict = **`g4_0_invalid`** tanpa memanggil `decide_g4_0` (`run_g4_0a.py:446-451`).
3. MLflow: eksperimen 36, run `g4-0a-calibration`, tag `verdict=g4_0_invalid`, `RunContract` sah (12 argumen sepadan dengan medan). Semua `*.json` (manifest, dp, parity, smoke) dan `hybrid_state.pkl` dilog.
4. `final.json` ditulis **selepas** run MLflow, dengan `abandoned=True`.

Catatan:
- **Tiada ujian yang meliputi `stage_final`.** Ini kali pertama laluan itu dijalankan. Jika ia gagal selepas run MLflow dibuka, ulangan akan mencipta run MLflow pendua.
- **MLflow tidak menyimpan sebab penutupan.** `abandoned` hanya ada dalam `final.json`, dan `hybrid.log` (yang mengandungi `PAUSED_COST`) tidak dilog. Tambah tag dan artifak selepas itu melalui skrip kecil yang tidak di-hash (N3).
- `hybrid_state.pkl` yang dilog mengandungi `reads` bersegel bagi (17, 0, 0). Jangan buka artifak itu.
- **Tertib:** `final` mesti dijalankan sebelum `g4_0_core.py`, `run_g4_0a.py`, `modal_g4_0a.py` atau teks 50a–50b diubah. Jika tidak, `manifest()` akan gagal dan run 1 tidak boleh ditutup lagi. Menambah `## Pindaan 50c` di hujung protokol tidak mengubah `spec_sha` run 1. Tetapi tertib dalam draf (tutup dahulu) lebih selamat. Kekalkan tertib itu.

**Penamaan semula `.g4_0a/` → `.g4_0a_run1/`: betul dan perlu.** `stage_manifest` enggan berjalan jika `manifest.json` wujud, dan `STATE` ditetapkan dalam kod. Tambah langkah-langkah ini:
- (i) rekod senarai SHA-256 setiap fail dalam `.g4_0a_run1/` dan log sebagai artifak MLflow, supaya arkib dapat dibuktikan tidak diusik;
- (ii) jadikan direktori itu baca sahaja;
- (iii) tambah `.g4_0a*/` pada `.gitignore` projek, kerana 488 MB setiap run tidak patut masuk git; atau pastikan ia tidak di-`add`;
- (iv) sandaran luar peranti, mengikut AGENT.md.

### (4) Kelemahan lain yang boleh menggagalkan run 2

1. **Pengelasan ralat (B1, blocker).** Lihat jadual [Ukur]. Ini lubang dalam kod beku yang bercanggah dengan 50a §7 ("sambungan Modal putus … disambung"). Run 1 tidak terkena kerana ia hanya ada satu pusingan.
2. **Timeout 1,800 s (B2, blocker).** Job hangat ≈ 11 s dan job sejuk terburuk yang pernah diukur ≈ 39 s (P48 `p90_job_s`), jadi timeout itu 46–160× lebih besar daripada masa sebenar. Setiap pusingan yang gagal (klien mati, rangkaian, timeout) dicaj USD 0.379. Pada median 70 s, satu kegagalan sudah cukup untuk run gagal siap [Lean `tolerance_1800`]. Dengan 300 s, toleransi ialah 8–28 kegagalan [Lean `tolerance_300`]. Pada 300 s, margin masih ≥ 7.7× job terburuk yang diukur. Jika timeout berlaku, job dihantar semula dengan kunci sama dan tiada output pernah diterima.
3. **Masa dinding.** Kod menghantar (seed, t) satu demi satu (4 job), jadi masa dinding ≈ 900 × (job maksimum 12–20 s + 2–4 s klien) ≈ **4–6 jam** [Inferens]. Anggaran 50a §9 "1–2 jam" mengandaikan 12 bekas serentak. Laptop yang tidur atau Wi-Fi yang putus akan berlaku dalam tempoh ini; log projek merekod sekurang-kurangnya empat run Modal yang terganggu oleh rangkaian atau klien (G2 attempt 1, P38 attempt 1, P48 attempt 2, P48 utama), ditambah preemption dalam G3 dan P48 [Ukur, log]. Gunakan keep-awake, kuasa AC dan rangkaian berwayar jika boleh. Tulis anggaran masa dinding dalam §6.
4. **Smoke tanpa perakaunan kegagalan** (N1).
5. **`spec_sha`.** Kod mesti meliputi `## Pindaan 50a:` hingga `\n## ` pertama selepas `## Pindaan 50c:`, dan gagal jika tajuk 50c tiada. **Selepas `manifest` run 2, jangan tambah `###` di dalam 50a–50c.** Jika ditambah, `manifest()` gagal dalam setiap stage, termasuk `final`, dan run 2 tidak boleh ditutup. Nota pelaksanaan baharu mesti berada di bawah tajuk `## ` baharu.
6. **`HASHED`.** Jika logik had keras diletakkan dalam modul baharu, modul itu mesti ditambah. Komit kod 50c sebelum `manifest`, supaya `git_dirty` bagi fail yang berkaitan kosong. Dalam run 1, `git_dirty` tidak kosong.
7. **Rekod `once`.** Penanda jeda hibrid baharu (contohnya `.g4_0a/hybrid_paused.json`) mesti:
   - ditulis secara atomik;
   - menyebabkan `hybrid` enggan berjalan selagi penanda itu wujud;
   - dikesan oleh `final`.

   Glob `*.json` dalam `final` akan melognya ke MLflow secara automatik. Laluan "cost cap reached during resends" (kini `SystemExit` biasa yang boleh disambung) mesti menulis penanda yang sama.
8. **`RATE_UPPER` sebagai had atas.** Nilainya 3× harga asas. Nota Terra menyebut 3× sebagai pengganda *non-preemptible*. Kerana fungsi ini terbukti preemptible (preemption dalam P48 dan G3), bil sepatutnya pada kadar asas, dan 3× menjadi margin untuk masa boot, masa terbiar dalam `scaledown_window` dan cubaan yang dipreempt [Inferens]. Semak invois Modal selepas run.
9. **Hash oracle remote berbanding hos (> 10⁻¹⁰ → `code_error`)** dan **hash resume**: risikonya rendah dan sudah diukur sekali (17, 0). Kekalkan.

### (5) Adakah draf cukup untuk dibekukan?

**Belum.** B1–B3 mesti dimasukkan dahulu, dan pengguna mesti memilih had (probe masa buta, atau 4.3 tanpa probe). Selepas itu, draf dengan teks pengganti di bawah sudah memadai untuk dibekukan, diikuti satu semakan kod Opus seperti dirancang.

---

## Blocker berbanding bukan blocker

**Blocker:**
- **B1.** Gangguan sambungan klien (`StreamTerminatedError`, `GRPCError`, `AttributeError '_transport'`) kini menjadi `code_error` → `g4_0_invalid`. `AttributeError` ini sudah berlaku 5 kali dalam P48 (4 dalam log utama, 1 dalam attempt 2), dan `StreamTerminatedError` sekali dalam G2 [Ukur].
- **B2.** `STEP_TIMEOUT_S = 1800` menjadikan W = 0.379. Run hanya tahan k ≤ 3 kegagalan (median 44 s) atau k = 0 (median 70 s) [Lean]. Tukar kepada 300 s.
- **B3.** Peraturan p90 × 1.25 pada n = 20, dengan masa hangat yang tidak diketahui (44–82 s) dan jeda yang muktamad, mempunyai risiko besar menghentikan run yang boleh siap. Gantikan dengan min × 1.10, dan pilih had berdasarkan probe masa buta, atau 4.3.

**Bukan blocker:**
- **N1.** Setiap cubaan smoke yang mati tanpa rekod dicaj USD 0.095 ke dalam P dan dicatat [Lean `unrecorded_smoke_hole`].
- **N2.** R = 0.15 (3 pusingan `control`) [Lean `recommended_numbers`].
- **N3.** Selepas `final` run 1, tambah tag MLflow `close_reason=paused_cost_projection` dan `superseded_by=Pindaan 50c`; log `hybrid.log`, `smoke.log` dan senarai SHA arkib; lakukan sandaran dan `.gitignore`.
- **N4.** Kiraan `n` ialah kiraan entri `step_s`. Resume menambah entri berganda dan sejuk. Nyatakan ini dalam teks.
- **N5.** Pembetulan masa dalam §6: `parity` 36 min, klasik 53 min, hibrid 4–6 jam dinding. USD 2.6 ialah unjuran dengan ×1.25; belanja jangkaan pada 44 s ≈ USD 2.1.
- **N6.** Pembetulan perkataan §4: "Sekurang-kurangnya dua rekod 82 s … p90 ≈ 48 s" sepatutnya "**Tepat** dua". "Paling banyak dua" juga betul jika rekod lain ≤ 44 s.
- **N7.** P = 5.0823, dibundar ke atas kepada 5.09, ditambah kos probe. Semak dengan papan pemuka Modal sebelum `manifest`.
- **N8.** Laporan kebolehulangan: hash smoke run 2 berbanding run 1 (hash sahaja).

---

## Teks pengganti konkrit

**§1, ayat penutupan.** Gantikan dengan:

> **Penutupan (sebelum sebarang fail yang di-hash atau teks 50a–50b diubah; memerlukan kelulusan pengguna):** (1) `.venv/Scripts/python scripts/run_g4_0a.py final --abandon-paused` → `g4_0_invalid`; semakan `manifest()` lulus pada 5 Disember (77/77 hash, `spec_sha` sama). (2) Tag MLflow pada run itu: `close_reason=paused_cost_projection`, `superseded_by=Pindaan 50c`; log `hybrid.log`, `smoke.log` dan senarai SHA-256 setiap fail `.g4_0a/`. Artifak `hybrid_state.pkl` mengandungi bacaan bersegel dan tidak dibuka. (3) `.g4_0a/` → `.g4_0a_run1/`, baca sahaja, tidak dikomit, disandarkan. `project_prior_usd` run 2 = 5.07 + 0.0123 (run 1) + kos probe masa jika ada, dibundar ke atas.

**§3.** Gantikan seluruhnya dengan:

> ## 3. Pengawal kos dan gangguan (menggantikan 50a §7 pengawal kos hibrid dan nota 50a.1 "hantar semula hibrid")
>
> Notasi: S = `smoke_cost` + `RATE_UPPER` × (`billed_s` + `lost_s`) run 2 (sama dengan `spent` dalam kod). `STEP_TIMEOUT_S` = **300 s**. W = 4 × 300 × `RATE_UPPER` = USD 0.0631. R = **0.15** (tiga pusingan `control`). P = `project_prior_usd`. Had: H = 4.0 [atau nilai yang dipilih pengguna ≤ 4.3 sebelum pembekuan], dan 9.50 (projek).
>
> 1. **Had keras, sebelum setiap penghantaran pusingan** (attempt 0, attempt 1, setiap hantar semula, dan pusingan pertama selepas resume): jika S + W + R > H atau P + S + W + R > 9.50, tulis penanda jeda dan berhenti. Akibatnya, belanja hibrid ≤ H − R dan G4-0 ≤ H [Lean `P50cRerun.all_checked_bound`, `frozen_total`].
> 2. **Unjuran, sebelum setiap (seed, t), hanya apabila `step_s` mempunyai ≥ 20 entri** (entri, termasuk entri berganda dan sejuk selepas resume): S + min(`step_s`) × (seed, t) berbaki × 1.10 × `RATE_UPPER` + R, terhadap H dan 9.50. Sebelum 20 entri, hanya had keras berkuat kuasa (unjuran smoke 50a §9 tidak dipakai).
> 3. **Jeda (1 atau 2) adalah muktamad:** `final --abandon-paused` → `g4_0_invalid`. Tiada kenaikan had di tengah run. Peraturan jeda `control` 50b kekal.
> 4. **Gangguan:**
>    - (a) Exception yang dinaikkan oleh iterator `starmap` sendiri (bukan objek dalam senarai hasil) dan jenisnya dalam {`modal.exception.ConnectionError`, `InternalFailure`, `OSError`, `grpclib.exceptions.StreamTerminatedError`, `grpclib.exceptions.GRPCError`, `asyncio.TimeoutError`, `AttributeError` yang mesejnya mengandungi `_transport`}: gangguan infrastruktur. Semua job pusingan itu dicaj `STEP_TIMEOUT_S`, kemudian dihantar semula dengan kunci sama selepas semakan 1.
>    - (b) Objek exception dalam senarai hasil: `FunctionTimeoutError`, `modal.exception.ConnectionError`, `InternalFailure` atau `OSError` ialah gangguan infrastruktur, dengan layanan yang sama. Selainnya ialah ralat kod → `code_error` → `g4_0_invalid`.
>    - (c) Exception lain yang dinaikkan di klien → `code_error`.
>    - (d) Selepas 5 hantar semula berturut-turut, state disimpan dan proses keluar; run boleh disambung.
>    - (e) `KeyboardInterrupt`/`CancelledError` atau laptop mati: `inflight` dicaj semasa resume (laluan sedia ada).
>    - (f) Ujian negatif bagi setiap jenis.
> 5. **Smoke:** setiap cubaan smoke yang tidak menulis rekod dicatat dalam log projek dan dicaj USD 0.095 ke dalam P sebelum `manifest` run 2 atau sebelum hibrid.
> 6. **Penanda jeda** `.g4_0a/hybrid_paused.json` (atomik): S, W, R, H, n entri, min, p90, unjuran, peraturan yang mencetuskan jeda, dan `(seed, t, attempt)` pusingan seterusnya. Tiada medan hasil. `hybrid` enggan berjalan jika penanda wujud. `final` menganggapnya jeda (glob `*.json` melognya).

**§4.** Gantikan butir kedua hingga keempat dengan:

> - Masa hangat setiap (seed, t) berada antara 44 s (smoke `cached`, proses yang sama) dan 82 s (langkah pertama run 1, proses baharu). Kedua-duanya adalah pengiraan yang sama pada hash yang sama. P48 menunjukkan p90/p50 ≈ 1.22–1.32 dan perbezaan hos antara sesi ≈ 15%.
> - Peraturan min × 1.10 berhenti pada n = 20 hanya jika min > ≈ 76 s [Lean `mean_switch`]. Had keras membenarkan run siap jika min ≤ 79.7 s (H = 4.0) atau ≤ 86.1 s (H = 4.3), tanpa kegagalan [Lean `recommended_numbers`]. Setiap pusingan gagal menolak ≈ 1.3 s daripada margin purata itu.
> - [Jika probe masa buta dijalankan:] probe ≈ 6 pusingan × 4 job pada kunci `[501, 4, s, 0, posterior, a]` dengan a ∈ {2…7} (di luar ruang G4-0, kerana attempt ∈ {0, 1}). Fungsi remote membuang trace dan memulangkan `seconds` sahaja. Kos ≈ USD 0.03 had atas. H dipilih daripada median hangat: ≤ 65 s → 4.0; > 65 s → 4.3. Keputusan ini dibuat sebelum pembekuan.

**§6.** Gantikan anggaran masa dengan:

> `dp` ≈ 15 min; `parity` ≈ 40 min (diukur 36 min); klasik ≈ 55 min berturutan (diukur 53 min); hibrid ≈ USD 2.1–3.3 jangkaan (44–70 s), masa dinding ≈ 4–6 jam (900 pusingan berturutan); laptop mesti berjaga, berkuasa AC dan pada rangkaian stabil.

**§5.** Tambah:

> - `modal_g4_0a.STEP_TIMEOUT_S = 300`; `g4_0_core.CONTROL_RESERVE = .15`; `cost_projection` (min × 1.10, n ≥ 20); `classify` dipecah kepada laluan "dinaikkan oleh iterator" dan "dipulangkan dalam senarai", dengan senarai jenis §3.4.
> - `spec_sha` meliputi `## Pindaan 50a:` hingga `\n## ` pertama selepas `## Pindaan 50c:`, dan gagal jika 50c tiada. Selepas `manifest`, tiada `###` ditambah di dalam 50a–50c.
> - Ujian: had keras sebelum attempt 0, attempt 1, hantar semula dan resume; jeda muktamad; `StreamTerminatedError` dan `AttributeError('_transport')` yang dinaikkan → infra; `AttributeError` lain atau `ValueError` yang dipulangkan → `code_error`; ≥ 20 entri bertukar mod tepat pada entri ke-20; semakan W = 0.0631.

---

## Satu tindakan seterusnya

Semak draf menjadi 50c v2 dengan B1–B3 dan N1–N8 (teks pengganti di atas). Kemudian minta pengguna membuat satu keputusan sebelum pembekuan: **probe masa buta (≈ USD 0.03, perlu kelulusan Modal) atau pra-komit H = 4.3 tanpa probe.** Penutupan run 1 (`final --abandon-paused`, dengan kelulusan pengguna) boleh dilakukan bila-bila masa sebelum kod 50c disentuh. Tiada run lain sebelum itu.
