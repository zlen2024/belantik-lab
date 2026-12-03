# Semakan kod G4-0, pusingan 2

Pengkritik: Opus (bebas). Tarikh: 4 Disember 2026. Commit `e8e58f5`, iaitu diff `aed3582..e8e58f5`.
Skop: pembaikan pusingan 1 (B1–B4, N1–N6) dan nota pelaksanaan 50a.1. Saya juga mencari bug baharu dalam `send_step`, resume dengan `S['prior']`, `final`, L4b, DP/parity cermin dan liputan ID dalam `decide`.
Had yang dipatuhi: tiada stage sebenar, tiada Modal, tiada pensampelan dengan kunci `[501, …]` pada data G4 sebenar, tiada suntingan repo dan tiada commit. Probe L4b menggunakan ruang nama lain, `[777, 8, idx]`.

Tag: **[Ukur]** = saya jalankan atau baca sendiri; **[Inferens]** = taakulan.

## Ringkasan

- **Skor: 8.5/10** (pusingan 1: 7/10). Keempat-empat blocker lama dibaiki dengan betul, dan pembaikannya diukur.
- **Belum sedia untuk `manifest`.** Tinggal satu blocker kod (R2-B1) dan satu keputusan pengguna (R2-B2). Kedua-duanya kecil. Selepas itu kod sedia.

## Apa yang saya jalankan [Ukur]

- `unittest` untuk tiga fail ujian: **43/43 lulus** (66 s).
- Harness hibrid palsu (T = 40, `step_job` palsu, jejak Bernoulli sintetik), dikemas kini untuk commit ini. Senario: run bersih, jeda lalu sambung, klien dibunuh di tengah `starmap`, `ConnectionError`, `FunctionTimeoutError`, ralat kod remote, hash `prior` diusik, dan `hybrid_reject`.
- Probe masa L4b: satu chunk sama seperti `l4b_chunk`, tetapi dengan kunci lain.
- Semakan `spec_sha()` selepas satu pindaan ditambah di hujung fail spec (pada salinan dalam memori sahaja).
- Semakan tertib verdict dalam `decide_g4_0`.

## Status pembaikan pusingan 1

| Item | Status | Bukti |
|---|---|---|
| B1 L4a/L4b | **Dibaiki** | L4a dikira dalam rekod `traj` (`l4a_report`). L4b dijalankan dalam stage `power` dengan lane `l4b` dan kunci `[501, 8, chunk]`. Ada ujian. [Ukur] |
| B2 saat hilang | **Dibaiki** | `send_step` menyimpan `inflight` sebelum setiap `starmap` dan mengenakan 1800 s bagi setiap job yang tidak pulang. [Ukur, harness] Klien dibunuh: `lost_s` = 7200 (4 × 1800), dan θ serta semua hash sama dengan run bersih. `FunctionTimeoutError` kini ditangkap. |
| B3 sisi cermin | **Dibaiki** | DP mengambil maksimum sisi r ≤ .5 dan sisi cermin. `parity` dijalankan pada kedua-dua grid. Ujian mengesahkan sisi tinggi < u_eff. |
| B4 provenance | **Dibaiki** | Kod oracle/sampler, `word_energy/**`, `run_p38b.py` dan `.p38_classical.json` ada dalam `HASHED`. `env_full` menyimpan `sources`. |
| N1 smoke | **Dibaiki** | Semakan awal kewujudan rekod. `timeout=450`. Kos > 0.10 hanya direkod. |
| N2 provenance traj | **Dibaiki** | `hybrid_rows`, hash pkl, hash 207 npz, `bias_arms` dan 207 ID klasik. `traj.json` = 1.67 MB pada T = 40, jadi ≈ 12.5 MB pada T = 300 [Inferens]. |
| N3 liputan ID | **Dibaiki, dengan bug tertib** | Lihat R2-N1. |
| N4 final | **Dibaiki** | Manifest yang gagal tetap memberi `g4_0_invalid`. MLflow dilog sebelum rekod ditulis. `--abandon-paused` memberi `g4_0_invalid`. |
| N5 tertib | **Dibaiki** | `power` memerlukan `traj` dan `control`. |
| N6 hash teks spec | **Dibaiki, tetapi skopnya terlalu luas** | Lihat R2-B1. |

Resume dan determinisme [Ukur, harness]:
- **Jeda lalu sambung:** θ akhir dan semua `trace_sha256` sama dengan run bersih.
- **Klien dibunuh lalu sambung:** sama juga.
- **`ConnectionError` dan `FunctionTimeoutError`:** dihantar semula dengan kunci yang sama, dan hasilnya sama.
- **Ralat kod remote:** `SystemExit`, dan keadaan disimpan di tengah langkah. Run semula memberi hasil yang sama.
- **Hash `prior` diusik:** ditolak dengan "resumed step does not reproduce the recorded hashes".
- **`hybrid_reject`:** berhenti dengan betul.

## Blocker

### R2-B1. `spec_sha()` menghash sehingga hujung fail, jadi setiap pindaan baharu menyekat run

- **Kod:** `run_g4_0a.py`, `spec_sha()`. Bait dihash dari `## Pindaan 50a:` hingga `\n## Pindaan 51`. Tajuk itu belum wujud, jadi hash meliputi sehingga **hujung fail**.
- **[Ukur]** Sekarang `j = -1`, jadi hash dibuat hingga EOF. Selepas `## Pindaan 50c: …` ditambah di hujung, `spec_sha()` berubah.
- **Senario gagal:** run dijeda kerana kos (`paused_cost`).
  1. 50a §7 menyatakan run hanya boleh disambung selepas pindaan yang menaikkan had kos.
  2. Pindaan itu ditambah di hujung fail spec, seperti biasa.
  3. `manifest()` kini menolak `hybrid`, `control`, `power` dan juga `final`.
  4. Akibatnya jalan sambung semula yang dibenarkan oleh spec menjadi mustahil.
  5. Perkara yang sama berlaku jika sebarang nota (contohnya nota keputusan) ditambah di hujung fail sebelum `final`.
- **Pembaikan tepat:** hentikan julat hash pada penanda tetap.
  - Pilihan 1: hash dari `## Pindaan 50a:` hingga tajuk `\n## ` yang **pertama selepas** `## Pindaan 50b:`.
  - Pilihan 2: hash hingga penanda eksplisit `<!-- END G4-0 FROZEN -->` di hujung nota 50a.1.
  - Tambah ujian: menambah teks di hujung fail tidak mengubah `spec_sha()`, tetapi mengubah satu bait dalam 50a/50b mengubahnya.
  - Pilihan tambahan: mulakan julat di `## Pindaan 50 —`, kerana §4 F1 Pindaan 50 masih berkuat kuasa.

### R2-B2. Nota 50a.1 mesti disahkan pengguna sebelum `manifest` (keputusan, bukan kod)

Nota itu berada dalam teks yang dihash. Selepas `manifest`, ia menjadi beku. Penilaian saya:

- **Tiada bahagian yang melonggarkan peraturan verdict.**
  - Sijil sisi cermin lebih ketat. Ia hanya boleh menambah `g4_0_rule_fail`, bukan membuangnya.
  - Provenance lebih ketat.
  - Kos smoke > 0.10 tidak pernah menjadi syarat `invalid` dalam teks beku. Dengan `timeout=450`, masa fungsi dihadkan kepada ≈ USD 0.095 (saat mula bekas tidak termasuk; ini sudah didedahkan).
- **Perlu keputusan jelas pengguna:**
  1. **Parameter L4b** dipilih oleh pelaksana, kerana §4 tidak menyatakannya: ρ ∈ {0, .2, .4, .55, .7, .85}, set tekanan, takrif "langkah lulus penjaga", dan L4b dijalankan dalam `power`. Ia deskriptif sahaja, tetapi ia definisi baharu.
  2. **Dasar timeout hibrid tidak ditulis dalam nota.** `send_step` menganggap `FunctionTimeoutError` sebagai gangguan infrastruktur dan menghantar semula sehingga 5 kali. Bagi `control`, pengguna memilih **satu** hantar semula sahaja (50b). Ralat kod lain menghentikan run, tetapi run boleh dimulakan semula dengan kunci yang sama. Tiada output diterima dalam kes ini, jadi tiada pemilihan keputusan [Inferens]. Namun ini dasar kos dan mesti dinyatakan dalam 50a.1 dan disahkan.

## Bukan blocker (baiki sebelum `manifest`, kosnya rendah)

**R2-N1. Tertib verdict: semakan liputan ID diletakkan selepas `controls_fail`.**
- **[Ukur]** `traj.ids = []` bersama kanari yang gagal memberi `g4_0_controls_fail`. Spec meletakkan `g4_0_invalid` dahulu.
- **Pembaikan:** pindahkan `traj_coverage_ok(...)` ke **sebelum** `if ctl['passed'] is False`, dan tambah ujian negatif untuk kes ini.

**R2-N2. Semakan kos dalam `send_step` lemah.**
- Ia hanya disemak selepas pusingan yang gagal, dengan `L_cost(S) > 4.0`.
- Nilai 4.0 ditulis terus, bukan `C.COST_CAP`.
- Had projek 9.50 tidak disemak.
- Kos kes terburuk pusingan seterusnya tidak dikira, jadi lebihan sehingga 4 × 1800 × 5.262×10⁻⁵ ≈ **USD 0.38** boleh berlaku [Inferens].
- **Pembaikan:** sebelum setiap hantar semula, semak `spent + len(args)*STEP_TIMEOUT_S*RATE_UPPER > C.COST_CAP` atau `prior_usd + spent + … > C.PROJECT_CAP`.

**R2-N3. L4b: masa dan memori.**
- **[Ukur]** 11 s setiap chunk, jadi 489 chunk ≈ **90 min** secara lokal.
- **[Ukur]** Hanya ≈ 1% oracle P48 berada dalam rejim binomial, iaitu ≈ 8,000 baris setiap chunk. Namun `pad=1<<15` menjadikan setiap array binomial 32,768 × 801 float64 ≈ 210 MB, dengan beberapa salinan sementara.
- Memori puncak tidak dapat diukur (tiada `psutil`). [Inferens] Jangkaan < 1.5 GB, iaitu ketat pada laptop dengan 2 GB RAM bebas.
- **Pilihan:** `pad=1<<13`.

**R2-N4. `final` melog 207 npz ke MLflow,** termasuk 3 × 168 MB θ exact, jadi ≈ 0.55 GB dalam `mlruns` lokal. Pastikan ruang cakera mencukupi, atau log hash sahaja bagi `exact.npz`.

**R2-N5. `test_l4b_small` memanggil `l4b_chunk(0, …)`, iaitu kunci beku `[501, 8, 0]`, pada pool mainan.** Ia tidak berbahaya kerana r berbeza, jadi output berbeza. Namun untuk kebersihan ruang nama, benarkan `l4b_chunk` menerima `root=501` supaya ujian boleh menggunakan nilai lain.

**Belum dibuat (diakui):** N8 (seed masih berturutan, ≈ 8–10 jam dinding) dan mmap untuk θ exact (≈ 0.5 GB). Kedua-duanya boleh diterima.

## Keputusan

- **Skor: 8.5/10.**
- **Sedia untuk `manifest`: belum.** Langkah yang diperlukan:
  1. Baiki **R2-B1** (julat `spec_sha`) dan **R2-N1** (tertib verdict), masing-masing dengan ujian.
  2. Tambah dasar timeout hibrid ke 50a.1.
  3. Dapatkan pengesahan pengguna bagi 50a.1 (**R2-B2**).
- Selepas itu, saya anggap kod **sedia untuk `manifest`** (≈ 9/10). Semakan pusingan 3 hanya perlu melihat diff kecil itu.
