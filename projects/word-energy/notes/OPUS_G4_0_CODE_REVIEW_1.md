# Semakan kod G4-0 (Pindaan 50a + 50b), pusingan 1

Pengkritik: Opus (bebas). Tarikh: 4 Disember 2026. Branch `sense-mechanism-gate`, HEAD `aed3582`.
Skop: `scripts/g4_dp_bound.py`, `scripts/g4_0_core.py`, `scripts/run_g4_0a.py`, `scripts/modal_g4_0a.py` dan tiga fail ujian, dibandingkan dengan Pindaan 50a §0–§11 dan Pindaan 50b (BEKU).
Tiada stage G4-0 dijalankan. Tiada Modal, GPU, extro-sim atau kerja berbayar. Tiada bacaan SemCor, holdout, PW-EVAL atau `eval_*`. Tiada kunci `[501, …]` digunakan pada θ/window G4 sebenar. `.g4_0a/` tidak wujud dan tidak disentuh.

Tag: **[Ukur]** = saya jalankan atau baca sendiri; **[Inferens]** = taakulan; **[Lean]** = disemak oleh Lean 4.

## Ringkasan

- **Skor: 7/10.** Logik keputusan (`step_decision`, gate L1, `eta_star`, `decide_g4_0`, kawalan job `control`) kemas dan fail-closed. Ruang nama RNG betul. Resume hibrid deterministik (diukur).
- **Belum sedia untuk `manifest`.** Ada 4 blocker. Semuanya mesti dibaiki **sebelum** `manifest`, kerana `manifest()` (`run_g4_0a.py:47-54`) menolak sebarang perubahan fail dalam `HASHED` selepas manifest ditulis, dan `manifest` tidak boleh ditulis semula. Jadi kod tidak boleh dibaiki selepas itu tanpa memulakan semula.
- **L4a/L4b: ya, mesti dilaksanakan (atau ditangguhkan secara rasmi melalui pindaan) sebelum `manifest`.** Sebab di B1.

## Apa yang saya jalankan [Ukur]

1. `unittest` tiga fail ujian: **37/37 lulus** (21 s, `OMP_NUM_THREADS=2`).
2. Semakan simetri DP (skrip sekali guna, tiada data G4): bandingkan set tolak pada r dan 1 − r dalam rejim binomial.
3. Harness hibrid palsu: `modal_g4_0a.hybrid()` dijalankan dengan `step_job` palsu, host palsu dan jejak Bernoulli sintetik dalam direktori `STATE` sementara (T = 40). Senario: bersih, jeda kos lalu sambung, klien mati di tengah langkah, `modal.exception.ConnectionError`, `FunctionTimeoutError`, `hybrid_reject`, dan langkah dengan 3 OOD (retry).
4. Rekod `traj.json` daripada harness dimasukkan ke `decide_g4_0` melalui penukaran yang sama seperti `stage_final`, serta beberapa kes sempadan.
5. API Modal 1.6.4 dalam `.venv` dibaca (tanpa memanggil Modal).
6. Lean 4.36.0 (toolchain `theory/`): satu fakta aritmetik tentang pembundaran (B3).

---

## Blocker

### B1. L4a dan L4b tidak dilaksanakan, tetapi mesti wujud sebelum `manifest`

- **Spec:** 50a §4 mentakrifkan L4a (amaran: kegigihan per posterior, ≥ 2 posterior dengan τ̂ ∈ (3, 4] pada satu langkah, rujukan P48 yang hash-nya direkod dalam manifest) dan L4b (2×10⁶ langkah simulasi, lane `l4b`, ruang nama `[501, 8, chunk]`, dijalankan secara lokal menurut §9).
- **Kod:** tiada. `HASHED` sudah memasukkan `.p48_rows.json.gz` (`run_g4_0a.py:26`), tetapi tiada kod yang menggunakannya.
- **Mengapa mesti sebelum `manifest` [Inferens]:**
  1. §7: `final` = `decide_g4_0` atas rekod sedia ada, **tanpa pengiraan baharu**. Jadi L4a/L4b mesti dikira dalam stage yang berjalan sebelum `final`.
  2. L4a memerlukan τ̂ dan r bagi setiap posterior pada setiap langkah. Data ini hanya ada dalam `hybrid_state.pkl`, bukan dalam rekod `traj` (lihat N2). Tempat yang wajar untuk mengiranya ialah `hybrid()` sendiri.
  3. Selepas `manifest`, menambah kod ke `modal_g4_0a.py` atau `run_g4_0a.py` mengubah hash. Akibatnya `manifest()` menolak setiap stage seterusnya (`run_g4_0a.py:51-53`).
- **Senario gagal:** manifest ditulis, `traj` siap, kemudian L4a ditulis. Semua stage (`control`, `power`, `final`) gagal dengan "files changed since the manifest". Satu-satunya jalan keluar ialah memadam `.g4_0a/`, iaitu run semula yang dilarang oleh §7.
- **Pembaikan tepat:** (a) dalam `hybrid()`, kira L4a daripada `S['rows']` sebelum `write_stage('traj')`, dan tulis `l4a = {per_post_persist, steps_with_ge2_in_3_4, warnings}` dengan rujukan P48 dibaca daripada `.p48_rows.json.gz`. (b) Tambah stage lokal `l4b` (atau sub-bahagian `power`) dengan ID `make_id('power', 'l4b', rep=chunk)` dan kunci `[501, 8, chunk]`. (c) Tambah ujian bagi kedua-duanya. Jika pengguna memilih untuk tidak melaksanakannya, perlu pindaan yang membuang L4a/L4b atau mengisytiharkannya "tidak dijalankan", **sebelum** `manifest`.

### B2. Saat Modal yang hilang dalam lengan hibrid tidak dikira apabila klien mati atau ralat tidak ditangkap

- **Spec:** 50a §7: "Saat yang hilang dikira dalam kos dan direkod". Pengawal kos USD 4.0 / 9.50 bergantung pada kiraan ini.
- **Kod:** `modal_g4_0a.py:218-226` hanya menangkap `ConnectionError`, `TimeoutError`, `OSError` dan `modal.exception.ConnectionError`. `starmap` dipanggil tanpa `return_exceptions=True`. `S` hanya disimpan selepas satu `t` lengkap (`:258`).
- **Ukuran [Ukur, harness]:**
  - Klien mati pada (seed 29, t = 15): selepas sambung semula, `billed_s` = 4840 s, sama dengan run bersih. Saat seed 17 pada t = 15 (sudah dibilkan oleh Modal sebelum klien mati) **tidak dikira**. `lost_s` = 0.
  - `modal.exception.FunctionTimeoutError`: ralat ini terlepas keluar daripada `hybrid()` (ia bukan `TimeoutError` terbina dalam; MRO disahkan dalam modal 1.6.4). `lost_s` = 0. `InternalFailure` juga sama.
  - Satu `ConnectionError` yang ditangkap hanya menambah `S['step_s'][-1]` (40 s dalam harness). Dengan `starmap` biasa, saat job lain yang sudah siap tidak kelihatan.
- **Senario gagal:** setiap kejadian boleh menyembunyikan sehingga 4 × 1800 s × 5.262×10⁻⁵ ≈ **USD 0.38** daripada pengawal. Beberapa kejadian dalam run 8–10 jam (N8) boleh membawa jumlah sebenar melebihi had USD 4.0 tanpa `paused_cost`.
- **Pembaikan tepat:** ikut corak `control_loop`:
  1. Sebelum setiap `starmap`, simpan `S['inflight'] = (seed, t, attempt, n_jobs)` secara atomik.
  2. Semasa sambung semula, jika `inflight` wujud, tambah `n_jobs × 1800 s` ke `lost_s` dan rekod kejadian itu.
  3. Guna `starmap(..., return_exceptions=True)`. Kelaskan dengan `classify()`. Bagi job yang gagal, caj `timeout` (1800 s). Bagi job yang berjaya, caj `seconds`.
  4. Tambah ujian dengan `step_job` palsu (harness ini boleh dijadikan ujian).

### B3. Sijil DP dan `parity` hanya meliputi r ≤ .5, tetapi Rule A tidak simetri di bawah r ↔ 1 − r

- **Spec:** 50a §3 mengandaikan "simetri r ↔ 1 − r" dan hanya meminta grid dalam [r_lo, .5]. Kod mengikut ini (`g4_dp_bound.py:24-30`, `:146-157`).
- **Fakta:** rejim binomial menggunakan k = (K + 2)//4. Untuk K ≡ 2 (mod 4), k(K) + k(N − K) = 801, bukan 800. Jadi set tolak pada 1 − r **bukan** cermin set tolak pada r.
  - **[Lean]** `round_mirror_breaks`: ∀ K ≤ 3200, K % 4 = 2 → (K+2)/4 + (3200−K+2)/4 = 801; `round_mirror_ok` untuk K % 4 ≠ 2 → 800. Kedua-duanya dibuktikan dengan `omega`, aksiom `[propext, Quot.sound]` sahaja. Fail: scratchpad `RoundMirror.lean`. Bukti ini hanya untuk aritmetik indeks, bukan kebarangkalian.
  - **[Ukur]** 1,957 daripada 1,958 nilai r dalam [10⁻³, .025) mempunyai set tolak cermin yang berbeza (contoh: r = .02, K = 162).
  - **[Ukur]** Had titik pada 1 − r (ρ = .4): maks **1.09×10⁻⁸**, berbanding 2.11×10⁻⁸ pada sisi r. Kedua-duanya < u_eff = 1.157×10⁻⁷. Jadi buat masa ini angka selamat, tetapi **tidak disijilkan**: tiada had selang dan tiada `parity` untuk r > .5.
- **Senario gagal:** kira-kira separuh posterior (r > .5) berada di luar sijil yang menjadi kriteria verdict (§3). Laporan akhir akan menyatakan "disijilkan untuk semua r ≥ r_lo melalui simetri", dan kenyataan itu salah.
- **Pembaikan tepat:**
  1. Dalam `run_dp`, kira juga sup pada grid cermin `1 − r_grid()` (reject set pada r' = 1 − r, pmf dengan r', atau secara setara `pmf_r[mask_{1−r}[::-1]]`). Lakukan ini dengan `interval_thresholds` yang sama.
  2. Ambil `sup = max(sisi r, sisi 1 − r)` bagi setiap ρ.
  3. Jalankan `run_parity` pada kedua-dua grid.
  4. Kos tambahan [Inferens]: DP ≈ ×2 (≈ 20–30 min), parity ≈ ×2 (≈ 2.3 jam pada 1.41 s/r [Ukur]).
  5. Perlu satu nota pindaan pendek: ini semakan yang lebih ketat, bukan pelonggaran. Ia membetulkan premis "simetri" dalam §3.

### B4. Manifest tidak menghash semua kod yang menentukan oracle dan sampler

- **Spec:** 50a §7: `manifest` merekod "hash spec/kod/env/data pw4, SHA kernel dan SHA driver".
- **Kod:** `HASHED` (`run_g4_0a.py:24-27`) tidak memasukkan fail-fail ini, walaupun semuanya dihantar ke Modal (`modal_g4_0a.py:16-19`) atau dibaca oleh fixture:
  - `scripts/run_r5_thrml.py` (`exact_posterior`, iaitu oracle, dan `classical`);
  - `scripts/run_z1gpt.py` (`gadget_ladder`), `run_z1g.py`, `run_r5b_pt.py`, `run_p42.py`, `run_g1.py`;
  - pakej `word_energy/` (`ising_selector_b`, `sense_gate_training`, `exact_training`);
  - `scripts/run_p38b.py` (`load_theta`) dan `.p38_classical.json` (hash pw2 dan θ yang dijangka, `run_g4_0a.py:79`).
- Selain itu, `G23.env_report(ROOT)` mengira `sources` (hash `word_energy/**` dan fail yang dihantar), tetapi manifest hanya menyimpan `['versions']` (`run_g4_0a.py:103`). Versi Python juga dibuang.
- **Senario gagal:** `run_r5_thrml.exact_posterior` diubah selepas manifest. `manifest()` tidak mengesannya, dan oracle Rule A berubah tanpa jejak. Rekod tidak dapat membuktikan kod mana yang menghasilkan verdict.
- **Pembaikan tepat:**
  1. Tambah fail-fail di atas ke `HASHED`.
  2. Simpan `env_report(ROOT)` penuh (`versions`, `python`, `platform`, `sources`) dalam `body`.
  3. Dalam `manifest()`, semak juga `sources`.

---

## Bukan blocker (baiki sebelum `manifest` kerana kosnya rendah)

**N1. `smoke`: tiada semakan awal, dan had USD 0.10 tidak dikuatkuasakan.** `modal_g4_0a.py:148-169`.
- `smoke()` tidak menyemak `L.load('smoke') is None` sebelum `starmap`. Jika dilancar kali kedua, job Modal berjalan dan dibilkan, dan hanya `write_stage` di hujung yang gagal. Ini bertentangan dengan semangat "satu run sahaja" dan membazir wang.
- `timeout=900` × 4 job × `RATE_UPPER` = **USD 0.19**, melebihi had 0.10 (§9).
- `status='fail'` apabila `cost > 0.10` (`:164`) membawa kepada `g4_0_invalid` untuk seluruh G4-0. Spec hanya meletakkan `invalid` bagi kegagalan kesamaan.
- **Pembaikan:** semak kewujudan `smoke.json` di awal; tetapkan `timeout=450` (4 × 450 × 5.262×10⁻⁵ = 0.095); rekod lebihan kos sebagai medan dan bukan `fail`, atau dapatkan keputusan pengguna dahulu.

**N2. Provenance rekod `traj` lemah.**
- `traj.json` [Ukur] hanya mempunyai `ids` dan ringkasan. Bacaan hibrid (label, p, τ̂, K, r, `trace_sha256` setiap posterior dan attempt) hanya ada dalam `hybrid_state.pkl`. Fail pkl itu tidak dihash dan tidak dilog ke MLflow (`stage_final` hanya log `*.json`).
- Lengan klasik (207 trajektori) tidak mempunyai ID (§7 memerlukan ID unik bagi setiap lane `exact/env/cal/bias`), dan hash `traj_*/*.npz` tidak direkod.
- Pemetaan indeks lengan bias `a` → (bentuk, η) tidak direkod.
- **Pembaikan:** tulis `hybrid_rows` (tanpa jejak mentah) dan `sha256` pkl dalam `traj.json`; tulis `classical = {name: {id, npz_sha256}}`; rekod `C.ARMS`; log pkl/npz ke MLflow.
- Saiz [Ukur → Inferens]: T = 40 memberi `traj.json` 0.55 MB dan pkl 3.15 MB. Pada T = 300 jangkaan ≈ 4 MB dan ≈ 24 MB. Kedua-duanya selamat.

**N3. `decide_g4_0` tidak menyemak liputan ID hibrid.** [Ukur] `traj` dengan `ids = []` dan `stop_reason=None` tetap memberi `g4_0_pass`.
- **Pembaikan:** jika `stop_reason is None`, mesti ada ID attempt 0 tepat bagi `SEEDS × range(300) × range(48)`; jika tidak, `g4_0_invalid`. Tambah ujian negatif.

**N4. `final`.**
- `stage_final` memanggil `manifest()`, yang memerlukan `status == 'ok'`. Jadi apabila manifest gagal, tiada verdict `g4_0_invalid` boleh ditulis.
- `write_stage('final')` berlaku sebelum MLflow. Jika MLflow gagal, `final` tidak boleh diulang.
- Tiada laluan untuk menulis `g4_0_invalid` apabila jeda kos tidak disambung (§7, 50b).
- **Pembaikan:** baca manifest tanpa syarat `ok`; log MLflow dahulu atau benarkan log semula tanpa menulis rekod; tambah `final --abandon-paused`.

**N5. Tertib stage.** `stage_power` (`run_g4_0a.py:224-231`) hanya memerlukan `traj`, jadi ia boleh berjalan sebelum `control` (§7: `traj → control → power`). **Pembaikan:** `require('control')`, dengan sebarang status bertulis.

**N6. Fail spec dikecualikan daripada semakan hash** (`run_g4_0a.py:51`). Ini perlu kerana pindaan kos boleh menambah teks. Namun teks beku 50a/50b boleh berubah tanpa dikesan. **Pembaikan:** hash bait antara tajuk "## Pindaan 50a" dan hujung 50b, dan semak hash itu dalam `manifest()`.

**N7. Kemonotonan ambang binomial hanya disemak pada 5 sub-titik setiap selang** (`g4_dp_bound.py:81`). Ini didedahkan dalam docstring ("evidence, not proof"). Rejim normal monoton secara analitik untuk r ≥ .025 [Inferens: terbitan Nr − c√(4Nr(1−r)) positif]. Ia boleh diterima, tetapi patut dinyatakan dalam laporan L2.

**N8. Masa dinding hibrid.** Seed diproses berturutan dengan 4 job setiap (seed, t), jadi hanya 4 bekas aktif. Spec menyebut 12 bekas dan "1–2 jam". Anggaran [Inferens]: 900 langkah × ≈ 30–40 s ≈ 8–10 jam. Ini meningkatkan pendedahan kepada gangguan (berkaitan B2). **Pilihan:** hantar 12 job (3 seed) dalam satu `starmap` setiap t. Kunci tidak berubah, dan semakan kos dibuat untuk ketiga-tiga seed sebelum penghantaran.

**N9.** Selepas jeda, `S['step_s']` mengandungi langkah separa yang dibaca semula. Kesannya p90 sedikit konservatif. Tidak berbahaya.

**N10. Memori klien hibrid.** θ_exact = 300 × 70,000 float64 [Ukur: IB2 mempunyai 70,000 parameter] ≈ 168 MB setiap seed, jadi ≈ 0.5 GB untuk 3 seed, ditambah JAX. Ini muat dalam 2 GB RAM bebas tetapi ketat. Pilihan: `np.load(..., mmap_mode='r')`.

**N11. `control`:** saat input yang di-preempt hanya dikira untuk percubaan terakhir (pemasa dalam fungsi). Ini berkait dengan jurang "billed seconds exclude container start" yang sudah didedahkan.

## Disemak dan betul

- **RNG [Ukur, baca kod]:** env `[501,2,seed,rep,t,post]`, cal `[501,3,…]`, hibrid `[501,4,seed,t,post,attempt]` (JAX `key(501)` + `fold_in`, `SeedSequence(path)`, CF `path+[7]`), bias `[501,5,seed,arm,M,t,post]`, kanari `[501,6,target,arm,key]`, kuasa `[501,9,cell,rep]`. Minibatch `[40, seed, t]`. Indeks posterior `3i + j` sepadan dengan `Q.subsets` dan `posterior_rows`. Semakan oracle remote berbanding host ≤ 10⁻¹⁰ melindungi susunan.
- **Logik langkah §4:** `hybrid_reject` didahulukan dan tidak dipadam oleh retry; unresolved-by-design ≥ 3 terus berhenti; retry sekali; attempt 1 yang conclusive digunakan untuk update. [Ukur] retry pada (29, 5): `[(0,'retry'), (1,'update')]`. `hybrid_reject` berhenti sebelum update dengan `gates={}`, dan `decide` memberi `g4_0_envelope_fail`.
- **Resume [Ukur]:** jeda lalu sambung, klien mati lalu sambung, dan `ConnectionError`: θ akhir dan semua `trace_sha256` **sama bitwise** dengan run bersih. Keadaan optax (`clip_by_global_norm` + `adam`, array JAX) dipickle dengan betul.
- **Pengawal kos §7:** formula `cost_projection` sepadan dengan spec (p90, 1.25, `RATE_UPPER`, rizab 0.05, had 4.0/9.50). Semakan berlaku sebelum setiap (seed, t). Jeda tidak menulis rekod `traj`.
- **50b `control`:** 160 ID, kiraan, `control_passed`, `control_record_valid`, peraturan job (infra ≤ 2 hantar semula untuk keempat-empat job; satu hantar semula selepas timeout; selain itu `invalid`), penanda `control_paused.json`, dan klien mati dikira sebagai infra dengan 230 s setiap job. Semua sepadan dengan spec.
- **Modal 1.6.4 [Ukur, sumber `.venv`]:** `starmap(..., return_exceptions=True)` wujud. Ralat yang dipulangkan **tidak** dibungkus (`wrap_returned_exceptions` tidak lagi memberi kesan). Timeout dipulangkan sebagai `FunctionTimeoutError` (`GENERIC_STATUS_TIMEOUT`), dan kegagalan dalaman sebagai `InternalFailure`. Jadi `classify()` betul. `@app.local_entrypoint` boleh dipanggil terus. Imej sama seperti P48.
- **JSON:** kunci `int`/`float` (`gates`, `sups`, `hashes`) dan penukaran baliknya dalam `stage_final` betul [Ukur]. `default=float` tidak menemui jenis numpy yang bermasalah.
- **DP:** pmf rantai Markov (konvolusi langsung), pemetaan K ke k, cabang degenerat dan minoriti sepadan dengan `g4_vec.rule_A`. Had selang P_a(K ≤ Lmax) + P_b(K ≥ Hmin) sah kerana K meningkat secara stokastik dalam r apabila ρ ≥ 0 (gandingan monoton, p11 ≥ p01) [Inferens]. Titik wajib (.025, r_deg, 5/N, r_lo, .5 dan jirannya) ada dalam grid.
- **Masa/memori stage lokal [Ukur → Inferens]:** `parity` 1.41 s setiap r → ≈ 70 min (×2 dengan B3); DP 0.116 s setiap selang binomial → ≈ 10–15 min; memori puncak < 0.5 GB.

## Keputusan

- **Skor: 7/10.**
- **Sedia untuk `manifest`: TIDAK.** Baiki B1–B4 dahulu. B1 dan B3 memerlukan nota pindaan pendek: L4a/L4b dilaksanakan atau ditangguhkan secara rasmi, dan premis simetri dibetulkan. Kemudian tulis ujian bagi B2 (harness ini boleh dijadikan ujian unit), B3 (grid cermin) dan N3.
- Jangkaan selepas pembaikan [Inferens]: ≈ 9/10, asalkan N1–N4 turut dibaiki.

### Langkah seterusnya (satu, terhad)

Baiki **B2, B3 dan B4 dalam kod**, tambah ujian (hibrid dengan `step_job` palsu, grid cermin, `HASHED` penuh), dan putuskan **B1** bersama pengguna (laksana atau tangguh melalui pindaan). Kemudian hantar untuk semakan pusingan 2 sebelum `manifest`.
