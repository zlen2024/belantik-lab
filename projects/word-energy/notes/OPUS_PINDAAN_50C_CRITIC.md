# Kritik Opus: Draf Pindaan 50c (probe masa sebelum unjuran kos hibrid)

Tarikh: 5 Disember 2026. Pengkritik: Opus (subagent). Skop: `notes/PINDAAN_50C_DRAF.md`, `scripts/g4_0_core.py`, `scripts/modal_g4_0a.py`, `scripts/run_g4_0a.py`, Modal CLI 1.6.4 dalam `.venv`, dan medan masa/kos dalam `.g4_0a/`.

**Skor: 6/10.** Arah draf ini betul dan ia jujur tentang apa yang sudah dilihat. Tetapi probe 10 rekod hampir pasti berhenti semula kerana sebab yang draf itu sendiri kemukakan (permulaan sejuk). Tuntutan "had 4.0 tidak berubah" juga terlebih kuat. Kedua-duanya mudah dibaiki.

Apa yang tidak dibuat: tiada run Modal atau cloud, tiada stage G4-0 dijalankan, tiada fail sedia ada diubah, tiada commit. SemCor, holdout, PW-EVAL dan `eval_*` tidak dibuka. Daripada `hybrid_state.pkl` hanya medan ini dibaca: `t`, `stop`, `billed_s`, `lost_s`, `step_s`, `inflight`, `code_error`, `smoke_cost`, `project_prior`, `smoke_equal`, kunci `prior`, dan `(seed, t, attempt)` setiap baris. Medan `action`, `reads`, `trace`, `sha` dan `seed[...]` tidak dibaca. Daripada `smoke.json` hanya masa dan kos dibaca.

Fail baharu (tidak dikomit): `theory/P50cCritic.lean` (SHA-256 `713c60e208d755b90842ed7701c841c8714c2a5cea7a79111a4211d34e052162`). Skrip ujian import sementara berada dalam scratchpad sesi dan tidak disimpan dalam projek.

---

## Fakta yang diukur [Ukur]

- State: `t = 0`, `stop = None`, `billed_s = 81.997`, `lost_s = 0`, `step_s = [81.997]`, `inflight = 0`, tiada `code_error`, `smoke_cost = 0.00796`, `project_prior = 5.07`, `smoke_equal = True`. Satu baris, `(17, 0, 0)`. `prior` masih kosong.
- Log: `PAUSED_COST {'projection_usd': 4.9109, 'project_usd': 9.9809}`. Semakan semula: 0.01227 + 82.0 × 899 × 1.25 × 5.262×10⁻⁵ + 0.05 = 4.911. Betul.
- Smoke, setiap job: `plain_s` 21.0 / 27.4 / 28.5 / 30.4 s; `cached_s` 8.2 / 11.5 / 11.8 / 12.4 s; `step_seconds` = 43.98 s. Langkah hibrid pertama = 82.0 s untuk 4 job, iaitu ≈ 20.5 s setiap job. Nilai ini terletak di antara larian hangat dengan cache (≈ 11 s) dan larian pertama tanpa cache (≈ 27 s).
- `manifest()` dan `spec_sha()` masih lulus. Jika tajuk `## Pindaan 50c` ditambah di hujung protokol, `spec_sha` tidak berubah. `manifest()` tidak menyemak hash fail protokol penuh.
- Ujian import lokal (tanpa Modal run atau deploy): `modal.cli.import_refs.import_file_or_module` memuatkan `scripts/modal_g4_0a.py` sebagai modul `modal_g4_0a`. Ia juga menambah `scripts/` pada `sys.path`. Selepas itu, `from scripts import g4_0_core` (seperti dalam `hybrid()`) memulangkan **objek modul yang sama** yang sudah ditampal. `run_g4_0a.C` juga nampak tampalan itu. `hybrid()` memanggil `C.cost_projection(...)` melalui atribut semasa larian. `resend_over_cap` tidak memakai unjuran itu; ia memakai `C.COST_CAP` dan `C.PROJECT_CAP` secara terus.
- `modal run` tidak memulakan subprocess. Local entrypoint berjalan dalam proses yang sama (`cli/run.py`, `cli/import_refs.py`).
- `final` merekod setiap `.g4_0a/*.json` sebagai artifak MLflow (`run_g4_0a.py:461-462`). Hanya nama dalam `C.STAGES` dibaca untuk verdict.

## Semakan Lean [Lean]

Fail `theory/P50cCritic.lean`. Toolchain Lean 4.36.0, Lake 5.0.0, Mathlib `fc4f59e5` (pin projek). Arahan `lake env lean P50cCritic.lean` dijalankan dalam `theory/`: exit 0. Axiom yang digunakan hanyalah `propext`, `Classical.choice` dan `Quot.sound`. Tiada `sorryAx`.

- `spend_bound`: model pengawal kos ialah senarai pusingan. Setiap pusingan berkos 0 ≤ c ≤ w. Pusingan yang disemak hanya dihantar jika s + w + r ≤ cap. Dua pusingan tanpa semakan tidak pernah berturutan. Di bawah model ini, belanja tidak pernah melebihi **cap − r + w**.
- `good_take`: setiap prefix bagi run yang sah juga sah. Jadi had itu kekal walaupun run berhenti di tengah.
- `frozen_numbers`: dengan nombor beku, 4.0 − 0.05 + 0.378864 = **4.328864**. Jumlah projek 5.07 + 4.328864 ≤ 9.50. Tetapi 4.328864 > 4.0.
- `two_round_W_not_enough`: ada run sah yang mencapai 4.328864 walaupun semakan awal langkah memakai W = 2w.
- `switch_point`: pada titik tukar (10 rekod, 891 langkah berbaki), p90 = 82 sentiasa memberi unjuran > 4.0. Satu rekod sejuk dan sembilan rekod 44 s memberi p90 = 47.8 dan lulus.

Lean hanya menyemak aritmetik model ini. Padanan antara model dan kod Python ialah bacaan kod saya [Inferens]: `hybrid` menyemak sebelum attempt 0, `resend_over_cap` menyemak sebelum setiap hantar semula, dan **tiada semakan sebelum pusingan pertama attempt 1**. Lean tidak membuktikan apa-apa tentang tingkah laku Modal, masa sebenar atau sampler.

---

## Jawapan kepada lima soalan

### (1) Adakah mengubah peraturan kos selepas run bermula sah? Adakah ia membuka pemilihan hasil?

- **Ini bukan laluan yang dibenarkan oleh 50a §7.** 50a §7 hanya membenarkan sambungan selepas pindaan yang *menaikkan had*. 50c tidak menaikkan had. Ia menukar cara unjuran dikira. Jadi 50c ialah **sisihan daripada protokol beku**, walaupun sisihan itu kecil. Ia mesti dilabel begitu dan diluluskan secara eksplisit oleh pengguna. Laporan akhir mesti menyebutnya. Peraturan kos bukan sebahagian daripada verdict (gate D/G/Lm, Rule A, kunci dan `decide_g4_0` tidak berubah), jadi sisihan ini boleh diterima jika didedahkan. [Inferens]
- **Maklumat yang bocor sangat sedikit.** Run dijeda sebelum seed 29. Ini sudah bermaksud langkah (17, 0) tidak menghentikan run, jadi hasilnya mesti `update` pada attempt 0 atau attempt 1. Satu-satunya maklumat tambahan ialah "attempt 0 sudah cukup". Itu lebih kurang 1 bit tentang 1 daripada 900 langkah, sedangkan gate hanya dinilai pada t = 300. Bacaan semula memakai kunci yang sama dan mesti sama hash, jadi hasil tidak boleh dicabut semula. Risiko pemilihan daripada maklumat ini boleh diabaikan. [Inferens]
- **Risiko sebenar ada pada masa depan.** Draf membiarkan "pindaan baharu" sebagai pilihan jika run dijeda lagi. Pada jeda kemudian, state sudah mengandungi trajektori (`seed[s]['d']`, `rel`, `L`) dan label langkah. Jika keputusan "pinda atau tinggalkan" dibuat selepas melihat data itu, pemilihan hasil menjadi mungkin. Ini blocker **B4**.

### (2) Adakah probe 10 rekod benar-benar mengehadkan belanja di bawah USD 4.0 dan 9.50?

- **Had 9.50: ya, sentiasa.** Belanja 50a paling tinggi (had atas) ialah 4.33, jadi jumlah projek ialah 5.07 + 4.33 = 9.40 ≤ 9.50. [Lean `frozen_numbers`]
- **Had 4.0: tidak dalam kes terburuk.** W = satu pusingan tidak meliputi pusingan pertama attempt 1, kerana kod beku tidak menyemak kos di situ. W = dua pusingan pun tidak cukup. Hantar semula dalam attempt 0 boleh menghabiskan margin, kemudian attempt 1 dihantar tanpa semakan. Kes terburuk ialah 4.33. Dalam kes itu rizab `control` habis dan `control_loop` akan memberi `paused_cost`. [Lean `two_round_W_not_enough`, `spend_bound`] Lubang ini ada dalam kod beku dan juga berlaku dalam mod asal; 50c tidak menciptanya. Tetapi ayat 50c "had USD 4.0 tidak berubah" dengan W = satu pusingan memberi gambaran yang terlebih yakin. Ini blocker **B2** (pembetulan teks). Dalam probe sendiri kes ini hampir mustahil: belanja ≈ 0.05, jadi kira-kira 10 pusingan penuh perlu hilang dahulu. [Inferens]
- **Kes lain:**
  - *Retry dan kehilangan 1,800 s:* setiap job yang gagal dicaj 1,800 s. Jika klien mati, `inflight × 1800` dicaj semasa resume. Kedua-duanya termasuk dalam `lost_s`, jadi termasuk dalam S. Ini betul.
  - *Attempt 1:* masanya ditambah ke entri `step_s` yang sama, dan pusingan pertamanya tidak disemak (lihat di atas).
  - *Resume:* lihat (4).
  - *Rizab control selepas traj:* dijamin hanya jika tiada lebihan seperti di atas.
- **Aritmetik draf betul:**
  - 9 × 82 s × 5.262×10⁻⁵ = USD 0.039.
  - p90 bagi {82, 44 × 9} = 47.8.
  - Titik pulang modal p90 pada titik tukar ≈ **66.9 s**. Draf menulis ≲ 66; itu cukup tepat.
  - Jika langkah hangat ialah 44 s, unjuran run penuh ≈ USD 2.6. Jika 55 s, ≈ 3.3.
- **Masalah besar (blocker B1): probe 10 rekod hampir pasti berhenti semula.**
  - Setiap `modal run` membuat app sementara baharu dengan kontena baharu. Import JAX dan kompilasi berlaku dalam masa fungsi. Jadi bacaan semula (17, 0) pada sesi resume juga akan **sejuk**, ≈ 82 s, seperti langkah pertama dahulu. [Inferens; disokong oleh `plain_s` berbanding `cached_s` dalam smoke]
  - Dengan dua rekod sejuk antara 10, nilai ke-9 dan ke-10 selepas disusun ialah 82. Maka p90 = 82 dan unjuran ≈ 4.9 > 4.0. [Lean `switch_point`]
  - Jadi probe 10 rekod berhenti semula **sama ada hipotesis permulaan sejuk betul atau salah**. Kemudian 50c melarang probe kedua, dan pengguna terpaksa memilih "pindaan 50d" atau `g4_0_invalid`.
  - Dengan **20 rekod**, p90 = x₁₇ + 0.1(x₁₈ − x₁₇). Dua rekod sejuk di hujung atas tidak lagi menguasai p90, jadi p90 = 47.8 jika langkah hangat ialah 44 s. Kos tambahan ≈ USD 0.02–0.04 had atas.

### (3) Adakah kaedah pembalut (monkeypatch) berfungsi? Adakah ia membuka lubang provenance? Adakah final/control menerimanya?

- **Ia berfungsi** [Ukur, ujian import lokal]. Syaratnya, pembalut mesti mengimport `scripts.g4_0_core` dan bukan `g4_0_core` sahaja. Jika pembalut dijalankan sebagai `python scripts/xxx.py`, `sys.path[0]` ialah `scripts/`, dan `import g4_0_core` akan mencipta modul kedua yang tidak ditampal.
- `scripts` ialah namespace package (tiada `__init__.py`). Laluannya juga termasuk `.venv/Lib/site-packages/win32/scripts` daripada pywin32. Tiada nama yang bertembung sekarang, tetapi ujian (d) patut menyemak `C.__file__`.
- `python -m modal` memanggil `entrypoint_cli()` (click), yang menamatkan proses dengan `sys.exit`. Log pembalut mesti ditulis dalam `try/finally`, atau CLI dipanggil dengan `standalone_mode=False`. `hybrid()` juga menamatkan diri dengan `SystemExit` apabila ia gagal.
- Kod jauh (`step_job`) tidak berubah. Fail yang di-hash tidak disentuh, jadi `require()` masih lulus.
- **Lubang provenance (blocker B3):** rekod `traj.json` tidak menyatakan peraturan kos mana yang berkuat kuasa. `final` dan `decide_g4_0` akan menerima run ini tanpa tanda. Draf mengakui perkara ini tetapi tidak menutupnya, walaupun ada cara murah tanpa menyentuh kod yang di-hash:
  - Pembalut menulis fail sisi `.g4_0a/cost_rule_50c.json`. Nama ini bukan nama stage.
  - Fail itu mengandungi SHA pembalut dan ujiannya, commit git, versi Modal, dan satu baris bagi setiap panggilan unjuran. Setiap baris hanya mengandungi medan kos: `len(step_s)`, mod (probe atau asal), input dan output.
  - `final` merekod semua `*.json` ke MLflow secara automatik, jadi bukti ini masuk ke rekod MLflow tanpa mengubah verdict.
  - Pembalut juga mesti enggan berjalan jika SHA dirinya berbeza daripada SHA yang dibekukan dalam teks 50c.
- Jika seseorang menjalankan `modal run ...::hybrid` biasa semasa probe, run dijeda serta-merta. Itu selamat (fail-closed). Selepas probe, kedua-dua laluan berkelakuan sama, tetapi semua resume patut melalui pembalut supaya fail sisi lengkap.
- `control` tidak terjejas oleh tampalan. Ia memakai `traj['cost_upper_usd']` dan `control_loop` beku.

### (4) Adakah resume daripada `hybrid_state` sedia ada selamat?

- **Ya, dengan dua catatan.** [Inferens daripada kod; medan state diukur]
  - Semasa resume, `prior[(17, 0, 0)]` diisi daripada baris lama (kerana `t ≥ S['t'] = 0`) dan disimpan pada `_save_state` pertama dalam `send_step`. Baris itu kemudian dibuang (`stop is None`).
  - Bacaan semula (17, 0) dibandingkan dengan hash lama, dan `smoke_equal` disemak semula.
  - Kos bacaan semula ditambah ke `billed_s`. `inflight = 0`, jadi tiada caj kehilangan.
- **Catatan 1:** `step_s = [82]` kekal, dan bacaan semula (17, 0) menambah **satu entri lagi** untuk (seed, t) yang sama. Kiraan probe ialah kiraan entri, bukan kiraan (seed, t) unik. Teks mesti menyatakan ini.
- **Catatan 2:** jika hash bacaan semula berbeza (contohnya CPU Modal yang berbeza memberi bit apungan yang berbeza), kod menetapkan `code_error` dan run tidak boleh disambung lagi. Hasilnya `g4_0_invalid`. Risiko ini rendah: smoke dan langkah hibrid (17, 0), yang dijalankan dalam dua sesi berbeza, sudah sama 48/48 (`smoke_equal = True`) [Ukur]. Tetapi risiko ini patut disebut dalam bahagian Had.

### (5) Adakah ada alternatif yang lebih mudah atau lebih jujur?

1. **Disyorkan: 50c v2.** Probe 20 rekod, W = dua pusingan, had 4.33 dinyatakan dengan jujur, fail sisi provenance, dan peraturan keputusan buta untuk jeda seterusnya. Perubahannya kecil dan menutup B1–B4.
2. **Naikkan had (laluan dalam 50a §7):** perlu G4-0 ≥ 4.92 dan projek ≥ 9.99. Pemalar itu berada dalam `g4_0_core.py` yang di-hash, jadi tampalan tetap diperlukan. Laluan ini juga menghabiskan hampir seluruh siling Modal USD 10 pengguna di atas kertas, berdasarkan sampel sejuk. Tidak lebih baik.
3. **Paling bersih: tinggalkan dan pradaftar semula.** Jalankan `final --abandon-paused` (`g4_0_invalid`), kemudian G4-0 v2 dengan kod yang dibaiki: peraturan warm-up, semakan sebelum attempt 1, dan provenance dalam kod. Kos sunk ≈ USD 0.012. Trajektori klasik boleh dijana semula secara lokal (USD 0, beberapa jam, deterministik). Smoke perlu diulang (≈ USD 0.01). Ini lebih perlahan tetapi tiada monkeypatch dan tiada sisihan. Pilihan yang munasabah jika pengguna mahu rekod paling bersih.

---

## Blocker berbanding bukan blocker

**Blocker (mesti dibaiki sebelum dibekukan):**
- **B1.** Probe 10 rekod hampir pasti dijeda semula kerana bacaan semula (17, 0) pada resume juga sejuk. Tukar kepada 20 entri.
- **B2.** Tuntutan "had 4.0 tidak berubah" dengan W = satu pusingan tidak benar. Kes terburuk ialah 4.33 (had 9.50 tetap selamat). Betulkan teks dan guna W = 2 pusingan.
- **B3.** Provenance: tambah fail sisi `.g4_0a/cost_rule_50c.json` dan semakan SHA kendiri dalam pembalut.
- **B4.** Pra-komit cara memutuskan jika run dijeda lagi, dengan melihat medan kos sahaja.

**Bukan blocker:**
- N1. Label 50c sebagai sisihan daripada protokol beku (bukan "pindaan menaikkan had"), dengan kelulusan eksplisit pengguna.
- N2. Kiraan probe ialah kiraan entri; entri (17, 0) muncul dua kali.
- N3. Risiko hash berbeza semasa resume membawa kepada `code_error` (rendah; sudah ada satu padanan merentas sesi).
- N4. Pembalut mesti mengimport `scripts.g4_0_core`, menyemak `C.__file__`, dan menulis log dalam `try/finally`.
- N5. Dalam mod asal, perlindungan menjadi lebih lemah menjelang akhir run (`steps_left` kecil). Ini kelemahan kod sedia ada; laporkan dalam Had.

---

## Teks pengganti konkrit

Gantikan §3 draf dengan teks berikut:

> ## 3. Peraturan (v2)
>
> Untuk lengan hibrid sahaja. Pindaan ini ialah **sisihan daripada 50a §7**: ia tidak menaikkan had, tetapi menukar bila unjuran p90 mula digunakan. Ia memerlukan kelulusan eksplisit pengguna. Had USD 4.0 (G4-0) dan USD 9.50 (projek) tidak berubah. Gate, Rule A, kunci dan verdict tidak berubah.
>
> - n = bilangan **entri** dalam `step_s`. Entri (17, 0) yang lama kekal, dan bacaan semula (17, 0) menambah satu entri lagi.
> - **Probe (n < 20):** sebelum setiap (seed, t), berhenti dengan `paused_cost` jika S + W + 0.05 > 4.0 atau 5.07 + S + W + 0.05 > 9.50. S = `smoke_cost` + `G23.cost(billed_s + lost_s)` (sama seperti `spent` dalam kod). W = 2 × 4 × 1,800 s × `RATE_UPPER` = USD 0.758 (attempt 0 dan attempt 1).
> - **n ≥ 20:** `g4_0_core.cost_projection` asal digunakan tanpa perubahan, atas semua entri.
> - **Had sebenar [Lean `P50cCritic.spend_bound`]:** kod beku tidak menyemak kos sebelum pusingan pertama attempt 1. Dalam kes terburuk (banyak job hilang), kos had atas 50a boleh mencapai 4.0 − 0.05 + 0.379 = USD 4.33. Had projek kekal: 5.07 + 4.33 = 9.40 ≤ 9.50. Jika ini berlaku, rizab `control` habis dan `control` memberi `paused_cost`.
> - **Sekali sahaja.** Jika `paused_cost` berlaku lagi, keputusan antara pindaan menaikkan had dan `final --abandon-paused` dibuat dengan melihat **medan kos sahaja**: `t`, `billed_s`, `lost_s`, `step_s`, `inflight` dan output unjuran. Ejen dan pengguna tidak membuka `rows`, `seed`, `prior`, `traj_*` atau baris log lain sebelum keputusan itu direkod.
>
> **Aritmetik [Inferens]:** 19 entri baharu × ≤ 82 s ≈ USD 0.082 had atas, atau ≈ USD 0.05 jika langkah hangat ialah 44 s. Pada titik tukar, p90 = x₁₇ + 0.1(x₁₈ − x₁₇) mesti ≲ 67 s. Dua rekod sejuk (82 s) dan lapan belas rekod 44 s memberi p90 = 47.8, jadi run diteruskan. Jika tiga atau lebih daripada 20 entri melebihi ≈ 67 s, run dijeda.

Tambah pada §4:

> - Pembalut mengimport `scripts.g4_0_core` (bukan `g4_0_core`) dan menyemak bahawa `C.__file__` berada dalam `scripts/` projek. Ia memanggil `modal.cli.entry_point.entrypoint_cli([...], standalone_mode=False)` dalam `try/finally`.
> - Pembalut menulis `.g4_0a/cost_rule_50c.json` secara atomik selepas setiap semakan. Fail itu mengandungi SHA pembalut dan ujiannya, commit git, versi Modal, dan untuk setiap panggilan: n, mod, S, W, unjuran dan keputusan. Tiada medan hasil. `final` merekod fail ini ke MLflow (glob `*.json`).
> - Pembalut enggan berjalan jika SHA-256 dirinya berbeza daripada nilai yang dibekukan dalam 50c.
> - Semua resume hibrid selepas 50c dijalankan melalui pembalut.
> - Ujian (e): W = 0.758, dan ambang n = 20 menukar mod tepat pada entri ke-20.

Tambah pada §6:

> - Bacaan semula (17, 0) mesti sama hash. Jika tidak, hasilnya `code_error` dan `g4_0_invalid`. Satu padanan merentas sesi sudah diukur (smoke berbanding hibrid, 48/48).
> - Dalam mod asal, perlindungan menjadi lebih lemah menjelang akhir run, kerana unjuran mengecil apabila `steps_left` mengecil. Kelemahan ini ada dalam kod beku.

---

## Satu tindakan seterusnya

Semak semula draf menjadi 50c v2 dengan empat pembaikan B1–B4 di atas (teks pengganti tersedia), kemudian minta pengguna memilih antara 50c v2 dan pradaftar semula (alternatif 3). Tiada kod atau run sebelum keputusan itu.
