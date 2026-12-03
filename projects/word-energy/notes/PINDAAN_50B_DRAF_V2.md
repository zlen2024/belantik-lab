# DRAF v2 Pindaan 50b: kriteria stage `control` (G4-0)

Status: **DRAF, belum dibekukan**. v2 dinilai 8/10 (`OPUS_PINDAAN_50B_V2_CRITIC.md`); C1–C3 daripada kritik itu sudah dimasukkan (v2.1), dengan satu hantar semula selepas tamat masa; semakan diff belum dibuat. Tiada stage G4-0 telah dijalankan. v1 dinilai 6/10 (`OPUS_PINDAAN_50B_CRITIC.md`); v2 menerapkan B1–B5 dan N2 daripada kritik itu. Pindaan ini menjelaskan §6 (a), (b) dan butir "flagged" dalam §8 Pindaan 50a. Semua yang lain tidak berubah.

## Mengapa

1. §6(a) meminta "0/80 CF ditolak secara statistik" pada N = 32,000, tetapi Rule A dan sijil DP hanya ditakrifkan untuk N = 3,200 (§2). [Ukur: teks spec]
2. §8 mentakrifkan "flagged" dengan ralat ≥ 0.02, tanpa penolakan statistik, tetapi §6(b) meminta kiraan penolakan statistik diasingkan. [Ukur: teks spec]

## 1. (a) Artifak post-hoc menjadi deskriptif

- Artifak: `.p41_results.json` (SHA-256 `5dd3b4729fc70cd7d5aaf89e32cbef35fdffc53c6d7c0837e65b46f0b1930a7f`, 40 baris) dan `.p43_results.json` (SHA-256 `299d461a17cb1a24c5c9fd0536340c6603a07166df8881db4579efb0c423b830`, 160 baris).
- Laporkan bagi setiap (fail, target, lengan): bilangan dengan |min − oracle| ≥ 0.02, degenerat, τ̂ > 4, R-hat tidak finit, minoriti < 5 (daripada min × 32,000).
- Tiada p-value dan tiada kesan pada verdict. Fail hilang atau hash berbeza: `g4_0_invalid`.
- Ini melonggarkan 50a secara teks: syarat artifak tidak lagi menentukan verdict. Artifak itu sudah dilihat sebelum spec ditulis dan syarat lama pasti dipenuhi, jadi ia tidak membawa bukti bebas.

## 2. (b) Kanari baharu menentukan verdict, dengan label Rule A

- θ daripada `run_p41.reconstruct` (F1: beza oracle ≤ 1×10⁻¹² pada t5/t6; hanya `pw4_center` dan `pw4_cues`). Sasaran daripada `run_p41.targets`. Oracle direkod: T1 0.409, T2 0.0263, T3 0.184, C0 0.691.
- Sampler `fast_pt.pt_cf_cached`, setting M3 (warm 50, 100 segmen, 32 rantai; N = 3,200).
- Kunci `[501, 6, target, arm, key]`: C0 = 0, T1 = 1, T2 = 2, T3 = 3; tanpa CF = 0, dengan CF = 1; key = 0…19. Kunci JAX: `key(501)` dilipat dengan (6, target, arm, key); `rng` = `SeedSequence` senarai sama; `cf_rng` = senarai + [7] (tanpa CF: `None`).
- **Ditandakan** = `read_posterior` tidak memberi "tested tanpa penolakan": p < α\* (2.0×10⁻⁷), unresolved, unresolved-by-design, OOD atau degenerat λ > 7.
- **Lulus** jika tanpa CF ditandakan ≥ 18/20 pada T1 **dan** ≥ 18/20 pada T2, **dan** dengan CF ditandakan ≤ 4/80. Tanpa CF pada T3 dan C0 dilaporkan sahaja.
- Rekod berasingan setiap sel: (i) penolakan statistik; (ii) ditandakan tanpa penolakan; (iii) bilangan |min − oracle| ≥ 0.02 (takrif §8, kini deskriptif untuk kanari).
- **Bacaan deskriptif berdaftar (T3 tanpa CF):** bilangan run "tested tanpa penolakan" dengan |min − oracle| ≥ 0.02, dilabel "bias disahkan oleh Rule A". Tidak mengubah verdict; wajib dalam had laporan akhir.

**Tafsiran yang dibenarkan.** Lulus bermaksud: pada T1 dan T2, label Rule A (`read_posterior`) tidak mengesahkan bacaan sampler tanpa CF, dan pada T1, T2, T3 dan C0 bacaan PT+CF M3 disahkan. Ia **tidak** bermaksud gate langkah G4 menghalang update. `step_decision` hanya menghalang update jika ada penolakan (p < α\*, berhenti terus), degenerat λ > 7 atau ≥ 3/48 posterior tidak teruji (diulang sekali, berhenti pada attempt 1; unresolved-by-design ≥ 3 berhenti terus). Satu atau dua posterior OOD atau unresolved dalam satu langkah tetap memberi `update`, dan min bacaannya digunakan dalam gradien. Perlindungan terhadap bias pada minoriti posterior ialah L1 (D/G/Lm), bukan kanari ini. Kanari juga tidak menunjukkan bahawa Rule A mengesan bias secara statistik, melainkan kiraan (i) sendiri menunjukkannya. Ramalan [Inferens] ialah (i) ≈ 0 pada T1 dan T2 kerana τ̂ > 4 hampir pasti.

### Denominator, rekod dan fail-closed

- Denominator tetap: 8 sel (4 sasaran × 2 lengan) × 20 kunci = 160 baris. ID setiap baris: `make_id('control', 'canary', arm=arm, rep=key, posterior=target)`.
- Stage `control` menulis `status='ok'` hanya jika: 160 baris lengkap dengan ID unik; setiap `read_posterior` selesai tanpa exception; setiap p dan τ̂ yang digunakan finit; oracle remote berbeza daripada oracle F1 ≤ 10⁻¹⁰; hash artifak (a) sepadan.
- Jika mana-mana syarat gagal, ia menulis `status='invalid'`, dan `decide_g4_0` sedia ada memetakannya kepada `g4_0_invalid`. Exception, NaN atau baris hilang **tidak pernah** dikira sebagai "ditandakan".
- Nilai ID ialah integer kod: `arm` ∈ {0, 1} (0 = tanpa CF), `rep` ∈ {0..19}, `posterior` ∈ {0, 1, 2, 3} (C0, T1, T2, T3).
- Rekod mengandungi:
  - `n_rows`;
  - `rows`: satu entri bagi setiap ID, dengan `label`, `p`, `tau`, `K`, `mean`, `oracle`, `trace_sha256`, `rule_cls`;
  - `counts[target][arm] = {flag, reject, flag_no_reject, err02, tested_no_reject_err02}` (integer), dengan kunci JSON rentetan `'0'..'3'` dan `'0'`, `'1'`;
  - `f1 = {oracle_max_abs_diff, keys_read, ok}` daripada `run_p41.reconstruct`.
- `status='ok'` juga memerlukan:
  - `f1.ok` (beza ≤ 10⁻¹² pada t5/t6, dan `keys_read` = `['pw4_center', 'pw4_cues']`);
  - setiap label `unresolved` mempunyai `rule_cls == 2`, setiap `ood` mempunyai `rule_cls == 3`, dan setiap `tested` mempunyai p finit.

  Jika tidak: `status='invalid'`.
- Bacaan T3 berdaftar = `counts['3']['0']['tested_no_reject_err02']`.
- `decide_g4_0` dipinda sebelum `manifest`, dengan ujian negatif bagi setiap cabang. Keputusannya `g4_0_invalid` jika:
  - `control.status` bukan `'ok'` atau `'invalid'`;
  - set `control.ids` ≠ set 160 ID yang dijangka, atau `n_rows != 160`;
  - set kunci `counts` bukan tepat {'0','1','2','3'} × {'0','1'};
  - mana-mana kiraan bukan integer atau di luar [0, 20];
  - `flag ≠ reject + flag_no_reject`;
  - `passed` ≠ (`counts['1']['0'].flag` ≥ 18 dan `counts['2']['0'].flag` ≥ 18 dan Σ_t `counts[t]['1'].flag` ≤ 4).

  `passed is False` → `g4_0_controls_fail`.
- Jika kod `control` berada dalam fail baharu, fail itu ditambah ke `HASHED`.
- Jika kriteria gagal: `g4_0_controls_fail`. Nombor tidak diubah dan tiada run semula.

## 3. Pelaksanaan

- **Susun atur beku (Modal CPU):** 4 job, satu bagi setiap sasaran. Setiap job menjalankan 40 bacaan (2 lengan × 20 kunci) berturutan dalam satu proses, dalam satu blok `with cached_classical():`. `cpu=1.0, memory=2048, retries=0, timeout=230, max_containers=4`.
- **Kos:** had masa fungsi bagi satu penghantaran = 4 × 230 s × `RATE_UPPER` = USD 0.048, dalam rizab USD 0.05. Saat mula bekas di luar `timeout` tidak dihadkan oleh kod dan direkod berasingan (anggaran [Inferens] ≤ USD 0.006). Anggaran [Inferens]: USD 0.02–0.04 had atas.
- **Semakan kos sebelum setiap penghantaran (termasuk hantar semula):** S = `traj['cost_upper_usd']` + kos had atas `control` yang sudah dibilkan atau hilang. Jika S + 0.048 > 4.0, atau `manifest['project_prior_usd']` + S + 0.048 > 9.50: `paused_cost` (lihat C2).
- Jika semakan kos memberi `paused_cost`, **tiada** rekod `.g4_0a/control.json` ditulis (sama seperti lengan hibrid). Fail penanda `.g4_0a/control_paused.json` ditulis secara atomik, mengandungi S, saat yang sudah dibilkan dan sebab. `final` enggan memberi verdict selagi penanda wujud tanpa rekod `control`. `control` boleh disambung dengan kunci yang sama hanya selepas pindaan yang menaikkan had dan kelulusan pengguna. Jika tidak disambung: `g4_0_invalid` (50a §7).
- **Kegagalan job** (dikelaskan di klien menggunakan `starmap(..., return_exceptions=True)`, supaya saat job yang selesai tidak hilang):
  - `modal.exception.ConnectionError`, `ConnectionError` atau `OSError` terbina dalam Python, atau `modal.exception.InternalFailure`: gangguan infrastruktur (50a §7). Keempat-empat job dihantar semula dengan kunci yang sama, paling banyak 2 kali. Setiap job yang hasilnya tidak diterima dikira 230 s dalam kos.
  - Input yang dipreempt dan dijalankan semula secara automatik oleh Modal dengan argumen yang sama: dibenarkan (kunci sama). Saatnya dikira.
  - `modal.exception.FunctionTimeoutError`: job yang tamat masa itu sahaja dihantar semula **sekali**, dengan kunci yang sama, selepas semakan kos. Percubaan yang tamat masa dikira 230 s. Tamat masa kali kedua bagi job yang sama: `status='invalid'`. (Keputusan pengguna, 4 Disember 2026: "Satu hantar semula".) Tiada output job itu pernah diterima, jadi hantar semula tidak memilih keputusan.
  - Semua exception lain (termasuk exception kod yang dinaikkan semula di klien): `status='invalid'`, tiada hantar semula. Bagi stage `control`, peraturan dua butir ini menggantikan "bekas mati" dalam 50a §7.
  - Gangguan infrastruktur yang masih gagal selepas 2 hantar semula: `status='invalid'`. Had ini berasingan daripada satu hantar semula selepas tamat masa.
- Saat dibilkan setiap job (dalam fungsi), saat hilang dan bilangan hantar semula direkod.
- **Provenance:** sebelum `manifest`, tambah ke `HASHED` (`scripts/run_g4_0a.py`): `scripts/run_p41.py`, `.p40_results.json`, `.p41_results.json`, `.p43_results.json`, `.p46_results.json`. `manifest` gagal jika hash `.p41_results.json` atau `.p43_results.json` berbeza daripada §1. θ dibina semula secara lokal (F1) dan dihantar ke Modal seperti lengan hibrid.
- Hash semasa [Ukur]: `.p40` `82ea87ee1069bcc40874814c3a99f0dfca12a4b73a49f97c944b3f79567d08a4`; `.p46` `e037cdae8bac9bb8b40fe47c424bf7f674c53c34cf7e44d32c581b77ee534c96`; `run_p41.py` `e155c33d655b179cddd824e0797da66eb29ac8f89fb5c070026717b1c6c5166c`.
- Stage `control` memerlukan rekod `traj` (apa-apa `stop_reason`); jika hibrid dijeda kerana kos, `control` tidak dijalankan.
- Stage berjalan selepas `traj`, sekali sahaja, dan tetap dijalankan walaupun `traj` berhenti (§7). Pindaan ini tidak meluluskan run; `control` perlu kelulusan sendiri.
- Kod (`control`, `decide_g4_0`, `HASHED`) ditulis, diuji dan dikomit **sebelum** `manifest`.

## Had

- Ramalan sebelum run [Inferens, daripada artifak yang sudah dilihat]:
  1. Lengan dengan CF pada rejim ini **sudah diukur** dalam P46 set H lengan M3: θ, sasaran, setting dan N yang sama, kunci `(46, …)` berbeza, dan `pt_cf` = `pt_cf_cached` bitwise (P47). Label Rule A daripada min/ESS yang direkod: 80/80 diuji, 0 penolakan, τ̂ maks 1.95 [Ukur].
  2. Tanpa CF, τ̂ pada N = 32,000 ialah 93–203 (T1/T2, 25 run). Dengan andaian autokovarians tidak negatif dan tidak menaik, τ pada 100 segmen ≥ 9.3. Jadi OOD hampir pasti dan kiraan (i) dijangka ≈ 0. Pada T3, bias purata +.042 berada di bawah ambang penolakan .071, dan OOD tidak dijamin.

  Oleh itu kanari ini terutamanya ujian regresi pelaksanaan (imej Modal, `pt_cf_cached`, `read_posterior`) dan ujian penapis τ̂, bukan ujian kuasa. `g4_0_controls_fail` dijangka hanya jika pelaksanaan berbeza daripada P46/P47, atau jika sampler tanpa CF menghasilkan τ̂ ≤ 4. Kes kedua mesti dilaporkan sebagai penemuan tentang penapis OOD.
- Sasaran dipilih post-hoc kerana sukar; ia tidak mewakili posterior lain.
- Gate yang berbias tetapi kelihatan bercampur baik (contohnya mod tersekat yang dikongsi semua rantai) tidak diuji oleh kanari ini.

## Alternatif yang tidak dipilih

- Takrif §8 (ralat ≥ 0.02) untuk verdict: ia mengukur sama ada sampler rosak, bukan sama ada gate menangkapnya.
- Menuntut penolakan statistik ≥ 18/20: hampir pasti gagal kerana OOD.
- Had tambahan ≤ 2/20 setiap sasaran untuk lengan CF (N1 kritik) dan menjalankan `control` sebelum `traj` (N3): tidak diterapkan; keputusan pengguna.
