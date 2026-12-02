# DRAF v2 — Pindaan 50a: pembaikan prospektif G4-0 (BELUM BEKU)

Status: **draf untuk kritik; tidak beku; tiada kod diubah; G4-0 belum dijalankan.** Ditulis 2 Disember 2026 oleh Claude Sonnet 5.5, selepas `notes/ASTRA_G4_0_PREREG_CRITIC.md` dan `notes/ASTRA_G4_0_RECHECK.md`. Pindaan 50 (`6812c81`) dan kod (`9fdb51d`) kekal dalam sejarah; 50a, jika dibekukan, menggantikan §1 (peraturan), §2 (null), §3 (margin) dan §5 (verdict) Pindaan 50 **secara prospektif** sebelum sebarang run.

## 0. Sebab dan bukti (disahkan sendiri oleh penulis dan Astra)

- B1 [Ukur]: `zstar_test(zeros((32,100)), .01)` memberi p = 1.3e-8 < α\*; peluang jejak semua-sifar di bawah null Markov (r = .01, ρ = .8) ialah 0.00128, jadi ~2,900 penolakan palsu dijangka daripada 10⁸ (had beku 20). Pindaan 50 akan gagal secara reka bentuk.
- B2 [Ukur]: 20/10⁸ ialah anggaran titik; Clopper–Pearson 95% atas = 2.906e-7, union 72,000 = 0.0209. Untuk ≤ 7 penolakan: 1.3148e-7 dan 0.00947; untuk ≤ 8: 1.4435e-7 dan 0.01039 (Astra; penulis tersilap dalam draf lisan).
- B3 [Ukur]: `decide_g4_0` memberi `g4_0_pass` dengan ε = −1 dan penolakan NaN.
- Baik: Astra menunjukkan kelas "unresolvable" boleh menyembunyikan kegagalan basin jarang seperti P41 (T1 seed 0: min .381125 lawan oracle .40918 dengan R-hat 1.00025 dan ESS 32,000).
- Pembetulan konteks: τ ≤ 2.8 ialah P44; P48 ≈ 3.09 (min ESS 1,035 daripada 3,200). 12 jam tidak disokong; ukuran warm 0.41–0.93 ms/ujian.

## 1. Seni bina: tiga lapisan (menggantikan satu peraturan z\*)

Oleh sebab oracle exact tersedia untuk setiap posterior (k ≤ 2), **ralat yang relevan kepada latihan boleh diukur tepat** dan bukan dianggar. Maka:

- **L1 (primer): gate gradien dan trajektori yang dikira tepat.** Setiap langkah, setiap seed: `rel_err = ‖ĝ − g‖ / max(‖g‖, 1e-3)` (daripada `Q.audit`), kosinus, dan jarak θ kepada trajektori exact. Posterior yang tidak boleh diuji secara statistik tetap menyumbang sepenuhnya kepada `ĝ`, jadi tiada baris "dibuang".
- **L2 (sekunder, statistik): ujian bias per posterior** dengan peraturan R2 di §2, hanya sebagai diagnostik bias terkumpul dan untuk FWER yang dilaporkan.
- **L3 (kawalan): kawalan positif dan negatif** pada artifak sedia ada (P41 dan P43), termasuk sampler yang sengaja tidak bercampur (lengan OLD), supaya gate terbukti menangkap kegagalan sebenar.

## 2. Peraturan posterior R2 (menggantikan z\* Pindaan 50)

Untuk bacaan sejuk x (C = 32 rantai × n), oracle r, `stats_fc`:
1. **Degenerat** (semua bacaan sama): p = (1 − r)^C jika semua 0, p = r^C jika semua 1. Ini sah untuk **sebarang kebergantungan dalam rantai** (kebarangkalian maksimum rantai pegun kekal pada satu nilai ialah 1 − r atau r), dengan andaian C rantai bebas dan pegun. Ia bukan ujian bias kecil.
2. **Under-resolved**: bukan degenerat tetapi minoriti < 5 bacaan, atau τ̂ = N/ESS > 4: **tidak diuji pada tahap posterior**; dikira dalam L1; direkod sebagai kelas `unresolved` dengan ralat tepat |r̂ − r| (oracle diketahui).
3. **Boleh diuji**: n_eff = N/τ̂ (τ̂ ≥ 1); λ = n_eff · min(r, 1 − r); λ ≥ 20 → z\* normal; λ < 20 → `scipy.stats.binomtest` exact (n = round(n_eff), k = round(m · n_eff)).
4. Penolakan: p < **α\* = 5e-8**. Tiada `mix_ok` yang meluluskan jejak degenerat; `mix_ok` hanya untuk kelas "boleh diuji" (R-hat ≤ 1.05, ESS ≥ 400).
5. Pecahan `unresolved` setiap (seed, langkah) ≤ 5%; jika dilanggar, langkah itu `inconclusive` dan G4-1 tidak boleh membuat update atas langkah itu tanpa keputusan yang dibekukan (ulang dengan rantai lebih panjang, atau henti).

## 3. L1: envelope daripada exact dan IID (menggantikan §3 Pindaan 50)

Setiap seed ∈ {17, 29, 43}, T = 300, Adam dipulihkan, B = 16, minibatch `SeedSequence([40, seed, t])`, trajektori exact dan K = 10 IID (M = 1,000):
- **Setiap langkah t**: δ_s(t) = 3 × median_k ‖θ_t^{iid,k} − θ_t^{exact}‖; B_rel,s(t) = 1.5 × kuantil 99% (merentas k, t′ ≤ t) bagi `rel_err` IID; kosinus minimum = 0.99.
- **Setiap 25 langkah** (12 checkpoint): ε_s(t) = 3 × median_k |L_dev(θ_t^{iid,k}) − L_dev(θ_t^{exact})|.
- **Peraturan L1 untuk hibrid (G4-1)**: bagi setiap seed, pelanggaran (d > δ, atau rel_err > B_rel, atau kosinus < .99, atau |ΔL_dev| > ε) ≤ 1% langkah dan tidak pernah 3 langkah berturut-turut.
- **Pengesahan envelope (leave-one-out)**: setiap replikat IID dinilai terhadap envelope yang dikira daripada 9 yang lain; ≥ 9/10 replikat setiap seed mesti lulus peraturan L1. Jika tidak: `g4_0_envelope_fail` (envelope terlalu ketat untuk dijadikan gate).
- **Sensitiviti bias (kuasa)**: untuk η ∈ {.05, .1, .2, .4}, trajektori exact-twin dengan r′ = σ(logit r + η) ditambah hingar IID: langkah pertama peraturan L1 dilanggar (atau tiada). η\* = η terkecil yang dikesan untuk ketiga-tiga seed dalam T = 300. G4-1 hanya boleh menuntut "tiada bias ≥ η\* dikesan".

## 4. Pengesahan null R2 (menggantikan §2 Pindaan 50)

- 10⁸ ujian (200 chunk × 500,000), rantai Markov dua keadaan pegun; r: separuh daripada oracle P48 (14,400, dibaca sahaja), separuh daripada {1e-4, 3e-4, 1e-3, .003, .01, .1, .5, .9, .99, .999, .9997}.
- **Strata nyata**: ρ ∈ {0, .2, .4, .55} (τ hingga ≈ 3.4, meliputi P44 2.8 dan P48 3.09); **strata tekanan** ρ ∈ {.7, .85} dilaporkan berasingan.
- **Lulus (strata nyata, agregat)**: penolakan pada α\* ≤ **7** daripada N_nyata (CP95 atas 1.3148e-7; union 72,000 → 0.00947 ≤ 0.01). Peluang lulus jika kadar sebenar = α\*: 0.867.
- **Pengawal per stratum** (7 bin r × 4 ρ = 28; n_s ≈ N/28): penolakan ≤ 2 setiap stratum.
- **Kelas degenerat**: sifar penolakan pada **semua** strata termasuk tekanan.
- Tuntutan hanya sah untuk **campuran (r, ρ) yang dijana**; G4-1 mesti merekod posterior di luar domain (r di luar bin, τ̂ > 4) sebagai `out_of_domain`, bukan lulus.

## 5. Kawalan L3 (USD 0, daripada artifak sedia ada)

Gunakan peraturan R2 dan pengiraan ralat tepat pada `.p43_results.json` (160 baris: OLD lawan CF, T1/T2/T3/C0) dan `.p41_results.json` (D lawan E):
- **Mesti ditandakan**: ≥ 18/20 run OLD pada T1 dan T2; kes P41 E seed 0 T1 (min .381125 lawan .40918).
- **Tidak boleh ditandakan**: 0/80 run CF pada keempat-empat sasaran (pada α\*); C0 OLD dan CF.
- T3 OLD (z̄ +3.4) deskriptif. Jika kawalan gagal: `g4_0_controls_fail`.

## 6. Sel kuasa (menggantikan 40 sel Pindaan 50)

r ∈ {.01, .1, .5, .9, .99} × anjakan logit ∈ {±.1, ±.2, ±.4, ±.8} × ρ ∈ {0, .4} = **80 sel**, 20,000 ujian setiap sel; anjakan dalam ruang logit (sentiasa sah, tiada pemotongan); `unresolved` dikira sebagai tidak dikesan. Ke-80 sel wajib ada; jadual kuasa deskriptif tetapi tidak boleh kosong.

## 7. Fail-closed dan provenance (menggantikan §5 dan kod `decide_g4_0`)

1. Setiap chunk menulis manifest: `spec_commit`, digest pokok kod (seperti `code_sha256`), `idx` (0–199), seed, n = 500,000, kiraan integer dalam [0, n] untuk setiap α; penulisan atomik.
2. Agregator menolak: ID berganda atau hilang, n ≠ 500,000, kiraan bukan integer atau di luar julat, digest tidak sama dengan kod semasa, atau chunk lama (spec berbeza).
3. Semua stage wajib (`traj`, `bias`, `null`, `control`, `power`, `final`); stage tiada → `g4_0_invalid`.
4. Jadual margin lengkap: δ(t) untuk t = 1..300, ε(t) untuk 12 checkpoint, tiga seed; δ > 0 dan finite, ε ≥ 0 dan finite, η\* direkod.
5. F2/F3 sebenar: pelaksanaan ujian unit secara programatik dan hash hasilnya direkod; ujian negatif untuk NaN, ε negatif, duplikasi, chunk lama, stage tiada, bentuk/pengekodan x salah (bentuk (32, n), nilai ∈ {0, 1}).
6. `zstar_test` menolak input tidak sah; ujian dua sisi sempadan λ = 20 memaksa kedua-dua mod.

## 7b. Verdict

`g4_0_invalid` → `g4_0_rule_fail` (null agregat/strata/degenerat) → `g4_0_controls_fail` → `g4_0_envelope_fail` → `g4_0_pass`.

## 8. Kos dan masa (jujur)

USD 0 (tiada Modal/GPU). Stage 0: ukuran warm 1,000 ujian × 3 ulangan dan satu langkah trajektori direkod sebelum run. Ukuran sedia ada: 0.41–0.93 ms/ujian warm; null 10⁸ pada 11 pekerja ≈ **1.0–2.4 j**; trajektori (exact + 10 IID + 4 lengan bias = 15 setiap seed, 3 seed, 300 langkah, 3 proses) ≈ **1–1.5 j**; kawalan dan kuasa ≈ 15 min. **Jumlah 2.5–4 j**; laptop hidup; null boleh disambung.

## 9. Had dan pendedahan

FIT-dev digunakan untuk kalibrasi ε (bukan ujian bebas); tiada locked test; penjana Markov ialah model stres, bukan keluaran sampler; kalibrasi ekor sehingga α\* = 5e-8; pooled CP sah untuk campuran yang dijana sahaja; margin heuristik (3×) diberi kuasa melalui η\*, bukan dijamin; τ̂ > 4 dan basin dalaman tersembunyi tidak dijamin ditangkap oleh L2 (L1 dan L3 menampungnya hanya setakat ralat yang kelihatan pada gradien); tiada tuntutan semantik atau cip.

## 10. Bukan skop 50a

G4-1, pemilihan sampler (A4/T4/CPU), bajet GPU, baseline B2/B2-d6/B1w setara, locked test, muat naik HF. Semuanya Pindaan 51 dan kelulusan pengguna.

## 11. Soalan terbuka untuk pengkritik

1. Adakah L1 (gradien/trajektori tepat) sebagai primer dan R2 sebagai sekunder reka bentuk yang betul, atau R2 patut kekal gate utama?
2. Adakah p degenerat (1 − r)^C sah di bawah hinton_init (rantai belum pegun) dan pembetulan apa diperlukan?
3. Adakah sempadan ρ nyata ≤ .55 dan τ̂ > 4 sebagai "under-resolved" munasabah; adakah strata 28 sel dan pengawal ≤ 2 mencukupi atau perlukan keyakinan serentak?
4. Adakah envelope leave-one-out dan η\* mencukupi untuk menjawab kritik kuasa, atau perlu estimand praktikal lain?
5. Apa yang terlepas daripada draf ini?
