# Ising B (IB, Pindaan 10): keputusan mengikut peringkat

23 November 2026.

- **Pradaftar:** [Pindaan 10](SENSE_MECHANISM_GATE_PROTOCOL.md), commit `b5155ac`, dibekukan sebelum kod IB ditulis.
- **Persekitaran:** R1–R4 ialah rujukan klasik CPU, dengan enumerasi tepat 2 × 64 state bagi setiap cue. R5 ialah simulator THRML. Tiada hardware.
- **Data:** SemCor dan holdout tidak dibaca.

## R1: Lean — LULUS

**Fail.** [IsingSelectorB.lean](../theory/IsingSelectorB.lean)
- **Arahan:** `cd theory && lake env lean IsingSelectorB.lean` menghasilkan exit 0, tanpa amaran.
- **Persekitaran:** Lean 4.36.0, Mathlib `fc4f59e5`.
- **Semakan:** 5 teorem, tiada `sorry`. `#print axioms` hanya memberi `propext`, `Classical.choice` dan `Quot.sound`.

| Claim | Teorem | Kandungan |
|---|---|---|
| IB-L2 | `star_marginal`, `star_posterior` | Jika emisi cue = `C_j · Σ_u g_j(h,u) / Z(h)`, marginal selector bagi berat star Ising atas semua blok leaf `Fin k → U` = `ρ(h) Π_j p_j(h)`. Selepas penormalan, ia sama dengan posterior campuran. Ini asas pemetaan THRML (R5) |
| IB-L1 | `evidence_perm`, `post_perm` | Melabel semula selector (contohnya flip h) mengekalkan evidence, dan posterior ikut dilabel semula |
| IB-L3 | `post_flat` | Emisi yang tidak bergantung pada h (κ = 0) memberi posterior = prior ternormal |

**Skop.** Identiti terhingga sahaja. Lean tidak menyemak JAX, Adam, ralat pensampelan atau data.

## R2: fixture enumerasi — LULUS

**Fail.**
- Model: [ising_selector_b.py](../word_energy/ising_selector_b.py).
- Ujian: [test_ising_selector_b.py](../tests/test_ising_selector_b.py).
- **Arahan:** `.venv/Scripts/python -m unittest tests.test_ising_selector_b` → 7/7 OK.

| Semakan Pindaan 10 | Keputusan |
|---|---|
| (a) Enumerasi bersama `(h, u₁, u₂)`, iaitu 2 × 64² state daripada tenaga star, memberi marginal h = posterior model | lulus, toleransi 1e-12 |
| (b) Flip h (κ, π dinegatifkan) memberi loss sama dan posterior terbalik | lulus, toleransi 1e-12 |
| (c) κ = 0 memberi `r = ρ` | lulus, toleransi 1e-12 |
| (d) Finite difference = autodiff (IB2, IB1) | lulus, rtol 1e-6 |
| (e) `score` (exp-matmul) = logsumexp langsung; `Σ_c p = 1`; loss dan posterior sama dengan pengiraan brute force | lulus, toleransi 1e-11 |
| (f) Tanda tenaga: `argmin_u E = sign(a + hκ)` bagi code seragam | lulus |
| IB1: posterior malar | lulus |

**Nota pelaksanaan.** Pindaan 10 menyatakan "code cue dan `b_c` daripada `initial('ising6', …)`". Namun `initial()` tidak menyediakan bias cue, jadi `b_c = 0` pada init. Code cue tetap diambil daripada `initial()`. Ini butiran pelaksanaan; keluarga model dan objektif tidak berubah.

## R3: sintetik dengan jawapan diketahui — GAGAL (`ib_cannot_recover_known_senses`)

**Run.**

| Perkara | Id / commit |
|---|---|
| Gate | `c40657b86c924543b02c814518d4d7d6` |
| Data | `949e3308…` (sama dengan B R3) |
| Kod | `f5bfcbe` (di-commit sebelum run) |

- **Latihan:** 9 run `ising-b-r3-{IB2,IB1,B1m}-seed{17,29,43}`, masing-masing 13–39 s.
- **Pasangan:** sama dengan B R3.

**Amaran awal yang direkod sebelum run.** Ujian asap pada generator seed 1 (1,500 update; bukan data R3) memberi IB2 AUC 50:50 .535, berbanding B2 .71. Loss IB juga lebih teruk daripada B1m. Spec tidak diubah kerana amaran ini.

**[Ukur] Gate beku.**

| Seed | IB2 AUC_bal 50:50 | Ambang (i) | (i) | CE IB1 − IB2 (dua-sense) | (ii) | IB1 = .5 (iii) |
|---|---:|---:|---|---:|---|---|
| 17 | .624 | .747 | gagal | −.009 | gagal | ya |
| 29 | .617 | .747 | gagal | −.005 | gagal | ya |
| 43 | .664 | .747 | gagal | −.004 | gagal | ya |

Gate (i) gagal 0/3 dan (ii) gagal 0/3, jadi **`R3_pass = false`**. R4 dan R5 tidak dijalankan.

**[Ukur] Deskriptif.** Nilai ialah julat atas seed.

| Ukuran | IB2 | B2 (R3 B) | Oracle |
|---|---|---|---|
| AUC_bal 50:50 | .62–.66 | .81–.83 | .99 |
| AUC_bal 90:10 | .936–.939 | .975–.978 | .997 |
| AUC_bb 90:10 | .84–.89 | .87–.91 | .98 |
| CE dua-sense: IB2 − B2 | **+.22 hingga +.24** (IB2 lebih teruk) | | |
| CE dua-sense: B1m − IB2 | **−.09 hingga −.10** (K=1 klasik lebih baik daripada IB2) | | |
| Penggunaan komponen dominan: satu / 50:50 / 90:10 | .94–.96 / **.71–.80** / .86–.88 | .89–.95 / .66 / .90 | — / .5 / .9 |
| ‖κ‖ purata: satu / 50:50 / 90:10 | 3.6–4.0 / 2.0–2.8 / 3.8–3.9 | | |

**[Inferens, menunggu critic]**
- **Selector spin memisahkan sense dengan baik pada 90:10**, hampir setara B2, termasuk sense minoriti.
- **Pada 50:50, pemisahannya separa.** Penggunaan komponen condong ke satu komponen (.71–.80, berbanding sebenar .5).
- **Selector tidak memperbaiki ramalan cue** (CE IB2 ≈ IB1).
- **IB secara keseluruhan meramal cue jauh lebih buruk daripada model klasik.**
  - Calon punca terkecil: **code cue Ising6 sebagai bottleneck kapasiti.** Ciri cue ialah tenaga bebas 6 spin di bawah medan `t`, jadi keluarga taburan cue `p(c | h)` yang boleh dicapai jauh lebih sempit daripada `e_c · t` (21-d).
  - Calon lain: pengoptimuman. Contohnya, `tanh` pada code cue dan κ yang besar pada perkataan satu-sense (perpecahan palsu yang tidak membantu CE).
- Mengikut §10.4, **critic checkpoint dipanggil**. Tiada lelaran IB tanpa pindaan baharu.

## Tafsiran disemak selepas critic (run `25757e201ec7410c97a59a57b8d8022f`)

Butiran penuh dalam [ISING_B_CRITIC.md](ISING_B_CRITIC.md). Verdict R3 (`ib_cannot_recover_known_senses`) **tidak diubah**. Semua diagnostik di bawah adalah post hoc.

**[Ukur, post hoc] Kegagalan berpunca daripada pengoptimuman, bukan kapasiti atau data.**
- **Bukan bug.** Exp-matmul sama dengan logsumexp langsung pada checkpoint terlatih (beza 7e-15).
- **Bukan `tanh` tepu atau tetapan latihan.** Hanya 1.5–3% parameter hampir tepu, dan tiada update yang di-clip.
- **Bukan kapasiti.** Apabila emisi difit terus kepada taburan cue sebenar generator, code Ising6 mencapai KL .146 dan AUC 50:50 **.985** (B21: .052 / .988).
- **Bukan data terhingga.** Dengan objektif data tak terhingga tepat (k = 2):
  - IB2 dari init beku kekal .51–.63, dengan komponen dominan .75–.95;
  - B2 naik ke .96.
- **Objektif sebenarnya memihak penyelesaian yang sejajar dengan sense.** Titik IB2 yang dibina daripada fit sense sebenar memberi objektif 4.258, lebih baik daripada 4.261–4.279 yang dicapai dari init, dengan AUC .984. Latihan tanpa label dari titik itu kekal sejajar (4.223, AUC .983).
- **Checkpoint terlatih senget sebelah.**
  - TV antara komponen ialah .49–.53, berbanding sebenar .72.
  - KL marginal ialah .26–.32, malah lebih buruk daripada IB1 (.22–.26). Ini menerangkan kegagalan gate (ii).

**[Lean]** [IsingBCritic.lean](../theory/IsingBCritic.lean) mengandungi 7 teorem. Ia lulus dengan exit 0, tiada `sorry`, dan hanya axiom standard.
- **C1:** setiap emisi IB ialah campuran cembung 64 taburan topik yang sama, dan hanya beratnya bergantung pada medan.
- **C2:** `F_c` adalah 1-Lipschitz (ℓ₁), jadi |score(+) − score(−)| ≤ 2‖κ‖₁. Checkpoint mencapai had ini, tetapi had ini tidak menyekat pemisahan.
- **C3:** dua cue dengan code yang sama tidak boleh dipisahkan oleh selector.

**[Inferens] Pembetulan tafsiran awal.** Tafsiran dalam §R3 yang menyebut "code Ising6 sebagai bottleneck kapasiti" **tidak disokong sebagai punca utama**. Kapasiti hanya menerangkan sebahagian jurang CE berbanding B2.

| Hipotesis | Status |
|---|---|
| "Selector spin Ising boleh membawa pemboleh ubah sense" | Tidak ditolak, selaras dengan IB-L2 |
| "Code Ising6 mencukupi untuk pemisahan" | Tidak ditolak |
| "Resipi Pindaan 10 menemui sense" | **Ditolak** |

**Hipotesis bersaing H_opt:** init membawa model ke lembah yang buruk. κ bermula kecil (.01), code cue rawak dengan `b_c = 0`, dan satu komponen menyerap marginal sebelum code menjadi bermaklumat.

**Tindakan yang dicadangkan critic (keputusan pengguna).** Buat pindaan baharu yang **hanya mengubah pengoptimuman**:
- **Kekal:** keluarga IB2, objektif, data R3, pasangan, gate dan seed.
- **Diubah:**
  - warm-start code cue dan `b_c` daripada IB1 terlatih;
  - init κ lebih besar;
  - bilangan restart tetap, dipilih menggunakan loss TRAIN sahaja.
- **Preflight:** objektif data tak terhingga.
- **Jika lulus:** H_opt disokong, dan R4 diteruskan.
- **Jika gagal:** pindaan berasingan untuk IB8 atau beberapa blok leaf.

## Audit Astra berbanding critic Claude

Audit penuh: [ASTRA_ISING_B_AUDIT.md](ASTRA_ISING_B_AUDIT.md). Run diagnostik Astra `cd1c1c51a8854b5ab71fab6f1b2b1afb` wujud dalam MLflow (FINISHED, artifact `config.json`, `diagnostic.json`, `run_contract.json`, `source_snapshot`). Nombor dalam run itu tidak diulang semula oleh Claude.

**Sepakat (dua audit bebas):**
- Bukan bug: exp-matmul = logsumexp (< 1e−14), 7 fixture lulus semula.
- Bukan `tanh` tepu: ~1.5–3% parameter |tanh| > .95.
- Bukan kapasiti: emisi Ising6 yang difit kepada taburan sebenar memberi AUC 50:50 .985 (Claude) / .987–.989 (Astra).
- Komponen IB2 kurang berbeza (TV .49–.53 berbanding B2 .75) dan senget sebelah (prior dominan .72–.81).
- Punca paling kuat ialah pengoptimuman/init. Verdict R3 kekal gagal 0/3.

**Tambahan daripada Astra:**
- [Ukur] Gradient awal κ 32–47 kali lebih kecil daripada gradient `a`. Ini menyokong mekanisme "satu komponen menyerap marginal sebelum κ aktif".
- [Ukur] Pada perkataan satu-sense, selector membantu TRAIN tetapi memburukkan CE EVAL sebanyak .042–.061. κ besar pada satu-sense ialah perpecahan palsu (overfit), bukan sense.
- [Ukur] Loss IB2 masih turun .010–.012 antara dua blok 1,000 update terakhir, jadi latihan belum mendatar sepenuhnya.
- [Ukur] Vector klasik 6-d hanya mencapai AUC .87–.89: code Ising6 (21 pekali per cue) lebih kaya daripada embedding linear 6-d.
- [Inferens] Had eksperimen populasi critic: ia guna dua cue sahaja, sedangkan R3 bercampur 2–4 cue.

**Berbeza: reka bentuk langkah seterusnya.**

| | Critic Claude | Astra |
|---|---|---|
| Diubah | warm start daripada IB1 + κ init lebih besar + R restart (pilih ikut loss TRAIN) | warm start daripada IB1 **sahaja** |
| Kekal | model, objektif, data, gate, seed | sama, ditambah init κ dan bilangan update |
| Kelebihan | peluang lulus lebih tinggi | satu pemboleh ubah: jika lulus, puncanya jelas |
| Kelemahan | jika lulus, tak tahu perubahan mana yang membantu | jika gagal, κ kecil masih calon punca |

[Inferens] Cadangan Claude: ikut reka bentuk Astra sebagai arm utama yang menentukan gate (satu pemboleh ubah, selaras dengan §5 ebm-training). Gabungan penuh critic boleh dipradaftar sebagai pindaan berasingan jika warm start sahaja gagal.

## Pindaan 11 R3: warm start daripada IB1 — GAGAL (`ib_opt_not_sufficient`)

- **Spec:** Pindaan 11, commit `39d7dbb` (dibekukan sebelum kod). **Kod:** `eab0913` (5 ujian baharu + 7 lama lulus sebelum run).
- **Gate:** run `6dd1fe40fc4646bda57b1d2b24719eb9`. Latihan: `ising-b-r3-IB2ws-seed*` (3 run), `ising-b-r3-IB2wsk-seed*` (3 run × 4 restart). Data dan pasangan sama dengan Pindaan 10. SemCor/holdout tidak dibaca.

**[Ukur] Gate beku (IB1 = .5 tepat: ya, semua seed).**

| Seed | IB2ws AUC_bal 50:50 | (i) ≥ .747 | CE IB1 − IB2ws | (ii) | IB2wsk AUC_bal 50:50 | (i) | CE IB1 − IB2wsk | (ii) |
|---|---:|---|---:|---|---:|---|---:|---|
| 17 | .524 | gagal | +.009 | lulus | .566 | gagal | +.016 | lulus |
| 29 | .535 | gagal | +.017 | lulus | .543 | gagal | +.019 | lulus |
| 43 | .552 | gagal | +.014 | lulus | .547 | gagal | +.014 | lulus |

Kedua-dua arm: (i) 0/3, (ii) 3/3, jadi `R3_pass = false` bagi IB2ws **dan** IB2wsk. Mengikut §11.3: **`ib_opt_not_sufficient`**. R4 tidak dijalankan.

**[Ukur] Deskriptif** (julat atas seed).

| Ukuran | IB2ws | IB2wsk | IB2 (Pindaan 10) | B2 |
|---|---|---|---|---|
| AUC_bal 50:50 | .52–.55 | .54–.57 | .62–.66 | .81–.83 |
| AUC_bal 90:10 | .64–.71 | .64–.71 | .94 | .98 |
| AUC_bb 90:10 | .53–.59 | .54–.60 | .84–.89 | .87–.91 |
| TV antara komponen (50:50) | .17–.26 | .24–.26 | .49–.53 | .75 |
| Prior dominan (50:50) | .62–.66 | .60–.66 | .72–.81 | |
| CE dua-sense arm − B2 | +.20 hingga +.22 | +.20 hingga +.22 | +.22 hingga +.24 | |
| CE B1m − arm | −.07 hingga −.08 | −.07 hingga −.08 | −.09 hingga −.10 | |
| Loss TRAIN penuh | 4.292–4.300 | 4.291–4.300 | 4.304–4.314 (post hoc) | |

- **Restart IB2wsk** (deskriptif, pemilihan ikut loss TRAIN): 12 restart semua memberi AUC 50:50 .528–.566. Beza loss TRAIN antara restart ≤ .003. Tiada restart yang berhampiran ambang.
- **[Ukur, post hoc, TRAIN sahaja]** Loss TRAIN penuh checkpoint Pindaan 10: IB1 4.327–4.336, IB2 4.304–4.314, B1m 4.271–4.276.

**[Inferens, menunggu critic]**
- **Warm start memburukkan pemisahan**, termasuk pada 90:10 (.94 → .64–.71), walaupun ia memberi loss TRAIN yang lebih rendah dan selector kini membantu CE (gate (ii) lulus 3/3, kali pertama).
- Ini bermakna, dalam keluarga IB pada data terhingga, **loss TRAIN yang lebih rendah tidak sejajar dengan pemisahan sense**. Selector digunakan untuk menampal sesuatu yang lain, bukan sense.
- Calon penjelasan terkecil: code Ising6 tidak dapat memodelkan marginal cue dengan baik (IB1 kira-kira .06 nats lebih buruk daripada B1m pada TRAIN), dan komponen kedua lebih menguntungkan jika digunakan untuk menampal misfit marginal itu, berbanding untuk memisahkan sense. Warm start daripada IB1 memulakan latihan tepat di titik misfit itu.
- Ini **bercanggah sebahagian** dengan dapatan critic sebelum ini, bahawa titik sejajar sense mempunyai objektif lebih baik. Dapatan itu menggunakan objektif populasi dua cue dan code yang difit kepada taburan per-sense sebenar (maklumat istimewa), jadi kedua-duanya boleh benar serentak. Ini perlu disemak oleh critic.
- Hipotesis H_opt dalam bentuk "init code cue ialah punca utama" **dilemahkan**. Mengikut §11.3, critic checkpoint dipanggil, dan langkah seterusnya memerlukan pindaan berasingan.

## Tafsiran Pindaan 11 selepas critic (run `2b850aa8d8354f4d8b2171ffe521bc24`)

Butiran penuh: [ISING_B_P11_CRITIC.md](ISING_B_P11_CRITIC.md). Verdict `ib_opt_not_sufficient` **tidak diubah**. Semua diagnostik post hoc; EVAL R3, SemCor dan holdout tidak dibaca oleh diagnostik baharu.

- **[Ukur] Bukan bug.** Warm start, draw κ, pasangan, `component_stats` dan pemilihan restart semuanya disemak bebas (beza ≤ 1e-14).
- **[Ukur] Tafsiran "misfit global" ditolak.** Pada objektif TRAIN R3 sebenar, titik IB2 sejajar sense (dibina daripada fit sense sebenar) memberi loss 4.228, dan selepas resipi beku 4.193–4.202 (AUC .98). Ini jauh lebih rendah daripada IB2ws/IB2wsk (4.291–4.300) dan B1m (4.271–4.276). "Loss lebih rendah tetapi pemisahan lebih buruk" hanya perbandingan setempat dalam lembah code yang buruk.
- **[Ukur] Misfit setempat disokong.** Bermula daripada code IB1, komponen kedua menampal misfit marginal (korelasi perpecahan dengan misfit .28–.42, dengan sense .14–.24). Pada κ = 0 gradient tepat sifar dan lengkungan negatif hampir di semua center, termasuk satu-sense, jadi arah pecahan dipacu misfit dan hingar sampel.
- **[Ukur] Kekuatan code ialah kuncinya.** Dengan code daripada fit sense dan κ kecil simetri (seperti IB2ws), latihan beku tetap memulihkan sense (AUC .94–.98).
- **[Ukur] Had gate (ii):** ia lulus hampir sepenuhnya melalui CE marginal; gain co-occurrence populasi IB2ws/wsk hanya −.003 hingga +.001.
- **[Lean]** [IsingBP11Critic.lean](../theory/IsingBP11Critic.lean): `pred_perm` (label komponen tidak mengubah ramalan, jadi objektif genap dalam κ apabila π = 0) dan `pred_identical` (komponen identik memberi gain co-occurrence tepat sifar). Disahkan semula oleh Claude: exit 0, axiom standard sahaja, tiada `sorry`.
- **[Inferens] Hipotesis H_code:** bottleneck ialah mempelajari code cue Ising6 yang bermaklumat sense. Code daripada init rawak atau IB1 tersangkut dalam lembah fit marginal yang κ, restart dan Adam tidak dapat keluar.

**Tindakan dicadangkan critic (keputusan pengguna): pradaftar "IB2-distill".** Init code Ising6, b, a dan κ dengan fit IB6 kepada emisi per-komponen checkpoint B2 bebas label (dilatih pada TRAIN), π daripada B2. Kawalan wajib: fit sama dengan κ = draw .01 dan π = 0. Lapor gain co-occurrence, bukan CE sahaja. Model akhir kekal Ising sepenuhnya; yang hilang ialah dakwaan latihan hujung-ke-hujung dalam keluarga Ising, kerana latihan memerlukan guru B2 klasik.

## Pindaan 12 R3: IB2-distill — LULUS (`ib_codes_recover_senses`)

- **Spec:** Pindaan 12, commit `c7a3e8f` (dibekukan sebelum kod). **Kod:** `de6e536` (5 ujian baharu + 12 lama lulus sebelum run).
- **Gate:** run `d9c277f6840c401981c79307428c26b1`. Latihan `ising-b-r3-{IB2d,IB2d0}-seed{17,29,43}`. Guru: `sense-b-r3-B2-seed*` (parameter sahaja). Data dan pasangan sama dengan Pindaan 10. SemCor/holdout tidak dibaca.
- **Persekitaran:** rujukan klasik CPU (enumerasi tepat). Bukan THRML, bukan hardware.

**[Ukur] Gate beku (IB1 = .5 tepat: ya).**

| Seed | IB2d AUC_bal 50:50 | CE IB1 − IB2d | IB2d0 AUC_bal 50:50 | CE IB1 − IB2d0 | (i) / (ii) kedua-dua arm |
|---|---:|---:|---:|---:|---|
| 17 | .840 | +.166 | .837 | +.161 | lulus / lulus |
| 29 | .830 | +.141 | .799 | +.123 | lulus / lulus |
| 43 | .842 | +.179 | .782 | +.116 | lulus / lulus |

Ambang (i) ialah .747. IB2d: (i) 3/3, (ii) 3/3. IB2d0 (kawalan yang menentukan): (i) 3/3, (ii) 3/3. Mengikut §12.4: **`ib_codes_recover_senses`**.

**[Ukur] Deskriptif** (julat atas seed).

| Ukuran | IB2d | IB2d0 | B2 | IB2 (P10) / IB2ws (P11) |
|---|---|---|---|---|
| AUC_bal 50:50 | .83–.84 | .78–.84 | .81–.83 | .62–.66 / .52–.55 |
| AUC_bal 90:10 | .95–.97 | .95–.97 | .98 | .94 / .64–.71 |
| AUC_bb 90:10 | .81–.88 | .81–.88 | .87–.91 | .84–.89 / .53–.59 |
| AUC 50:50 pada **init** (sebelum latihan) | .82–.84 | .60–.61 | | |
| Gain co-occurrence EVAL dua-sense: init → akhir | .12–.13 → .12–.13 | **.0001–.0002 → .10–.13** | | |
| CE dua-sense arm − B2 | +.05 hingga +.08 | +.07 hingga +.12 | | +.22 hingga +.24 (IB2) |
| CE B1m − arm | **+.06 hingga +.08** | +.02 hingga +.07 | | −.09 hingga −.10 (IB2) |
| TV antara komponen 50:50 | .68–.75 | .63–.70 | .75 | .49–.53 / .17–.26 |
| Prior dominan 50:50 | .67–.68 | .65–.71 | | .72–.81 |
| Loss TRAIN penuh: init → akhir | 4.210–4.223 → 4.191–4.202 | 5.10–5.40 → 4.216–4.254 | | 4.304–4.314 |
| Objektif fit distill (KL berwajaran, terpilih) | .110–.122 | sama | | |

**[Inferens]**
- **H_code disokong.** Dengan code Ising6 yang difit kepada guru B2, kawalan simetri IB2d0 (κ kecil, π = 0, gain co-occurrence ≈ 0 pada init) **menemui sense sendiri** semasa latihan beku: AUC 50:50 .60 → .78–.84, gain co-occurrence ≈ 0 → .10–.13. Selector tidak disalin; ia dipelajari.
- Kegagalan Pindaan 10 dan 11 berpunca daripada code cue, bukan selector spin, objektif atau kapasiti Ising6.
- IB2d setara B2 pada pemisahan (.83–.84 berbanding .81–.83) dan kini **meramal cue lebih baik daripada B1m klasik** (K = 1, parameter-matched), walaupun masih .05–.08 nats di belakang B2.
- Latihan mengekalkan code yang baik (IB2d: init .82–.84 → akhir .83–.84).

**Had yang mesti dilaporkan:**
- Resipi kini memerlukan **guru klasik B2** (softmax d = 21). Model akhir IB adalah Ising sepenuhnya (selector + blok leaf Ising6), tetapi dakwaan "IB boleh dilatih hujung ke hujung dalam keluarga Ising sahaja" **tidak** disokong.
- Data sintetik sahaja, 3 seed. Pseudoword (R4) dan THRML (R5) belum diuji; Pindaan 12 hanya meliputi R3. R4 memerlukan pindaan baharu (guru B2 R4 pw3b) dan keputusan pengguna.
- IB2d0 seed 43 paling dekat dengan ambang (.782) dan CE B1m − arm paling kecil (+.02).

## Pindaan 12: tafsiran disemak selepas critic Opus (run `ising-b-r3-p12-critic` = `6646fdb7b5e7493399c8de6d1329a81c`)

Butiran penuh: [ISING_B_P12_CRITIC.md](ISING_B_P12_CRITIC.md). Verdict `ib_codes_recover_senses` **tidak diubah**. Diagnostik baharu adalah post hoc, menggunakan window generator segar (seed 99991); EVAL beku, SemCor dan holdout tidak dibaca.

- **[Ukur] Keputusan lulus adalah tulen.** Tiada kebocoran: guru B2 hanya dilatih pada TRAIN, fit distill hanya membaca parameter B2, dan pasangan sama dengan Pindaan 10. Pada window segar, IB2d0 memberi .838 / .799 / .788 (seed 43 kekal ≈ .04 di atas ambang). Gain co-occurrence window segar IB2d0 ialah .115–.136 (B2 .14).
- **[Lean]** [IsingBP12Critic.lean](../theory/IsingBP12Critic.lean): pemetaan (t0, t1) ↔ (a, κ) ialah bijeksi yang mengekalkan emisi, tanda prior `π = pi_B0 − pi_B1` betul, dan posterior pada κ = 0, π = 0 tepat 1/2. Disahkan semula oleh Claude (exit 0, tiada `sorry`).
- **[Ukur] Kawalan post hoc** (resipi beku, AUC 50:50 pada window segar):
  - **C0** (code distill kekal, `a` daripada draw P10): .77 / .79 / .84, tetapi CE TRAIN lebih buruk daripada IB1 dalam 2/3 seed. Maklumat sense berada dalam code.
  - **M0** (code difit kepada marginal campuran B2, tanpa pecahan): .62 / .51 / .51. Kembali kepada kegagalan P10.
  - **R0** (pecahan guru diganti pecahan rawak sama saiz): .52 / .53 / .52. Latihan tidak menemui sense dan tidak mengekalkan pecahan itu. Kaveat: guru R0 lebih sukar difit (KL .24–.30).
- **[Ukur] Selepas latihan, κ IB2d0 sejajar dengan κ guru** (|cos| .75–.87, berbanding .31–.47 bagi draw awal). IB2d0 mewarisi kesilapan gurunya lebih kerap daripada seed B2 bebas (.58 berbanding .41–.51 bagi seed 17 dan 29; tiada lebihan pada seed 43).

**Pindaan tafsiran (menggantikan dua dakwaan dalam bahagian Pindaan 12 R3 di atas):**
- Ayat "IB2d0 **menemui sense sendiri**" dan "selector tidak disalin; ia dipelajari" adalah **dakwaan berlebihan**. Yang betul: pada κ = 0 posterior tepat 1/2, tetapi maklumat sense sudah berada dalam code dan `a` yang diwarisi daripada pecahan komponen guru. Latihan mempelajari κ dan π ke arah pecahan guru itu.
- **Tafsiran yang disokong:** dengan code Ising6 yang mewarisi pecahan komponen B2, IB mempelajari selector sehingga setara B2. Code yang hanya fit marginal (M0) atau mempunyai pecahan rawak (R0) tidak mencukupi.
- **H_code (versi sempit) disokong:** bottleneck P10/P11 ialah struktur pecahan dalam code, bukan kualiti fit marginal dan bukan sekadar sebarang pecahan.
- **Tidak disokong:** IB dilatih hujung ke hujung dalam keluarga Ising.
- **Hipotesis bersaing H_copy:** IB2d0 sebahagian besarnya melatih semula selector B2 di atas mampatan Ising6 emisi B2, jadi hasilnya mengikut kualiti guru. Ujian pembeza (belum dijalankan, perlu pradaftar): lengkung kebergantungan guru, iaitu distill daripada guru B2 yang dilemahkan (AUC guru ≈ .6–.83). Cerun ≈ 1 bermaksud H_copy; IB2d0 yang konsisten mengatasi guru lemah bermaksud latihan IB menambah nilai.

**Syarat untuk pradaftar R4 (cadangan critic):** IB2d0 kekal arm penentu; M0 (dan/atau R0) sebagai kawalan wajib, dengan lulus hanya jika IB2d0 lulus **dan** M0 gagal; lapor AUC/CE guru dan nisbah IB2d0/B2; baseline Ising hujung ke hujung (resipi IB2 P10 pada pw3b); deskriptif κ berbanding guru, pewarisan kesilapan, dan gain co-occurrence init/akhir; dakwaan ditulis sebagai "IB distill daripada guru klasik". Untuk R5, checkpoint ditag `trained_with_classical_teacher=true`.

**Ulasan Astra:** tertangguh kerana had penggunaan; rujuk [ASTRA_ISING_B_P12_REVIEW.md](ASTRA_ISING_B_P12_REVIEW.md) kemudian.

## Pindaan 13: lengkung kebergantungan guru — verdict beku `ib_adds_beyond_teacher` (tafsiran samar, critic dipanggil)

- **Spec:** Pindaan 13, commit `64596d7`. **Kod:** `d3659b3` (3 ujian baharu lulus sebelum run).
- **Run keputusan:** `b1c68f1bdedf4e0eaeeba86da6018a34` (`ising-b-r3-pindaan13-curve`). 15 titik `ising-b-r3-tcurve-U{U}-seed{s}`, masing-masing ≈ 105 s. U = 6000 menggunakan semula Pindaan 12.
- **Preflight:** replay guru U = 6000 seed 17 = `sense-b-r3-B2-seed17` tepat (beza maksimum 0.0).
- Rujukan klasik CPU; EVAL R3 dengan pasangan Pindaan 10. SemCor/holdout tidak dibaca.

**[Ukur] Titik** (`A_T` = AUC_bal 50:50 guru, `A_S` = pelajar IB2d0, Δ = A_S − A_T):

| U | seed 17: A_T → A_S (Δ) | seed 29 | seed 43 |
|---|---|---|---|
| 100 | .498 → .595 (+.097) | .505 → .572 (+.067) | .497 → .510 (+.014) |
| 200 | .496 → .516 (+.020) | .505 → .557 (+.052) | .501 → .555 (+.055) |
| 400 | .502 → .514 (+.012) | .507 → .503 (−.005) | .500 → .654 (+.154) |
| 800 | .548 → .643 (+.095) | .572 → .539 (−.034) | .503 → .531 (+.028) |
| 1600 | .603 → .629 (+.026) | .645 → .659 (+.014) | .601 → .658 (+.057) |
| 6000 (P12) | .829 → .837 (+.008) | .813 → .799 (−.013) | .834 → .782 (−.052) |

**[Ukur] Aturan beku:** 15 titik guru lemah (A_T < .75); min Δ = **+.043**; Δ > 0 dalam 13/15 (.87). Jadi **`ib_adds_beyond_teacher`**. Cerun OLS (deskriptif) = .78. Objektif fit distill meningkat dengan U (.015–.019 pada U = 100 hingga .083–.093 pada U = 1600; P12 .11–.12).

**[Inferens, menunggu critic] Mengapa tafsiran ini samar:**
- **Julat guru tidak seperti yang diharapkan.** 12/15 guru lemah berada hampir pada peluang (A_T .50–.57); hanya U = 1600 memberi guru separa (.60–.65). Tiada guru dalam .65–.80.
- **"Menambah nilai" di atas guru peluang mungkin hanya keupayaan IB sendiri.** Pelajar daripada guru peluang mencapai .50–.65, iaitu setanding IB2 hujung ke hujung Pindaan 10 (.62–.66). Ini kawalan yang sepadan dengan isyarat yang didakwa.
- **Pada guru separa (U = 1600), pelajar sedikit di atas guru** (+.014 hingga +.057, min +.032) tetapi kekal jauh di bawah ambang R3 (.747). Tiada bukti IB menguatkan guru separa ke tahap B2.
- **Pada guru kuat (6000), pelajar sama atau sedikit di bawah guru** (−.05 hingga +.01).
- Bacaan sementara: IB mengikut guru pada skala besar (cerun .78, ditambah keupayaan asas kecil sendiri), bukan menemui sense secara bebas. Verdict beku tidak diubah; critic Opus dipanggil kerana kawalan (IB P10) sepadan dengan isyarat yang didakwa.

## Pindaan 13: tafsiran disemak selepas critic Opus (run `ising-b-r3-p13-critic` = `9e25403436c048d591e3915df3540785`)

Butiran penuh: [ISING_B_P13_CRITIC.md](ISING_B_P13_CRITIC.md). Verdict beku `ib_adds_beyond_teacher` **kekal dalam rekod**, tetapi ia **artifak rekaan**. Ukuran baharu menggunakan window generator segar (seed 99991); EVAL beku, SemCor dan holdout tidak dibaca.

- **[Ukur] Tiada bug.** Pasangan sama dengan P10; init semua titik betul (κ draw P10, π = 0); hash sepadan.
- **[Ukur] Early stopping ialah tombol pelemahan yang buruk.** Pada U ≤ 400, pecahan guru sudah TV .21–.24 tetapi arahnya tidak berkaitan sense (korelasi dengan oracle .13–.21), jadi guru awal menyerupai kawalan R0 (pecahan rawak), bukan "guru sense yang lemah". AUC_bal hampir tidak bergantung pada magnitud pecahan, hanya arahnya.
- **[Lean]** [IsingBP13Critic.lean](../theory/IsingBP13Critic.lean): apabila semua titik lemah mempunyai A_T = c, aturan beku hanya menguji pelajar (tiada sebutan guru lagi); offset `.01ε` ialah satu-satunya pemecah simetri (dengan andaian Adam ekuivarian, tidak dibuktikan). Disahkan semula oleh Claude: exit 0, tiada `sorry`.
- **[Ukur] Pelajar daripada guru peluang berada di bawah IB hujung ke hujung P10**: −.077, CI90 [−.105, −.049]. Jadi "+.043 di atas guru" bukan nilai tambah sebenar.
- **[Ukur] Hingar Δ** datang daripada sensitiviti code terhadap guru peluang mana yang di-distill (SD .047 setiap titik), bukan hingar pengoptimuman (draw κ alternatif mengubah AUC ≤ .006). AUC makro bersifat bimodal setiap center: satu center tambahan yang diselesaikan ≈ +.045, lebih besar daripada margin .03.

**[Ukur] Gain pelajar mengikut kekuatan guru** (EVAL, bootstrap kluster seed, CI90):

| A_T guru | Gain berbanding guru | Gain berbanding IB dari kosong (P10) |
|---|---|---|
| ≈ .51 (U ≤ 800) | +.046 [+.018, +.075] | −.077 [−.105, −.049] |
| ≈ .62 (U = 1600) | +.032 [+.018, +.047] | +.014 [−.002, +.030] |
| ≈ .83 (U = 6000) | −.019 [−.039, +.001] | +.171 [+.140, +.203] |

- **[Ukur] Tiada penguatan guru separa:** pelajar menyelesaikan 7/9 center yang diselesaikan guru U ≤ 1600; pada U = 1600 hanya 1/0/2 center tambahan, kadar yang sama seperti pada guru peluang; pada U = 6000, 0 center tambahan.

**Pindaan tafsiran (menggantikan bacaan "menambah nilai"):**
- Data menyokong **H_copy+b**: `A_S ≈ .5 + α(A_T − .5) + b`, dengan α ≈ .8–1 dan b ≈ +.04–.06 (kira-kira satu center ditemui sendiri, bergantung pada code permulaan). **H_add tidak disokong.**
- Dakwaan yang dibenarkan: "dengan code Ising6 yang di-distill daripada guru klasik B2 bebas label, selector Ising mengekalkan kira-kira 80–100% pemisahan sense guru." Tidak dibenarkan: "IB menambah melebihi guru" atau "IB mempelajari sense sendiri".

**Ujian pembeza yang dicadangkan critic (belum dijalankan, perlu pradaftar):** putaran pecahan guru tanpa label, `t_wz = m_w ± |Δ_w|(cos θ·u_w + sin θ·r_w)`, yang mengekalkan magnitud pecahan dan TV komponen. Kebolehlaksanaan (guru sahaja): θ = 0/30/45/60/75/90° memberi A_T ≈ .84/.83/.78/.68/.57/.51. Reka bentuk: θ ∈ {45, 55, 65, 75}°, 3 seed, dengan aturan H_add hanya jika, atas titik A_T ∈ [.6, .8], min(A_S − A_T) ≥ .03 **dan** min(A_S − max(A_T, A_IB2 dari kosong)) ≥ .03.

**Syarat tambahan untuk R4 (jika diteruskan):** R4 ialah ujian pemindahan guru sahaja. Ukuran utama A_S/A_T atau Δ, dengan aturan lulus gaya H_copy (contohnya A_S ≥ A_T − .03 **dan** M0 gagal); IB2 dari kosong sebagai baseline; kiraan center yang diselesaikan dan pertindihan pelajar–guru sebagai deskriptif; R5 ditag `trained_with_classical_teacher=true`.

## Pindaan 14: ujian putaran θ guru — `ib_tracks_teacher` (seed berselisih, critic dipanggil)

- **Spec:** Pindaan 14, commit `35b7cba`. **Kod:** `c8a37ef` (3 ujian baharu lulus sebelum run).
- **Run keputusan:** `c7f07cf106944eaaaa25cad444aa8459` (`ising-b-r3-pindaan14-rotation`). 12 titik `ising-b-r3-rot{θ}-seed{s}`, ditag `trained_with_classical_teacher=true`.
- Rujukan klasik CPU; EVAL R3 dengan pasangan Pindaan 10. SemCor/holdout tidak dibaca.

**[Ukur] Titik** (A_T guru diputar → A_S pelajar IB2d0; A_0 = IB2 dari kosong P10: .624 / .617 / .664; center diselesaikan guru / pelajar / pelajar sahaja, daripada 10 center 50:50 [dibetulkan selepas critic: asalnya ditulis "20"]):

| θ | seed 17 | seed 29 | seed 43 |
|---|---|---|---|
| 45° | .766 → **.861** (6/7/2) | .752 → .738 (6/5/0) | .773 → .726 (6/5/0) |
| 55° | .705 → .717 (4/4/1) | .697 → .671 (3/3/1) | .715 → .742 (3/5/2) |
| 65° | .629 → .715 (0/4/4) | .628 → .575 (1/1/1) | .636 → .693 (0/4/4) |
| 75° | .555 → .675 (0/3/3) | .560 → .564 (0/0/0) | .564 → .646 (0/2/2) |

**[Ukur] Aturan beku:** 9 titik separa (A_T ∈ [.60, .80], iaitu θ = 45/55/65°); min(A_S − A_T) = **+.015**; min(A_S − max(A_T, A_0)) = **+.012**. Kedua-duanya di bawah +.03, dan yang pertama di atas −.03, jadi **`ib_tracks_teacher`** (H_copy+b). Cerun OLS (deskriptif) = .71.

**[Ukur] Deskriptif lain:**
- Min Δ titik separa mengikut seed: seed 17 **+.065**, seed 29 **−.031**, seed 43 +.012. Seed berselisih.
- Pelajar kadangkala menyelesaikan center yang guru tidak selesaikan: sehingga 4 center pada θ = 65° (seed 17 dan 43), tetapi 0–1 pada seed 29.
- CE pelajar − guru: −.43 hingga −1.05 nats. Guru yang diputar meramal cue dengan buruk (putaran merosakkan emisinya); latihan pelajar pada TRAIN membetulkan sebahagian besar ramalan itu.
- Gain co-occurrence pelajar menurun dengan θ: .06–.10 (45°) → .01–.04 (75°).

**[Inferens, menunggu critic]**
- Mengikut aturan beku, H_add **tidak disokong**: secara purata IB mengikut guru separa ditambah sedikit (+.01 hingga +.02), bukan menguatkan guru.
- Tetapi kesan ini tidak seragam. Pada seed 17 (dan sebahagiannya seed 43), pelajar menemui center yang guru tidak selesaikan, kerana latihan pada data membetulkan sebahagian arah pecahan yang diputar. Seed 29 tidak.
- Mengikut AGENT.md (seed berselisih), critic Opus dipanggil. Verdict beku tidak diubah.

## Pindaan 14: tafsiran disemak selepas critic Opus (run `ising-b-r3-p14-critic` = `1c1a14ceea47411f9a11b736158b1a91`)

Butiran penuh: [ISING_B_P14_CRITIC.md](ISING_B_P14_CRITIC.md). Verdict beku `ib_tracks_teacher` **kekal**. Ukuran baharu menggunakan window generator segar (seed 99991) dan latihan baharu pada TRAIN dengan resipi beku; EVAL beku, SemCor dan holdout tidak dibaca.

- **[Ukur] Tiada bug.** A_0 sama tepat dengan IB2 P10, init semua titik betul, dan `teacher.npz` = `rotate_teacher(B2, θ, s)` tepat. Pembetulan: AUC 50:50 dikira atas **10** center (bukan 20).
- **[Ukur] Pelajar tidak menerima pecahan guru.** IB2d0 membuang pecahan distill (κ ditetapkan semula ke draw P10, π = 0); pelajar hanya mewarisi code Ising6, `b` dan titik tengah `a`, kemudian mempelajari semula pecahan daripada TRAIN. Jadi θ menguji kualiti asas code yang diwarisi.
- **[Ukur] Guru diputar adalah rosak, bukan "separa sedar sense".** Penjajaran sense emisi guru jatuh daripada .66–.67 (tanpa putaran) ke .23–.54. Pelajar lebih sejajar daripada guru dalam 9/12 titik, tetapi sentiasa di bawah .66. corr(A_S, penjajaran pelajar) = .99, berbanding corr(A_S, A_T) = .72. [Inferens] Kes ketiga, **H_refit**: code membawa asas yang mengandungi sebahagian arah sense, dan IB memfit semula pecahan daripada data di dalam asas itu.
- **[Ukur] Perselisihan seed berpunca daripada sensitiviti code distill terhadap draw r**, bukan hingar pengoptimuman (menukar κ/susunan batch mengubah A_S ≤ .05, tetapi menukar code mengubahnya besar: θ = 65°, code s29 .56–.59 berbanding code s17 .72–.76) dan bukan draw r yang "buruk" bagi seed 29. Dua draw r tambahan bagi setiap seed (θ = 55/65°, 18 titik): seed 29 menjadi positif dengan satu draw baharu (+.06), seed 43 menjadi negatif (−.07/−.08); hanya seed 17 konsisten. **Min Δ atas 18 titik = +.008**, SD dalam seed .045 (≈ satu center).
- **[Ukur] Kuasa ujian rendah.** CI90 bootstrap kluster seed bagi min Δ separa beku ialah [−.017, +.047], meliputi 0 dan .03. Rekaan beku menggunakan satu r bagi setiap seed untuk semua θ, jadi tiga titik separa setiap seed tidak bebas.
- **[Ukur] Bila guru membantu:** A_S − A_0 positif dalam semua 6 titik θ ≤ 55° (+.05 hingga +.24), bercampur pada θ = 65/75°. Pelajar mengatasi IB dari kosong hanya apabila A_T ≳ .70. OLS: `A_S − .5 = .71(A_T − .5) + .076`.
- **[Lean]** [IsingBP14Critic.lean](../theory/IsingBP14Critic.lean): putaran mengekalkan norma pecahan, titik tengah dan sudut θ dengan u (dalam ruang medan 21-d sahaja); menutup jurang .015 ke margin memerlukan sekurang-kurangnya 3 flip daripada 90 AUC per-center; min pooled = min purata seed. Disahkan semula oleh Claude (exit 0, tiada `sorry`).

**Pindaan tafsiran:**
- **H_add tidak disokong; barisan ujian penguatan IB ditutup.** IB kadang-kadang membaiki guru separa (sehingga 4 center), tetapi tidak boleh dipercayai: tanda Δ bertukar dengan draw r.
- **Bacaan program P10–P14 (rujukan klasik CPU, sintetik R3):** IB hujung ke hujung gagal; dengan code Ising6 yang di-distill daripada guru klasik bebas label, selector Ising mencapai .78–.86 (setara guru); kualiti pelajar ditentukan oleh code yang diwarisi. **Dakwaan yang dibenarkan:** "selector Ising dengan code yang di-distill daripada guru klasik bebas label boleh mewakili dan membaca pecahan sense guru." **Tidak dibenarkan:** "model Ising mempelajari sense" atau "latihan Ising menambah melebihi guru". Tiada apa-apa dalam P10–P14 dijalankan pada THRML atau hardware.
- **Pilihan arah (keputusan pengguna):** (a) R4 pseudoword sebagai ujian pemindahan guru sahaja, dengan kawalan critic P12–P14 (IB2d0 penentu, M0/R0, laporan guru, aturan lulus `A_S ≥ A_T − .03` dan M0 gagal, IB2 dari kosong sebagai baseline, kiraan center, ≥ 2 draw bebas bagi sebarang tombol rawak, tag `trained_with_classical_teacher=true`); (b) laluan berbeza untuk pembelajaran code Ising-native (contohnya latihan sampler/PCD), soalan penyelidikan baharu yang memerlukan pradaftar sendiri; (c) hentikan barisan IB.

## Ulasan Terra (P12–P14 dan program) berbanding critic Opus

Ulasan: [ASTRA_ISING_B_P12_REVIEW.md](ASTRA_ISING_B_P12_REVIEW.md) (ditulis oleh Terra), [TERRA_ISING_B_P13_REVIEW.md](TERRA_ISING_B_P13_REVIEW.md), [TERRA_ISING_B_P14_REVIEW.md](TERRA_ISING_B_P14_REVIEW.md), [TERRA_ISING_B_PROGRAM_REVIEW.md](TERRA_ISING_B_PROGRAM_REVIEW.md). Tiada verdict beku diubah.

**Ralat yang Terra jumpa dan Claude sahkan [Ukur]:**
- **Metadata update salah.** Dalam P12 (`run_ising_b_distill.py`) dan P14 (`run_ising_b_rotation.py`), medan config `updates` / `student_updates` merekod 600 kerana ia diimport daripada `sense_gate_training.UPDATES` (600). Latihan sebenar menggunakan `optimise()` dengan `UPDATES` = 6000 daripada `run_sense_b`; sejarah latihan mempunyai 6000 baris. Hanya metadata yang salah, bukan latihan atau keputusan. 18 run yang terjejas ditag `erratum_updates_metadata` dalam MLflow, dan import dibetulkan untuk run akan datang.
- **Kos tidak tepat.** P12 mengulang fit distill untuk kedua-dua arm (18 restart, bukan 9; hasilnya deterministik dan sama). Pemasa bajet optimizer bermula selepas fit, jadi fasa guru/distill tidak dikawal oleh had 1800 s. Mod `eval-only` P13 masih menjalankan preflight latihan guru.

**Di mana Terra tidak bersetuju dengan critic Opus (dan bacaan Claude) [Ukur]:**
- **P14, "pelajar hanya mengatasi IB dari kosong apabila A_T ≳ .70" adalah terlalu kuat.** Dalam jadual P14 sendiri, pelajar mengatasi A_0 pada θ = 65° seed 17 (.715 berbanding .624) dan seed 43 (.693 berbanding .664), serta θ = 75° seed 17 (.675 berbanding .624), walaupun A_T < .70. Bacaan yang betul: semua 6 titik θ ≤ 55° positif; titik lebih lemah bercampur.
- **P14, "pelajar sentiasa di bawah penjajaran guru asal .66" tidak tepat:** seed 17 θ = 45° memberi .703 (guru asal .674).
- **P14, permutasi seed:** pertukaran label baris memberi p ≈ .04, tetapi θ = 55/65° berkongsi draw r; permutasi blok berpasangan memberi p ≈ .22. Kesan seed tidak signifikan apabila struktur rekaan dihormati.
- **P14, tombol θ bergantung pada koordinat guru:** menskalakan embedding dan medan secara songsang mengekalkan logit B2 (beza 3.6e-15), tetapi θ selepas penskalaan mengubah emisi (TV .26–.37 berbanding putaran asal). Jadi "θ" bukan kuantiti intrinsik guru.
- **P13:** H_copy+b sesuai sebagai penerangan deskriptif, bukan mekanisme sebab-akibat yang terbukti.
- **Program:** frasa "kualiti pelajar ditentukan oleh code" terlalu kuat (`a`, `b`, guru, draw dan latihan juga berubah). Larangan "model Ising mempelajari sense" perlu berlingkup pada **pembelajaran code dari kosong dengan resipi yang diuji**; selector memang dilatih memisahkan sense selepas distill. CI P14 [−.017, +.047] tidak menolak tambahan kecil; menutup barisan H_add ialah keputusan keutamaan, bukan penolakan statistik.

**Persetujuan:** Opus dan Terra bersetuju bahawa tiada bug yang mengubah keputusan, verdict P13 ialah artifak guru peluang, H_add tidak disokong oleh aturan beku, dan dakwaan "selector Ising dengan code yang di-distill daripada guru klasik bebas label boleh membaca pecahan sense guru" disokong pada R3 sintetik.

**Cadangan arah:** kedua-duanya memilih **(a) R4 pseudoword sebagai ujian pemindahan guru** (Opus: hentikan barisan penguatan; Terra: (a)). Terra menambah syarat wajib selain senarai critic Opus: **guru mesti melepasi null berpasangan sebelum kriteria pemindahan digunakan** (jika tidak, guru peluang dan pelajar peluang boleh lulus margin .03 bersama); tetapkan unit analisis berkelompok, bilangan seed guru, aturan R0, agregasi, bajet dan pengendalian kegagalan sebelum EVAL; laporkan kos guru dan distill.

## Pindaan 15 R4 pseudoword: ujian pemindahan guru — `transfer_not_specific` (critic dipanggil)

Run keputusan `ising-b-r4-pindaan15` = `480712b031e54215bdc4f35ef5ac3bce`. 12 run latihan (`ising-b-r4-{IB2d0,M0,R0,IB2}-seed{17,29,43}`). Persekitaran: rujukan klasik CPU, tiada THRML/hardware. Evaluator menghasilkan semula B2 Pindaan 9 R4 dengan tepat (`macro_auc` .5802, semakan identiti lulus sebelum keputusan). 15 sasaran `random:50:50`.

**Gate beku [Ukur]:**

| Ujian | Hasil |
|---|---|
| (G) guru B2 | LB gabungan > 0, 3/3 seed > q97.5 null: **lulus** |
| (T1) IB2d0 | LB > 0, 3/3 seed: **lulus** |
| (T2) LB95 (IB2d0 − B2) > −.03 | −.0252: **lulus** |
| (T3) M0 gagal | M0 LB > 0, 3/3 seed: **gagal** (M0 juga memisahkan) |

Jadi verdict beku ialah **`transfer_not_specific`**: pelajar membaca pecahan sense guru hampir sama baik dengan guru, tetapi kawalan M0 (distill marginal, tanpa pecahan guru) juga lulus. Pecahan yang diwarisi tidak terbukti diperlukan.

**AUC_bal 50:50 makro (min seed; per seed 17/29/43) [Ukur]:**

| Skorer | AUC | − null, CI95 | Seed |
|---|---|---|---|
| B2 (guru) | .580 | [.043, .120] | .588 / .571 / .582 |
| IB2d0 (penentu) | .569 | [.033, .114] | .563 / .557 / .588 |
| M0 (kawalan marginal) | .562 | [.030, .102] | .567 / .576 / .543 |
| R0 (guru diputar 90°) | .556 | [.030, .085] | .544 / .564 / .561 |
| IB2s (IB dari kosong, resipi P10) | .583 | [.047, .125] | .573 / .588 / .587 |

**Beza berpasangan (bootstrap sasaran, CI95) [Ukur]:** IB2d0 − B2 −.011 [−.025, +.006]; IB2d0 − M0 +.007 [−.009, +.023]; IB2d0 − R0 +.013 [−.003, +.032]; **IB2d0 − IB2s −.013 [−.022, −.005]**; IB2s − B2 +.003 [−.014, +.020]; M0 − B2 −.018 [−.043, +.006].

**Deskriptif lain [Ukur]:**
- Nisbah `(A_S − .5)/(A_T − .5)` = .86.
- Sasaran dengan AUC > .6: guru 5, pelajar 3, kedua-dua 3, pelajar sahaja 0.
- Sel aa: B2 .572, IB2d0 .569, M0 .567, R0 .550, IB2s .584.
- Sel bb: B2 .545, IB2d0 .539, M0 .517, R0 .541, IB2s .547. Hanya R0 mempunyai LB > 0; bb lemah bagi semua skorer.
- CE held-out-cue PW-EVAL: B2 7.116 < IB2s 7.127 < B1w 7.175 < IB2d0 7.196 < M0 7.209. IB2d0 lebih teruk daripada B2 (−.080 [−.090, −.070]) dan daripada IB2s (−.069), tetapi lebih baik daripada M0 (+.013).
- Objektif fit distill: IB2d0 .307–.317, R0 .335–.340, M0 .234–.242.
- Kos: latihan guru ≈ 61–66 s, fit split 776–966 s, fit M0 ≈ 413–425 s, IB ≈ 67 s. Run paling panjang ≈ 18 min, di bawah had 2 jam. Jumlah masa fit ≈ 104 min CPU.

**Penyimpangan daripada spesifikasi beku [Ukur]:** sel deskriptif 70:30 (bal, bb) dan 90:10 (bb) yang disenaraikan dalam §15.4 **tidak dilaksanakan** dalam `run_ising_b_r4.py`. Hanya 50:50 (bal/aa/bb) yang dilaporkan. Gate tidak terjejas kerana ia hanya menggunakan 50:50. Penyimpangan ini diserahkan kepada critic.

**Bacaan awal (sebelum critic) [Inferens]:**
- Pada R4, **IB dari kosong (IB2s) sudah setara guru** (.583 berbanding .580) dan sedikit lebih baik daripada IB2d0. Ini berbeza dengan R3 sintetik (P10/P11), di mana IB dari kosong gagal. Jadi pada pseudoword, distill daripada guru tidak diperlukan untuk prestasi ini.
- M0 dan R0, yang tidak mewarisi pecahan guru, juga di atas null. Ini selaras dengan bacaan bahawa sebahagian besar isyarat datang daripada latihan selector IB atas teks itu sendiri, bukan daripada pecahan yang di-distill.
- Dakwaan yang dibenarkan: pada R4 pseudoword, selector IB (distill atau dari kosong) memisahkan sense pseudoword di atas null pada tahap guru B2. Dakwaan "IB memindahkan pecahan sense guru secara khusus" **tidak** disokong oleh aturan beku.
- Hanya 15 sasaran, jadi CI lebar. Beza antara arm ±.02 tidak dapat dibezakan selain IB2d0 − IB2s.

## Pindaan 15: tafsiran disemak selepas critic Opus (run `ising-b-r4-p15-critic` = `a274f99bc2a942a9b992da93cbaccc8c`)

Nota: [ISING_B_P15_CRITIC.md](ISING_B_P15_CRITIC.md). Lean: `theory/IsingBP15Critic.lean`, 7 teorem; `lake env lean` exit 0, tiada `sorry`, aksiom standard sahaja. Lean hanya menyemak peraturan keputusan yang ditranskripsi, bukan Python atau AUC. **Verdict beku `transfer_not_specific` tidak berubah.** Pengiraan, evaluator (B2 sama tepat dengan P9) dan log semuanya bersih.

**Pembetulan kepada bahagian di atas [Ukur, disahkan Claude daripada `results.json` run keputusan]:** sel 70:30 dan 90:10 **sudah dikira** dan dilog. Hanya ringkasan aku yang tidak melaporkannya, jadi tiada penyimpangan pelaksanaan. Sel-sel itu:

| Sel | B2 | IB2d0 | M0 | R0 | IB2s | IB2d0 − B2 (CI95) |
|---|---|---|---|---|---|---|
| 70:30 bal (14 sasaran) | .565 | .543 | .548 | .523 | .555 | −.022 [−.050, −.001] |
| 70:30 bb | .575 | .534 | .553 | .517 | .551 | −.042 [−.078, −.008] |
| 90:10 bb | .555 | .539 | .542 | .542 | .548 | −.017 [−.034, −.000] |

Pada sel tidak seimbang, IB2d0 lebih rendah daripada guru secara konsisten. IB2d0 − M0 tetap tidak jelas (−.019 hingga +.002).

**Tafsiran yang dipinda:**
1. [Inferens] **Pemindahan khusus guru tidak dapat dikenal pasti pada R4.** IB dari kosong sudah setara guru (IB2s .583 berbanding B2 .580), jadi tiada ruang untuk pemindahan kelihatan. T3 ialah ujian null pada kawalan, bukan ujian berpasangan IB2d0 berbanding M0 [Lean: dua contoh balas]. Dengan 15 sasaran, beza minimum yang boleh dikesan (kuasa 80%) ≈ .023 bagi IB2d0 − M0.
2. [Ukur] **M0 ialah kawalan "tanpa pecahan" yang adil.** Tiada arm mewarisi κ guru (`init_from_fit`: κ = draw .01, π = 0), jadi pemisahan selector datang daripada latihan IB. M0 masih mewarisi geometri cue korpus guru. Korelasi AUC per sasaran IB2d0–IB2s ialah r = .98.
3. [Ukur] **Distill merugikan pada R4:** IB2d0 − IB2s = −.013 [−.022, −.005], dan CE IB2d0 lebih teruk .069 daripada IB2s. Objektif fit ≈ 2.7× nilai R3.
4. [Ukur + Inferens] **Kesimpulan program "IB tidak mempelajari code sendiri dengan resipi yang diuji" dihadkan** kepada R3 sintetik dengan topik sense bebas per center. Ia tidak dibawa ke teks.
5. **Hipotesis bersaing H_shared [Inferens]:** resipi IB P10 mempelajari code bermaklumat sense apabila profil cue setiap sense juga muncul pada center lain dalam korpus. Kegagalan R3 berpunca daripada generator (topik unik per sense), bukan daripada keluarga IB. Bukti awal [Ukur, **post hoc**, 2 seed, seed 4242, critic]: IB2 dari kosong .61–.62 dengan topik bebas, .935–.968 dengan topik dikongsi. Ini **bukan** keputusan beku. Ujian H_shared yang sah memerlukan pradaftar baharu (≥ 3 seed, tahap perkongsian dikawal; ramalan: lulus .747 pada shared dan gagal pada independent).

**Dakwaan yang dibenarkan selepas P15:** pada R4 pseudoword, selector IB (distill atau dari kosong) memisahkan sense pseudoword di atas null pada tahap hampir sama dengan guru klasik B2. Peranan khusus guru tidak dapat dikenal pasti. **Tidak dibenarkan:** "IB memindahkan pecahan guru secara khusus" dan "Ising tidak boleh mempelajari sense" (di luar R3 topik bebas).

**Pilihan seterusnya (keputusan pengguna):** (a) pradaftar ujian H_shared pada sintetik, murah dan pada CPU; (b) R5 THRML dengan IB2s, yang tidak memerlukan guru, sebagai calon; (c) hentikan barisan IB. Semuanya memerlukan pindaan berasingan.

## Ulasan Terra P15 berbanding critic Opus

Ulasan: [TERRA_ISING_B_P15_REVIEW.md](TERRA_ISING_B_P15_REVIEW.md). Terra menjalankan semula Lean (exit 0, aksiom standard) dan `tests.test_ising_b_r4` (5 lulus), menyemak hash 12 checkpoint, dan mengesahkan sel 70:30/90:10 [Ukur]. Verdict tidak berubah.

**Persetujuan:** verdict dikira dengan betul. T3 bukan ujian berpasangan. Manfaat khusus guru tidak terbukti pada R4. Dakwaan "IB tidak belajar code sendiri" dihadkan kepada R3. H_shared wajar diuji secara prospektif.

**Pembetulan yang diterima Claude [Inferens]:**
- **Item 2 pindaan critic di atas terlalu kuat.** "Pemisahan selector datang daripada latihan IB" hanya tepat jika κ = 0. Init P15 menggunakan κ rawak kecil (.01·N), jadi posterior awal boleh sedikit bergantung pada cue. Bacaan yang betul: arah split guru tidak disalin ke κ, tetapi asal setiap pemisahan akhir tidak ditentukan.
- **M0 tidak bebas sepenuhnya daripada guru.** Marginal ialah campuran komponen dan prior guru, jadi M0 lulus hanya menunjukkan bahawa fit eksplisit kepada emisi komponen tidak diperlukan, bukan bahawa pengaruh guru diasingkan.
- **T2 lulus dengan tipis** (LB −.0252, .0048 di atas margin). Bootstrap sasaran tidak meliputi variasi seed, draw pseudoword atau korpus baharu. MDE ≈ .023 ialah anggaran kasar.
- **Penjelasan R3 berbanding R4 lebih luas:** saiz data, vocab, kesukaran dan kriteria gate (R3 separuh jurang oracle; R4 di atas null) juga calon. H_shared hanyalah satu daripadanya.
- **Terra mengakui** cadangan R4 asalnya (T3 berasaskan M0 gagal null) mempunyai had reka bentuk yang kini terdedah.

**Tindakan seterusnya (Opus dan Terra bersetuju):** pradaftar eksperimen sintetik H_shared berpasangan. Generator independent dan shared dipadankan (bilangan center, vocab, window, prevalens, bajet), dengan ≥ 3 seed generator bebas × 3 seed latihan berpasangan, analisis berkelompok mengikut seed generator, serta sel 50:50 dan minoriti. Memerlukan keputusan pengguna.

## Pindaan 16: ujian sintetik H_shared — `h_shared_supported` (kawalan dalaman 90:10 juga bergerak, critic dipanggil)

Run keputusan `ising-b-p16-decision` = `2e4812f06884497bbcd07c72eec0d74d`. Terdapat 60 latihan (`ising-b-p16-{IB2,B2}-g{G}-{cond}-seed{s}`):
- 2 dijalankan di CPU laptop (`cpu_gpu_simulator`), termasuk latihan kesetaraan.
- 58 dijalankan di Modal CPU (`remote_simulator`, 2 core, 2 GiB, Linux gVisor), dengan imej dipin kepada JAX 0.12.0.1, numpy 2.5.4, optax 0.2.9 dan scipy 1.18.1.

Persekitaran: rujukan klasik float64. Tiada THRML atau hardware.

**Kesetaraan Modal berbanding laptop [Ukur]** (run `ising-b-p16-modal-equivalence`): beza loss akhir 3.2e-12, beza AUC 0, beza parameter maksimum 5.8e-10, semuanya dalam toleransi 1e-6. Oleh itu Modal digunakan untuk baki latihan.

**Kos [Ukur]:** latihan 8–37 s setiap satu (median 17 s), jumlah ≈ 20 min CPU. Masa sebenar di Modal ±3 minit (detached, serentak). Anggaran kos Modal < $0.10.

**Insiden pelaksanaan [Ukur]:** dua cubaan awal `--mode all` gagal kerana sambungan klien terputus (`StreamTerminatedError: Connection lost`) sebelum ada latihan yang dilog. Cara pelaksanaan kemudian ditukar:
- Data TRAIN dimuat naik sekali ke Volume, dengan semakan hash di container.
- Latihan dijalankan secara detached dan menulis hasil ke Volume, kemudian dikutip dan dilog di laptop.

Teras latihan, data dan aturan tidak berubah. Ini perubahan pengangkutan sahaja.

**Gate beku [Ukur]:** oracle AUC_bal 50:50 ialah .992–.994 pada semua sel, jadi generator sah.

| Generator | IB2s independent | IB2s shared | Δ_g | Gate (i) ind / sh |
|---|---|---|---|---|
| 20261201 | .556 | .981 | +.426 | gagal / lulus |
| 20261202 | .574 | .952 | +.379 | gagal / lulus |
| 20261203 | .564 | .944 | +.380 | gagal / lulus |
| 20261204 | .554 | .981 | +.427 | gagal / lulus |
| 20261205 | .548 | .960 | +.412 | gagal / lulus |

Keputusan: shared lulus 5/5, independent lulus 0/5, Δ_g > 0 bagi 5/5, dan min Δ = +.405 (≥ .10). Verdict beku: **`h_shared_supported`**. Semua 15 pasangan (generator, seed) mempunyai Δ antara +.315 dan +.453.

**Deskriptif [Ukur]** (min atas 5 generator × 3 seed):

| | IB2s ind | IB2s sh | B2 ind | B2 sh |
|---|---|---|---|---|
| 50:50 bal | .559 | .964 | .879 | .984 |
| 90:10 bal (**tidak dikongsi**) | .840 | .982 | .950 | .992 |
| 90:10 bb | .717 | .947 | .883 | .953 |
| CE semua window | 4.680 | 4.418 | 4.333 | 4.209 |
| Perpecahan palsu satu-sense (center 0–9) | .099 | .133 | .086 | .075 |

- B2 juga naik dalam keadaan shared: Δ 50:50 ialah +.040 hingga +.153 mengikut generator.
- **Penting [Ukur]:** kumpulan 90:10, yang sengaja **tidak** dikongsi dan sepatutnya menjadi kawalan dalaman, turut naik bagi IB2s (.840 → .982). Kesan perkongsian bukan terhad kepada center yang dikongsi. Ia mengubah pembelajaran code secara global.

**Bacaan awal (sebelum critic) [Inferens]:**
- Dalam keadaan shared, IB dari kosong benar-benar mempelajari sense (≈ .96, hampir oracle), dan dalam independent ia gagal (≈ .56). Ini menghasilkan semula kegagalan R3 dan menunjukkan generator, bukan keluarga IB, yang menentukannya.
- Tetapi kawalan 90:10 juga naik. Mekanismenya mungkin bukan "sense yang dikongsi mudah dipelajari" secara tempatan. Penjelasan alternatif: keadaan shared mempunyai **lebih sedikit topik berbeza yang digunakan** (50, berbanding 90 dalam independent: 10 + 20 + 20 daripada center 0–29, ditambah 40 topik baharu dalam independent sahaja). Jadi beban code Ising6 untuk 300 cue lebih ringan. Setiap sense 50:50 pula dilihat ≈ 5× lebih banyak dalam TRAIN (300 + 2 × 600 kejadian berbanding 300). Ini **beban/kekerapan topik**, satu pengacau yang tidak dikawal oleh reka bentuk beku. Ia perlu dibezakan sebelum dakwaan "perkongsian merentas center" dibuat dengan kuat.
- Dakwaan beku yang dibenarkan (§16.4) kekal: pada generator ini, perkongsian membolehkan resipi P10 dari kosong lulus gate R3, dan tanpa perkongsian ia gagal. Mekanisme khususnya belum dikenal pasti.

## Pindaan 16: tafsiran disemak selepas critic Opus (run `ising-b-p16-critic` = `d5ecac5da2d9420fa60707f3d510bb9c`)

Nota: [ISING_B_P16_CRITIC.md](ISING_B_P16_CRITIC.md). Lean: `theory/IsingBP16Critic.lean`, 7 teorem; Claude menjalankan semula `lake env lean`, exit 0, tiada `sorry`, aksiom standard. **Verdict beku `h_shared_supported` tidak berubah.** Pengiraan, padanan antara keadaan dan pengangkutan Modal disahkan bersih (60 checkpoint dinilai semula; loss konsisten dengan log).

**Erratum (disahkan Claude) [Ukur]:**
1. **Kumpulan 90:10 bukan kawalan.** Formula beku `10 + ⌊j/2⌋` untuk j < 40 merangkumi center **10–29** (disahkan: set = {10, …, 29}). Jadi setiap sense 50:50 **dan** 90:10 (termasuk sense minoriti) dikongsi oleh **satu** center tambahan. Ayat prosa dalam spesifikasi §16.1 ("setiap sense center 50:50 dikongsi oleh tepat dua center; 90:10 tidak dikongsi") bercanggah dengan formula. Kod dan fixture mengikut formula. Ini kesilapan Claude semasa menulis spesifikasi. Aturan gate hanya menggunakan 50:50, jadi verdict tidak terjejas, tetapi bacaan "kawalan 90:10 turut naik" dalam bahagian keputusan di atas **tidak sah**.
2. **Pendedahan:** sense 50:50 dilihat ≈ **3×** (300 + 600 kejadian TRAIN), bukan 5×. Sense minoriti 90:10 dilihat ≈ 11× (60 + 600).
3. **Pembahagian latihan:** **1** di laptop (seed 17 kesetaraan) dan **59** di Modal. Latihan seed 29 g20261201 independent datang daripada cubaan Modal pertama (`train_remote`, teras yang sama), bukan dari laptop.

**Diagnostik post hoc critic** [Ukur, post hoc, generator segar 99161–99163 × 3 seed, 45 latihan IB2 tempatan; bukan keputusan beku]:

| Keadaan | AUC_bal 50:50 |
|---|---|
| independent | .588 |
| shared (seperti dijalankan) | .955 |
| shared50 (seperti prosa: hanya 50:50, dua kali) | .988 |
| relabel50 (cue dan pendedahan sama, tetapi dilabel semula ke center sendiri, tanpa center lain) | .620 |
| base30 (50 topik, tiada data tambahan) | .650 |

- Apabila 90:10 benar-benar tidak dikongsi (shared50), ia **tidak** naik (.809 berbanding .867 independent).
- Lebih banyak data per sense (relabel50) dan lebih sedikit topik (base30) **tidak** menerangkan kesan itu.

**Tafsiran yang dipinda [Inferens]:**
- Syak pengacau "bilangan topik / beban code" dalam bahagian keputusan **ditolak** oleh diagnostik post hoc. Mekanisme yang paling selaras ialah **anchor**: sesuatu sense juga muncul sebagai satu-satunya sense bagi center lain. Center satu-sense itu "mengajar" code Ising untuk topik tersebut, dan center dua-sense kemudian boleh membezakannya.
- H_shared disokong dalam bentuk **anchor yang lebih sempit**, pada data sintetik bersih sahaja. B2 juga mendapat manfaat, jadi kesan ini tidak khusus kepada Ising.
- Kesimpulan P10–P14 "IB tidak boleh belajar code sendiri" dihadkan kepada data **tanpa anchor satu-sense**.
- Bacaan R4 (IB2s ≈ B2) selaras dengannya, tetapi belum disahkan. Ia memerlukan semakan sama ada perkataan komponen pseudoword kekal sebagai center (anchor) dalam data pw3b.
- **Pesaing yang tinggal:** ketulenan anchor. Jika anchor hanya bertindih sebahagian dengan sense, AUC sepatutnya jatuh. Ini belum diuji.

**Satu tindakan seterusnya (critic): revise explanation**, iaitu erratum ini. Ujian ketulenan anchor atau semakan anchor dalam pw3b memerlukan keputusan pengguna dan pindaan berasingan.

## Ulasan Terra P16 berbanding critic Opus

Sumber: `notes/TERRA_ISING_B_P16_REVIEW.md` (HEAD `1cccba6`).

**Persetujuan [Ukur/Inferens]:**
- Verdict beku `h_shared_supported` kekal.
- 90:10 memang dikongsi mengikut formula.
- Pendedahan sense 50:50 ≈ 3×; minoriti 90:10 ≈ 11×.
- Pembahagian latihan: 1 tempatan dan 59 Modal.
- `relabel50` melemahkan penjelasan "lebih data sahaja".
- Lean `IsingBP16Critic.lean`: exit 0, dengan axiom standard sahaja.

**Pembetulan dan pengehadan [Inferens]:**
- **R4 bukan anchor perkataan komponen.** pw3b menukar token `b → a` sebelum window dibina [Ukur, daripada kod sahaja], jadi `b` tidak kekal sebagai center berasingan. Bacaan R4 dalam erratum P16 di atas ("selaras dengan anchor") **ditarik balik**. P16 tidak menerangkan R4.
- **Pengacau belum diasingkan sepenuhnya.** `relabel50` serentak mengubah ketulenan, bilangan center aktif dan kekerapan gradient setiap center. Kesimpulan yang selamat: jumlah pendedahan sahaja dan bilangan topik sahaja, dalam kawalan yang diuji, tidak cukup menerangkan jurang. Bilangan topik belum ditolak secara umum.
- **Center satu-sense masih ada κ/π sendiri.** Model tidak memaksa center satu-sense diterangkan oleh `a` sahaja.
- **Pengangkutan Modal.**
  - Input disemak dengan hash dan hasil konsisten.
  - Hash checkpoint pula dikira di laptop, bukan di container.
  - Nama fail output tiada hash input, dan tiada manifest worker.
  - Risiko fail lama atau tidak sepadan ditandakan untuk run akan datang; tiada bukti ia berlaku di sini.

**Tindakan:** pengguna memilih ujian ketulenan anchor, iaitu **Pindaan 17** (dibekukan dalam protokol). Pembaikan pengangkutan Terra (Volume baharu, nama berhash, manifest SHA di container) dimasukkan ke §17.5.

## Pindaan 17: ketulenan anchor — `purity_needed`

Rujukan MLflow:
- Run keputusan: `ising-b-p17-decision` = `d44c8a6b0d3c4b8380c30ce383a15916`.
- Run kesetaraan Modal: `eeaf6232a92f41d1ad85a8a4b538682e`.
- Kod: commit `c1f37d2`; spec beku: commit `3ddfef2`.

Pelaksanaan: tier klasik, 90 latihan (1 tempatan, 89 Modal CPU).

**Kesetaraan [Ukur].** Semakan dibuat melalui laluan Volume yang sama dengan run sebenar. Beza loss 1.1e-14, beza AUC 0, maksimum beza parameter 1.5e-10.

**Collect [Ukur].** 89/89 dilog. Tiada yang ditolak: setiap manifest yang ditulis dalam container sepadan dengan hash input dan SHA-256 checkpoint selepas muat turun.

**Kos [Ukur].** Masa latihan Modal ≈ 29 minit-CPU-kontena secara keseluruhan (maksimum 37 s per latihan); masa dinding < 5 min. Anggaran kos < $0.10.

### IB2s AUC_bal 50:50 (min 3 seed) [Ukur]

| g | oracle | pure | p75 | mixed | Δ_g (pure − mixed) |
|---|---|---|---|---|---|
| 20261211 | .997 | .991 | .873 | .581 | +.410 |
| 20261212 | .991 | .988 | .822 | .578 | +.410 |
| 20261213 | .997 | .994 | .906 | .579 | +.415 |
| 20261214 | .992 | .987 | .917 | .564 | +.423 |
| 20261215 | .993 | .988 | .922 | .573 | +.415 |

- Gate (i): `pure` lulus 5/5, `mixed` lulus 0/5.
- Δ_g > 0 bagi 5/5 generator; min Δ = **+.414**.
- Julat per seed: Δ antara +.34 dan +.47 (15/15 positif).
- Verdict beku: **`purity_needed`** (aturan §17.4 baris 2). Critic tidak diwajibkan oleh spec untuk verdict ini.

### Deskriptif [Ukur]

- **Trend ketulenan.** IB2 50:50: .575 (p = .5) → .888 (p = .75) → .990 (p = 1). Trend monoton dalam 5/5 generator.
- **Klon mixed tidak dipisahkan.** IB2 pada center tambahan `mixed` sendiri memberi AUC_bal .576; pada center `p75` memberi .916.
- **90:10, yang tidak dikongsi.** IB2 bal: pure .795, p75 .865, mixed .889. Ia turun apabila anchor tulen, sama seperti `shared50` post hoc (.809).
- **B2 tidak memerlukan ketulenan.**
  - 50:50 bal: pure .991, p75 .991, mixed .991 (beza pure − mixed per g ≤ .001).
  - Klon `mixed` B2: .991.
- **CE EVAL center 0–29.** IB2: pure 4.566, p75 4.492, mixed 4.500. B2 ≈ 4.254 dalam ketiga-tiga keadaan.
- **|κ| min.**
  - IB2 pada center tambahan: pure 2.51, p75 2.59, mixed 1.79.
  - IB2 pada center satu-sense 0–9: pure 1.78, p75 2.26, mixed 2.76.
- **Perpecahan palsu.** IB2 pada center 0–9: pure .146, p75 .110, mixed .078. Pada center tambahan `pure`: .059.

### Bacaan

- **[Inferens]** Dengan cue TRAIN yang sama tepat, center aktif yang sama, 600 window per center dan pendedahan per sense yang sama, **ketulenan** anchor menentukan sama ada IB P10 dari kosong melepasi gate. Pengelompokan window sense yang sama pada center tambahan **tidak** cukup. Ini menutup pengacau Terra (bilangan center aktif dan kekerapan gradient per center) bagi tetapan ini.
- **[Inferens]** Keperluan ketulenan ini **khusus kepada IB**. B2 melepasi dengan baik dalam semua keadaan, termasuk memisahkan klon 50:50 itu sendiri.
  - Bacaan yang selaras ialah: kesukaran IB ialah memulakan perpecahan selector pada center dua-sense. Center satu-sense yang tulen memberi titik tetap kepada code cue.
  - Mekanisme dalaman **tidak** diuji, dan spec melarang dakwaan mekanisme.
- **[Inferens]** CE IB2 lebih teruk pada `pure` (4.566) berbanding `mixed` (4.500) walaupun AUC jauh lebih tinggi. Jadi objektif CE dan pemisahan sense IB tidak sejajar pada generator ini. Ini selaras dengan bacaan P10–P14 bahawa loss rendah tidak menjamin pemisahan sense.
- **Dakwaan yang dibenarkan (§17.4):** pada generator sintetik terkawal, dengan center aktif, window per center, multiset cue dan pendedahan sense yang dipadankan, anchor satu-sense membolehkan IB P10 dari kosong melepasi gate R3, sedangkan anchor campuran 50:50 tidak.
- **Tidak didakwa:** mekanisme dalaman; apa-apa tentang R4/pw3b (pw3b menggabungkan `b → a`, jadi tiada anchor komponen); SemCor, THRML atau hardware.
- **Soalan terbuka untuk teks sebenar [Inferens]:** perkataan polisemi sebenar jarang mempunyai center lain yang membawa satu sense secara tulen. Ini mungkin mengehadkan IB dari kosong pada korpus sebenar. Ia belum diukur.

## Diagnostik D17a: indeks anchor dalam pw3b PW-TRAIN — tidak bermaklumat (pada paras hingar)

Rujukan MLflow:
- Run pw3b: `d17a-anchor-index-pw3b` = `6877469f61494951a2db595f4abc4557`.
- Kalibrasi: `9ce1c025ce6c4c278a5199bd23f817b4`.
- Definisi dibekukan dalam commit `4f7e690` sebelum pw3b dibaca.

Hanya kunci `train_*` dibaca (hash disemak). PW-EVAL tidak dibaca. Tiada latihan dibuat.

**Data yang boleh diukur [Ukur].**
- Hanya **16/45** sasaran random cukup window (N ≥ 50): 50:50 9/15, 70:30 6/15, 90:10 1/15.
- Kesemua 9 kawalan dilangkau.
- N ialah 53–92 window bagi setiap separuh origin (kecuali `all/th`, N = 200). Sintetik pula ≈ 150.
- Calon anchor: 76–465 center. Sintetik pula 60.

**Indeks (median) [Ukur].**

| Kumpulan | I | I_null |
|---|---|---|
| 50:50 | .963 | .852 |
| 70:30 | 1.072 | .732 |

- Siling per origin sangat kecil (.06–.37), dan A_real ≈ A_null bagi banyak sasaran.
- Beza berpasangan I − I_null (50:50 + 70:30, n = 15): median +.196, positif 14/15.

**Semakan post hoc [Ukur, tidak dilog sebagai keputusan].** Kalibrasi sintetik pada N = 60 masih memisahkan keadaan dengan jelas:

| P17 | Median I | Median null |
|---|---|---|
| pure | 1.015 | .157 |
| p75 | .559 | .142 |
| mixed | .238 | .125 |

Jadi saiz sampel sahaja tidak menerangkan lantai tinggi dalam pw3b.

**Bacaan [Inferens].**
- Jalur bacaan beku **tidak boleh digunakan**: I_null sendiri jatuh dalam jalur "seperti anchor tulen" (≥ .80).
- Lantai ukuran dalam pw3b sangat tinggi, dan sebab yang mungkin ialah:
  - kontras antara dua origin dalam profil cue (2000 vocab, N ≈ 60) kecil, jadi siling kecil;
  - maksimum atas ratusan calon yang bising menaikkan A walaupun di bawah null.
- Lebihan +.2 atas null (14/15) menunjukkan **mungkin** ada center yang lebih menyerupai satu origin. Namun magnitudnya tidak boleh dipetakan kepada skala sintetik (pure / p75 / mixed).
- **D17a tidak menjawab** sama ada pw3b mempunyai anchor tulen. P17 masih tidak menerangkan R4.

**Pilihan seterusnya (memerlukan keputusan pengguna):** ukuran yang lebih kuat. Contohnya:
- guna kolam penuh PW-TRAIN (bukan subsampel 200k), dengan bilangan calon dipadankan kepada null;
- guna log-likelihood berlicin dan bukan TV;
- guna kalibrasi sintetik pada V dan bilangan calon yang sama dengan pw3b.

## Ulasan Terra P17 dan D17a berbanding bacaan asal

Sumber: `notes/TERRA_ISING_B_P17_REVIEW.md` (HEAD `abf07cb`).

**Persetujuan [Ukur/Inferens].**
- Padanan P17 disemak semula secara bebas untuk kelima-lima generator:
  - cue, k, sense dan doc sama tepat;
  - 600 window per center;
  - tepat 1200 window tambahan per sense;
  - indeks batch dan pasangan penilaian sama tepat.
- Pengangkutan Modal: 90 nama run unik, hash checkpoint sepadan, dan 89 run remote mempunyai tag hash worker.
- Lean (fail sementara Terra): peruntukan blok berjumlah 1200/600, dan kontras marginal center berlawanan ialah `(2p−1)(a−b)`. Exit 0, axiom standard.
- D17a "tidak bermaklumat untuk mengelaskan ketulenan" diterima sebagai adil.

**Pembetulan dan pengehadan.**
- **Erratum pendedahan [Ukur].** "Pendedahan per sense = 1500" ialah **jangkaan**. Jumlah tepat ialah 1200 + bilangan window sense itu pada center asal, iaitu **1472–1528**. Ia tetap sama antara keadaan yang dipadankan.
- **p75 melepasi gate 5/5 [Ukur].** AUC p75 .82–.92 berbanding gate ≈ .745. Ini tidak ditekankan dalam bacaan asal. Jadi **ketulenan sempurna tidak diperlukan**. `purity_needed` dihadkan kepada perbandingan pure berbanding mixed 50:50.
- **"Ketulenan menentukan" terlalu kuat [Inferens].** Intervensi itu juga mengubah perkara berikut:
  - kontras marginal antara ID center tambahan (sifar pada p = .5);
  - bilangan center satu-sense;
  - gradient bersama.

  Pesaing terkecil ialah: center tambahan p > .5 mempunyai marginal cue yang berbeza, dan code cue berkongsi mempelajari kontras itu. Pengoptimuman (κ/π, simetri init, clipping global) belum disingkirkan.
- **Ujian pembeza yang dicadangkan.** Bekukan κ = π = 0 bagi center tambahan sahaja, kemudian bandingkan pure dengan mixed.
- **Kelemahan kod D17a [Ukur].** `I_null` dibahagi dengan siling label **sebenar**, bukan siling null. Hanya satu permutasi dibuat bagi setiap sasaran, jadi ketidakpastian null tidak diukur. Petunjuk 14/15 kekal deskriptif sahaja.
- **Baki risiko Modal.** Nama output tidak memasukkan hash kod atau ID cubaan. Ia perlu dibaiki jika Volume digunakan semula dengan kod berubah.

**Tindakan seterusnya (Terra):** pradaftar diagnostik anchor PW-TRAIN yang dikalibrasi dan dinilai pada bahagian TRAIN terpisah mengikut artikel. Ia menggunakan permutasi berulang, simulasi yang dipadankan dengan N, vocab dan bilangan calon pw3b, serta laporan liputan, tanpa latihan dan tanpa PW-EVAL.

## Pindaan 18: selector center tambahan dibekukan — `gap_persists_frozen`

Rujukan:
- Run keputusan MLflow: `ising-b-p18-decision` = `7a3309af13a149c0b2e4b1152f5db4dc`.
- Kod: commit `6ef49ea`; spec beku: commit `ec8d102`.

Pelaksanaan: tier klasik, 45 latihan IB2s-fx di CPU tempatan, ≈ 18.6 s setiap satu (jumlah 13.9 min), tanpa Modal dan tanpa kos. Data P17 digunakan semula dengan hash disemak. `kappa`/`pi` center 30–69 kekal **tepat 0** dalam kesemua 45 checkpoint [Ukur].

### IB2s AUC_bal 50:50 (min 3 seed) [Ukur]

Format setiap sel: fx (beku), dengan nilai P17 dalam kurungan.

| g | pure | p75 | mixed | Δfx_g | Δfx − Δ17 |
|---|---|---|---|---|---|
| 20261211 | .992 (.991) | .822 (.873) | .528 (.581) | +.464 | +.054 |
| 20261212 | .986 (.988) | .805 (.822) | .523 (.578) | +.464 | +.054 |
| 20261213 | .994 (.994) | .836 (.906) | .517 (.579) | +.477 | +.062 |
| 20261214 | .988 (.987) | .758 (.917) | .510 (.564) | +.478 | +.055 |
| 20261215 | .988 (.988) | .891 (.922) | .529 (.573) | +.459 | +.044 |

- Gate (i): pure-fx lulus 5/5, mixed-fx lulus 0/5.
- Δfx_g > 0 bagi 5/5 generator, min **+.468**.
- Verdict beku: **`gap_persists_frozen`** (aturan §18.4 baris 2). Critic tidak diwajibkan oleh spec.

### Deskriptif [Ukur]

- **Jurang lebih besar apabila dibekukan.** Jurang bertambah +.044 hingga +.062 dalam 5/5 generator. Puncanya mixed turun ke paras rawak (.575 → .521), manakala pure tidak berubah (.990).
- **p75-fx: .822** (P17 .888). Ia masih melepasi gate 5/5, tetapi g = 20261214 hampir di sempadan (.758 berbanding ≈ .746).
- **|κ| min center sasaran 10–19 (fx; P17 dalam kurungan):**

  | Keadaan | fx | P17 |
  |---|---|---|
  | pure | 4.17 | 4.35 |
  | p75 | 1.96 | 2.67 |
  | mixed | 1.46 | 1.72 |

  Selector center sasaran hanya membesar apabila anchor tulen.
- **90:10 bal:** pure .808, p75 .892, mixed .887. Corak sama seperti P17.
- **CE EVAL center 0–29:** pure 4.552, p75 4.490, mixed 4.514. CE kekal paling teruk pada pure walaupun AUC tertinggi, sama seperti P17.

### Bacaan

- **[Inferens]** Jurang pure − mixed **tidak memerlukan selector center tambahan yang dilatih**. Membekukan selector itu malah mengurangkan sedikit prestasi mixed dan p75, tanpa menjejaskan pure.
- **[Inferens]** Penjelasan "selector tambahan / dinamik pengoptimuman center tambahan" ditolak bagi resipi ini.
- **[Inferens]** Bacaan yang paling selaras ialah **kontras marginal center tambahan** `(2p−1)(a−b)`, yang dipelajari melalui `a` dan code cue berkongsi. Ia sifar pada mixed dan maksimum pada pure, dan menolak κ center sasaran ke arah perpecahan.
- **Mediator tidak dibuktikan.** Spec melarang dakwaan itu.
- **Dakwaan yang dibenarkan (§18.4):** jurang pure − mixed P17 kekal apabila center tambahan dikekang kepada satu komponen; selector center tambahan yang dilatih tidak diperlukan untuk kesan itu dalam resipi ini.
- **Tidak didakwa:** apa-apa tentang R4/pw3b, SemCor, THRML atau hardware.

## Diagnostik D19: kontras anchor dalam PW-TRAIN — ambigu (critic dipanggil)

Rujukan MLflow:
- Run pw3b: `d19-anchor-contrast-pw3b` = `a3adeb54b5b24ff4b305327e8787b451`.
- Semakan sintetik: `1bf7fdc95383452ba7dd68581daddd15`.
- Kod: commit `dbebed8`; spec beku: commit `4cee883`.

Data: kolam penuh PW-TRAIN (549,911 window, 270 artikel), kunci `train_*` sahaja dengan hash disemak. PW-EVAL tidak dibaca. Tiada latihan.

**Sintetik P17 [Ukur].** Median R: pure 1.01, p75 .49, mixed .15. Mixed sedikit di atas 0 kerana pemilihan calon ekstrem.

**pw3b [Ukur].** Calon ialah 579–586 center bagi setiap pemisahan.

| Strata | n | Median R | inj-pure | inj-p75 | inj-mixed | Dikesan (G > p95 null) | Pure disuntik dipulihkan (median) |
|---|---|---|---|---|---|---|---|
| 50:50 | 15 | 1.477 | 1.035 | .529 | −.002 | 8/15 | .28 / .20 |
| 70:30 | 15 | .935 | 1.072 | .511 | −.010 | 6/15 | .28 / .85 |
| 90:10 | 15 | 1.112 | 1.051 | .540 | −.009 | 7/15 | .05 / .06 |
| kawalan | 9 | −4.89 | — | — | — | **0/9** (sah, ≤ 20%) | — |

- **Bacaan beku §19.4:** ketiga-tiga strata jatuh dalam jalur **"seperti anchor tulen"** (median R ≥ titik tengah p75–pure ≈ .78–.80).
- **Taburan R:** 27/45 sasaran random mempunyai R > 1, dan 9/45 mempunyai |R| > 2 (maksimum 13.2, minimum −5.5). R kawalan mencecah −176.
- **Liputan suntikan:** suntikan pure bagi origin minoriti hanya muat bagi 5–12/15 sasaran, kerana origin minoriti kekurangan window.
- **Kaitan R4 (deskriptif, n = 44, keputusan R4 yang dilog `480712b0…`):**
  - Spearman R lawan AUC_bal IB2s = **−.11**;
  - Spearman R lawan B2 = −.30.
  - Ramalan selaras P17/P18 (ρ > 0) **tidak disokong**.

**Bacaan awal [Inferens], menunggu critic.**
- **Pengesanan sah dan bermaklumat.** Kawalan 0/9 berbanding random 21/45 atas null. Ini bermakna kira-kira separuh pseudoword mempunyai center lain dengan kontras sepanjang arah origin melebihi permutasi.
- **Jalur "seperti anchor tulen" meragukan.**
  - R yang dinormalkan tidak terbatas. Nilai > 1 tidak boleh berlaku bagi campuran origin, jadi calon terpilih ialah perkataan yang **lebih ekstrem sepanjang `d`** daripada origin itu sendiri, bukan salinannya.
  - Penyebut menjadi kecil apabila kontras origin lemah pada separuh B.
  - Suntikan pure jarang dipilih kerana perkataan sebenar lebih ekstrem atau lebih bising pada A.
- **Kontras ini tidak meramal AUC R4 IB2s per sasaran** (ρ ≈ −.11). Jadi pada tahap per-sasaran, ia tidak menyokong anchor/kontras sebagai penjelasan kejayaan R4.

**Status:** keputusan ambigu dan pengukuran tidak stabil. Critic Opus (dengan Lean) dipanggil mengikut AGENT.md, dan placeholder Terra dibuat (`notes/TERRA_D19_REVIEW.md`).

## D19: tafsiran disemak selepas critic Opus (run `d19-critic` = `4315e71099624bf491e91e353d52bd03`, commit `d7adf5a`)

**Pengukuran.**
- **[Ukur]** Jalur "seperti anchor tulen" ialah **artifak reka bentuk**, bukan dapatan. Kod mengikut spec, tetapi arah `d` diambil daripada separuh pilih dan digunakan semula pada separuh nilai, jadi bias pemenang (*winner's curse*) tidak tertanggal.
  - Arah yang boleh dihasilkan semula (rel) hanya ≈ .4. Bagi kawalan, rel ≈ 0.
  - |R| mengikut rel: Spearman −.76.
- **[Ukur, post hoc]** Pemisahan tiga hala bebas kebocoran (R3) memberi median .34–.45, dengan hanya 9/45 sasaran > 1.
- **[Ukur]** Calon terpilih ialah perkataan generik yang profil cue-nya pekat. Contoh: `does` dipilih 128/1080 kali, `york` 69, `rather` 51. Perkataan yang sama dipilih untuk sasaran yang tidak berkaitan dan juga untuk kawalan.
- **Pengesanan G** (21/45 berbanding 0/9) sah secara dalaman, tetapi hanya menunjukkan bahawa *wujud* perkataan yang condong sepanjang kontras. Ia bukan ukuran ketulenan.
- **ρ = −.11 dengan R4 tidak boleh ditafsir** kerana R didorong oleh penyebut.

**Hipotesis [Inferens].** Anchor/kontras marginal bagi R4 masih **belum diuji, bukan disangkal**. Ukuran post hoc yang lebih bersih tidak menunjukkan kaitan khusus IB (ρ dengan IB2s − B2 ≈ 0). Ini lemah dan tidak menyokong, tetapi kuasanya rendah. Pesaing terkecil: kejayaan R4 per sasaran mengikut kebolehpisahan generik konteks dua origin, yang turut dikongsi B2.

**Lean [Lean].** `theory/D19Critic.lean`: 6 teorem, termasuk r = 2p − 1 dan |R| ≤ 1 bagi campuran.
- Disahkan semula: `lake env lean` exit 0, tiada `sorry`, axiom standard.
- R > 1 hanya membuktikan profil sampel bukan campuran tepat. Jadi bacaan awal "lebih ekstrem daripada origin" juga tidak disokong.

**Tindakan seterusnya (critic): repair the measurement.** Pradaftar D19b dengan ciri berikut:
- pemisahan artikel tiga hala;
- median atas arah;
- suntikan melalui pemilihan yang sama;
- rel per sasaran dengan ambang beku;
- kawalan berkelompok mengikut artikel;
- kaitan R4 melalui IB2s − B2 sahaja.

Ini memerlukan keputusan pengguna.

## Pindaan 19: soft berbanding hard — `hard_breaks_pure` (critic dipanggil)

Run keputusan: `ising-b-p19-decision` = `50a268dd50ce4660983a81031e697f70`. Spec: commit `49c971a`; kod: `2a1bc73`.

Pelaksanaan [Ukur]:
- tier klasik;
- 60 latihan di CPU tempatan, ≈ 18.5 s setiap satu (jumlah 18.5 min, maksimum 19.6 s);
- tanpa Modal dan tanpa kos;
- data P17 digunakan semula dengan hash disemak;
- rujukan LOO ialah checkpoint IB2 P17, dimuat dengan hash disemak.

### AUC_bal 50:50 (min 3 seed) [Ukur]

| g | pure: LOO / soft / hard | mixed: LOO / soft / hard |
|---|---|---|
| 20261211 | .991 / .989 / .717 | .581 / .511 / .492 |
| 20261212 | .988 / .984 / .694 | .578 / .520 / .508 |
| 20261213 | .994 / .992 / .705 | .579 / .507 / .508 |
| 20261214 | .987 / .987 / .683 | .564 / .499 / .495 |
| 20261215 | .988 / .985 / .709 | .573 / .503 / .501 |

Gate (i) lulus [Ukur]:
- soft-pure 5/5, soft-mixed 0/5;
- hard-pure **0/5**, hard-mixed 0/5.

Kontras hard − soft [Ukur]:
- pure: min **−.286**, negatif dalam 5/5;
- mixed: min −.007, negatif dalam 4/5.

Verdict beku: **`hard_breaks_pure`** (aturan 2).

### Deskriptif [Ukur] (min 5 g × 3 seed)

- **Penggunaan komponen minoriti, center 10–19** (pure / mixed):
  - LOO .476 / .100;
  - soft .477 / .020;
  - hard .165 / **.0002**.
- **|κ| min center 10–19** (pure / mixed):
  - LOO 4.35 / 1.72;
  - soft 2.37 / .13;
  - hard 2.88 / 1.95.
- **90:10 bal** (pure / mixed):
  - LOO .795 / .889;
  - soft .573 / .589;
  - hard .803 / .822.
- **soft − LOO:** pure ≈ −.002 hingga 0. Pada mixed nilainya −.059 hingga −.072 dalam 5/5 generator.
- **CE asal center 0–29** (pure / mixed):
  - LOO 4.566 / 4.500;
  - soft 4.544 / 4.521;
  - hard 4.568 / 4.479.
- **Perpecahan palsu center 0–9** (pure): LOO .146, soft .012, hard .008.

### Tafsiran [Inferens]

- Hard assignment gaya MSSG **merosakkan** pemisahan pada pure, iaitu kes yang berjaya dengan LOO dan soft. Ia juga tidak membantu mixed. Bacaan paling selaras ialah component collapse: pada mixed, hampir semua window EVAL jatuh pada satu komponen.
- Surrogate soft itu sendiri sama dengan LOO pada pure, tetapi lebih teruk pada mixed. Selector center 10–19 hampir mati pada mixed (|κ| .13). Jadi menghentikan gradient melalui posterior mengubah latihan, seperti amaran Terra.
- Soft juga menjatuhkan 90:10 kepada ≈ .57–.59.
- Ini tidak mengenal pasti mekanisme. Hard boleh gagal kerana:
  - init κ kecil, jadi argmax awal ditentukan oleh hingar;
  - tiada mekanisme yang menghalang satu komponen memonopoli.

  Kedua-duanya belum diuji. Keputusan ini sintetik sahaja, dan tiada dakwaan tentang R4, teks, THRML atau hardware.

**Status:** critic Opus (dengan Lean) dipanggil mengikut aturan P19.4 dan AGENT.md. Placeholder Terra: `notes/TERRA_P19_REVIEW.md`.

## D19b: dihentikan oleh aturan masa (belum ada bacaan)

- [Ukur] Semakan sintetik V0 (run `e513d3fae03c4e6f8cc5fb4cc17da6f7`) lulus: median R3 pure 1.005, p75 .487, mixed .137.
- [Ukur] Pada pw3b, selepas 3 sasaran, unjuran masa ialah **56 min (> 30 min)**. Run berhenti sendiri mengikut §D19b.7, dan tiada skor pw3b yang dilog.
- Tiga sasaran pertama dicetak ke log konsol sahaja. Ia bukan keputusan dan tidak digunakan.
- Pemindahan ke Modal, atau kebenaran untuk run tempatan yang lebih panjang, memerlukan keputusan pengguna.

## P19: tafsiran disemak selepas critic Opus (`notes/P19_CRITIC.md`, run `p19-critic-diagnostics` = `ddbf5ae9b72b4809a8bcf1b1439dfec3`, post hoc)

- [Ukur] Tiada bug pelaksanaan ditemui. Surrogate, `stop_gradient`, paksi one-hot, pemecah seri, normalisasi dan mask semuanya disemak. Gradient π analitik sama dengan autodiff (beza ≤ 3e-18).
- [Ukur] Pada init, gradient hard ≈ 11× soft pada κ dan ≈ 80× pada π. Tugasan awal didorong hingar (pecahan z = 0 ialah .536).
- [Ukur] Checkpoint beku menunjukkan **prior π lari** pada center 10–19: |σ(π) − .5| bagi hard ialah .33 (pure) dan .499 (mixed). Bagi LOO .04 (pure) dan **.37 (mixed)**, jadi LOO asal juga condong pada mixed.
- [Ukur, post hoc, TRAIN sahaja, g = 20261211, 1–2 seed] Apabila π dibekukan pada 0, keselarian hard naik ke .975 (pure) dan .85/.70 (mixed). LOO-π0 pula memberi .98 (pure) dan .91/.89 (mixed), berbanding .57 dengan π bebas.
- [Lean] `theory/P19Critic.lean` mengandungi 6 teorem dan dibina semula secara bebas (exit 0, tanpa `sorry`, axiom standard sahaja). Teorem itu merangkumi: LOO CE = −log Σ q p; surrogate soft ialah had atas LOO CE (Jensen); tiada titik pegun bagi prior apabila semua tugasan hard jatuh pada satu komponen; dan tugasan hard terkunci apabila π > Σ|Δ|.
- [Inferens] Kegagalan hard terutamanya disebabkan oleh sebutan prior log ρ dalam surrogate, bukan "kredit hard" itu sendiri. Hipotesis kredit berasaskan konteks masih belum diuji, bukan disangkal. Pesaing paling kecil: kegagalan mixed dalam P17/P19 sebahagian besarnya datang daripada prior π yang lari pada center sasaran.
- [Inferens] Amaran: π = 0 ialah prevalens sebenar 50:50, jadi kawalan itu membocorkan maklumat oracle. Ia ialah kawalan diagnostik, bukan kaedah.
- **Tindakan seterusnya (cadangan critic; perlu keputusan pengguna):** pradaftar P20 dengan π dibekukan pada 0 bagi semua center, untuk dua arm (LOO-π0 dan hard-π0), pada P17 pure/mixed (60 latihan, ≈ 19 min tempatan). Kontras utama: LOO-π0 − LOO pada mixed. Kos 90:10 dilaporkan.

## D19b: keputusan — gate `alat_sah`, tetapi V1 kosong (tafsiran berhati-hati)

Rujukan run:
- Run `d19b-pw3b` = `3912e4cd691043c1bb499324105a7ac9` (device_class `remote_simulator`).
- Semakan sintetik: `e513d3fae03c4e6f8cc5fb4cc17da6f7`.

Pelaksanaan [Ukur]:
- Run tempatan dihentikan oleh aturan 30 min (unjuran 56 min).
- Dengan kelulusan pengguna, run dipindahkan ke Modal CPU: 54 kontena, satu bagi setiap sasaran, 1 core dan 4 GiB setiap satu. Anggaran kos < $0.20.
- Hanya kunci `train_*` PW-TRAIN dihantar, dengan hash disemak di tempatan dan dalam kontena.
- Semakan kesetaraan (sasaran `one/project`, tempatan lawan Modal, toleransi 1e-9) **lulus**.
- 54/54 baris disahkan melalui hash manifest.
- Kod per-sasaran diasingkan ke `target_row` tanpa perubahan logik, dan fixture masih lulus. Skrip Modal: `scripts/modal_d19b.py`.

### Gate [Ukur]

- **V0 lulus:** R3 sintetik pure 1.005, p75 .487, mixed .137.
- **V1 kosong:** 9 kawalan biasa dan 9 kawalan berkelompok **semuanya mempunyai 0–2 arah sah** (ambang kelayakan 30/60). Oleh itu G3 = None, dan tiada kawalan yang bermaklumat.
  - Kadar pengesanan 0/0 lulus V1 secara **kosong** (vacuous). Ini akibat aturan kelayakan `cos(d_D, d_E) ≥ .20`: kawalan tanpa sense sebenar tidak mempunyai arah origin yang boleh diulang.
  - Ia ialah kelemahan reka bentuk yang tidak dijangka dalam spec atau erratum.
- **V2 lulus:** skala suntikan setiap strata (50:50 / 70:30 / 90:10):
  - pure .93 / .97 / .84;
  - p75 .46 / .48 / .44;
  - mixed .02 / −.02 / −.03.
- **V3 lulus:** beza r^E pure antara terpilih dan tidak terpilih ialah .016 / −.022 / .009. Jadi penilaian tiga hala tidak bias oleh pemilihan.
- **V4 lulus:** 10 / 10 / 12 daripada 15 sasaran layak.
- Bacaan gate: **`alat_sah`**.

### Bacaan (deskriptif) [Ukur]

| Strata | Median R3 (layak) | Jalur | R3 pasangan + suntikan pure / p75 / mixed | Kadar pulih suntikan pure | Dikesan (null dalam artikel) |
|---|---|---|---|---|---|
| 50:50 | .42 | separa, setara p75 | .81 / .56 / .45 | .50 | 2/9 bermaklumat |
| 70:30 | .29 | separa, setara p75 | .88 / .54 / .26 | .53 | 2/10 |
| 90:10 | .52 | separa, setara p75 | .86 / .62 / .49 | .46 | 5/10 |

- **Null window (deskriptif):** 5 / 3 / 4 sasaran layak dikesan. Kawalan 0/9, tetapi ini juga kosong atas sebab yang sama.
- **R4 eksploratori** (dilihat post hoc pada sasaran yang sama; bukan ujian): Spearman R3 lawan IB2s − B2 = **+.17**, n = 32.

### Tafsiran [Inferens]

- Penilai tiga hala kini **terkalibrasi pada anchor yang disuntik** dan tidak bias oleh pemilihan (V2, V3). Ini pembaikan sebenar berbanding D19, yang memberi R > 1 bagi 27/45 sasaran.
- Pada skala itu, calon terbaik dalam PW-TRAIN membawa kontras origin **separa**, setara kira-kira p75, bukan anchor tulen. Ia selaras dengan R3 post hoc critic D19 (.34–.45).
- **Had utama: perlindungan positif palsu (V1) tidak diuji.** Aturan kelayakan menapis kawalan, jadi tiada bukti langsung bahawa sasaran tanpa sense tidak akan memberi R3 ≈ .3–.5. V3 (penilaian tak bias selepas pemilihan) menyokong secara tidak langsung bahawa R3 > 0 mencerminkan kontras sebenar calon terpilih. Ia bukan pengganti kawalan.
- 32/45 sasaran random layak, berbanding 0/9 kawalan. Aturan kelayakan sendiri bertindak seperti penapis "ada kontras origin yang boleh diulang". Ini pemerhatian deskriptif, bukan ujian yang didaftarkan.
- Pengesanan anchor di bawah null dalam artikel adalah rendah (9/29 bermaklumat). Kontras separa itu sebahagian besarnya boleh dijelaskan oleh artikel/topik, dan tidak menambah banyak selepas artikel dikawal.
- Hubungan dengan R4 lemah (+.17, eksploratori). D19b **tidak** menunjukkan bahawa IB menggunakan calon ini.
- Tiada dakwaan tentang SemCor, THRML atau hardware.

**Status:** gate beku memberi `alat_sah`, jadi critic tidak diwajibkan oleh aturan D19b.5. Namun V1 yang kosong ialah masalah ukuran yang bermakna, dan dicadangkan untuk semakan Terra atau critic sebelum bacaan ini digunakan.

## Pindaan 20: kawalan prior oracle π = 0 — `prior_runaway_supported`

Run keputusan: `ising-b-p20-decision` = `38af4ef1769c490bb41469f18ea4018d`. Spec: commit `25e2428`; kod: `ec2aa2b`.

Pelaksanaan [Ukur]:
- tier klasik;
- 60 latihan di CPU tempatan, ≈ 18.8 s setiap satu (jumlah 18.8 min, maksimum 22.4 s);
- tanpa Modal dan tanpa kos;
- `pi` kekal **tepat 0** dalam kesemua 60 checkpoint.

### AUC_bal 50:50, center 10–19 (min 3 seed) [Ukur]

| g | pure: LOO / LOO-π0 / hard-π0 | mixed: LOO / LOO-π0 / hard-π0 |
|---|---|---|
| 20261211 | .991 / .991 / .990 | .581 / **.830** / .692 |
| 20261212 | .988 / .988 / .985 | .578 / **.855** / .660 |
| 20261213 | .994 / .994 / .994 | .579 / **.911** / .717 |
| 20261214 | .987 / .988 / .990 | .564 / **.834** / .592 |
| 20261215 | .988 / .987 / .987 | .573 / **.852** / .640 |

Gate (i) lulus [Ukur]:
- LOO-π0: pure 5/5, mixed **5/5**;
- hard-π0: pure 5/5, mixed 0/5;
- LOO P17: mixed 0/5.

Kontras utama `Δπ` (LOO-π0 − LOO, mixed) [Ukur]: +.249 / +.276 / +.331 / +.270 / +.279, min **+.281**, positif 5/5.

Verdict beku: **`prior_runaway_supported`** (aturan 2).

**Bacaan sekunder** [Ukur]: hard-π0 − LOO-π0 = −.196 pada mixed (negatif 5/5) dan −.0004 pada pure. Bacaan: **"kredit hard merugikan di bawah prior terkawal"**.

### Deskriptif [Ukur] (min 5 g × 3 seed)

- **Jurang pure − mixed:** LOO-π0 .08–.16 setiap g, berbanding LOO P17 .41–.42. Jurang mengecil kira-kira dua pertiga tetapi tidak hilang.
- **Kos prior oracle yang salah pada center 90:10 (20–29), LOO-π0 lawan LOO P17:**

  | | bal | aa | bb |
  |---|---|---|---|
  | pure | .661 lawan .795 | .662 lawan .798 | .722 lawan .655 |
  | mixed | .738 lawan .889 | .739 lawan .892 | .806 lawan .745 |

  bal turun ≈ .13–.15, manakala `bb` naik.
- **Penggunaan komponen minoriti, center 10–19, mixed:** LOO-π0 .466, hard-π0 .445, LOO .100.
- **|κ| min center 10–19, mixed:** LOO-π0 2.13, hard-π0 .67, LOO 1.72.
- **Perpecahan palsu center 0–9** (pure / mixed): LOO-π0 .235 / .189, LOO .146 / .078. Center satu-sense lebih kerap dipecah palsu apabila prior dipaksa 50:50.
- **CE asal center 0–29** (pure / mixed): LOO-π0 4.595 / 4.500, LOO 4.566 / 4.500.

### Tafsiran [Inferens]

- **Dakwaan yang dibenarkan:** pada data P17, membekukan prior selector pada prevalens sebenar memulihkan pemisahan sense IB2 bagi anchor bercampur (mixed .575 → .856, gate 5/5). Kegagalan mixed P17 selaras dengan prior π yang lari. **π = 0 ialah maklumat oracle; kaedah tanpa oracle belum diuji.**
- **Kaveat Terra (`TERRA_P19_REVIEW.md` §5):** intervensi ini membekukan **seluruh prior** pada semua 70 center, termasuk anchor dan center 90:10. Ia mengubah gradient dan clipping yang berkongsi kod cue. Jadi ia menguji kesan membekukan prior dalam resipi ini, dan **tidak mengasingkan** prior center sasaran sahaja.
- Jurang pure − mixed tidak hilang sepenuhnya (≈ .13). Ketulenan anchor masih menyumbang, tetapi jauh lebih kecil daripada yang dibaca daripada P17 dan P18. Bacaan `purity_needed` (P17) dan `gap_persists_frozen` (P18) kekal sah sebagai verdict beku. Namun **sebahagian besar** jurang itu kini selaras dengan dinamik prior, bukan ketulenan semata-mata.
- **Kos:** prior 50:50 yang dipaksa menjejaskan center 90:10 (bal −.13 hingga −.15) dan meningkatkan perpecahan palsu center satu-sense. Kaedah sebenar perlu mempelajari prior tanpa membiarkannya lari, contohnya dengan regularisasi atau had.
- **Kredit hard:** walaupun prior dikawal, hard tetap lebih teruk daripada LOO pada mixed (−.20) dengan |κ| lebih kecil. Ia selaras dengan bacaan Terra bahawa kegagalan hard bukan disebabkan prior sahaja. Arm "hard untuk emisi, soft untuk prior" belum diuji.
- Tiada dakwaan tentang R4/pw3b, teks sebenar, SemCor, THRML atau hardware. Critic tidak diwajibkan oleh aturan P20.4 bagi verdict ini.

## Diagnostik post hoc: skew prior π dalam checkpoint R4 (keputusan pengguna "Semak π dalam R4")

Butiran run:
- Run: `r4-prior-skew-posthoc` = `39c3a27c243f47b6946b7b74c44e8f57`.
- Skrip: `scripts/diag_r4_prior_skew.py`.
- Status: **post hoc, tidak dipradaftar**. Ia hanya membaca parameter checkpoint R4 yang sudah dilog (hash disemak) serta metadata R4/V3b.
- Tiada PW-EVAL, window PW-TRAIN, SemCor atau holdout dibuka.
- Center pseudoword dalam pw3b ialah id V3b yang sama, kerana pw3b ialah subsampel window TRAIN V3b.

**Ukuran** (bagi setiap sasaran):
- prior majoriti model = max(σ(π_a), 1 − σ(π_a)), purata 3 seed;
- prevalens majoriti sebenar = `r_train` fixture V3b;
- **lebihan** = prior model − prevalens sebenar.

Sebagai perbandingan, P17 LOO pada mixed: |σ(π) − .5| = .37, iaitu prior majoriti ≈ .87, berbanding nilai sebenar .5, jadi lebihan ≈ +.37.

### Median per strata (random, n = 15/14/15) [Ukur]

| Strata | Sebenar | IB2s | IB2d0 | R0 | M0 |
|---|---|---|---|---|---|
| 50:50 | .52 | .61 (+.06) | .60 (+.07) | .64 (+.11) | .67 (+.14) |
| 70:30 | .67 | .63 (−.06) | .65 (−.02) | .63 (−.04) | .70 (+.02) |
| 90:10 | .87 | .57 (**−.29**) | .67 (−.20) | .67 (−.20) | .69 (−.18) |

- Pecahan sasaran dengan lebihan > .20: **0** dalam semua strata bagi IB2s, IB2d0 dan R0. Bagi M0, 3/15 pada 50:50.
- Median |σ(π) − .5| atas semua 2000 center: IB2s .12, IB2d0 .16.
- Kawalan: prior majoriti IB2s .55–.64, tanpa lari.
- Spearman lebihan lawan AUC_bal per sasaran (random): IB2s +.40, IB2d0 +.44.

### Tafsiran [Inferens]

- **Corak runaway prior P17 tidak muncul dalam R4.** Pada pseudoword 50:50, prior IB hanya condong sedikit (≈ .60). Pada 90:10, prior malah **kurang** condong daripada prevalens sebenar (.57 lawan .87), iaitu prior tertarik ke 50:50.
- Oleh itu penemuan P20 (prior lari merosakkan mixed) **tidak** menjelaskan prestasi R4 secara terus, dan kaedah "kawal prior" tidak dijangka memberi keuntungan besar pada pw3b dalam bentuk yang sama.
- Korelasi lebihan lawan AUC yang positif (≈ +.4) bercanggah dengan arah "prior lari merosakkan". Ia berkemungkinan dikelirukan oleh strata dan kekuatan isyarat sasaran: sasaran dengan pemisahan kuat boleh mempelajari prior yang lebih tajam. Ia bukan bukti sebab-akibat.
- **Had:**
  - σ(π) ialah prior, bukan pecahan tugasan posterior;
  - identiti komponen tidak berlabel, jadi "majoriti" diambil sebagai max;
  - satu checkpoint bagi setiap seed;
  - analisis post hoc.

  Tiada dakwaan tentang SemCor, THRML atau hardware.

## Status jalur D19b (29 November 2026): ditangguh sebagai jalur sampingan (keputusan pengguna)

[Inferens] D19b tidak digunakan dalam keputusan semasa. Ia boleh disambung semula jika jalur utama (prior/selector, P20 dan seterusnya) menemui jalan buntu atau kaitan dengan anchor. Ada dua kerja terbuka jika disambung:
- baiki V1 dengan kawalan yang mempunyai kontras palsu yang boleh diulang, supaya kawalan itu lepas aturan kelayakan;
- uji pada sasaran bebas.

**Pembetulan selepas ulasan Terra P20 (`notes/TERRA_P20_REVIEW.md`):**
- [Ukur] "0 sasaran dengan lebihan > .20" hanya benar bagi **purata seed**. Mengikut seed, bilangannya ialah IB2s 2/1/0 dan IB2d0 1/2/1. Contohnya `any/those` IB2d0 seed 29 mempunyai lebihan +.378.
- [Ukur] Spearman lebihan lawan AUC dalam strata hampir sifar bagi IB2s (−.05 / +.12 / +.02). Korelasi terkumpul +.4 kebanyakannya datang daripada komposisi strata.
- [Inferens] P20 belum terbukti menerangkan R4. Namun kawalan prior **tidak** boleh disimpulkan tidak membantu R4, kerana intervensi yang dipadankan pada R4 belum diukur.

## Pindaan 21: prior warm-up tanpa oracle — `nonoracle_prior_works`

Run keputusan: `ising-b-p21-decision` = `cbf8e4fea2f242d59ba692ddd0671a82`. Spec: commit `defc4f5`; kod: `ac27cf9`, ditambah pemindahan optimiser verbatim ke `word_energy/prior_schedule.py` untuk Modal.

**Pelaksanaan** [Ukur]:
- **Tempatan dahulu.** 5 latihan pertama dijalankan tempatan, kira-kira 29 s setiap satu. Unjuran menjadi 51 min, jadi run berhenti ikut aturan 30 min.
- **Modal untuk baki.** Dengan kelulusan pengguna, 85 latihan lagi dijalankan di Modal CPU (2 core, 2 GiB setiap kontena). Data yang dihantar hanyalah data sintetik. Anggaran kos < $0.15.
- **Semakan kesetaraan.** Satu latihan `loo_warm` dijalankan tempatan dan di Modal; beza loss akhir 2.4e-13 dan beza AUC 0, jadi lulus.
- **Pengesahan.** Kesemua 85 hasil Modal disahkan melalui hash manifest, tanpa penolakan.

### AUC_bal 50:50 mixed, center 10–19 (min 3 seed) [Ukur]

| g | LOO | LOO-π0 (oracle) | **LOO-warm** | Kos 90:10 bal (warm − LOO) |
|---|---|---|---|---|
| 20261221 | .602 | .855 | **.853** | −.036 |
| 20261222 | .534 | .829 | **.827** | −.020 |
| 20261223 | .587 | .903 | **.882** | −.027 |
| 20261224 | .546 | .800 | **.795** | −.014 |
| 20261225 | .566 | .853 | **.850** | −.029 |

- **Gate (i) pada mixed:** LOO lulus 0/5. LOO-π0 dan LOO-warm masing-masing lulus **5/5**.
- **Gate (i) pada pure:** semua arm lulus 5/5.
- **Kontras utama:** min `Δw` = **+.274**, positif 5/5.
- **Replikasi P20:** min `Δπ` = +.281, iaitu P20 berulang pada generator baharu.
- **Pecahan manfaat oracle yang didapati semula:** **.98**.
- **Kos 90:10:** min `C` = **−.025**, dalam had −.05.

Verdict beku: **`nonoracle_prior_works`** (aturan 3).

### Deskriptif [Ukur] (min 5 g × 3 seed; nilai ditulis pure / mixed)

**90:10 bal**

| Arm | pure / mixed |
|---|---|
| LOO | .795 / .881 |
| LOO-π0 | .692 / .738 |
| LOO-warm | .792 / .834 |

**90:10 bb**

| Arm | pure / mixed |
|---|---|
| LOO | .674 / .735 |
| LOO-π0 | .754 / .786 |
| LOO-warm | .697 / .735 |

**Prior** (skew = |σ(π) − .5| pada center 10–19, mixed; prior majoriti = pada center 20–29, mixed, sebenar .9):

| Arm | Skew prior | Prior majoriti |
|---|---|---|
| LOO | .380 (lari) | .88 |
| LOO-π0 | 0 | .50 |
| LOO-warm | **.062** | **.83** |

**Lain-lain:**
- **Penggunaan komponen minoriti, center 10–19, mixed:** LOO .088, π0 .459, warm .409.
- **Perpecahan palsu center 0–9:**

  | Arm | pure / mixed |
  |---|---|
  | LOO | .130 / .099 |
  | LOO-π0 | .226 / .195 |
  | LOO-warm | .201 / .183 |

- **Kadar clipping:** **0** dalam kedua-dua separuh latihan, bagi semua arm dan keadaan.
- **Masa:** jumlah 2444 s, kontena paling lama 58 s.

### Tafsiran [Inferens]

- **Dakwaan yang dibenarkan:** pada generator sintetik baharu, menangguhkan pembelajaran prior selector (warm-up separuh bajet) memulihkan pemisahan sense IB2 bagi anchor bercampur (.567 → .841, gate 5/5) dengan kos 90:10 tidak melebihi .05, **tanpa maklumat prevalens**. Ia mendapatkan semula ≈ 98% manfaat kawalan oracle π = 0.
- **Mekanisme.** Selepas warm-up, prior pada center 50:50 kekal hampir seimbang (skew .06, bukan .38). Prior pada center 90:10 mempelajari kebanyakan prevalens sebenar (.83, sebenar .9). Ini selaras dengan bacaan bahawa prior lari kerana ia dipelajari **sebelum** emisi membawa maklumat sense. Ia bacaan yang konsisten, bukan mediator yang dibuktikan.
- **Kebimbangan clipping Terra (P20) ditolak bagi resipi ini.** Norma gradient tidak pernah melebihi 5, jadi pembuangan gradient π tidak mengubah skala clipping.
- **Kos yang kekal:**
  - Perpecahan palsu center satu-sense masih naik (.13 → .20 pada pure), hampir sama dengan π0.
  - 90:10 bal turun sedikit (−.025).
  - Hanya satu panjang warm-up (3000) diuji, jadi ia bukan tetapan optimum.
- **Had:** sintetik sahaja. Penemuan R4 sebelum ini menunjukkan tiada corak prior lari yang jelas dalam teks (purata seed). Oleh itu manfaat pada pw3b tidak boleh diandaikan dan perlu diuji secara berasingan. Tiada dakwaan tentang SemCor, THRML atau hardware.
- Critic tidak diwajibkan oleh aturan P21.4 bagi verdict ini.

**Pembetulan P21 selepas ulasan Terra (`notes/TERRA_P21_P22_REVIEW.md`):**
- [Ukur] Norma gradient **selepas topeng** tidak pernah melebihi 5 dalam 90/90 history (maksimum .493). Clipping tidak aktif pada trajectory yang dilapor.
- [Lean] Norma selepas topeng < 5 tidak mengimplikasikan norma penuh < 5 (contoh (4, 4)). Jadi dakwaan "kebimbangan clipping Terra ditolak" **terlalu kuat**. Yang sah: clipping tidak aktif pada trajectory yang dilapor. Gradient counterfactual penuh dan sumbangan keadaan Adam yang tidak di-reset belum diukur.
- [Inferens] Bacaan 98% ialah nisbah dua purata atas 5 generator, bukan keyakinan generalisasi. Perpecahan palsu center satu-sense (.13 → .20) kekal sebagai kos yang relevan.

## Pindaan 22: R4-warm — `warm_equivalent_r4`

Run keputusan: `ising-b-p22-r4warm-decision` = `32015e24142f4d56adb0390d7b992f07`. Spec: commit `0af9e20` dengan erratum P22.5 (`8e8b485`).

Pelaksanaan [Ukur]:
- Tier klasik, CPU tempatan.
- 3 latihan IB2s-warm, kira-kira 62 s setiap satu.
- Penilaian R4 penuh: 200 permutasi null dan 1000 bootstrap.
- Hanya kunci TRAIN pw3b dan kunci `eval_*` V3b dibaca; `gate_*` tidak dinyahmampat.
- Rujukan B2 dan IB2s dipin ikut ID run R4.
- **Semakan identiti fail-closed lulus.** B2 dan IB2s sama dengan R4 (≤ 1e-12) dalam semua 6 kumpulan, bagi bal/aa/bb, CI dan per seed.
- Kadar clipping 0 dalam ketiga-tiga latihan.

### Keputusan [Ukur]

| random:50:50 (n = 15) | Macro AUC_bal | − null, CI95 |
|---|---|---|
| B2 | .580 | [+.043, +.120] |
| IB2s | .583 | [+.047, +.125] |
| **IB2s-warm** | **.579** | [+.047, +.118] |

- `primary(IB2s-warm)` lulus.
- **Dw = warm − IB2s = −.0035, CI95 [−.010, +.003]**, iaitu dalam ±.03.

Verdict beku: **`warm_equivalent_r4`**.

**Deskriptif [Ukur]:**
- **Beza warm − IB2s dalam strata lain:**
  - 70:30: −.009 [−.025, +.003];
  - 90:10: −.001 [−.009, +.007].
- **Kawalan:** IB2s-warm tidak `primary` dalam ketiga-tiga kumpulan kawalan; macro AUC .490–.505.
- **Sasaran dengan AUC > .6:** 50:50 ialah 5/5/5 dan 70:30 ialah 2/2/2 (B2/IB2s/warm).
- **CE held-out-cue PW-EVAL:** warm − IB2s = −.0020 [−.0033, −.0006]. Warm sedikit lebih baik, tetapi saiznya sangat kecil (7.125 lawan 7.127).
- **Skew prior** (lebihan prior majoriti berbanding `r_train`, median; IB2s / warm):
  - 50:50: +.064 / +.059;
  - 70:30: −.056 / −.070;
  - 90:10: −.292 / −.286.
- **Bilangan sasaran-seed dengan lebihan > .2:** 3 bagi kedua-dua arm.

### Tafsiran [Inferens]

- Pada R4 pseudoword, warm-up prior **serasi dengan kesetaraan praktikal dalam ±.03** bagi estimand ini (min tiga seed, 15 sasaran, bootstrap sasaran). CI ini sempit, kira-kira ±.007, jadi keuntungan kecil yang bermakna tidak kelihatan.
- Ini selaras dengan diagnostik prior R4: IB2s dalam teks tidak mengalami prior lari secara purata, jadi warm-up tidak banyak mengubahnya. Prior selepas warm-up hampir sama dengan resipi asal.
- Manfaat P21 bergantung pada kehadiran prior lari. Generator sintetik P17 menghasilkannya, tetapi pw3b tidak. Kaedah warm-up **selamat**, iaitu tiada kerugian pada teks, tetapi **tidak membantu** pada tugas ini.
- **Had:**
  - satu korpus pseudoword;
  - 15 sasaran yang sudah dilihat dalam R4;
  - PW-EVAL ialah data pembangunan;
  - satu panjang warm-up.

  Tiada dakwaan tentang SemCor, holdout, teks sebenar di luar pw3b, THRML atau hardware.
- Critic tidak diwajibkan oleh aturan P22.3 bagi verdict ini.

## Diagnostik D23: audit deskriptif R4 — "isyarat sebahagian besarnya dikongsi" (eksploratori)

Run: `d23-r4-audit` = `53201a4c19eb4fbfb031c307b736f7bd`. Spec: commit `238d8b5`; kod: `436d1d5`.

Data dan sasaran [Ukur]:
- Hanya `results.json` R4/P22 dan `fixture.json` V3b dibaca. Tiada split mentah.
- 44 sasaran random, 15 daripadanya 50:50.
- Skorer: B2 (guru), IB2s, IB2d0, M0, R0 dan IB2s-warm (IB2w).
- Hasil R4 sudah dilihat sebelum audit ini; label **eksploratori**.

### Jawapan [Ukur]

**Q1. Persetujuan antara skorer.** Median Spearman AUC_bal per sasaran ialah **.80** pada 50:50 dan .68 pada semua random.
- IB2s dengan IB2d0: .98.
- IB2s dengan IB2w: .92.
- B2 dengan model IB: .80–.85.
- Paling rendah: B2 dengan R0, .60.

**Q2. Pecahan varians** (50:50, sel = purata seed):

| Komponen | Jumlah kuasa dua |
|---|---|
| Sasaran | .422 |
| **Skorer** | **.009 (2.1% daripada sasaran)** |
| Baki | .042 |

Varians antara seed dalam sel ialah purata .0014. Bandingkan dengan varians antara sasaran per skorer, .003–.007.

**Q3. Beza berpasangan per sasaran (50:50, n = 15):**

| Pasangan | Median | \|beza\| > .03 | Tanda +/− | p |
|---|---|---|---|---|
| IB2s − B2 | −.001 | 3/15 | 7/8 | 1.00 |
| IB2d0 − B2 | −.021 | 6/15 | 4/11 | .12 |
| M0 − B2 | −.014 | 7/15 | 4/11 | .12 |
| IB2s − M0 | +.022 | 6/15 | 10/5 | .30 |
| IB2w − IB2s | −.002 | 0/15 | 6/9 | .61 |

**Q4. Kepekatan.**
- 5 sasaran teratas menyumbang **69–77%** daripada lebihan (AUC − .5)⁺ setiap skorer.
- Set 5 teratas **sama tepat** (Jaccard 1.0) bagi B2, IB2s, IB2d0 dan IB2w: `short/scored`, `church/wrote`, `rock/site`, `british/film`, `all/th`.
- Bagi M0 dan R0, Jaccard ialah .67 (4 daripada 5 sama).
- Sasaran dengan AUC > .6: 5 (B2, IB2s, IB2w), 3 (IB2d0, M0) dan 2 (R0).

**Q5. Kovariat (semua random).**
- AUC lawan log support: ρ +.07 hingga +.26.
- AUC lawan ketakseimbangan |r_train − .5|: ρ −.23 hingga −.42. Sasaran yang lebih tak seimbang lebih sukar, selaras dengan strata.

**Q6. Simetri sense (aa − bb pada 50:50).** Median −.018 hingga +.048; 5–7/15 sasaran mempunyai aa − bb > .05. Tiada corak yang konsisten merentas skorer.

**Bacaan beku:** **"isyarat sebahagian besarnya dikongsi"**.
- Syaratnya dipenuhi: median ρ .80 ≥ .70, dan skorer/sasaran .021 < .10.
- "Perbezaan khusus model wujud" **tidak** dipenuhi: hanya 3/15 sasaran mempunyai |IB2s − B2| > .03, dan p = 1.0.

### Tafsiran [Inferens]

- Pada R4, sasaran mana yang "senang" dan mana yang "susah" ditentukan hampir sepenuhnya oleh **sasaran itu sendiri**, bukan oleh model. Semua skorer, termasuk B2 klasik dan M0 tanpa pecahan guru, bersetuju pada susunan sasaran. Purata .58 didorong terutamanya oleh **lima pseudoword** yang sama bagi semua model.
- Ini selaras dengan bacaan (a) dalam D23: isyarat tugas dikongsi, dan sumbangan khusus selector Ising belum terasing pada benchmark ini. Ia **tidak** menunjukkan bahawa Ising tiada nilai, kerana benchmark ini mungkin tidak sensitif kepada perbezaan antara model.
- Audit ini tidak mengenal pasti **kenapa** lima sasaran itu mudah. Kemungkinan termasuk perbezaan topik yang jelas antara dua perkataan asal, contohnya `church/wrote` dan `british/film`. Itu hipotesis, bukan ukuran.
- **Implikasi untuk arah seterusnya:** kerja yang bertujuan membezakan IB daripada baseline perlukan sasaran atau benchmark yang lebih sensitif. Contohnya, analisis pada lima sasaran "senang" lawan sasaran sukar, atau set pseudoword baharu dengan kesukaran terkawal. Ia memerlukan pindaan dan keputusan pengguna.
- **Had:** n = 15 pada 50:50; korelasi dan ujian tanda deskriptif sahaja; tiada pembetulan ujian berbilang. Tiada dakwaan tentang teks sebenar, SemCor, THRML atau hardware.

## Pindaan 23 — R5: fixture IB2 ↔ THRML — `sampler_not_converged` (critic dipanggil)

Run: `r5-thrml-fixture` = `f6e81d0540a34da8a85b07b1ae34d09c` (`execution_tier = thrml_simulator`, `device_class = cpu_gpu_simulator`, THRML 0.1.4). Spec: commit `e64a41f`; kod: `1760fa6`. CPU tempatan, 163 s. Pengguna meluluskan run lebih awal ("nnti terus run, aku lulus awal").

### M0: identiti pemetaan [Ukur] — lulus

- **Mainan, 6 window (k = 2, 3):** posterior daripada enumerasi brute-force graf Ising (dengan Δ_w) berbeza daripada formula IB2 sebanyak ≤ 3.9e-16.
- **Realistik, 3 window k = 3:** beza ≤ 7.8e-16. Window k = 4 hanya disemak dengan formula.
- **`model.energy` THRML** lawan tenaga rujukan: beza 0 dalam semua 10 window.
- **[Lean]** `theory/R5Mapping.lean` membuktikan normalizer bergantung-h ialah bias h tambah pemalar (exit 0, axiom standard sahaja).

### Sampling [Ukur]

| Set | Window | k | r exact | r̂ THRML | z | R-hat | ESS |
|---|---|---|---|---|---|---|---|
| mainan | w0 | 2 | .541 | .655 | 2.04 | 1.64 | 73 |
| mainan | w1 | 2 | .448 | .467 | .23 | 5.0 | 34 |
| mainan | w2 | 2 | .616 | .653 | .46 | 3.1 | 36 |
| mainan | w0 | 3 | .784 | .612 | −2.01 | 6.4 | 32 |
| mainan | w1 | 3 | .155 | .375 | 2.53 | ∞ | 31 |
| mainan | w2 (cue berulang) | 3 | .392 | .625 | 2.67 | ∞ | 31 |
| **realistik** | c10 | 4 | .0191 | .0175 | −1.39 | 1.002 | 13,530 |
| **realistik** | c10 | 3 | .0013 | .0012 | −.23 | 1.001 | 24,166 |
| **realistik** | c10 | 3 | .0668 | .0665 | −.15 | 1.002 | 17,284 |
| **realistik** | c10 | 3 | .7788 | .7860 | .68 | 1.018 | 1,492 |

- **O2 (hibrid held-out-cue):**
  - Realistik: 13/13 kedudukan dengan |z| ≤ 1.67 dan ESS 2,983–42,252.
  - Mainan: |z| ≤ 3.11, tetapi ESS rendah (31–654).
- **Seluruh run:** max |z| = 3.11 daripada 38 perbandingan.
- **Verdict beku:** **`sampler_not_converged`** (aturan 1). Semua 6 window mainan gagal gate R-hat dan ESS. Oleh itu **tiada dakwaan kesetaraan dibuat** bagi run ini secara keseluruhan.

**Kawalan negatif, tanpa Δ_w** [Ukur]:
- Mengabaikan normalizer emisi mengubah posterior tepat sebanyak .08–.29 dalam mainan, dan sehingga **.78** dalam realistik.
- Dalam realistik, posterior tanpa Δ menjadi tepat 0.000, iaitu salah sepenuhnya. Sampler mengikut graf yang salah itu (r̂ = 0).

### Tafsiran [Inferens] (sebelum critic)

- **Pemetaan IB2 → graf Ising bintang dengan bias normalizer klasik adalah tepat** pada fixture ini (M0).
- **Normalizer emisi sangat penting.** Tanpanya, posterior salah secara besar. Jadi bahagian klasik eksplisit itu wajib, dan bagaimana ia dikira pada perkakasan masih belum dipetakan.
- **Pada slice realistik (P21), THRML sepadan dengan exact** dalam ketidakpastian MC, dengan mixing yang baik. Ini deskriptif dan bukan verdict, kerana gate berlaku pada semua window.
- **Pada mainan, block Gibbs tidak bercampur.** R-hat sampai ∞ bermaksud sesetengah chain tidak pernah menukar h dalam 5,000 langkah. Punca yang paling munasabah: reka bentuk mainan meletakkan κ ~ 1.5·N(0, 1) dan medan daun 2.5·tanh, jadi gandingan h–daun kuat dan h "terkunci" bersama 6k daun. Ini isu **pencampuran sampler** pada gandingan kuat, iaitu risiko sebenar bagi perkakasan block Gibbs. Ia bukan kegagalan pemetaan, tetapi mekanismenya belum disahkan.
- Tiada dakwaan tentang cip, Z1, kelebihan semantik atau pemetaan normalizer ke perkakasan.

**Status:** critic Opus (dengan Lean) dipanggil mengikut §R5.4. Placeholder Terra: `notes/TERRA_R5_REVIEW.md`.

## R5: tafsiran disemak selepas critic Opus (`notes/R5_CRITIC.md`; run post hoc `r5-critic-diagnostics` = `fb1e29e60cbc4da590f529cd3fcaa614`)

- [Ukur] Critic mengira autokorelasi h **tepat** di bawah jadual beku, menggunakan operator sapuan heat-bath sistematik pada semua keadaan, k ≤ 3. ESS yang diramal bagi 6 window mainan ialah 36, 5.4, 10.6, 1.4, .05 dan .08. Gate ESS ≥ 400 **tidak mungkin dicapai secara matematik** dengan bajet itu. ESS terukur 31–73 hanyalah lantai formula batch-means (≈ C), jadi z mainan tidak bermakna.
- [Ukur] Ramalan sepadan dengan THRML dalam empat semakan bebas:
  - kadar flip;
  - ESS realistik 18k / 12k / 2.1k diramal lawan 24k / 17k / 1.5k terukur;
  - κ × .5: 369 lawan 353; pada κ × .25, THRML sepadan dengan brute-force (z = .37);
  - 101k sapuan: 134 lawan 138.
- [Ukur] Semakan kod: pewarnaan, susunan blok dan bacaan h betul. R-hat ∞ betul secara takrif, kerana 32/32 chain tidak pernah flip. `hinton_init` menggunakan σ(βb), bukan σ(2βb); ini hanya menjejaskan titik mula.
- [Ukur] **Pemacu ialah κ, bukan medan daun.** Σ|κ| mainan ialah 6.3–7.3 lawan 4.68 dalam realistik. Slice realistik mempunyai medan dan gandingan daun ≈ 5× lebih kuat, tetapi masih bercampur. **Pembetulan:** sebutan "medan daun 2.5 tanh" dalam tafsiran R5 di atas tidak tepat. Window realistik .7788 bercampur kerana κ lebih lemah, bukan kerana posteriornya ekstrem.
- [Lean] `theory/R5Critic.lean` dibina semula secara bebas: exit 0, tanpa `sorry`, axiom standard sahaja. Ia membuktikan tiga perkara: kondisional h ialah logistik 2x; kebarangkalian flip ≤ e^(−2x); dan kebarangkalian tiada flip dalam n sapuan ≥ 1 − nε.
- [Inferens] Pemetaan disokong (M0 lulus; THRML sepadan dengan exact apabila κ lemah). Pensampelan setia dengan block Gibbs biasa pada bajet ini untuk κ kuat **tidak diuji, dan secara angka tidak boleh berjaya**. Jadi dakwaan pemetaan masih terbuka, bukan disangkal. Mana-mana pelaksana block Gibbs yang setia dijangka mengalami halangan yang sama; ini bukan dakwaan hardware.
- **Tindakan seterusnya (cadangan critic; perlu keputusan pengguna):** pradaftar R5b dengan 6 window mainan dan gate yang sama. Tambah parallel tempering merentas replika berskala κ, s ∈ {1, .7, .5, .35, .25}, dengan swap Metropolis. ESS diramal tepat dahulu sebelum sampling. CPU tempatan, < 10 min.

## Pindaan 24 — R5b: parallel tempering THRML — `pt_matches_exact`

Run keputusan: `r5b-pt-decision` = `f0961d2a4df74a61bdee1220b3ddf53a`. Tag: `execution_tier = thrml_simulator`, `device_class = remote_simulator`, THRML 0.1.4 di Modal CPU. Spec: `f3aa70e`; kod: `618c7a6`.

**Pelaksanaan** [Ukur]:
- **Semakan kesetaraan:** satu job (O1-PT window 0) dijalankan tempatan dan di Modal; beza min slot sejuk **0.0**, beza R-hat 0.0.
- **Job:** 27/27 siap di Modal tanpa ralat. Jumlah masa kontena ≈ 878 s, satu kontena CPU bagi setiap job; anggaran kos < $0.05.
- **Hash:** hasil setiap job disimpan bersama SHA-256 dan disemak sebelum keputusan dibuat.
- **Semakan pemetaan berlulus:**
  - replika s = 1 sama tepat dengan graf R5;
  - enumerasi brute-force graf berskala sama dengan formula IB2 berskala (≤ 1e-10) bagi semua s dan window.

### Keputusan [Ukur]

- **Semua 21 perbandingan (6 O1 + 15 O2) berstatus `ok`.** Tiada yang degenerate, dan tiada observable malar.
- **Penumpuan:** R-hat 1.001–1.007, ESS 4,624–24,202.
- **Kesepadanan dengan exact:** **max |z| = 1.96**.

Verdict beku: **`pt_matches_exact`**.

| Toy | r exact | PT slot sejuk | z | R-hat PT | ESS PT | Baseline bajet sama: r̂ / R-hat / ESS |
|---|---|---|---|---|---|---|
| 0 | .541 | .535 | −1.45 | 1.003 | 12,833 | .562 / 1.19 / 165 |
| 1 | .448 | .454 | 1.11 | 1.004 | 8,158 | .572 / 2.20 / 45 |
| 2 | .616 | .616 | −.02 | 1.002 | 8,792 | .567 / 1.45 / 83 |
| 3 | .784 | .790 | 1.18 | 1.004 | 8,045 | .643 / 3.30 / 40 |
| 4 | .155 | .158 | .60 | 1.004 | 9,548 | .444 / 8.11 / 32 |
| 5 (cue berulang) | .392 | .395 | .28 | 1.007 | 4,624 | .531 / ∞ / 31 |

**Diagnostik PT:**
- Kadar terima swap setiap pasangan replika: .62–.88.
- Round trip slot 0 → atas → 0: median 388–582 bagi setiap chain (minimum 369 merentas semua job).
- Flip h slot sejuk: median 175–363 bagi setiap chain.

**Kos dan kecekapan, pada bajet sapuan yang sama** (25,000 sapuan replika bagi setiap chain):
- **ESS per 1000 sapuan replika:** PT 5.8–16.0, baseline .04–.21, iaitu ≈ **50–300× lebih cekap**.
- **Masa dinding kontena:** PT ≈ 28–48 s, baseline ≈ 8–10 s. Overhead swap di host dan panggilan THRML bagi setiap segmen menjadikan PT ≈ 4–5× lebih perlahan bagi bilangan sapuan yang sama.
- Walaupun begitu, ESS per saat masih jauh lebih baik untuk PT.

### Tafsiran [Inferens]

- **Halangan pencampuran R5 dapat diatasi dalam simulator.** Hamiltonian replica exchange dengan tangga κ dan swap tenaga penuh menjadikan sampel slot sejuk THRML sepadan dengan posterior tepat bagi keenam-enam toy, termasuk O2 hibrid. Block Gibbs satu replika dengan bajet sapuan yang sama masih gagal.
- **Bersama R5:**
  - pemetaan IB2 → graf Ising bintang, dengan bias normalizer dikira klasik, adalah tepat;
  - dengan tempering, simulator mengambil sampel yang betul walaupun κ kuat.

  Rantai bukti ini merangkumi fixture kecil sahaja.
- **Implikasi kepada laluan perkakasan, dinyatakan sebagai keperluan dan bukan dakwaan:**
  - backend perlu membaca dan menulis state penuh replika, atau menyokong pertukaran replika;
  - tenaga silang perlu dikira, sama ada di host atau di cip;
  - normalizer emisi perlu dibekalkan secara klasik.

  Kos I/O host, ketepatan bias/J dan darjah graf 6k belum diukur. Ini bukan bukti kesediaan cip atau tempering on-chip.
- **Had:**
  - enam toy kecil (k ≤ 3, V = 12);
  - satu tangga yang tetap;
  - swap di host;
  - tiada scaling ke saiz penuh;
  - O2 masih hibrid.
- Critic tidak diwajibkan oleh aturan R5b.4 bagi verdict ini.

**Pembetulan R5b selepas ulasan Terra (`notes/TERRA_R5B_REVIEW.md`):**
- [Ukur] Baseline sebenarnya menjalankan **24,998** sapuan (5000 + 9999 × 2), bukan 25,000 seperti yang dilog. Beza ialah .008%.
- [Ukur] Median round trip 388–582 dan median flip 175–363 ialah julat **O1 sahaja**. Merentas semua 21 job PT, julatnya ialah 388–729 (round trip) dan 106–411 (flip).
- [Ukur] Nisbah ESS PT/baseline bagi enam O1 ialah 78×, 181×, 106×, 203×, 302× dan 149×. Nisbah masa kontena ialah 3.5–5.5×, dan nisbah ESS/s ialah 14.5–61×. Nisbah ini deskriptif dan tidak stabil, kerana baseline tidak bertumpu.
- [Ukur] 15 perbandingan O2 bukan validasi bebas bagi emisi. z O2 bersamaan z posterior pada graf leave-one-out.
- [Ukur] **Jurang fail-closed prospektif:**
  - `decide_rule(True, [])` memberi `pt_matches_exact`;
  - satu baris `ok` dengan `se_value = NaN` pun memberi `pt_matches_exact`.

  Ia **tidak berlaku** dalam run ini: 27 job lengkap dan unik, dan semua statistik finite. Verdict kekal. Reka bentuk seterusnya mesti menyemak grid job, nilai finite dan bilangan z.
- [Inferens] Frasa "mengatasi halangan" dihadkan kepada: mengatasi kegagalan diagnostik yang diperhatikan pada fixture dan jadual ini.

## Pindaan 25 — R5c: PT pada checkpoint P21 yang dilatih — `pt_not_converged_realistic` (critic dipanggil)

Run keputusan: `r5c-pt-decision` = `db1a0a9c5c6441d0933977a79c2ca4aa` (`thrml_simulator`, `remote_simulator`, THRML 0.1.4, Modal CPU). Spec: `a38029f`; kod: `b49c103`.

Pelaksanaan dan integriti [Ukur]:
- Kesetaraan tempatan lawan Modal (satu job PT): beza min 0.0.
- 180/180 job siap tanpa ralat, dengan hash SHA-256 disemak.
- Semakan pemetaan lulus: s = 1 sama dengan graf R5, dan brute-force sama dengan formula pada semua window k = 2.
- Grid lengkap dan unik, semua nilai finite.

### Keputusan [Ukur]

**Penumpuan (R-hat ≤ 1.05, ESS ≥ 400, tidak degenerate):**

| Arm | Bertumpu | Max \|z\| (yang bertumpu) |
|---|---|---|
| PT | **51/60** | 5.37 |
| Base-W | 49/60 | 2.21 |
| Base-T | 50/60 | 2.82 |

Verdict beku: **`pt_not_converged_realistic`** (aturan 2).

**Punca 9 kegagalan PT** — semuanya **degenerate**, iaitu 0 flip h dalam slot sejuk, dan semuanya pada **posterior ekstrem**. Nilai exact ialah ≤ 1e-5 atau ≥ .99998. Dalam kesemua sembilan, min PT sama dengan exact dalam ≤ 2e-5. Contoh:

| Window | r exact | PT | Base-W (R-hat) | Base-T (R-hat) | Σ\|κ\| |
|---|---|---|---|---|---|
| 20261222:pure:c10:k2 | .00000 | .00000 (deg) | .268 (10.6) | .106 (3.9) | 10.8 |
| 20261222:pure:c10:k4 | 1.00000 | 1.00000 (deg) | .719 (∞) | .875 (∞) | 10.8 |
| 20261223:pure:c10:k4 | 1.00000 | 1.00000 (deg) | .351 (7.7) | .563 (∞) | 10.1 |
| 20261224:pure:c10:k4 | .00001 | .00000 (deg) | .446 (8.1) | .325 (3.3) | 9.0 |

**Satu |z| > 4 pada PT:** 20261222:mixed:c20:k4.
- Nilai exact .99980 lawan PT .99997, iaitu beza mutlak 1.7e-4.
- Hanya 2 flip, jadi SE sangat kecil dan tidak boleh dipercayai.

**Window "keras" di center 10, keadaan pure (Σ|κ| 9–10.8):**
- Base-W dan Base-T terkunci pada **mod yang salah**, dengan min .1–.9 berbanding exact ≈ 0 atau 1, dan R-hat 3–∞.
- PT berada pada mod yang betul, tetapi slot sejuk tidak pernah melawat mod minoriti, kerana kebarangkalian mod itu ~1e-5.
- Satu window keras tidak ekstrem, 20261224:pure:c10:k2 (exact .026): PT bertumpu (z −.81, 427 flip), manakala Base-W dan Base-T gagal (R-hat 3.0 dan 1.9).

**Kos** (median bagi setiap job):

| Arm | Jumlah masa | ESS/s |
|---|---|---|
| PT | 44.5 s (normalizer klasik 2.6 s, kompil THRML 20.9 s, sampling 12.3 s, swap host 2.5 s) | 1,066 |
| Base-W | 9.7 s | 11,898 |
| Base-T | 13.3 s | 48,263 |

- Nisbah median ESS/s PT lawan Base-W ialah **.08**, dan lawan Base-T **.02**.
- **Kebanyakan window realistik bercampur dengan baik tanpa PT**, dan overhead PT (kompil 5 program dan swap) tidak berbaloi di situ.

### Tafsiran [Inferens] (sebelum critic)

- **Bentuk kegagalan gate ini ialah masalah pengukuran pada posterior ekstrem, bukan pensampelan yang salah.** Bila r ~ 1e-5, 64,000 bacaan dijangka hanya mengandungi ~0–1 bacaan minoriti. Gate degenerasi fail-closed (cadangan Terra) dengan betul menolak dakwaan. Akibatnya, gate ESS/R-hat tidak boleh dilepasi pada posterior ekstrem, walaupun sampler berada pada mod yang betul. Reka bentuk gate ini tidak sesuai untuk kebarangkalian kejadian jarang.
- **PT masih menunjukkan nilai sebenar pada window keras:** baseline terkunci pada mod yang salah (bias besar), manakala PT tidak. Ini konsisten dengan R5b, tetapi tidak membuktikan PT melawat mod minoriti dengan kadar yang betul.
- **Kos:** pada checkpoint realistik, kebanyakan window tidak memerlukan tempering. PT lebih perlahan kira-kira 12–40× ESS/s secara median. Ini menyokong strategi adaptif: guna PT hanya pada graf κ kuat. Strategi itu belum diuji.
- Tiada dakwaan tentang cip, Z1, teks sebenar atau scaling.

**Status:** critic Opus (dengan Lean) dipanggil mengikut §R5c.4. Placeholder Terra: `notes/TERRA_R5C_REVIEW.md`.

## R5c: tafsiran disemak selepas critic Opus (`notes/R5C_CRITIC.md`; run post hoc `r5c-critic-posthoc-diagnostics` = `ae2d6df2485f46c18c610d65c56a1bca`)

- [Ukur] **Gate degenerasi tidak dapat dilepasi pada posterior ekstrem, walaupun oleh sampler sempurna.**
  - Dalam 9 window degenerate, jangkaan bilangan bacaan minoriti ialah .0004–1.56 daripada N = 64,000.
  - Bagi 20261222:pure:c10:k4 (massa minoriti 5.77e-9), P(sekurang-kurangnya satu bacaan minoriti) ≤ N·r < 4e-4 bagi sebarang sampler yang tepat pada sasaran. Batas ini tidak memerlukan andaian kebebasan.
  - Bagi sampler i.i.d., P(tiada window yang degenerate) = 2e-12.
- [Ukur] **Kes |z| 5.37 ialah hingar.**
  - Enam replikat PT baharu bagi window itu memberi 0–70 bacaan minoriti (jangkaan 12.7) dan z −1.37 hingga .42; 2/6 daripadanya degenerate.
  - z plug-in juga gagal ke arah sebaliknya: 20261223:mixed:c10:k4 lulus dengan bacaan minoriti 25× berlebihan.
- [Ukur] **Replika panas (s = .25) bercampur** dan sepadan dengan exact pada s = .25 bagi semua 12 window keras atau ekstrem.
- [Ukur] **Pepijat pelaksanaan: titik mula tersebar tidak berkesan.**
  - h dikemas kini pertama daripada P(h | daun), jadi nilai h yang dipaksa ditimpa pada sapuan pertama.
  - Selepas satu sapuan, P(h = +1) ialah .867 dan .852 bagi dua kumpulan. Mod akhir rantai baseline yang terkunci sepadan dengan separuh mula hanya 49% kali.
  - Verdict tidak terjejas, tetapi dakwaan "titik mula tersebar" dalam R5c **tidak sah**.
- [Ukur] **Pembetulan kecil:** bagi dua window degenerate, beza PT − exact ialah 2.25e-5 dan 2.44e-5, bukan ≤ 2e-5. Satu nilai exact ialah .999976, iaitu ≥ .99998 hanya selepas pembundaran.
- [Lean] `theory/R5cCritic.lean` dibina semula secara bebas: exit 0, tanpa `sorry`, axiom standard sahaja. Ia membuktikan:
  - batas kesatuan bagi lawatan minoriti;
  - batas bawah Bernoulli;
  - SE plug-in = 0 apabila semua min rantai sama;
  - satu contoh berangka.

  `MeasureTheory` tidak dibina dalam Mathlib yang dipin, jadi batas kesatuan dinyatakan pada ruang laluan terhingga.
- [Inferens] Hipotesis "PT berpindah ke checkpoint yang dilatih" **belum diuji** bagi massa minoriti < ~1e-4, dan **tidak disangkal**. Hanya satu window keras yang boleh diukur (20261224:pure:c10:k2): PT lulus di situ, manakala kedua-dua baseline gagal.
- [Inferens] Hipotesis pesaing terkecil: PT betul pada mod majoriti tetapi tersilap besar pada massa minoriti.
- [Inferens] Nisbah ESS/s didominasi oleh window mudah. Masa kompil dan swap host ialah artifak simulator. Ini menyokong hipotesis PT adaptif, bukan dakwaan hardware.
- **Tindakan seterusnya (critic: baiki pengukuran):** pindaan yang mengekalkan grid, tangga dan bajet R5c, dan hanya mengubah pengukuran:
  1. sebelum run, setiap window dikelaskan daripada exact: **boleh diukur** jika N·min(r, 1 − r) ≥ 50, selainnya `unresolvable_at_budget` (tidak menentukan gate);
  2. bagi window yang boleh diukur, gate berdasarkan ralat log-odds dengan selang berasaskan ekskursi, bukan z plug-in;
  3. titik mula tersebar dibaiki, dan fixture ditambah untuk menyemak h selepas sapuan pertama.

**Pembetulan R5c selepas ulasan Terra (`notes/TERRA_R5C_REVIEW.md`):**
- [Ukur] **Pepijat seed:** `run_job` mengira seed sebagai `int.from_bytes(gid, little) % 2**31`. Semua gid bermula dengan `2026`, jadi **ke-60 window berkongsi satu seed** (909258802) bagi setiap arm. Kebebasan antara window tidak boleh diandaikan. Ia tidak membatalkan batas satu-window.
- [Ukur] **Percanggahan spec–kod:**
  - §R5c.4 meletakkan syarat 60 z/SE > 0 (`invalid_run`) **sebelum** gate degenerasi, tetapi kod memeriksa degenerasi dahulu.
  - Kod juga membenarkan R-hat = ∞ bagi baseline, walaupun prosa menyatakan "semua finite".
  - Verdict sejarah dikekalkan, tetapi bacaan literal jadual boleh memberi `invalid_run`.
- [Ukur] Kumpulan titik mula dalam diagnostik critic ialah 1024 setiap kumpulan, bukan 2048. Sebahagian replika panas mempunyai 0 flip pada sekurang-kurangnya satu chain, jadi "semua replika panas bercampur" terlalu kuat.
- [Inferens] Dakwaan "mustahil walaupun sampler sempurna" dibaca sebagai **amat tidak mungkin** (≤ 3.7e-4), bukan mustahil mutlak. "z ialah hingar" bermaksud konsisten dengan hingar, bukan bukti bias sifar. "Kebanyakan window tidak memerlukan PT" ialah hipotesis.
- [Inferens] PT adaptif dan bridge/MBAR untuk ekor ekstrem ialah kajian berasingan.

## Pindaan 26 — R5d: pengukuran dibaiki dan dikalibrasi — `pt_mostly_equivalent`

Run keputusan: `r5d-decision` = `f1a6e798a72542bda84d10fa0b35cadc` (`thrml_simulator`, `remote_simulator`, THRML 0.1.4 di Modal CPU). Spec: `7bfe012`; kod: `3d56c1f`, `90482ae` dan `3ef6a2d`.

**Pelaksanaan** [Ukur]:
- K1 dijalankan di CPU tempatan.
- **Pembetulan sebelum sebarang hasil direkod** (`90482ae`): K1 ranap kerana selang [0, 0] menyebabkan ralat logit. Kini endpoint di luar (0, 1) dipetakan kepada log-odds tak terhingga mengikut §R5d.4, dan K1 dijalankan semula dari awal.
- **Kesetaraan tempatan lawan Modal:** min setiap chain sama tepat.
- **K2:** 60/60 job siap.
- **E:** 180/180 job siap. Satu kontena dipreempt oleh Modal dan dimulakan semula dengan input yang sama.
- Hash disemak, semakan pemetaan lulus, dan 180 seed adalah unik.
- **Kelas window:** 42/60 boleh diukur dan 18 `unresolvable_at_budget`. α_w = .05/42.

### Kalibrasi [Ukur]

- **K1 (dua-state, 12 sel × 1000 replikat):**
  - `fail_outside` = **0** dalam setiap sel.
  - Liputan bagi kes yang ada keputusan ≥ .996.
  - Kuasa mengesan bias odds × 4: .97–1.0 apabila data mencukupi.
  - Kes jarang dengan ekskursi panjang keluar sebagai `inconclusive`, bukan lulus palsu.
- **K2 (6 toy R5b × 10 replikat, prosedur PT R5d):** `pass_equivalent` **60/60**, `fail_outside` 0.

### Penilaian E [Ukur]

| Arm | pass_equivalent | fail_outside | inconclusive | unresolvable |
|---|---|---|---|---|
| **PT** | **35/42** | 0 | 7 | 18 |
| Base-W | 34/42 | 0 | 8 | 18 |
| Base-T | 39/42 | 0 | 3 | 18 |

Verdict beku: **`pt_mostly_equivalent`** (aturan 4: 83% `pass_equivalent`, baki `inconclusive`, tiada `fail_outside`).

**Tujuh PT `inconclusive`:**
- Dua mempunyai < 30 ekskursi minoriti lengkap.
- Lima mempunyai selang log-odds yang melepasi ±log 2, seperti [−.95, .53] atau [−.25, 1.43].
- **Satu window keras yang boleh diukur, 20261224:pure:c10:k2** (exact .0257):
  - PT memberi .0177, dan selang log-odds **[−.77, −.10] berada sepenuhnya di bawah sifar**. Ini mengisyaratkan PT **kurang menganggar** massa minoriti, mungkin sehingga odds × .5.
  - Ia tidak memenuhi `fail_outside`, kerana selang itu tidak sepenuhnya di luar −log 2.
  - Base-W (.256, R-hat 3.2) dan Base-T (.084, R-hat 1.5) jauh lebih teruk.

**Window keras yang tidak boleh diukur (center 10, pure)** — titik mula bersyarat kini berkesan:
- Pada lima window (exact ≈ 0 atau 1), Base-W dan Base-T **terkunci separuh-separuh pada kedua-dua mod**: min .33–.50, R-hat 3.3 hingga ∞.
- PT berada pada mod yang betul (1.0 atau 0.0) dengan R-hat 1.0.
- Ini deskriptif sahaja dan bukan gate, kerana window itu `unresolvable_at_budget`.

**Kos, median setiap job:** PT 39.9 s, Base-W 7.9 s, Base-T 11.7 s.

### Tafsiran [Inferens]

- Dengan pengukuran yang dikalibrasi, **posterior selector slot sejuk PT sepadan dengan exact dalam odds faktor dua pada 35/42 window yang boleh diukur**, dan tiada window menunjukkan bias di luar margin.
- 18 window ekstrem tidak dinilai pada bajet ini. Ini **bukan** dakwaan tentang ekor ekstrem.
- **Nilai PT tertumpu pada window keras.** Pada window yang boleh diukur, Base-T (5× kerja, satu replika) mencapai `pass_equivalent` sama kerap atau lebih kerap dengan kos dinding lebih rendah, kerana kebanyakan window mudah bercampur.
- Pada window keras dengan κ kuat, baseline terkunci pada kedua-dua mod, manakala PT berada pada mod yang betul. Satu window keras yang boleh diukur mengisyaratkan PT kurang menganggar massa minoriti; ini selaras dengan hipotesis pesaing critic R5c, iaitu mod majoriti betul tetapi massa minoriti tersilap.
- Bersama R5 dan R5b:
  - pemetaan IB2 → graf Ising dengan normalizer klasik adalah tepat;
  - block Gibbs biasa gagal pada κ kuat;
  - PT membetulkan pemilihan mod dan sepadan dengan exact pada kebanyakan window yang boleh diukur.

  Ketepatan massa minoriti pada window paling keras masih **terbuka**.
- Ini replikasi pembangunan pada grid yang sudah dilihat, dalam simulator, dengan swap di host. Tiada dakwaan tentang cip, Z1, teks sebenar atau ekor ekstrem.
- Critic tidak diwajibkan oleh aturan R5d.6 bagi verdict ini.

**Pembetulan R5d selepas ulasan Terra (`notes/TERRA_R5D_REVIEW.md`, tanpa Astra):**
- [Ukur] **Tiga sel K1 kosong:** (.01, 50), (.002, 10) dan (.002, 50) mempunyai 0 keputusan, iaitu 100% `inconclusive`. Kod menganggap liputan `None` sebagai lulus. Jadi "liputan ≥ .996" hanya merangkumi sel yang ada keputusan. 0/1000 `fail_outside` memberi batas atas 95% ≈ .003, bukan ≤ α_w.
- [Ukur] K1 tidak mengkalibrasi false-equivalence pada sempadan odds × 2. K2 hanya toy, dan gate K2 (`fail_outside` ≤ 1/60) akan lulus walaupun semuanya `inconclusive`.
- [Ukur] Merentas seluruh grid, **35/60** window lulus. 18 `unresolvable` dan 7 `inconclusive` bukan kejayaan.
- [Ukur] Empat R-hat baseline bernilai ∞ diterima oleh kod sebagai kegagalan diagnostik (`inconclusive`), walaupun §R5d.6 menyebut semua nilai yang diperlukan mesti finite. Verdict sejarah dikekalkan; pindaan masa depan mesti memisahkan ∞ (rantai terkunci) daripada NaN.
- [Inferens] "Interval dikalibrasi" bermaksud lulus syarat K1/K2 pada keluarga rujukan itu, bukan jaminan liputan pada checkpoint E.
- [Inferens] Window keras 20261224:pure:c10:k2 (odds × .46–.91) ialah isyarat yang wajar disiasat, bukan bukti bias.
- [Lean] Logit monoton pada (0, 1). Ini dibuktikan oleh Terra dalam fail sementara: exit 0, axiom standard sahaja.

## Pindaan 27 — R5e: `measurement_not_calibrated` (run PT tidak dijalankan)

Run: `r5e-decision` = `13453e93b69d40588fa0ac0ba544088d` (kalibrasi klasik, CPU tempatan). Spec: `c519f2c`.

**Kalibrasi dua-state** (500 eksperimen × 20 run bagi setiap sel) [Ukur]:

| L | ρ = 1: keputusan "bias" (had .07) | ρ = 1: `outside` | ρ = .5: setara palsu (had .07) | ρ = .7: kuasa (`within`) | ρ = .35: `outside` |
|---|---|---|---|---|---|
| 3 | .066 | 0 | 0 | 1.0 | 1.0 |
| 6 | **.072** | 0 | 0 | 1.0 | 1.0 |
| 12 | .044 | 0 | 0 | 1.0 | 1.0 |

- Pada ρ = .5 (tepat pada margin), keputusan ialah 94–96% `inconclusive`. Ini betul.
- Sel **L = 6, ρ = 1** gagal had beku .07 (.072). Verdict beku: **`measurement_not_calibrated`**, dan mengikut §R5e.3, 30 run PT di Modal **tidak dijalankan**.

[Inferens] Kegagalan ini tipis:
- Selang-t nominal 5%. Purata kadar keputusan "bias" palsu merentas L ialah .061, dan dengan 500 eksperimen ralat Monte Carlo ≈ .01. Jadi .072 kira-kira 2σ di atas nominal.
- Had .07 dipilih terlalu dekat dengan nominal berbanding ralat MC kalibrasi. Ia kelemahan reka bentuk, bukan bukti selang itu rosak.
- Selang-t pada logit min run mungkin sedikit anti-konservatif, contohnya disebabkan kecondongan logit pada r kecil.
- Kuasa dan kawalan setara palsu adalah baik.

Soalan massa minoriti pada W\* **masih belum dijawab**.

## Pindaan 28 — R5f: replikasi massa minoriti pada W\* — `no_minority_bias_detected`

Run: `r5f-decision` = `9a5681ae56d34ddf975e4ea0e1ab8c6f` (`thrml_simulator`, `remote_simulator`, Modal CPU). Spec: `0b25aff`; kod: `run_r5f.py` dan `modal_r5f.py`.

**Pelaksanaan** [Ukur]:
- **Kalibrasi lulus** (2000 eksperimen setiap sel, had .0646):
  - "bias" palsu .047–.058;
  - setara palsu pada margin 0;
  - kuasa 1.0.
- **Semakan lain:**
  - kesetaraan tempatan lawan Modal tepat;
  - exact W\* sama dengan brute-force (≤ 1e-10);
  - 30/30 run siap tanpa ralat;
  - 0 run gagal diagnostik (median 250 ekskursi lengkap).

**Keputusan** [Ukur]:
- exact r = .025664.
- **PT-normal (20 run):** min r̂ = .025263, SE .00065. Selang ralat log-odds 95% ialah **[−.073, +.038]**.
- Verdict beku: **`no_minority_bias_detected`**.
- **PT-long (10 run, 4× bajet; deskriptif):** min r̂ = .025144, selang [−.047, +.005]. Ini juga `no_minority_bias_detected`.
- **Julat ralat log-odds bagi satu run PT-normal:** −.294 hingga +.178. Nilai R5d (−.382, satu run) berada di hujung bawah taburan ini.
- **Masa median:** 42 s (normal), 87 s (long).

**Tafsiran** [Inferens]:
- Isyarat "PT kurang menganggar massa minoriti" daripada R5d pada W\* **tidak berulang**. Merentas 20 run bebas, ralat purata berada dalam ±.07 log-odds, iaitu odds faktor kira-kira 0.93–1.04.
- Selang R5d [−.77, −.10] berpunca daripada satu run, dengan selang pasangan-ensemble dalam run itu terlalu sempit berbanding variasi sebenar antara run. Ini selaras dengan amaran Terra bahawa selang-t 16 pasangan bergantung pada andaian kebebasan dan pencampuran.
- Implikasi kepada R5d: keputusan per-window daripada satu run kurang boleh dipercayai berbanding replikasi antara run.
- Hipotesis pesaing critic R5c ("mod majoriti betul tetapi massa minoriti salah") **tidak disokong** pada W\*.
- **Skop:** satu window keras sintetik yang sudah dilihat, dalam simulator, dengan swap di host. Tiada generalisasi ke window lain, ekor ekstrem atau cip.
- Critic tidak diwajibkan oleh aturan §R5e.4 bagi verdict ini.

**Pembetulan R5e/R5f selepas ulasan Terra (`notes/TERRA_R5F_REVIEW.md`):**
- [Ukur] Ayat P28 "data PT bagi W\* belum pernah dijalankan" tidak tepat secara literal. Hasil R5d pada W\* sudah diketahui dan menjadi sebab memilih window ini. Yang betul: 30 run baharu R5f belum diperoleh ketika P28 dibekukan.
- [Ukur] **Gate setara palsu mengira satu kelas sahaja.** `minority_bias_within_margin` juga mendakwa selang berada dalam margin. Pada ρ = .5, kadarnya ialah .0215 / .0210 / .0215. Jadi kadar setara palsu sebenar ≈ .021, bukan 0. Ia masih di bawah .0646, dan verdict tidak berubah.
- [Ukur] Semakan kesetaraan tempatan lawan Modal hanya membandingkan min satu run, kerana `chain_means` tidak disimpan dalam output R5f. Ia bukan kesamaan 32 chain.
- [Ukur] Ralat R5d (−.382) berada **di bawah semua** 20 nilai R5f (−.294 hingga +.178), bukan di dalam julat itu.
- [Inferens] R5f melemahkan hipotesis kurang-anggaran besar yang berulang pada W\*, tetapi **tidak membuktikan** bahawa selang dalam-run R5d anti-konservatif secara umum, atau bahawa isyarat R5d pasti hingar. Ia juga tidak mengesahkan atau membatalkan 35 `pass_equivalent` R5d pada window lain.
- [Inferens] R5e (min logit setiap run) dan R5f (logit min) ialah estimand yang berbeza.
- [Lean] Odds min R5f berbanding odds exact berada dalam [1/2, 2], bagi anggaran titik sahaja. Dibuktikan dengan `norm_num`: exit 0, axiom standard.

## Pindaan 29 — R5g: audit replikasi antara-run — `r5d_intervals_reliable_on_subset`

Run: `r5g-decision` = `a7fd3df557124ee0b5b78e2fa16c86b8` (`thrml_simulator`, `remote_simulator`, Modal CPU). Spec: `f4e3363`; kod: `b81d0e6`.

**Pelaksanaan** [Ukur]:
- Pemilih subset menghasilkan 9 window beku daripada ciri pra-run.
- Kesetaraan tempatan lawan Modal: **kesemua 32 `chain_means` sama**.
- 90/90 run tanpa ralat, dan semakan pemetaan lulus.
- Masa median 42 s setiap run.

**Keputusan** [Ukur]:
- **Liputan terkumpul:** selang per-run R5d meliputi r exact dalam **90/90** run. Clopper–Pearson 95%: [.960, 1].
- **Setiap window 10/10**, dan setiap kategori 30/30 (hampir sempadan, keras, mudah).
- Verdict beku: **`r5d_intervals_reliable_on_subset`**.

**Kestabilan keputusan per-run** (pass / inconclusive / fail daripada 10 run):

| Window | Kategori | r exact | Keputusan per-run | Selang antara-run (log-odds) |
|---|---|---|---|---|
| 2 | hampir sempadan | .00099 | 0 / 10 / 0 | [−.14, .12] |
| 22 | hampir sempadan | .99900 | 0 / 10 / 0 | [−.51, −.01] (`within_margin`) |
| 4 | hampir sempadan | .99863 | 2 / 8 / 0 | [−.07, .11] |
| 38 (W\*) | keras | .02566 | 6 / 4 / 0 | [−.14, .09] |
| 10 | keras | .00167 | 0 / 10 / 0 | [−.51, .52] |
| 28 | keras | .00362 | 8 / 2 / 0 | [−.11, .08] |
| 0, 1, 12 | mudah | .59 / .33 / .35 | 10 / 0 / 0 setiap satu | ± ≤ .007 |

- **Tiada `fail_outside`** dalam 90 run.
- **Bacaan sekunder:** tiada window dengan bias antara-run `outside_margin`. Window 22 memberi `within_margin` [−.51, −.01], iaitu isyarat kurang-anggaran yang kecil dan berada dalam margin. **Pembetulan (Terra):** exact P(h = +1) = .999, jadi ralat negatif pada h = +1 bermaksud minoriti h = −1 sedikit **terlebih** anggar, bukan terkurang. R5g juga memberi **46 pass / 44 inconclusive / 0 fail**: liputan 90/90 tidak sama dengan 90 keputusan kesetaraan.

**Tafsiran** [Inferens]:
- Pada subset ini, selang per-run R5d **tidak anti-konservatif**: 90/90 meliputi exact, termasuk W\*.
- Keputusan "inconclusive" R5d pada W\* dan window hampir sempadan mencerminkan **ketidakstabilan keputusan sebenar pada bajet satu run**. Contohnya, W\* memberi 6 pass dan 4 inconclusive merentas 10 run. Ia bukan selang yang salah.
- Oleh itu, nilai R5d −.38 pada W\* paling munasabah dibaca sebagai hasil hujung taburan yang masih diliputi selang.
- Window hampir sempadan (Np ≈ 63–87) hampir sentiasa `inconclusive` pada bajet ini. Ambang Np ≥ 50 terlalu rendah untuk memberi keputusan yang berguna.
- **Skop:** 9 window pada grid yang sudah dilihat, dalam simulator. Liputan 90/90 serasi dengan nominal .9988, tetapi tidak membuktikan liputan pada 42 window atau di luar grid.
- Critic tidak diwajibkan oleh aturan §R5g.4.

## Pindaan 30 — S1: benchmark semantik V4 — `ib_b2_inconclusive` (critic dipanggil)

Run: `s1-decision` = `5b9230d902e244428a81889ff90ae045` (klasik; latihan di Modal CPU). Fixture: `s1-v4-fixture` = `c706698cfca24d9cb675e43580de258c`. Spec: `e9bdca6`; kod: `84b6608` dan `b2806a3`.

**Pelaksanaan** [Ukur]:
- **Fixture V4:**
  - 190 calon perkataan (selepas mengecualikan perkataan V3/V3b) dan 9,365 pasangan 50:50 yang sah;
  - 36 pasangan dipilih (12 bagi setiap tertil d), 35 layak, dan 6 kawalan;
  - V1 dan V2 lulus.
- **Identiti penilai lawan R4:** sama ≤ 1e-12 bagi semua kumpulan, jenis dan seed.
- **Latihan:** 9 latihan (IB2/B2/B1w × 3 seed) di Modal. Kesetaraan tempatan lawan Modal: beza loss 7e-15. Masa 24–75 s setiap latihan.

**Keputusan** [Ukur] (random 50:50, n = 35):

| Model | Macro AUC_bal | − null, CI95 | primary |
|---|---|---|---|
| IB2 | .559 | [+.040, +.084] | lulus |
| B2 | .574 | [+.049, +.104] | lulus |
| B1w | .500 | [0, 0] | — |

- **Δ = IB2 − B2 = −.0146, CI95 [−.0292, −.0003].**
  - CI mengecualikan 0, iaitu B2 lebih baik secara statistik, tetapi min −.0146 > −.02.
  - Jadi ia bukan `b2_advantage` dan bukan setara.
- Verdict beku: **`ib_b2_inconclusive`**.
- **Mengikut tertil kesukaran** (Δ, CI95):
  - sukar: **+.014** [−.005, +.040];
  - sederhana: −.012 [−.031, +.004];
  - mudah: **−.044** [−.065, −.020].
- **Kawalan:** IB2 .502 dan B2 .501, kedua-duanya tidak di atas null.
- **Spearman IB2 lawan B2 per sasaran:** .76.

**Tafsiran** [Inferens] (sebelum critic):
- Pada sasaran baharu, IB2 dari kosong **sedikit lebih lemah** daripada B2 secara keseluruhan (≈ −.015 AUC). Bezanya kecil, di bawah margin .02, tetapi CI hampir sepenuhnya negatif.
- Kelemahan itu tertumpu pada pasangan **mudah** (topik berbeza): −.044, dengan CI mengecualikan 0.
- Pada pasangan **sukar**, Δ positif (+.014) tetapi CI merangkumi 0. Ini **tidak** menyokong hipotesis "Ising membantu pada pasangan sukar" mengikut syarat beku, iaitu LB95 > 0.
- Tiada bukti kelebihan semantik IB2 berbanding B2 pada benchmark ini.
- **Had:**
  - artikel PW-EVAL sudah digunakan dengan sasaran lain;
  - satu korpus pseudoword;
  - n = 35;
  - strata 50:50 sahaja;
  - tier klasik.

  Arm yang serasi dengan Z1 (gadget) **tidak** termasuk dalam S1.

**Status:** critic Opus (dengan Lean) dipanggil mengikut §S1.4. Placeholder Terra: `notes/TERRA_S1_REVIEW.md`.

## S1: tafsiran disemak selepas critic Opus (`notes/S1_CRITIC.md`; run post hoc `s1-critic-diagnostics` = `c7403b65e1204e739926a7c6ed080c91`)

- [Ukur] Tiada pepijat, leakage, ralat tanda atau masalah penilai ditemui. Verdict `ib_b2_inconclusive` **teguh**.
- [Ukur, Lean] **"CI mengecualikan 0" adalah rapuh:**
  - bootstrap 10,000 sampel: [−.0292, **+.0004**];
  - bootstrap sasaran × seed: [−.0305, +.0012];
  - Wilcoxon p = .062;
  - tanpa sasaran paling negatif: −.012 [−.026, +.002].

  `S1Critic.lean` membuktikan verdict tidak bergantung pada had atas CI. Jadi yang perlu diperbetul hanya perkataan, bukan verdict. **Pembetulan:** B2 lebih baik **hanya secara lemah dan tidak teguh**.
- [Ukur] SD Δ per sasaran ialah .045, bukan .036 seperti anggaran pra-data, jadi kuasa lebih rendah daripada yang dirancang.
- [Ukur] **Tertil sukar berada pada lantai:** B2 .515 dan IB2 .530. Nilai +.014 datang daripada dua sasaran di mana B2 berada di bawah peluang; median Δ ialah −.002. **S1 tidak menguji** "Ising membantu pada pasangan sukar".
- [Ukur] **Kesukaran berbelit dengan support:** ρ(d, log support) = −.50. Δ menjejak log support (ρ +.54) sama seperti ia menjejak d (ρ −.43). Defisit pada pasangan mudah tidak boleh dikaitkan dengan perbezaan topik semata-mata.
- [Ukur] **Kapasiti tidak dipadankan:**
  - IB2 70k parameter, B2 132k;
  - per center 13 lawan 44: kontras IB2 ialah κ 6-dimensi, manakala kontras B2 ialah t₁ − t₀ 21-dimensi.

  Spec tidak memerlukan padanan, jadi ia confound tafsiran, bukan pelanggaran spec.
- [Ukur] IB2 tidak underfit secara global: CE held-out ialah 7.126 lawan 7.123. Jurang hanya wujud pada tertil mudah, iaitu CE +.026, pemisahan origin .28 lawan .36, dan entropi posterior yang lebih tinggi.
- [Inferens] Hipotesis kelebihan semantik Ising **tidak disokong**, bukan disangkal. Bersama R4/D23, ia kini lemah pada tier klasik. IB2 berkelakuan seperti B2 yang dilemahkan: kira-kira 80% isyarat B2.
  - Penjelasan utama: H_cap, iaitu kapasiti kontras center yang kurang.
  - Pesaing: H_supp, iaitu IB2 lebih sukar dioptimumkan pada sasaran dengan support rendah.
- [Inferens] **Implikasi hardware:**
  - Arm gadget Z1 patut dibingkai sebagai "model setara boleh berjalan di cip", bukan "Ising mengatasi klasik".
  - Jika H_cap betul, menambah dimensi kod D akan menaikkan darjah h kepada D·k, dan ini bercanggah dengan had darjah 16 Z1.
- [Lean] `theory/S1Critic.lean` dibina semula secara bebas: exit 0, tanpa `sorry`. Ia mengandungi 6 teorem: logik keputusan dan kiraan parameter.
- **Tindakan seterusnya (critic):** pindaan eksploratori dengan arm **B2-d6** (K = 2, d = 6), iaitu B2 dengan kapasiti kontras seperti IB2, menggunakan resipi dan penilai yang sama.
  - Jika |IB2 − B2-d6| ≤ .02 pada tertil mudah, H_cap disokong.
  - Jika B2-d6 − IB2 ≥ .03, H_cap ditolak.

**Pembetulan S1 selepas ulasan Terra (`notes/TERRA_S1_REVIEW.md`):**
- [Ukur] **PW-EVAL dibaca sebelum latihan.** `build()` membina window eval, menyemak support eval ≥ 10 bagi setiap origin, dan mengira oracle, blind dan `auc_mssg` dalam `validation.json` sebelum IB2/B2 dilatih. Jadi ayat "PW-EVAL dibaca sekali" **tidak tepat**.
  - Syarat support eval memang tertulis dalam §S1.1, tetapi bercanggah dengan §S1.5 ("kelayakan PW-TRAIN sahaja").
  - Tiada bukti tuning IB2/B2 berdasarkan skor itu. Namun proses ini bukan penilaian buta sepenuhnya.
- [Ukur] **Holdout dalam pembinaan sejarah.** `fit_articles()` memanggil `parse('train')`, yang membaca teks keseluruhan fail train (600 artikel) **sebelum** penapis hash memilih 540 artikel FIT. Jadi dakwaan "holdout tidak dibaca" terlalu kuat.
  - Yang betul: artikel holdout **dikecualikan sebelum tokenisasi dan pembinaan window**. Tiada artikel holdout masuk ke window.
  - Ini meliputi semua kerja pseudoword yang menggunakan `fit_articles` (V3, V3b, pw3b, R4, P22, D23 dan S1), bukan S1 sahaja.
- [Ukur] Arm deskriptif `mssg − B2` yang dijanjikan §S1.4 **tidak** dilaporkan dalam keputusan S1. Skor mssg dalam `validation.json` menggunakan pasangan sendiri, jadi ia bukan perbandingan berpasangan.
- [Ukur] CI tertil mudah [−.0651, −.01997]: hujung atas berada sedikit **di atas** −.02. Ia di bawah sifar, tetapi tidak sepenuhnya di luar margin.
- [Inferens] Perbezaan antara tertil memerlukan CI langsung bagi Δ_sukar − Δ_mudah. Ia post hoc, dan perlu disahkan pada sasaran dan artikel bebas.
- [Ukur] Terra tidak melihat critic Opus S1 kerana critic di-commit selepas HEAD semakan Terra (`487577a`).

## Z1G — keputusan (Pindaan 32, 30 November 2026)

**Verdict: `gadget_exact_mixing_limited`** (aturan 4). 2/6 window gadget bertumpu. MLflow `z1g-gadget` = `8dfa92aae00d428e9119fdb862bd9ffd`; butiran dalam `.z1g_results.json`.

**Penempatan [Ukur].** Sijil k = 2 lulus:
- 43 tapak, semuanya berbeza;
- 0 tepi di luar offset Z1;
- pariti dua warna betul;
- 72 tepi logik.

Antara tapak yang dipakai terdapat **58 tepi fizikal tambahan** yang mesti diprogram J = 0. Kebolehprograman sifar setiap tepi belum disahkan.

**Exact [Ukur].** Bagi keenam-enam window, spin bantu dimarginalkan secara analitik dan semua 2^13 keadaan dienumerasi:

| Ukuran | Nilai maksimum | Had |
|---|---|---|
| TV taburan bersama | 4.7e-15 | 1e-10 |
| \|P(h) gadget − oracle IB2\| | 1.7e-15 | 1e-10 |
| \|O2 − exact\| | 5e-17 | 1e-10 |

**Julat [Ukur].**
- max |a| gadget: toy .74–.90, grid 2.06–2.25.
- max |bias|: toy ≤ .57, grid hingga 4.88 (W\*).
- max |J| logik (κ): hingga 3.77.

**Pensampelan THRML** (32 rantai, 1000 + 2000 × 2, Modal; kesetaraan tempatan lawan Modal tepat sama) [Ukur]:

| Window | Gadget 2-warna: R-hat / ESS / z | Asal 7-blok: R-hat / ESS / z |
|---|---|---|
| toy0 | 1.77 / 63 / −0.07 | 2.01 / 53 / 0.18 |
| toy1 | 4.96 / 33 / 1.64 | 5.43 / 33 / 2.65 |
| toy2 | 3.01 / 39 / −1.16 | 3.07 / 44 / −1.17 |
| grid0 (mudah) | **1.0002 / 33,523 / −0.40** | 1.0002 / 48,731 / 0.82 |
| grid12 (mudah) | **1.0003 / 47,145 / 0.80** | 1.0001 / 53,845 / 2.02 |
| grid38 (W\*, keras) | 5.25 / 32 / 7.70 | 8.49 / 32 / 3.89 |

**Bacaan [Inferens].**
- Pada window mudah, gadget 2-warna bertumpu dan sepadan dengan exact. ESS-nya kira-kira 0.7–0.9× ESS graf asal per sapuan.
- Pada window κ kuat (toy, W\*), kedua-dua graf gagal bercampur, sama seperti R5. Gadget tidak memperbaiki atau memburukkan keadaan secara jelas.
- z = 7.7 pada W\* datang daripada rantai yang tidak bertumpu. Mengikut aturan beku, ia bukan `gadget_sampling_mismatch`, tetapi bukti kegagalan pencampuran.
- Langkah wajar seterusnya ialah PT, atau setara pada cip, ke atas gadget. Belum diuji.

**Dakwaan yang dibenarkan:** gadget IB2 k = 2 boleh ditempatkan secara kombinatorik pada offset Z1 yang diterbitkan, mengekalkan taburan logik dengan tepat, dan bercampur di bawah block Gibbs 2-warna dalam simulator THRML pada window lemah sahaja, bukan pada window κ kuat.

**Tiada dakwaan** tentang cip, julat J sebenar, kebolehprograman tepi atau kelajuan.

Critic tidak wajib, kerana verdict 4.

## S1b — keputusan (Pindaan 31, eksploratori, 30 November 2026)

**Bacaan: `h_cap_rejected`.** MLflow `s1b-b2d6` = `943e5e88ec024f31921b40be080374c7`.

**Identiti dengan S1 [Ukur].** 0 mismatch. AUC IB2 dan B2 sama dengan S1 (≤ 1e-12).

**Kiraan parameter [Ukur]:**

| Arm | Parameter |
|---|---|
| IB2 | 70k |
| B2 | 132k |
| B2d6 | 42k |

B2d6 ada lebih sedikit parameter daripada IB2, dan kontras center-nya sama 6-dimensi.

**Keputusan [Ukur]** (AUC makro; Δ dengan CI bootstrap sasaran 95%):

| Tertil | n | IB2 | B2 | B2d6 | B2d6 − IB2 | B2 − B2d6 |
|---|---|---|---|---|---|---|
| mudah | 12 | — | — | — | **+.041 [.021, .060]** | +.003 [−.010, .016] |
| sederhana | 12 | .562 | .575 | .576 | +.013 [−.004, .032] | −.001 [−.013, .011] |
| sukar | 11 | .530 | .515 | .521 | −.009 [−.030, .010] | −.006 [−.016, .007] |
| semua | 35 | .559 | .574 | .575 | +.016 [.004, .028] | −.001 [−.008, .006] |

Pada pemeriksaan primer, B2d6 lulus (LB terkumpul > 0, 3/3 seed di atas null).

**Bacaan [Inferens].**
- B2d6 hampir sama dengan B2 pada setiap tertil. Ini walaupun B2d6 hanya ada sepertiga parameter B2, dan dimensi kontrasnya sama dengan IB2.
- Jadi kekurangan IB2 pada pasangan mudah **tidak** dijelaskan oleh kapasiti kontras center (H_cap ditolak). Ia lebih mungkin berpunca daripada bentuk selektor itu sendiri: spin Ising h dengan gandingan κ, berbanding campuran klasik dengan t₀/t₁. Contohnya parametrisasi emisi, prior π, atau dinamik latihan.
- H_supp (kesan sokongan atau kesukaran) belum diuji secara langsung.
- Eksploratori: sasaran sudah dilihat dalam S1, dan verdict S1 kekal.
- Kaveat Terra S1 masih terpakai: PW-EVAL dibaca semasa `build()`, dan `parse('train')` membaca teks holdout sebelum ditapis.

## Z1G-PT — keputusan (Pindaan 33, 30 November 2026)

**Verdict: `gadget_pt_partial`** (aturan 3). Bilangan window yang bertumpu: `pt_state` 5/6, `pt_label` 5/6, `pt_orig` 6/6. MLflow `z1gpt` = `fb379e91115e4e0d82ae268052d24715`; butiran dalam `.z1gpt_results.json`.

**Fixture [Ukur/Lean]:**
1. Gandingan bantu sama merentas 5 rung (perbezaan 0.0).
2. |ΔE swap penuh − logik| ≤ 1.4e-14.
3. `pt_state` dan `pt_label` sama secara bit, dalam fixture pendek dan juga **dalam keenam-enam run penuh**.
4. Lean `theory/Z1GptSwap.lean`: exit 0, aksiom standard sahaja.

Kesetaraan tempatan lawan Modal: tepat sama.

**Pensampelan** (cold readout P(h = +1); 32 ensemble; 500 + 2000 segmen × 2 sapuan) [Ukur]:

| Window | Oracle | Gadget PT: R-hat / ESS / z | `pt_orig`: R-hat / ESS / z |
|---|---|---|---|
| toy0 | .541 | 1.004 / 7,600 / −0.02 | 1.003 / 6,082 / 0.57 |
| toy1 | .448 | 1.004 / 8,690 / 1.73 | 1.003 / 8,841 / 0.46 |
| toy2 | .616 | 1.004 / 6,500 / −0.41 | 1.003 / 11,384 / 0.07 |
| grid0 | .594 | 1.000 / 44,501 / −1.34 | 1.000 / 59,656 / −0.31 |
| grid12 | .351 | 1.000 / 35,128 / −0.80 | 1.000 / 64,000 / 0.88 |
| grid38 (W\*) | .0257 | **1.057** / 601 / 1.04 | 1.013 / 2,403 / −0.27 |

**Swap dan round trip.**
- Kadar terima swap gadget hampir sama dengan graf asal (cth. W\* .83/.92/.88/.82 lawan .85/.93/.90/.83).
- Round trip pula sedikit lebih rendah pada W\* (695 lawan 758 setiap rantai).
- `pt_label` memprogram semula gandingan 222k–312k kali setiap run (2 replika × swap diterima, dijumlahkan atas 32 ensemble).

**Bacaan [Inferens].**
- PT membaiki pencampuran gadget secara besar. Toy0–2 berubah daripada R-hat 1.8–5.0 (Z1G) kepada 1.004.
- Pada W\*, gadget PT hampir bertumpu: R-hat 1.057 dengan had 1.05, dan z = 1.04.
- ESS gadget PT lebih rendah daripada `pt_orig` pada W\* (601 lawan 2,403) dan pada grid0/12 (kira-kira 0.55–0.75×). Ini selari dengan Z1G, di mana sapuan 2-warna gadget berkorelasi sedikit lebih tinggi.
- Swap label suhu (tanpa full-state write) setara tepat dengan swap keadaan dalam simulasi ini.
- Kos flashing pada cip tidak diukur, dan tiada dakwaan cip.

Critic wajib (aturan 3), dan sedang dipanggil.

### Pembetulan Terra pada Z1G-PT (`TERRA_Z1GPT_REVIEW.md`)

Verdict `gadget_pt_partial` disahkan betul. Lima perkara dalam rekod di atas perlu dibaca seperti berikut.

1. **Fixture 2** [Ukur]: max |ΔE swap penuh − logik| ialah **2.13e-14** (grid38), bukan ≤ 1.4e-14. Nilai ini masih jauh di bawah had 1e-12.
2. **Nisbah ESS gadget/asal** [Ukur]:

   | toy0 | toy1 | toy2 | grid0 | grid12 | W\* |
   |---|---|---|---|---|---|
   | 1.25 | .98 | .57 | .75 | .55 | .25 |

   Julat ".25–.75×" hanya terpakai pada toy2 dan grid. Setiap nisbah datang daripada satu realisasi seed dengan RNG berbeza, jadi ia bukan perbandingan berpasangan.
3. **"Sama secara bit dalam keenam-enam run penuh" terlalu kuat.** Bagi run penuh, kod hanya membandingkan 32 `chain_means`; trace cold tidak disimpan. Bitwise penuh (0/6400 elemen berbeza, SHA-256 sama) hanya disahkan pada fixture pendek toy0, oleh Astra secara tempatan. `pt_label` dan `pt_state` berkongsi seed dan jadual, jadi kedua-duanya **bukan dua replikasi bebas**.
4. **Jurang fail-closed** [Ukur]. Jurang ini tidak berlaku dalam run ini, tetapi menjadi risiko untuk run akan datang:
   - `decide_rule` tidak menyemak keunikan window/arm atau `isfinite(z)`, jadi 12 baris pendua dengan z = NaN boleh menghasilkan `gadget_pt_mixes`;
   - `run_job` menetapkan z = 0 apabila SE = 0;
   - status Lean direkod sebagai string, tidak disemak secara automatik.
5. **`coupling_reprogrammings` ialah bilangan perubahan label replika** (2 × swap diterima, termasuk warm-up), bukan bilangan flash fizikal, transaksi, latency atau joule.

Dakwaan "PT tanpa full-state write" ialah laluan konseptual yang bergantung pada beberapa andaian backend:
- state kekal semasa pengaturcaraan semula;
- κ **dan** bias h (Δ_s) boleh diprogram per replika;
- sync dan batching.

Paper 2608.01615 §II.2.2 menganggarkan flashing lebih mahal daripada readout (readout ≈ 10²–10³ iterasi Gibbs), dan membincangkan reflash jarang. Itu anggaran paper, bukan ukuran kita.

**Lean** [Lean]: Terra mengesahkan exit 0 dan aksiom standard. Lean hanya membuktikan identiti bersyarat. Invariant implementasi (permutasi `temp_of`, pemegang cold yang unik) belum dibuktikan.

**Tindakan seterusnya yang dicadangkan Terra:** baiki ukuran melalui protokol replikasi W\* berpasangan yang dibekukan. Ia meliputi:
- semakan keunikan/kelengkapan, z finite dan SE > 0;
- hash trace cold;
- beberapa seed bebas;
- bajet setara yang dilaporkan bagi gadget dan graf asal;
- ladder dan cutoff tidak diubah.

Verdict P33 tidak berubah.

### Critic Opus pada Z1G-PT (`Z1GPT_CRITIC.md`)

Verdict `gadget_pt_partial` ditranskripsi dengan betul dan tidak berubah.

**Kegagalan W\* ialah pencampuran yang lebih perlahan, bukan bias** [Ukur/Inferens]:
- Bagi readout binari h, split-R-hat ≈ √(1 + (τ−1)/h). Formula ini sepadan dengan kesemua 12 baris; bagi W\* ia meramal 1.051, dan yang direkod ialah 1.057. Gate R-hat ≤ 1.05 setara dengan τ ≲ 103 segmen.
- Gadget PT pada W\* memberi τ ≈ 106–119, berbanding τ ≈ 27 bagi `pt_orig`.
- Dalam surrogate dua-keadaan pasca-hoc (C = 32, p = .0257, τ = 106), R-hat melebihi 1.05 dalam 54% replikasi. Jadi lulus atau gagal pada W\* sebahagian besarnya ditentukan oleh hingar.

**Semakan kod:** tiada pepijat ditemui, dan |z| ≤ 1.73 pada semua window.

**Jurang rekod:** `chain_means` dan flip setiap rantai bagi arm gadget tidak disimpan. Oleh itu kemungkinan rantai terperangkap tidak dapat ditolak daripada rekod.

**Hipotesis:**
- **H_slow:** sasaran betul, tetapi τ kira-kira 4× lebih panjang kerana spin bantu memperlahankan pencampuran dalam setiap rung. Ladder bukan penghalang, sebab kadar swap dan round trip hampir sama dengan graf asal.
- **H_trap:** sebahagian rantai terperangkap.

**Lean** [Lean]: `theory/Z1GptCritic.lean` membuktikan marginal bantu Σ_t = 2e^{|J|}e^{Jxy} bagi x, y ∈ {±1}, dengan andaian cosh(2a) = e^{2|J|}, dan juga bentuk nisbahnya. Build exit 0 (disemak semula), tiada `sorry`, aksiom standard sahaja.

**Tindakan seterusnya (tambah kawalan):** run W\* sahaja, sejajar dengan cadangan Terra:
- arm `pt_state` gadget dan `pt_orig`, 3 seed bebas setiap satu;
- `N_SEG` = 8000;
- simpan trace setiap rantai dan bilangan flip.

Gate beku:

| Hipotesis | Disokong jika |
|---|---|
| H_slow | semua 3 seed gadget lulus (R-hat ≤ 1.05, ESS ≥ 400, \|z\| ≤ 4) dan τ_gadget/τ_orig ∈ [2, 8] |
| H_trap | mana-mana seed memberi R-hat > 1.05 dan min rantai bimodal |

Perlu kelulusan pengguna (6 job Modal).

## Z1G-W — keputusan (Pindaan 34, 30 November 2026)

**Verdict: `wrep_h_slow`** (aturan 3). MLflow `z1gw-wstar` = `1290632b90434cf89922cf6c91e5443e`. Butiran dalam `.z1gw_results.json`; trace cold penuh dalam `.z1gw_traces.npz` (SHA-256 setiap job direkod).

**Semakan sebelum run [Ukur/Lean]:**
- Lean `Z1GptSwap.lean` dan `Z1GptCritic.lean`: exit 0 (disemak secara automatik).
- Regresi P33 dengan rule yang ditampal: `gadget_pt_partial`.
- Kesetaraan tempatan lawan Modal (`N_SEG` 200): `chain_means` dan hash trace sama tepat.
- 6 baris unik, z finite, SE > 0.

**W\*** (oracle .0257; 32 ensemble; 500 + 8000 segmen × 2 sapuan) [Ukur]:

| Arm | Seed | Min | z | R-hat | ESS | τ (segmen) | Rantai outlier |
|---|---|---|---|---|---|---|---|
| gadget `pt_state` | 1 | .0232 | −0.89 | 1.013 | 2,869 | 89 | 0 |
| gadget `pt_state` | 2 | .0284 | 0.71 | 1.019 | 1,915 | 134 | 1 (\|z_c\| 4.15) |
| gadget `pt_state` | 3 | .0243 | −0.34 | 1.017 | 1,629 | 157 | 0 |
| `pt_orig` | 1 | .0255 | −0.11 | 1.003 | 9,245 | 28 | 0 |
| `pt_orig` | 2 | .0274 | 1.21 | 1.004 | 12,171 | 21 | 0 |
| `pt_orig` | 3 | .0272 | 0.88 | 1.004 | 8,787 | 29 | 0 |

**Nisbah τ gadget/asal** mengikut seed: 3.2, 6.4, 5.4. Mediannya **5.4**, dalam julat beku [2, 8].

Round trip PT hampir sama (gadget ≈ 2,480–2,530 lawan asal ≈ 2,584–2,604 setiap rantai).

**Bacaan [Inferens].**
- Dengan run 4× lebih panjang, gadget PT bertumpu pada W\* bagi ketiga-tiga seed, dan tiada bias dikesan (|z| ≤ 0.89).
- Gadget bercampur kira-kira 3–6× lebih perlahan per segmen berbanding graf asal. Ladder bukan punca, kerana round trip hampir sama. Ini selari dengan H_slow: spin bantu dan kemas kini 2-warna menambah autokorelasi pada h.
- Kegagalan W\* dalam P33 paling mungkin akibat bajet yang terlalu pendek untuk τ ini, bukan rantai terperangkap. Satu rantai outlier pada seed 2 (|z_c| 4.15, dalam rantai yang bertumpu) dicatat sebagai deskriptif.
- **Skop:** satu window, simulator THRML. Nisbah τ ialah per segmen PT, bukan per unit masa atau tenaga pada cip; satu sapuan gadget hanya 2 blok, berbanding 7 bagi graf asal.

Critic tidak wajib, kerana verdict 3.

## G1 — keputusan (Pindaan 35, 30 November 2026)

**Verdict: `g1_pass`.** Tiada semakan gagal. MLflow `g1-fixture` = `78466bad5a364bb1b94a39816af1ec12`; butiran dalam `.g1_results.json`.

**Fixture:** 11 window k = 2, iaitu:
- toy × 3;
- dua gangguan toy × 3 (dengan κ × 2);
- grid0;
- W\*.

Ditambah 5 nilai J daun–daun pada toy window 0.

**Keputusan [Ukur]** (nilai maksimum atas semua window):

| Semakan | Maksimum | Had |
|---|---|---|
| 1. Formula dua posterior lawan autodiff (relatif kepada ‖∇‖∞) | 1.6e-15 | 1e-10 |
| 2. Finite difference, 5 arah | 1.5e-10 | 1e-7 |
| 3. Posterior gadget lawan r_S (k = 2) dan r_{S\j} (k = 1) | 3.0e-15 | 1e-10 |
| 4. Gradien dengan posterior gadget lawan autodiff | 8.9e-15 | 1e-10 |
| 5. J ∈ {0, ±1e-8, ±1e-3}: posterior gadget / FD loss | ≤ 5.6e-16 / ≤ 8.9e-10 | 1e-10 / 1e-7 |
| 6. Oracle IID: \|z\| maksimum (55 ujian, M = 20,000) | 1.85 | 4 |

Pada semakan 5, a(J) ≈ √|J| (a = 1e-4 pada J = 1e-8) dan |da/dJ| = 2,500 pada J = 1e-8, iaitu singular pada J = 0. Latihan berlaku dalam J logik, jadi singulariti ini tidak masuk gradien. Ini disahkan oleh FD yang licin merentasi J = 0.

**Lean** [Lean]: `theory/G1Grad.lean` membuktikan derivatif log(e^f + e^g) = r₊f′ + r₋g′ dan juga derivatif loss A_{S\j} − A_S. Exit 0, aksiom standard sahaja.

Sebelum itu, modul kalkulus Mathlib (`Log.Deriv`, `ExpDeriv`) perlu di-build secara tempatan dari sumber, iaitu 4,426 job, tanpa muat turun cache.

**Bacaan [Inferens].**
- Pada fixture sintetik k ≤ 2, gradien loss IB2 tepat sama dengan formula dua posterior.
- Kedua-dua posterior yang diperlukan (konteks penuh dan leave-one-out) ialah tepat marginal h bagi graf gadget.
- Penganggar linear dengan sampel exact adalah tidak bias.
- Oleh itu, laluan latihan hibrid "host kira emisi/normaliser/Adam, sampler hanya ambil sampel h daripada gadget" sah secara matematik.
- G1 **tidak** menguji bias PT terhingga, latihan sebenar, dataset atau extro-sim. Itu skop G2 dan G3.

## G2 dan G3 (Pindaan 36 dan 37, beku `421eac9`): parity lokal–Modal dan gradien gadget PT — `g2_pass`, `g3_pass`

Tier: classical reference (exact, oracle IID) dan THRML simulator di Modal CPU (`remote_simulator`). Bukan extro-sim, bukan cip. Data: sintetik `generate17(20261221, 'mixed')`, kunci `train_*` sahaja. θ0 = checkpoint P21 (MLflow `f4ee1629…`, hash disemak). Minibatch beku: 16 window k = 2 (pool 13,964).

### G2 — `g2_pass` (MLflow `b99b805f05124b579858b1f036c7d034`)

| Semakan | Keputusan |
|---|---|
| Versi pakej lokal = Modal = pin | ya; 56 hash sumber sama; Python 3.13.15 lawan 3.13.18 (direkod sahaja) |
| Parity host, 27 window (emisi, log Z, mapping, gadget, p_h, loss, ∇loss) | max beza relatif 3.3e-16 (had 1e-12) |
| Gadget k = 1 | sijil lulus (22 tapak, 36 edge logik, 15 edge fizikal tambahan = 0); TV max 1.8e-15 atas 32 posterior |
| Jejak sampler bitwise | 3/3 sha256 sama |
| Pilot mixing, 48 posterior, N_SEG 4000 | 48/48 converged; \|z\| max 3.11; R-hat max 1.004; ESS min 7,033; τ max 18.2 |

[Ukur] Cubaan pertama terputus sambungan Modal ("Connection lost") semasa kiraan host tempatan, sebelum sebarang keputusan; log disimpan (`.g2_log_attempt1_connection_lost.txt`). Pembaikan infrastruktur sahaja (cache `funcs()`, `spawn` kerja remote), protokol tidak berubah, kemudian run semula.

### G3 — `g3_pass` (MLflow `f11a1cf3ecf947dc91e98b5867b5d8e7`)

[Ukur] Audit gradien di 6 checkpoint trajektori exact (gadget seed 1, 288 posterior):

| t | ‖g‖ | \|z_d\| max | cos | ralat relatif |
|---|---|---|---|---|
| 0 | 1.454 | 1.48 | 1.0000 | 0.0015 |
| 1 | 1.364 | 1.15 | 1.0000 | 0.0011 |
| 2 | 1.263 | 1.35 | 1.0000 | 0.0014 |
| 3 | 1.153 | 1.20 | 1.0000 | 0.0011 |
| 4 | 1.037 | 0.93 | 1.0000 | 0.0012 |
| 5 | 0.920 | 1.82 | 1.0000 | 0.0013 |

Oracle IID (M = 1000): \|z_d\| max 1.68, cos min 0.99992.

[Ukur] Pembelajaran, 5 langkah Adam lr 1e-2 dari L(θ0) = 4.4586:

| Lengan | L(θ5) | ΔL |
|---|---|---|
| exact | 2.80388 | −1.65475 |
| iid seed 1/2/3 | 2.80273 / 2.80313 / 2.80440 | sd 0.00090 |
| gadget seed 1/2/3 | 2.80387 / 2.80381 / 2.80388 | −1.65476 / −1.65482 / −1.65475 |

Had = 0.1·|ΔL_exact| + 3·sd(ΔL_iid) = 0.168; beza gadget–exact terbesar 7e-5. Semua 1,008 posterior gadget (audit + trajektori) converged; \|z\| max 3.46; R-hat max 1.003; ESS min 8,743. Lean `G3Linear.lean` exit 0 (aksiom standard).

**Kos** (dikira daripada saat dalam container, bukan invois): G2 USD 0.03 asas / 0.10 pada 3×; G3 USD 0.63 / 1.90; jumlah ≈ USD 0.67 asas, 2.00 pada 3× — bawah siling USD 5. Masa dinding G3 9.3 minit.

### Tafsiran dan had

- [Inferens] Pada checkpoint P21 dan minibatch sintetik ini, gradien IB2 yang dianggar dengan gadget PT di Modal tidak bias dalam had MCSE, dan latihan hibrid 5 langkah menurunkan loss exact sama seperti gradien exact. Ini lulus semua gate yang dipradaftar.
- [Ukur] Minibatch ini **mudah dari segi mixing** (τ ≤ 18, ESS ≥ 7,000). Ia tidak mewakili window sukar seperti W* (τ gadget ≈ 89–157 dalam Z1G-W). G3 tidak menunjukkan prestasi pada window yang lambat.
- [Inferens] Had pembelajaran (0.168) jauh lebih longgar daripada beza yang diukur (7e-5); keputusan ini kukuh terhadap had tersebut, tetapi had itu sendiri tidak menguji ketepatan halus.
- [Ukur] Trajektori exact pernah dilihat secara tempatan semasa semakan fixture hos sebelum run G3 (lengan exact sahaja); tiada parameter diubah selepasnya.
- **Tidak dibuktikan:** latihan penuh, generalisasi, k > 2, WikiText-2, extro-sim, cip, atau kelajuan.

## P38 (Pindaan 38, spec `f151dc8`): pilot hibrid IB2 atas WikiText-2 FIT pw2 — `p38_invalid`

**Verdict: `p38_invalid`.** Kembar exact menaikkan dev loss pada ketiga-tiga seed, jadi syarat sah ΔL_ex < 0 gagal. Akibatnya, lengan hibrid **tidak dihantar** ke Modal dan tiada posterior gadget dijalankan. MLflow: `p38-classical` `c14d5dfe1cbe4ae69e25f6efd896b783`, `p38-hybrid` `0c6c2386bc664fa09d137dd01bd727f5`.

- **Data** [Ukur]: pemuat hanya membaca `pw4_center` dan `pw4_cues`; `eval_*` tidak dibuka. Set pw2 mengandungi 190,000 window train dan 10,000 window dev.
- **Fixture** [Ukur]:
  - F2, identiti gradien pada θ_s seed 17: 3.6e-16.
  - F3: sijil k = 2 OK; TV 3.1e-15; mapping 6.1e-16.
  - F4: trace bitwise lokal dan Modal sama, 3/3.
  - Lean `G3Linear`: exit 0.
- **Pembelajaran exact** [Ukur]: 16 langkah, Adam lr 1e-2 baharu, B = 16, mula dari checkpoint 500 update.

  | Seed | L0 dev | ΔL_ex | ΔL_iid |
  |---|---|---|---|
  | 17 | 7.0878 | +0.0114 | +0.0118 |
  | 29 | 7.0895 | +0.0209 | +0.0209 |
  | 43 | 7.0781 | +0.0191 | +0.0192 |

- **Jadual deskriptif (B)** [Ukur]: dev CE selepas 6,000 update, min ± sd atas 3 seed. FIT-dev bukan penilaian bebas; ini bukan dakwaan semantik.

  | Lengan | Dev CE | Parameter |
  |---|---|---|
  | IB2 | 6.9910 ± .0009 | 70k |
  | B2 | 6.8829 ± .0045 | 132k |
  | B2-d6 | 6.8939 ± .0022 | 42k |
  | B1w, cue-blind | 6.9252 ± .0051 | 132k |

  IB2 lebih buruk daripada B1w pada CE pw2.
- **Kos** [Ukur]: classical USD 0.067 pada 3×. Kos hibrid hampir sifar: hanya job F4. Percubaan 1 terputus semasa F4 kerana laptop mati; lognya disimpan dalam `.p38_log_attempt1_laptop_off.txt`. Kumulatif G2 + G3 + P38 ≈ USD 2.07 pada 3×.
- [Inferens] Keputusan ini adalah tentang reka bentuk ujian (jadual pengoptimum dan saiz minibatch), bukan tentang sampler. Tiada bukti diperoleh tentang gadget PT atas data sebenar. Critic dipanggil.

**Critic P38** (Opus, `notes/P38_CRITIC.md`):
- **Bukan bug** [Ukur]: kembar exact dihasilkan semula; surrogate sama dengan autodiff ≤ 5.7e-15; loss minibatch turun 48/48 langkah; θ_s dibina semula ≤ 3e-10.
- **Punca: reka bentuk gate.** [Lean + Ukur] Langkah pertama Adam baharu ialah lr·sign(g). Semua kira-kira 44k parameter sisi cue bergerak kerana softmax merangkumi semua cue, dan kemas kini cue-only mengulang kenaikan dev loss. Malah sambungan gelung latihan asal (Adam warm, B = 128) untuk 16 update memberi −.0008 / −.0008 / +.0009. Jadi gate ΔL_dev < 0 dalam 16 langkah kurang kuasa walaupun untuk latihan exact.
- **Hipotesis hibrid:** belum diuji.
- **IB2 lawan B1w** [Ukur]: IB2 tanpa cue lain ≈ 7.00, lebih buruk daripada B1w. Defisitnya pada p(c|w), bukan pada penggunaan konteks. Ini bukan dakwaan semantik.
- **Lean** `theory/P38Critic.lean`: exit 0, tiada `sorry`, aksiom standard sahaja. Disemak semula oleh agen utama.
- **Tindakan seterusnya yang dicadangkan:** repair the measurement, iaitu draf Pindaan 39 dengan ujian kesetiaan trajektori terhadap replikat IID. Belum diterima pengguna.

## P38b (Pindaan 39, spec `317237d`): audit optimizer 2×2 lokal — `p38b_explained`

**Verdict: `p38b_explained`.** Run dijalankan di lokal sahaja (Modal USD 0); MLflow `p38b-optimizer-audit`. Kedua-dua syarat sah lulus:
- R0: kembar exact P38 dihasilkan semula dengan beza 0.
- R1: gelung beku dibina semula hingga θ_s dengan beza ≤ 3e-10.

[Ukur] Purata ΔL_dev bagi setiap lengan (3 seed × 4 aliran baharu, 16 update, clip 5 + Adam .01):

| Lengan | Purata ΔL_dev | ΔL_dev < 0 |
|---|---|---|
| baharu, B16 | +.0181 | 0/12 |
| baharu, B128 | +.0056 | 0/12 |
| dipulihkan, B16 | +.0110 | 0/12 |
| dipulihkan, B128 | −.0001 | 7/12 |

[Ukur] Kesan setiap seed (17 / 29 / 43), semuanya melepasi 2 SE:

| Kesan | Seed 17 | Seed 29 | Seed 43 |
|---|---|---|---|
| Reset | +.0039 | +.0075 | +.0077 |
| Batch | +.0099 | +.0130 | +.0125 |
| Interaksi (deskriptif) | +.0011 | +.0017 | +.0015 |

Ketiga-tiga ramalan beku tepat, termasuk ramalan bahawa lengan dipulihkan B128 memberi tanda bercampur dengan |ΔL| < 2e-3 pada 11/12 pasangan.

[Inferens] Kegagalan P38 diterangkan oleh dua faktor reka bentuk: Adam yang di-reset dan minibatch kecil (B = 16). Faktor saiz batch lebih besar. Gelung latihan asal pun hanya memberi perubahan sebesar hingar dalam 16 update, jadi ΔL_dev 16 langkah bukan observable yang sesuai untuk menguji hibrid.

Keputusan ini tidak menguji hibrid, dan tidak membenarkan pemilihan optimizer sebagai bukti confirmatory.

## P40 (Pindaan 40, spec `3a1ac4f`): kesetiaan trajektori hibrid atas WikiText-2 FIT pw2 — `p40_mixing_fail`

**Verdict: `p40_mixing_fail`.** MLflow `p40-fidelity` `10864095855f4c3aaf7adee2ba78e6f7`. Semua fixture lulus:
- F1: hanya `pw4_*` dibaca.
- F2: 3.1e-16.
- F3: TV 3.3e-15.
- F4: trace bitwise sama, 3/3.
- R1: ≤ 3e-10.
- Lean `G3Linear`: exit 0.

**Posterior** [Ukur]:
- 1,726 daripada 1,728 posterior converged. Gate mixing pada t = 0 lulus (144/144).
- Kegagalan tertumpu pada **satu window**: seed 17, t = 5, center 150, cue (53, 1716). Butirannya:

  | Posterior | Oracle | Gadget | z | R-hat | ESS | τ |
  |---|---|---|---|---|---|---|
  | S | .409 | .681 | 9.44 | 1.076 | 261 | 122 |
  | S\1 | .026 | .136 | 4.59 | 1.093 | 207 | 155 |

  Kedua-duanya ditanda "tidak converged".
- Satu lagi posterior yang ditanda converged turut melepasi ambang: seed 17, t = 6, center 444, dengan z 4.90, ESS 1,251, τ 26.
- Secara keseluruhan:
  - z mempunyai min .013 dan sd 1.19;
  - 3 posterior melepasi |z| > 4.53;
  - τ mempunyai median 1.07 dan p99 6.4;
  - z_d gagal pada (17, t5) dengan nilai 9.51, dan pada (17, t6) dengan nilai 4.79.

**Kesetiaan trajektori** [Ukur]. Gate ini tidak menentukan verdict, kerana urutan verdict meletakkan mixing lebih dahulu.

| Seed | d_hib | Median d_iid | Nisbah |
|---|---|---|---|
| 17 | .341 | .377 | 0.91 |
| 29 | .113 | .374 | 0.30 |
| 43 | .090 | .378 | 0.24 |

Ketiga-tiga nisbah berada di bawah had 3. ΔL_dev deskriptif:

| Seed | Hibrid | Exact |
|---|---|---|
| 17 | +.00918 | +.00929 |
| 29 | +.00305 | +.00303 |
| 43 | +.00703 | +.00703 |

Nilai kos minimum di atas jejak hibrid ialah .989.

**Kos** [Ukur]: P40 ialah USD 0.47 asas atau 1.41 pada 3×. Kumulatif ialah **USD 3.48 pada 3×** daripada siling 5.

[Inferens]
- Pada data sebenar wujud window yang jarang tetapi sukar dicampur, serupa W*: τ > 100 berbanding median ~1. Pada N_SEG 1,000, posterior window itu bias, dan diagnostik R-hat/ESS menangkapnya (fail-closed berfungsi).
- Pada aras trajektori, kesan satu posterior bias itu masih kecil (seed 17 nisbah 0.91). Tetapi ini tidak boleh dijadikan alasan untuk mengabaikan gate.
- Sama ada posterior di t = 6 itu bias sebenar atau kesan susulan, ia belum ditentukan.
- Critic dipanggil.

**Critic P40** (Opus, `notes/P40_CRITIC.md`) dan **Terra** (`notes/TERRA_P40_REVIEW.md`, `e7dfb87`):

- **Pembinaan semula** [Ukur]:
  - θ seed 17 dibina semula; oracle sama ≤ 8.9e-16.
  - Mapping, marginal gadget dan oracle sama ≤ 1.3e-15.
- **Mekanisme** [Ukur]:
  - Cue 1716 (dan cue 1285 di t6) membentuk basin kedua apabila 6 daun diterbalikkan. Jisim basin ini kecil: .0315 untuk S dan .0021 untuk S\1.
  - Halangannya ~12–15 nats. Ladder κ tidak mengecilkan halangan ini, kerana ia hanya menskala κ dan tidak menyentuh gandingan daun.
- **Rerun lokal untuk S** [Ukur]: z turun apabila chain dipanjangkan, iaitu konsisten dengan transient permulaan.

  | Konfigurasi | z |
  |---|---|
  | N_SEG 1,000 | 7.6 |
  | N_SEG 4,000 | 5.1–6.1 |
  | N_SEG 16,000 | 3.3 |
  | warm 4,000 | 2.0–2.3 |

- **Diagnostik R-hat/ESS tidak menangkap bias** [Ukur]: posterior t6 dan run N_SEG 16,000 lulus R-hat/ESS walaupun masih bias.
- **Gate kesetiaan tidak informatif** [Inferens]: SE gadget ≈ 0.18× SE IID, jadi had 3× membenarkan kira-kira 16× hingar gadget.
- **Kesimpulan bersama Terra dan critic:** ini kegagalan sempit, iaitu ~2 daripada 576 window. Ia bukan sanggahan latihan hibrid secara umum, tetapi ia menyangkal dakwaan "tiada bias pada setiap window".
- **Lean** `theory/P40Critic.lean`: exit 0 dan aksiom standard sahaja (disemak semula oleh agen utama).
- **Tindakan seterusnya dipersetujui kedua-dua pihak:** kawalan lokal berpasangan, iaitu init PT asal lawan init stationary exact bagi setiap rung, pada t5 S, t5 S\1 dan t6 S, dengan 5 kunci setiap satu. Kos Modal USD 0. Belum diluluskan.

## P41 (Pindaan 41, spec `222b337`): kawalan init stationary — `p41_kernel_or_se`

**Verdict: `p41_kernel_or_se`.** Lengan E tidak dikalibrasi pada T1 dan T2. Dijalankan di lokal sahaja (409 s, Modal USD 0). MLflow `p41-stationary-init` `24aaf42f67ba42ffba2622f359aed4e3`.

**Fixture** [Ukur]: semua lulus.

| Fixture | Hasil |
|---|---|
| F1: oracle θ yang dibina semula | ≤ 9e-16 |
| F2: salinan sampler berbanding `pt_post` | bitwise sama |
| F3: init E | marginal h z −0.04; pecahan B .0312 berbanding jisim exact .0315 |
| F4: Lean `P41Stationary` (K^n π = π) | exit 0 |

**Ringkasan setiap sasaran** [Ukur]. z̄ ialah purata atas 5 kunci; "Chain dalam B" ialah bilangan chain (daripada 32) yang berada lebih separuh masa dalam basin B.

| Sasaran | z̄ D | z̄ E | Pecahan B, D | Pecahan B, E | Jisim B exact | Chain dalam B, D | Chain dalam B, E |
|---|---|---|---|---|---|---|---|
| T1 | +7.10 | −2.40 | .34–.53 | 0–.036 | .0315 | 14–24 | 0–2 |
| T2 | +5.48 | −2.51 | .10–.16 | ≈ 0 | .0021 | — | — |
| T3 | +3.15 | −0.18 | .04–.07 | — | .0034 | — | — |
| C0 | +1.16 | +1.16 | — | — | — | — | — |

Butiran tambahan:
- **T1 lengan E:** satu kunci tiada chain dalam B, dan memberi z −10.98 dengan se .0026. Empat kunci lain memberi z −0.54 hingga +0.39.
- **T2 lengan E:** z antara −3.3 dan −0.8.
- **T3:** semua run lengan D ditanda converged, tetapi z +2.5 hingga +3.4. Lengan E dikalibrasi.
- **C0:** lengan D dan E memberi hasil yang sama. [Inferens] Ini kesan coupling: kunci yang dikongsi menyebabkan chain bergabung dengan cepat pada window yang mudah.

[Inferens] **Tafsiran.** Ini perlu disemak oleh critic.
1. **Lengan D:** `hinton_init` meletakkan terlalu banyak chain dalam basin B (10–17×). Basin itu melekit, jadi berlaku bias positif. Ini mengesahkan ada komponen transient permulaan.
2. **Lengan E:** jangkaan mean memang tidak bias (Lean dan F3). Tetapi dengan 32 chain, basin berjisim 0.2–3% diwakili oleh 0–2 chain. Taburan mean menjadi sangat condong (skewed). Kebanyakan run "terlepas" basin B, jadi ralatnya negatif kecil dengan se yang sangat kecil. Sebab itu z tidak normal, dan z̄ negatif.
3. Jadi masalah yang tinggal ialah **kalibrasi SE dan anggaran peristiwa jarang (rare-event) dengan C = 32 chain**. Ia bukan bukti pepijat kernel: T3 E dikalibrasi, dan T1 E dikalibrasi pada 4 daripada 5 kunci.

Critic dipanggil mengikut protokol.

**Critic P41** (Opus, `notes/P41_CRITIC.md`) dan **Terra** (`notes/TERRA_P41_REVIEW.md`, `3711ef5`)

Run tambahan [Ukur]: 70 run lokal, iaitu T1 E 30, T2 E 30, T3 E 7, T1 D 2, dan replay kunci 0. Replay kunci 0 tepat sama dengan run asal.

Ketakbiasan dan pergerakan antara basin [Ukur]:
- Purata estimate atas kunci baharu tidak bias berbanding oracle. Nilai t: T1 0.21, T2 0.26, T3 −0.50.
- Lintasan antara basin hampir tiada: ~1.4e-5 bagi setiap replika bagi setiap segmen. Pada T2, 17 daripada 30 run tiada lintasan langsung.
- Swap: gandingan aux sama di semua rung, dan tenaga swap sama dengan tenaga penuh dalam 9.3e-15.

[Inferens] Model "chain beku dalam basin" meramalkan z̄ T2 ≈ −2.1, dengan peluang hanya 9% untuk lulus peraturan beku. Jadi sampler yang betul tetapi tidak bercampur antara basin pun akan diberi label `kernel_or_se`.

Punca `hinton_init` terlalu memenuhi basin B [Ukur]:
- Init mengambil σ(b) per spin tanpa mengambil kira gandingan.
- Kira-kira 14% keadaan bermula dalam B, dan 26% di puncak halangan.
- Jisim B bertambah dengan κ, jadi swap menyalurkan replika B ke rung sejuk.

Kunci 0 T1 (titik yang dibangkitkan Terra) [Ukur]: kunci ini langsung tiada B. Residual dalam A ialah −3.57 se; kira-kira 60% ralat diterangkan oleh B yang hilang, dan baki −.009 belum diterangkan.

Lean [Lean]: `theory/P41Critic.lean` membuktikan lima sifat model basin beku: estimate tidak bias, P(tiada B) = (1−m)^C, dan batas bawah ralat. Exit 0, aksiom standard; disemak semula oleh agen utama.

Kesimpulan bersama [Inferens]: kernel nampak betul. Kegagalan datang daripada pergerakan antara basin dan z yang condong.

Pembaikan yang patut diuji:
- ladder yang turut melembutkan gandingan daun, atau pergerakan cluster-flip exact;
- gate yang memantau penghunian basin dan bilangan lintasan.

Menambah chain sahaja tidak praktikal: ~1,500 chain diperlukan untuk m = .002.

Tindakan seterusnya yang dipersetujui critic dan Terra: audit invarians satu segmen (lokal, USD 0), ditambah semakan permulaan dari keadaan kunci 0.

## P42 (Pindaan 42, spec `d2290a5`): audit invarians satu segmen — `p42_invariant`

**Verdict: `p42_invariant`.** Ke-184 ujian lulus: max |z| 2.97 berbanding had 4.04, dan taburan z mempunyai min .15, sd 1.07. Dijalankan di lokal sahaja (95 s, Modal USD 0). MLflow `p42-invariance` `7398d26888004b149fdd2883bde0336c`.

**Fixture** [Ukur]: semua lulus.

| Fixture | Hasil |
|---|---|
| F1, oracle θ | ≤ 8e-16 |
| F2, langkah vmap + swap lawan `pt_state` (T1–T3) | bitwise sama |
| F3, dua laluan enumerasi | ≤ 1.4e-15 |
| F4, Lean `P42Swap` (identiti swap Metropolis) | exit 0 |

**Keputusan** [Ukur]:
- **Invarians.** Untuk 50,000 keadaan product-rung exact bagi setiap sasaran, P(h), P(B) dan P(h ∩ A) pada setiap rung kekal selepas satu segmen Gibbs dan selepas swap pada pariti 0 dan 1.
- **Ujian dalam-A.** r_A dikekalkan.

  | Sasaran | r_A exact | 1 langkah PT | 10 langkah PT |
  |---|---|---|---|
  | T1 | .3900 | .3917 (z .77) | .3899 (z −.06) |
  | T2 | .0244 | .0257 (z 1.89) | .0243 (z −.05) |

- **Pertukaran basin dalam satu segmen:** hanya 0–4 daripada 50,000 keadaan bagi setiap rung, iaitu konsisten dengan kadar lintasan ~1e-5. Kadar penerimaan swap ialah .87–.98.

[Inferens] **Tafsiran.**
- Kernel Gibbs THRML dan swap PT dalam pelaksanaan kita mengekalkan taburan stationary exact. Ini benar pada tahap satu langkah, untuk tiga window, pada dua titik θ.
- Kegagalan P40 dan P41 datang daripada **mixing antara basin**: halangan basin daun ~12–15 nats tidak dilembutkan oleh ladder yang hanya menskala κ, dan `hinton_init` meletakkan terlalu ramai replika dalam basin B. Z yang condong turut menyumbang.
- Residual kunci 0 T1 (−.009) paling munasabah ialah peristiwa ekor (z taburan berat), bukan bias kernel dalam A, kerana r_A dikekalkan selepas 10 langkah.
- Had: lulus tidak membuktikan tiada pepijat langsung, dan tidak membuktikan mixing jangka panjang.

## P43 (Pindaan 43, spec `c3b8690`): pergerakan cluster-flip exact — `p43_calibrated`

**Verdict: `p43_calibrated`.** Dijalankan di lokal sahaja (1,950 s), dengan kos Modal USD 0. MLflow `p43-cluster-flip` `87920ec25b9d420b9fb847ab1ea437ba`.

**Fixture** [Ukur]: F1–F4 semuanya lulus.
- F1: oracle ≤ 8e-16.
- F2: apabila CF dimatikan, keputusan bitwise sama dengan `pt_state` (T1–T3).
- F3: Δlog π CF berbanding beza tenaga gadget penuh, ≤ 7e-15.
- F4: Lean `P43ClusterFlip` lulus (aux invariant dan detailed balance involusi).

**A. Invarians langkah CF** [Ukur]: ke-90 ujian lulus (max |z| 3.41 berbanding had 3.86). Bilangan pertukaran basin dalam satu langkah CF, daripada 50,000 keadaan bagi setiap rung:

| Sasaran | Pertukaran basin bagi setiap rung |
|---|---|
| T1 | 326–3,180 |
| T2 | 190–237 |
| T3 | 242–325 |

Bandingkan dengan 0–4 sahaja bagi segmen Gibbs dalam P42.

**B. Kalibrasi** [Ukur]: 20 kunci yang dikongsi, kedua-dua lengan bermula daripada `hinton_init`.

| Sasaran | OLD z̄ (bilangan converged) | CF z̄ (bilangan converged) | max \|z\| CF | Estimate CF berbanding oracle | Pecahan B CF berbanding exact |
|---|---|---|---|---|---|
| T1 | +6.29 (0/20) | −0.25 (20/20) | 2.34 | .4085 / .4092 | .0316 / .0315 |
| T2 | +5.20 (0/20) | +0.05 (20/20) | 2.26 | .0264 / .0263 | .0021 / .0021 |
| T3 | +3.38 (20/20) | −0.07 (20/20) | 1.72 | .1844 / .1845 | .0033 / .0034 |
| C0 | −0.19 (20/20) | +0.01 (20/20) | 1.76 | .6915 / .6915 | — |

Masa bagi setiap run CF ialah ~11–14 s, iaitu kira-kira 5–18% lebih lama daripada OLD.

[Inferens]
- Pergerakan cluster-flip exact menyelesaikan masalah mixing antara basin daun pada ketiga-tiga window sukar.
- CF pulih daripada `hinton_init` yang buruk dalam warm 200, tanpa memerlukan init exact.
- Diagnostik R-hat/ESS dan z kini dikalibrasi.
- Lengan OLD T3 ditanda "converged" walaupun z̄ +3.4. Ini sekali lagi menunjukkan bahawa diagnostik lama tidak mencukupi tanpa CF.

**Had:**
- Ujian ini meliputi tiga window sukar terpilih dan satu window mudah, pada dua titik θ sahaja.
- CF ialah langkah host, bukan Gibbs asli pada cip.
- Basin yang bentuknya bukan flip satu kluster cue tidak ditangani.

## P44 (Pindaan 44, spec `ae1bab3`): kesetiaan trajektori hibrid dengan PT+CF, T = 8 — `p44_pass`

Kod `23056f4`. MLflow run `7f32be6acb9c47d6869229d6978a1a8c` (`p44-fidelity`, `remote_simulator`, tier hibrid `thrml_simulator+host_cluster_flip`). Masa dinding 712 s.

**Fixture** [Ukur]:
- F1: hanya `pw4_center` dan `pw4_cues` dibaca.
- F2 (rel 3e-16) dan F3 (TV 3e-15) lulus.
- R1 ≤ 3e-10.
- Lean `G3Linear` dan `P43ClusterFlip` exit 0.
- F4: trace lokal = Modal secara bitwise (3/3).
- Semakan tambahan sebelum run: `pt_post_cf` dengan CF dimatikan menghasilkan trace yang bitwise sama dengan sampler P40 (`g23_common.pt_post`).

**Ujian beku** [Ukur]:

| Ujian | Ambang | P44 (PT+CF) | P40 (PT) |
|---|---|---|---|
| Converged | semua | **1,152 / 1,152** | 1,726 / 1,728 |
| max \|z\| posterior | 4.45 | **3.58** | 9.44 |
| max \|z_d\| | 3.98 | **2.76** | 9.51 |
| min kos(ĝ, g) | .9 | **.99988** | .989 |
| max R-hat / min ESS / max τ | — | 1.0011 / 11,572 / 2.8 | 1.093 / 207 / 155 |
| d_hib / median(d_k): seed 17, 29, 43 | ≤ 3 | **.33 / .13 / .16** | .91 / .30 / .24 (T = 12) |

- Gate mixing t = 0 lulus 144/144. Setiap langkah t = 0..7 juga 144/144.
- Purata kadar penerimaan CF ialah 0.092.

**Window sukar P40 (seed 17)** [Ukur], deskriptif. Ini θ trajektori P44, bukan θ P40.

| Window | Posterior | z | Estimate / oracle |
|---|---|---|---|
| t5 w150 | [53, 1716] | −0.89 | .4065 / .4092 |
| t5 w150 | [1716] | +0.59 | .0269 / .0263 |
| t5 w150 | [53] | −1.99 | .9669 / .9690 |
| t6 w444 | [56, 1285] | +2.71 | .1903 / .1841 |
| t6 w444 | [1285] | −1.56 | .1115 / .1140 |
| t6 w444 | [56] | +0.89 | .7353 / .7332 |

Semuanya converge dengan ESS ≥ 27,000. Dalam P40, t5 w150 memberi z 9.4.

**ΔL_dev** [Ukur], deskriptif:

| Seed | exact | hibrid | purata IID |
|---|---|---|---|
| 17 | +.00452 | +.00451 | +.00453 |
| 29 | +.00019 | +.00019 | +.00020 |
| 43 | +.00260 | +.00259 | +.00258 |

**Kos** [Ukur]: USD 0.32 asas, **0.95 pada kadar 3×**. Kumulatif **4.43** pada 3×, di bawah pengawal 4.75. Baki sebelum pengawal ~0.32, dan sebelum siling USD 5 ~0.57.

[Inferens]
- Dengan PT+CF, latihan hibrid IB2 kekal pada trajektori exact sepanjang 8 langkah. Hibrid berada 3–8× lebih dekat kepada trajektori exact berbanding replikat IID M = 1,000.
- Ini menutup kegagalan P40: punca kegagalan itu ialah mixing antara basin daun, dan CF menyelesaikannya dalam latihan sebenar, bukan hanya pada window terpilih.
- τ turun daripada ≤ 155 kepada ≤ 2.8. Jadi selepas CF, N_SEG 1,000 jauh melebihi keperluan. Peluang penjimatan kos ini belum diuji.

**Had:**
- Satu trajektori hibrid bagi setiap seed, dan hanya 8 langkah dengan B = 16.
- CF ialah langkah host. Pada Z1 ia memerlukan host dalam gelung, dan itu belum diuji.
- Basin dengan bentuk lain tidak ditangani.
- Tidak menguji semantik, latihan penuh, extro-sim, cip, atau k > 2.

## P45 (Pindaan 45, spec `6e0398d`): erratum P40–P44 dan pengetatan fail-closed — verdict sejarah tidak berubah

Daripada tindakan tunggal semakan Terra/Astra (`notes/TERRA_P42_P44_REVIEW.md`). Lokal, USD 0, tiada MLflow run.

- **Erratum spec** (E3, E7, E8, dalam protokol Pindaan 45): α gabungan dua keluarga ≤ 0.02 (union bound), bukan 0.01; P44 juga mengubah T dan kunci gadget, bukan sampler sahaja; "crossings" P43 termasuk perubahan akibat swap.
- **Pembetulan kod** [Ukur]:
  - `run_p43.decide`: ujian invarians (tepat 90, unik, finite) disemak sebelum baris B, jadi kegagalan A kini memberi `p43_not_invariant`.
  - `run_p40.audits_ok` (diguna oleh P40 dan P44): tepat 3 × T audit `(seed, t)` unik, 6 `z_d` finite, `g_norm` dan `cos` finite; jika tidak, `*_invalid`.
  - `run_p42.decide`: tepat 184 ujian dengan kunci unik.
- **Ujian regresi** [Ukur]: kes kegagalan baharu dalam `tests/test_p40.py`, `test_p42.py`, `test_p43.py`, `test_p44.py`. Satu kes lama berubah mengikut spec: audit `z_d` NaN kini `p44_invalid` (dahulu `p44_bias`).
- **Verdict sejarah** [Ukur], `tests/test_p45_history.py`: `decide` baharu atas artifak yang dirakam memberi `p40_mixing_fail`, `p42_invariant`, `p43_calibrated`, `p44_pass`, sama seperti yang direkod. Semua audit P40 (36) dan P44 (24) lulus `audits_ok`.
- Semua ujian P38–P45 lulus.

## P46 (Pindaan 46, spec `fa4d744`): panjang minimum PT+CF — `p46_reduce_M3`

Kod `d03b12b`. MLflow run `a3c7c919dc894690b05425db4f4e56f1` (`p46-nseg`, lokal `cpu_gpu_simulator`). Masa dinding 90 minit. Modal USD 0.

**Fixture** [Ukur]:
- F1: θ P40 (t5/t6) dan θ P44 (3 seed × t = 0..7) yang dibina semula memberi oracle sama, ≤ 2.4e-15; hanya `pw4_center` dan `pw4_cues` dibaca.
- F2: baris CF P43 (sasaran 1, k 0) dihasilkan semula tepat (mean .40775).

**Keputusan** [Ukur]: semua lengan PT+CF bermula dari `hinton_init`; setiap lengan 80 run H + 54 run S, semua 134 `converged`.

| Lengan (warm/N_SEG) | z̄ H: C0 / T1 / T2 / T3 (had .67) | max \|z\| H (3.84) | max \|z\| S (3.74) | z̄ S (.41) | min ESS | max R-hat | s/run | Lulus |
|---|---|---|---|---|---|---|---|---|
| R 200/1000 | +.26 / −.11 / −.11 / +.16 | 2.83 | 3.45 | −.25 | 16,058 | 1.0006 | 14.3 | ya |
| M1 100/300 | +.05 / −.13 / −.16 / +.19 | 3.10 | 3.27 | +.20 | 5,485 | 1.0018 | 9.0 | ya |
| M2 50/200 | +.43 / −.45 / −.05 / −.07 | 2.80 | 3.11 | +.27 | 3,265 | 1.0033 | 8.6 | ya |
| M3 50/100 | −.22 / +.09 / −.51 / +.27 | **3.66** | 2.28 | +.15 | 1,644 | 1.0067 | 8.1 | ya |

Pecahan basin B pada set H sepadan dengan jisim exact bagi semua lengan (contohnya T1 .0312–.0317 berbanding .0315; T3 M3 .0038 berbanding .0034).

[Inferens]
- Dengan CF, warm 50 cukup untuk pulih daripada `hinton_init` pada window sukar, dan 100 segmen sampel masih memberi z terkalibrasi.
- **Penjimatan masa jauh lebih kecil daripada jangkaan:** 150 segmen (M3) cuma 1.76× lebih pantas berbanding 1,200 segmen (R), iaitu 8.1 s berbanding 14.3 s. Kira-kira ~7 s setiap run ialah overhead tetap (pembinaan ladder dan kompilasi JIT THRML bagi setiap posterior), bukan sampling. Anggaran draf "T = 12 penuh ≈ USD 0.3" **salah**; dengan M3 ia lebih kurang USD 0.8 pada 3×.
- Tuas kos seterusnya ialah overhead tetap itu (contohnya kompilasi sekali bagi setiap struktur graf dengan parameter sebagai input traced), bukan panjang rantai.
- Margin M3 nipis: max |z| H 3.66 berbanding had 3.84, dan z̄ T2 −.51 berbanding .67. M2 mempunyai margin lebih selesa dengan masa hampir sama (8.6 s). Ini pemerhatian sahaja; verdict beku tetap `p46_reduce_M3`.

**Had:** bukan pengesahan latihan; setting dipilih daripada 4 lengan (pemilihan berbilang) dan mesti dipradaftar semula dalam run hibrid; θ daripada dua trajektori sahaja; masa diukur pada laptop, bukan Modal.

## P47 (Pindaan 47, spec `58673a6`): guna semula kompilasi JIT dalam PT+CF — `p47_faster`

Kod `8db7352` (`scripts/fast_pt.py: pt_cf_cached`). MLflow run `709581406dfd4faaa8d087249e00cf48` (`p47-jit-reuse`, lokal). Modal USD 0.

**Kesetaraan** [Ukur]: **116 / 116** perbandingan bitwise sama (`x`, `L`, kadar swap, kadar penerimaan CF) berbanding `run_p43.pt_cf`, pada 4 sasaran H dan 54 posterior S P46, setting M3 (50/100) dan R (200/1000). Hanya 2 struktur graf dikompil (k = 1 dan k = 2).

**Kelajuan** [Ukur, laptop, purata 54 posterior S, susunan bergilir, selepas pemanasan]:

| Setting | `pt_cf` (s) | `pt_cf_cached` (s) | Speedup |
|---|---|---|---|
| M3 (150 segmen) | 7.95 | **0.80** | **9.9×** |
| R (1,200 segmen) | 13.12 | 6.09 | 2.2× |

Pemanasan (kompilasi pertama setiap k): lama 5.4 / 6.9 s, baharu 0.9 / 1.4 s.

[Inferens]
- Kompilasi berulang memang punca utama overhead. Selepas cache, masa hampir berkadar dengan bilangan segmen (~5 ms setiap segmen, gelung host: swap, CF, penukaran array).
- Gabungan M3 + cache memberi ~16× lebih pantas berbanding sampler P44 (R tanpa cache) di laptop.
- Anggaran kasar Modal: latihan hibrid T = 12, 3 seed (1,728 posterior) ≈ 1,700–3,500 core-s termasuk permulaan kontena, iaitu ~USD 0.1–0.2 pada 3×, berbanding USD 1.41 untuk P40. Ini belum diukur di Modal; cache hidup dalam proses, jadi kontena perlu memproses banyak window.
- Penjimatan lanjut (gabungan rung, kunci dalam jit) akan memecahkan kesetaraan bitwise dan dikecualikan daripada P47.

**Had:** bitwise dan masa diukur di laptop sahaja; F4 dalam run Modal seterusnya mesti memeriksa bitwise lokal = Modal untuk `pt_cf_cached`.

## P49 (Pindaan 49, spec `543290f`): probe extro-sim L4 — tidak dapat dijalankan (kerosakan platform)

[Ukur] Semakan lokal (Pindaan 49a): Adam tulisan tangan = optax ≤ 1.0e-17; satu langkah (27) melalui fungsi job dengan stub optax: 144/144 converged, max |z| 2.60, max |z_d| 3.10, 435.8 s di laptop.

[Ukur] Dua job `l4` (`01a23206-3953-7591-9840-9885505ca445`, `01a23207-d127-74f6-8d7f-d37d3253ff70`) gagal sebelum kod berjalan dengan ralat platform `executor: failed to fetch input: artifact status 404 Not Found` (job pertama juga `500: database error` semasa menunggu). Diagnosis dua job `cpu` yang hanya memulangkan panjang input (1 KB dan 5.6 MB) gagal dengan ralat yang sama (`01a2320d-95d5-739a-914d-685ac8077db8`, `01a2320d-d9bf-7191-ba14-14a294972c47`), jadi puncanya bukan saiz input atau kod projek. Jumlah caj ≈ USD 0.0009; baki USD 1.59.

[Inferens] Laluan extro-sim tidak tersedia pada masa ini; tiada data kelajuan L4. Mengikut panduan extro-sim, ralat platform yang berulang dilaporkan kepada sokongan dengan id job di atas. Tiada percubaan lanjut dibuat.

## P48 (Pindaan 48/48a/48b/48c, spec `cef9e27`): latihan hibrid IB2 T = 100 dengan PT+CF M3 + cache — `p48_invalid` (kegagalan penganggar pada kebarangkalian ekstrem)

Langkah 0–26 di Modal (`remote_simulator`, retry/resume Pindaan 48a, kelulusan kos 48b); langkah 27–99 di laptop (Pindaan 48c, 10 proses, USD 0, ~135–190 s setiap langkah). MLflow run `2779509f245141e69c700ff1cf1f029e` (`p48-long-hybrid`). Kos Modal P48 USD 0.60 pada 3× (termasuk caj konservatif retry dan cubaan 2 yang hilang); kumulatif **USD 5.03**.

**Fixture** [Ukur]: F1–F3, R1, Lean (`G3Linear`, `P43ClusterFlip`) lulus; **F4 `pt_cf_cached` lokal = Modal bitwise (3/3)**; gate mixing t = 0 lulus (144/144).

**Verdict beku** [Ukur]: `p48_invalid`, kerana `rows_ok` gagal: **6 daripada 14,400** posterior mempunyai se = 0 dan z = NaN. Kesemuanya ialah posterior dengan oracle ekstrem (r ≤ 3.5e-4 atau ≥ 0.9993) yang memberi 3,200 sampel semuanya sama (M3: 32 rantai × 100). Daripada 10 baris dengan min(r, 1−r) × 3,200 < 3, 6 gagal begini. Satu baris lain mempunyai |z| = 5.44 > 4.96 (seed 43, t 75: oracle .9943, mean .9981, se .0007; se berasaskan oracle .0013 memberi z ≈ 2.9).

**Selain itu** [Ukur]:
- 14,394 / 14,400 converged; max R-hat 1.018; min ESS 1,035; purata z (finite) +0.0006, sd 1.04; pecahan |z| > 3 ialah 0.61% (normal: 0.27%).
- Audit gradien: max |z_d| **3.86** (had 4.54), min kos(ĝ, g) **.9987**.
- **Kesetiaan lulus pada keempat-empat checkpoint** (d_hib / median d_iid; had 3):

| t | seed 17 | seed 29 | seed 43 |
|---|---|---|---|
| 25 | .64 | .54 | .52 |
| 50 | .53 | .55 | .54 |
| 75 | .53 | .51 | .63 |
| 100 | .58 | .55 | .67 |

- ΔL_dev pada t = 100 (exact / hibrid / purata IID): seed 17 +.0647 / +.0661 / +.0649; seed 29 +.0746 / +.0752 / +.0747; seed 43 +.0712 / +.0718 / +.0709.

[Inferens]
- Trajektori hibrid PT+CF kekal dalam band hingar IID sepanjang 100 update pada ketiga-tiga seed. Kegagalan verdict datang daripada penganggar SE (**pembetulan critic:** bukan Wald, tetapi sd 32 purata rantai / √32, jadi se = 0 apabila semua purata rantai sama) apabila p̂ ∈ {0, 1} atau hampir, pada sampel pendek M3, bukan daripada bias sampler: posterior tersebut converge (R-hat ~1, τ ~1) dan purata z ≈ 0. Ekor |z| yang lebih berat (0.61%) konsisten dengan se yang terlalu kecil pada kebarangkalian ekstrem.
- M3 dipilih dalam P46 tanpa posterior ekstrem sebegini; margin nipis yang dicatat dalam P46 kini nyata.

**Had:** satu trajektori hibrid setiap seed; B = 16; tiada semantik; langkah 27–99 di laptop, bukan Modal; CF ialah langkah host.

**Critic Opus P48** (`notes/P48_CRITIC.md`, `theory/P48Critic.lean` exit 0, aksiom standard) [ringkasan]:
- [Ukur] Simulasi sampler i.i.d. exact dengan oracle P48 sebenar: penganggar SE P48 gagal `rows_ok` atau gate 4.96 dalam **400/400** run (purata 4.1 baris se = 0; P48: 6). Ketujuh-tujuh baris bermasalah dihasilkan semula bitwise; 20 kunci M3 bebas setiap satu: 459 hit sisi jarang berbanding 461.5 dijangka (z −0.12). Jadi `p48_invalid` ialah kegagalan pengukuran, bukan bias sampler.
- [Ukur] 82/88 baris dengan |z| > 3 ialah baris pukal biasa; z mengikut lebih kurang t₃₁, jadi ambang normal 4.96 memberi FWER ≈ 0.29 (P40 ≈ 0.13, P44 ≈ 0.11; ralat ini hanya menjadikan gate lebih ketat, jadi `p44_pass` kekal). Nota keputusan di atas yang mengaitkan ekor 0.61% dengan kebarangkalian ekstrem dibetulkan oleh dapatan ini.
- [Ukur] Main semula trajektori daripada min yang dilog: jarak 0.0 pada t = 27, setiap checkpoint dan npz t = 100 (resume Adam betul); F4 dan semakan kunci bersih. Isu kecil: `device_class` gabungan dalam cubaan MLflow pertama (run akhir memakai `remote_simulator`).
- [Inferens] Hipotesis 100 update disokong secara deskriptif tetapi tidak diuji kuat: nisbah kesetiaan purata .565 berbanding .563 yang dijangka daripada hingar sahaja.
- **Satu tindakan seterusnya (repair the measurement):** skor varians-oracle z* = (r̂ − r)/√(r(1 − r)·max(1, τ̂)/3,200), ujian binomial exact dua hujung apabila λ < 20, buang syarat se > 0; sahkan pada null simulasi (FWER ≤ 0.01) sebelum dipakai pada run baharu dengan kunci baharu. P48 kekal `p48_invalid`.
