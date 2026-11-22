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
