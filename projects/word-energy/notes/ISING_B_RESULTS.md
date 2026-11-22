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

**Seterusnya:** R3 (sintetik, 9 latihan), kemudian R4 (pseudoword, 9 latihan), kemudian R5 (persetujuan THRML).
