# B (Pindaan 9): keputusan mengikut peringkat

22 November 2026.

- **Pradaftar:** [Pindaan 9](SENSE_MECHANISM_GATE_PROTOCOL.md), commit `c1ec606`, dibekukan sebelum sebarang kod B ditulis.
- **Persekitaran:** semuanya rujukan klasik CPU. Tiada THRML, Torx atau hardware.
- **Data:** SemCor dan holdout tidak dibaca.

## R1: Lean — LULUS

**Fail.** [SenseMixtureB.lean](../theory/SenseMixtureB.lean)
- **Arahan:** `cd theory && lake env lean SenseMixtureB.lean` menghasilkan exit 0.
- **Persekitaran:** Lean 4.36.0, Mathlib `fc4f59e5`, `import WordEnergy.Boltzmann`.
- **Semakan:** 9 teorem, tiada `sorry`. `#print axioms` bagi setiap satu hanya memberi `propext`, `Classical.choice` dan `Quot.sound`.

| Claim | Teorem | Kandungan |
|---|---|---|
| B-L4a | `evidence_perm`, `post_perm`, `marg_perm`, `loss_perm`, `marg_swap` | Pertukaran nama komponen σ (bersama semua parameter) mengekalkan evidence, ramalan dan loss. Posterior baharu = posterior lama ∘ σ |
| B-L4b | `post_const_lik`, `marg_const` | Jika likelihood dan ramalan semua komponen sama, posterior = prior ternormal dan ramalan = ramalan satu komponen |
| B-L4c | `symmetric_partials`, `symmetric_finite_difference` | Bagi loss dua komponen yang simetri, pada titik simetri **sebarang** operator D atas keratan fungsi (terbitan, terbitan berarah, beza terhingga) memberi nilai sama bagi kedua-dua komponen. Jadi komponen yang serupa menerima gradient yang serupa |

**Skop.**
- B-L4c dinyatakan dengan satu parameter nyata bagi setiap komponen dan operator D umum. Olean kalkulus Mathlib tidak dibina dalam persekitaran ini, jadi `deriv` tidak diimport.
- Lean tidak menyemak kod JAX, Adam, floating point atau data.

## R2: fixture enumerasi — LULUS

**Fail.**
- Model: [sense_mixture_b.py](../word_energy/sense_mixture_b.py).
- Ujian: [test_sense_mixture_b.py](../tests/test_sense_mixture_b.py).
- **Arahan:** `.venv/Scripts/python -m unittest tests.test_sense_mixture_b` → 7/7 OK.

| Semakan Pindaan 9 | Ujian | Keputusan |
|---|---|---|
| (a) komponen serupa → `r = ρ`, loss B2 = loss B1; gradient komponen sama (B-L4c secara numerik) | `test_a_…` | lulus, toleransi 1e-12 / 1e-14 |
| (b) cue bertentangan memilih komponen yang betul | `test_b_…` | lulus, posterior ≥ .99 |
| (c) tukar nama komponen → loss sama, posterior bertukar | `test_c_…` | lulus, toleransi 1e-12 |
| (d) finite difference = autodiff | `test_d_…` (K = 1, 2) | lulus, rtol 1e-6 |
| (e) loss dan posterior sama dengan pengiraan brute force gelung; `Σ_c p(c|w,z) = 1` | `test_e_…` (K = 1, 2, 3) | lulus, toleransi 1e-12 |
| (f) multiset TV tidak berubah di bawah permutasi occurrence | `test_f_…` | lulus |
| Peraturan init §9.2 | `test_init_rule` | lulus |

**Seterusnya:** R3, iaitu data sintetik dengan jawapan diketahui (9 latihan CPU). Ia diikuti R4 (pseudoword, 9 latihan) hanya jika R3 lulus.
