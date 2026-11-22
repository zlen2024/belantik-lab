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

## R3: sintetik dengan jawapan diketahui — LULUS

**Run.**

| Perkara | Id / commit |
|---|---|
| Data | `949e330871cf411db861e4129bcc2eb3` |
| Gate | `0774e3697d4a42f1ac55493b0ea89823` |
| Kod | `c83aba3` (di-commit sebelum run) |

- **Latihan:** 9 run, iaitu `sense-b-r3-{B2,B1,B1w}-seed{17,29,43}`.
- **Ujian asap:** hanya pada generator seed 1, bukan data R3.
- **Pasangan:** dicabut sekali (seed 20261130), bebas daripada model, dan dipakai semula oleh semua arm, seed dan oracle.

**[Ukur] Gate beku.**

| Seed | B2 AUC_bal 50:50 | Oracle | Ambang (i): .5 + .5·(oracle − .5) | (i) | CE B1w − B2 (dua-sense) | (ii) | B1 = .5 tepat (iii) |
|---|---:|---:|---:|---|---:|---|---|
| 17 | .829 | .994 | .747 | lulus | +.107 | lulus | ya |
| 29 | .813 | .994 | .747 | lulus | +.100 | lulus | ya |
| 43 | .834 | .994 | .747 | lulus | +.104 | lulus | ya |

`R3_pass = true` (3/3, 3/3, iii), jadi menurut peraturan beku kita **teruskan ke R4**.

**[Ukur] Deskriptif.** Nilai ditunjukkan untuk seed 17/29/43. Setiap kumpulan ada 10 center.

| Ukuran | Satu-sense | Dua-sense 50:50 | Dua-sense 90:10 |
|---|---|---|---|
| AUC_bal B2 (oracle) | — | .81–.83 (.99) | .975–.978 (.997) |
| AUC_bb B2 (oracle) | — | .83–.84 (.99) | **.87–.91** (.98) |
| Penggunaan komponen dominan (purata posterior) | .89–.95 | .66 (sebenar .5) | .90 (sebenar .9) |
| cos(t₁, t₂) | .43–.56 | .30–.32 | −.00–.06 |
| Purata TV antara pasangan occurrence | .08–.13 | .40 (bal) | |
| CE: mematikan selector (`r = ρ`) − CE asal | −.02 hingga −.04 | +.13 (dua-sense, gabungan) | |
| CE B1w − B2 | −.06 hingga −.07 (B2 lebih teruk sedikit) | +.10 (gabungan) | |

**[Inferens]**
- **B menemui semula sense yang diketahui.** Ini termasuk sense minoriti 10%: AUC_bb .87–.91. Pemilih sense membantu ramalan cue sebanyak ~.13 nats bagi perkataan dua-sense.
- **Perpecahan palsu kecil bagi perkataan satu-sense.**
  - Satu komponen mendominasi (~.9), dan kedua-dua komponen kekal serupa (cos ~.5).
  - Kosnya ialah ~.06 nats CE berbanding B1w, iaitu harga parameter tambahan.
- **Pada 50:50, penggunaan komponen tidak seimbang (.66 berbanding .5).** Ini menunjukkan pemisahan yang separa sahaja, dan ia selaras dengan AUC .82 berbanding oracle .99.
- **Had.** Generator ini iid, dengan topik terpisah yang jelas (.8 jisim topik). Teks sebenar jauh lebih sukar, jadi R3 hanya menunjukkan bahawa mekanisme dan pengoptimuman B *boleh* berfungsi.
