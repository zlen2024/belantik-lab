Status: DRAF — hasil akhir (G4) belum siap. HEAD: d03b12b. Dikemas kini: 2026-12-01

# Kronologi commit keputusan (Ising B / IB2, Pindaan 10 → 46)

Sumber: `git log -- projects/word-energy` (subjek commit) dan `notes/ISING_B_RESULTS.md`. Hash ialah commit **keputusan** (results), kecuali dinyatakan. Verdict disalin verbatim daripada subjek commit; ayat ringkas ialah parafrasa. Tier: **K** = classical reference (CPU), **T** = THRML simulator laptop, **M** = THRML simulator / latihan di Modal CPU (`remote_simulator`). Tiada baris cip fizikal.

## Fasa A — model IB dan kod cue (sintetik, classical)

| Tarikh | Hash | Pindaan | Tier | Verdict | Satu ayat |
|---|---|---|---|---|---|
| 2026-11-23 | `b5155ac` | P10 (pradaftar) | — | — | Ising B dipradaftar sebelum kod ditulis. |
| 2026-11-23 | `3d87f91` | P10 R1/R2 | K + Lean | lulus | Lean 5 teorem (IB-L1..L3) dan 7 fixture enumerasi lulus. |
| 2026-11-23 | `84d4c92` | P10 R3 | K | `ib_cannot_recover_known_senses` | IB2 gagal gate 0/3 seed pada sintetik berjawapan; R4/R5 tidak dijalankan. |
| 2026-11-28 | `2215d1c` | P11 | K | `ib_opt_not_sufficient` | Warm start menurunkan loss TRAIN tetapi memburukkan pemisahan sense. |
| 2026-11-28 | `dab9c0a` | P12 | K | `ib_codes_recover_senses` | Lulus dengan code Ising6 disuling daripada guru B2; critic: pemisahan diwarisi daripada guru. |
| 2026-11-28 | `b1789d4` | P13 | K | `ib_adds_beyond_teacher` | Verdict beku, tetapi critic (`71f843d`): artifak guru pada paras peluang. |
| 2026-11-28 | `4d9a798` | P14 | K | `ib_tracks_teacher` | Putaran guru; seed berselisih (critic `e39930c`). |
| 2026-11-28 | `9d6e8eb` | P15 (R4) | K | `transfer_not_specific` | Pada pseudoword, IB2 dari kosong menyamai guru; pemindahan khusus guru tidak dapat dikenal pasti. |

## Fasa B — mekanisme H_shared dan prior π (sintetik)

| Tarikh | Hash | Pindaan | Tier | Verdict | Satu ayat |
|---|---|---|---|---|---|
| 2026-11-29 | `d7ed66e` | P16 | M | `h_shared_supported` | IB2 dari kosong naik .56 → .96 apabila topik dikongsi (5/5 generator). |
| 2026-11-29 | `12d162b` | P17 | M | `purity_needed` | IB2 pure .990 lawan mixed .575; B2 tidak terjejas. |
| 2026-11-29 | `82792ee` | P18 | K | `gap_persists_frozen` | Jurang pure–mixed kekal walaupun selector center tambahan dibekukan. |
| 2026-11-29 | `a5db84a` | P19 | K | `hard_breaks_pure` | Responsibility hard merosakkan kes pure; critic: prior π runaway. |
| 2026-11-29 | `5220edd` | P20 | K | `prior_runaway_supported` | Kawalan oracle π = 0: mixed .575 → .856. |
| 2026-11-29 | `ceba82c` | P21 | K + M | `nonoracle_prior_works` | Warm-up prior tanpa oracle: mixed .567 → .841. |
| 2026-11-29 | `61b14b5` | P22 | K | `warm_equivalent_r4` | Warm-up selamat tetapi tiada keuntungan pada R4. |

## Fasa C — sampler THRML (R5–R5g)

| Tarikh | Hash | Pindaan | Tier | Verdict | Satu ayat |
|---|---|---|---|---|---|
| 2026-11-29 | `397235a` | P23 (R5) | K + T | `sampler_not_converged` | Pemetaan exact (≤ 8e-16); toy κ kuat tidak bercampur di bawah block Gibbs. |
| 2026-11-29 | `e866cb0` | P24 (R5b) | M | `pt_matches_exact` | Parallel tempering ladder κ sepadan exact pada 6 toy (max \|z\| 1.96). |
| 2026-11-29 | `7212137` | P25 (R5c) | M | `pt_not_converged_realistic` | Critic (`a945891`): gate tidak dapat mengesahkan posterior ekstrem. |
| 2026-11-30 | `5ac8e33` | P26 (R5d) | M | `pt_mostly_equivalent` | Pengukuran dibaiki: 35/42 setara, 0 fail_outside. |
| 2026-11-30 | `01e7de6` | P27 (R5e) | K | `measurement_not_calibrated` | Kalibrasi gagal (.072 > .07); run PT tidak dijalankan. |
| 2026-11-30 | `1c83342` | P28 (R5f) | M | `no_minority_bias_detected` | 20 run PT pada W\*: tiada bias massa minoriti. |
| 2026-11-30 | `0c872e2` | P29 (R5g) | M | `r5d_intervals_reliable_on_subset` | Selang R5d meliputi exact dalam 90/90 run. |

## Fasa D — semantik dan topologi Z1

| Tarikh | Hash | Pindaan | Tier | Verdict | Satu ayat |
|---|---|---|---|---|---|
| 2026-11-30 | `487577a` | P30 (S1) | K/M | `ib_b2_inconclusive` | IB2 .559 lawan B2 .574, Δ −.0146; B2 lebih baik secara lemah. |
| 2026-11-30 | `1423334` | P31 (S1b) | K/M | `h_cap_rejected` | B2-d6 (42k param) setara B2; kapasiti kontras bukan punca jurang IB2. |
| 2026-11-30 | `1326c44` | P32 (Z1G) | K + M | `gadget_exact_mixing_limited` | Gadget k ≤ 2 boleh ditempatkan dan tepat; bercampur hanya pada window mudah. |
| 2026-11-30 | `fb7708b` | P33 (Z1G-PT) | M | `gadget_pt_partial` | PT pada gadget: 5/6 window bertumpu; W\* hampir. |
| 2026-11-30 | `70c5275` | P34 (Z1G-W) | M | `wrep_h_slow` | Run lebih panjang: gadget bertumpu pada W\*, τ median 5.4× graf asal. |

## Fasa E — gate latihan hibrid (G1–G3) dan pilot WikiText-2

| Tarikh | Hash | Pindaan | Tier | Verdict | Satu ayat |
|---|---|---|---|---|---|
| 2026-11-30 | `733f840` | P35 (G1) | K + Lean | `g1_pass` | Gradien dua-posterior = autodiff (1.6e-15); posterior gadget exact. |
| 2026-11-30 | `fc5ce38` | P36 (G2) | K + M | `g2_pass` | Parity lokal–Modal 3.3e-16; trace bitwise 3/3. |
| 2026-11-30 | `5bb8566` | P37 (G3) | M | `g3_pass` | 5 langkah Adam: ΔL gadget sama dengan exact (beza ≤ 7e-5). |
| 2026-11-30 | `6fac097` | P38 | K | `p38_invalid` | Kembar exact menaikkan dev loss; lengan hibrid tidak dihantar. |
| 2026-11-30 | `f23158e` | P39 (P38b) | K | `p38b_explained` | Kegagalan P38 diterangkan oleh reset Adam dan batch kecil. |
| 2026-11-30 | `28bcb96` | P40 | K + M | `p40_mixing_fail` | 1,726/1,728 converged; kegagalan tertumpu pada satu window sukar. |
| 2026-11-30 | `b9f0d12` | P41 | K + T | `p41_kernel_or_se` | Init hinton terlebih isi basin B; basin jarang dengan 32 chain. |
| 2026-11-30 | `4abd81f` | P42 | T | `p42_invariant` | Kernel Gibbs dan swap PT mengekalkan taburan exact (184/184). |
| 2026-11-30 | `b4ac976` | P43 | T | `p43_calibrated` | Cluster-flip exact membuka pergerakan antara basin; dikalibrasi. |
| 2026-12-01 | `5560785` | P44 | K + M | `p44_pass` | Dengan PT+CF, trajektori hibrid kekal pada exact selama 8 langkah. |
| 2026-12-01 | `32478bd` | P45 | K | verdict sejarah tidak berubah | Erratum P40–P44 dan pengetatan fail-closed `decide`. |
| 2026-12-01 | `fa4d744` (pradaftar), `d03b12b` (kod) | P46 | T | ⏳ **sedang berjalan** | Panjang minimum PT+CF yang masih dikalibrasi. |

## Keputusan pengguna (bukan eksperimen)

| Tarikh | Hash | Keputusan |
|---|---|---|
| 2026-11-30 | `add0acf` | WikiText-2 FIT (train sahaja); HF private dahulu; siling Modal USD 5; extro-sim tidak dibenarkan. |
| 2026-11-30 | `399fe98` | Artifak HF dalam format Equinox `.eqx` (loader, config, pin, ujian round-trip, `gadget_graph.json`); upload masih perlu "ya" eksplisit, selepas G4. |
| 2026-12-01 | `66c2623` | Siling Modal dinaikkan ke USD 10 (pengawal 9.50 pada 3×); extro-sim masih tidak dibenarkan. |

## Belum ada

| Gate | Status |
|---|---|
| G4 — latihan penuh, ≥ 3 seed, ujian beku sekali | ⏳ MENUNGGU G4 |
