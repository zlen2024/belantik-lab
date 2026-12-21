Status: DRAF — hasil akhir (G4) belum siap. HEAD: d03b12b. Dikemas kini: 2026-12-01

# Sumber setiap dakwaan

Laluan relatif kepada `projects/word-energy/`. "RES" = `notes/ISING_B_RESULTS.md`; "PROT" = `notes/SENSE_MECHANISM_GATE_PROTOCOL.md`. MLflow: SQLite tempatan mengikut `TRACKING_DECISION.md`. **TBD** = sumber belum dijumpai.

| # | Dakwaan dalam REPORT | Tag | Fail | Commit | MLflow run |
|---|---|---|---|---|---|
| 1 | Definisi IB2 (tenaga, emisi, normalizer, star Ising) | — | PROT Pindaan 10 §10.2; `word_energy/ising_selector_b.py` | `b5155ac` | — |
| 2 | Marginal `h` graf star = posterior (IB-L2) | Lean | `theory/IsingSelectorB.lean`; RES R1 | `3d87f91` | TBD |
| 3 | IB2 70k / B2 132k / B2-d6 42k / B1w 132k parameter | Ukur | RES S1 critic, S1b, P38 | `5b2d23b`, `1423334`, `6fac097` | `943e5e88ec024f31921b40be080374c7` (S1b) |
| 4 | Tanpa normalizer, posterior beralih ≤ .78 | Ukur | RES R5 | `397235a` | TBD |
| 5 | Graf R5 = K7, darjah 6k; Z1 darjah 16, dua-warna, offset | Ukur/sumber | `notes/Z1_CLAIMS_CHECK.md` §1; `notes/TERRA_Z1_TOPOLOGY_REVIEW.md` | `c5ec7c9` | — |
| 6 | Identiti gadget ≤ 8.5e-16; K7 TV 1.3e-15; jadual kos k = 1/2/3 | Ukur | `notes/Z1_CLAIMS_CHECK.md` §2 | `c5ec7c9` | — |
| 7 | Marginal bantu `Σ_t = 2e^{|J|}e^{Jxy}` | Lean | `theory/Z1GptCritic.lean`; RES Z1G-PT critic | `d72ab0c` | — |
| 8 | Penempatan k ≤ 2: 43 tapak, 72 tepi, 58 tepi tambahan; TV ≤ 4.7e-15; julat a/bias/κ | Ukur | RES Z1G; `.z1g_results.json` | `1326c44` | `8dfa92aae00d428e9119fdb862bd9ffd` |
| 9 | Angka 215,904 tidak dijumpai dalam kertas | Ukur | `notes/Z1_CLAIMS_CHECK.md` §4 | `c5ec7c9` | — |
| 10 | Gradien dua-posterior = autodiff 1.6e-15, dll. | Ukur + Lean | RES G1; `.g1_results.json`; `theory/G1Grad.lean` | `733f840` | `78466bad5a364bb1b94a39816af1ec12` |
| 11 | G2 parity 3.3e-16, trace bitwise 3/3 | Ukur | RES G2; `.g2_results.json` | `fc5ce38` | `b99b805f05124b579858b1f036c7d034` |
| 12 | G3 ΔL gadget = exact; 1,008 posterior converged | Ukur | RES G3; `.g3_results.json` | `5bb8566` | `f11a1cf3ecf947dc91e98b5867b5d8e7` |
| 13 | PT ladder κ: 21/21, max \|z\| 1.96; 50–300× ESS | Ukur | RES R5b | `e866cb0` | `f0961d2a4df74a61bdee1220b3ddf53a` |
| 14 | Z1G-PT 5/6; Z1G-W τ ratio 5.4 | Ukur | RES Z1G-PT, Z1G-W; `.z1gpt_results.json`, `.z1gw_results.json` | `fb7708b`, `70c5275` | `fb379e91115e4e0d82ae268052d24715`, `1290632b90434cf89922cf6c91e5443e` |
| 15 | S1: IB2 .559, B2 .574, Δ −.0146 | Ukur | RES S1 | `487577a` | `5b9230d902e244428a81889ff90ae045` |
| 16 | S1 "CI kecualikan 0" rapuh; tertil sukar di lantai | Ukur + Lean | `notes/S1_CRITIC.md`; `theory/S1Critic.lean` | `5b2d23b` | `c7403b65e1204e739926a7c6ed080c91` |
| 17 | Kaveat PW-EVAL dibaca semasa build; holdout dibaca sebelum ditapis | Ukur | `notes/TERRA_S1_REVIEW.md`; RES S1 | `101369e` | — |
| 18 | S1b `h_cap_rejected` | Ukur | RES S1b | `1423334` | `943e5e88ec024f31921b40be080374c7` |
| 19 | P38 dev CE IB2 6.991, B2 6.883, B2-d6 6.894, B1w 6.925; `p38_invalid` | Ukur | RES P38; `.p38_results.json`, `.p38_classical.json` | `6fac097` | `c14d5dfe1cbe4ae69e25f6efd896b783`, `0c6c2386bc664fa09d137dd01bd727f5` |
| 20 | P38b kesan reset/batch | Ukur | RES P38b; `.p38b_results.json` | `f23158e` | nama `p38b-optimizer-audit`; id TBD |
| 21 | P40 `p40_mixing_fail`, z 9.44, kos 1.41 | Ukur | RES P40; `.p40_results.json`; `notes/P40_CRITIC.md` | `28bcb96` | `10864095855f4c3aaf7adee2ba78e6f7` |
| 22 | P41 `p41_kernel_or_se` | Ukur | RES P41; `.p41_results.json`; `notes/P41_CRITIC.md` | `b9f0d12` | `24aaf42f67ba42ffba2622f359aed4e3` |
| 23 | P42 184/184 invarians | Ukur | RES P42; `.p42_results.json` | `4abd81f` | `7398d26888004b149fdd2883bde0336c` |
| 24 | P43 CF dikalibrasi | Ukur + Lean | RES P43; `.p43_results.json`; `theory/P43ClusterFlip.lean` | `b4ac976` | `87920ec25b9d420b9fb847ab1ea437ba` |
| 25 | P44 `p44_pass`, 1,152/1,152, max \|z\| 3.58, kos 0.95, kumulatif 4.43 | Ukur | RES P44; `.p44_results.json` | `5560785` | `7f32be6acb9c47d6869229d6978a1a8c` |
| 26 | P45 verdict sejarah tidak berubah | Ukur | RES P45; `tests/test_p45_history.py` | `32478bd` | tiada run |
| 27 | P46 sedang berjalan | — | PROT Pindaan 46; `.p46_log.txt` (separa) | `fa4d744`, `d03b12b` | TBD |
| 28 | Siling Modal USD 10, pengawal 9.50 | — | `notes/TRAINING_DECISIONS_2026-11-30.md` | `66c2623` | — |
| 29 | WikiText-2 FIT, HF private, extro-sim tidak dibenarkan | — | `notes/TRAINING_DECISIONS_2026-11-30.md` | `add0acf` | — |
| 30 | Format HF `.eqx` dan syarat loader | — | `notes/TRAINING_DECISIONS_2026-11-30.md` | `399fe98` | — |
| 31 | Definisi G4 | Inferens (Terra) | `notes/TERRA_TRAINING_APPROACH_REVIEW.md` | `4f804bd` | — |
| 32 | Pelan Z1-first, empat tahap pelaksanaan | — | `plans/word2energy/WORD_ENERGY_Z1_FIRST_PLAN.md` | `387cd12` | — |
| 33 | Gaussian joint tiada kelebihan berbanding SGNS pada toy M2 | Ukur (toy) | `README.md` projek | TBD | TBD |
| 34 | Kos run Modal sebelum G2 | — | — | — | **TBD** |
| 35 | MLflow id untuk R5, R5c–R5g, P11–P22 | — | sebahagian dalam RES | — | **TBD** (belum disemak dalam `tracking/mlflow.db`) |
