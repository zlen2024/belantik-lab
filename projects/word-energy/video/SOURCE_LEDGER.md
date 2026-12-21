# Source ledger: angka utama dalam video

Semua laluan relatif kepada `projects/word-energy/`. Sumber setiap paparan ada dalam [STORYBOARD.md](STORYBOARD.md). Di sini hanya angka yang membawa kesimpulan.

Tahap bukti: **C** = classical/exact, **T** = simulator THRML, **L** = bukti Lean, **H** = chip Z1 fizikal. Tiada satu pun angka dalam video ini bertahap H.

## IB2 dan sampler

| Dakwaan dalam video | Nilai | Tahap | Panel / seed | Sumber |
|---|---|---|---|---|
| P10: IB2 dari kosong gagal | AUC .624 / .617 / .664, gate .747 | C | data synthetic, 3 seed | `notes/ISING_B_RESULTS.md` P10 |
| P12: code daripada guru, lulus | 3/3; purata .806, B2 .825 | C | 3 seed (purata dikira untuk carta) | `notes/ISING_B_RESULTS.md` P12 |
| P13–P15: tafsiran selepas critic | 12/15 guru hampir rawak; kawalan tanpa guru turut lulus | C | 15 pseudoword | `notes/ISING_B_RESULTS.md`, `notes/ISING_B_P13_CRITIC.md` dan critic P14, P15 |
| P16–P17: ketulenan anchor | .560, .960; .990, .888, .575; B2 .991 | C | synthetic, 5 generator | `notes/ISING_B_RESULTS.md` P16–P17 |
| P23: mixing gagal | pemetaan ≤ 8×10⁻¹⁶, bacaan bebas .05–36 (sasaran 400) | T | fixture kecil | `notes/ISING_B_RESULTS.md` P23 |
| P24: Parallel Tempering | 21/21, \|z\| maks 1.96, R-hat ≤ 1.007 | T, L | fixture | `notes/ISING_B_RESULTS.md` P24, `theory/R5bSwap.lean` |
| P25–P29 | 51 / 49 / 50 converge; P28 .025263 lawan .025664 | T | 60 window | `notes/ISING_B_RESULTS.md`, `notes/R5C_CRITIC.md` |
| P30: S1 | CI [−.0292, −.0003], rapuh | C | teks | `notes/ISING_B_RESULTS.md` P30 dan critic |
| G4-0 | lulus pada run 2 | T | fixture training hibrid | `notes/G4_0_RUN2_RESULT.md` |

## Word2Energy dan E1 (MRR@10, WordNet, 60 anchor, 149,459 calon, *exploratory, reused dev*)

| Model | MRR@10 | Hit@10 | Beza berpasangan, 95% CI | Sumber |
|---|---|---|---|---|
| R0, 6 spin, corpus kecil | .002 | – | – | `notes/W2E_R0_RESULT.md` |
| Word2Vec 300 tempatan | .18157 | 20/60 | rujukan | `notes/W2E_WORD2VEC300_SCALE.md` |
| J0, 128 spin | .12076 | 14/60 | – | `notes/W2E_WT103_SCALE_RUN.md` |
| Plan A: A0 / A1 / A2 | .1269 / .0602 / .1164 | – | – | `notes/W2E_PLAN_A_RESULT.md` |
| A0 joint readout | .16028 | 16/60 | merentas 0 | `notes/W2E_JOINT_READOUT_REPLICATION.md` |
| E1, encoding ensemble Word2Vec | .18106 | 21/60 | lawan Word2Vec −.00051 [−.0129, +.0090] | `notes/W2E_ISING_ENSEMBLE_RESULT.md` |
| E1-D Wide | .18272 | 22/60 | merentas 0 | `notes/W2E_E1_DIRECT_RESULT.md` |
| E1-R | .19124 | 20/60 | lawan Wide +.0085 [−.0407, +.0700] | `notes/W2E_E1_RANK_RESULT.md` |
| Wikilex V1, seed 17 (dipilih oleh validation) | .200787 | 22/60 | lawan E1-R +.009544 [−.019527, +.032028] | `notes/W2E_WIKILEX_RESULT.md` |
| Wikilex V1, seed 29 / 43 | .199947 / .195668 | 22 / 21 | – | `notes/W2E_WIKILEX_RESULT.md` |

E1 pada simulator: satu pasangan sahaja (bank, money). Exact −.11927440, THRML −.11708531, chain SE .00380928. Sumber: `experiments/w2e/ising_ensemble_v1/standalone_fixture.json`.

## Contoh jawapan model

Dibaca terus daripada fail ranking yang direkodkan (`rankings.json` bagi `ising_ensemble_v1`, `e1_rank_v1` dan `wikilex_v1`, di bawah `experiments/w2e/`). Tiada contoh direka. Jawapan yang salah turut dipaparkan.

## Pengiraan baca sahaja yang dibuat untuk video

Formula skor pasangan yang sudah didokumenkan dinilai pada checkpoint sedia ada. Tiada latihan dan tiada sampel baharu.

| Nilai | Keputusan | Semakan |
|---|---|---|
| S(bank, money), E1 | −.11927 | sepadan dengan rekod −.11927440 |
| S(shut, closed): E1 → E1-R → Wikilex | −.0683 → −.0550 → −.0365 | formula yang sama; nilai ini tiada dalam nota asal |
| Medan 900 spin untuk tiga pasangan | `build/e1_pairs.json` | daripada `ising_ensemble_v1/student.npz` |

## Apa yang tidak boleh disokong oleh sumber

- Kelebihan ke atas Word2Vec: CI masih merentas sifar pada panel yang digunakan semula.
- Prestasi, masa atau tenaga chip Z1: tiada run fizikal.
- Lean mengesahkan pernyataan matematik sahaja, bukan latihan, kod atau hardware.
