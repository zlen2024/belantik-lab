# Track P2: guru lebih baik daripada sumber di komputer ini (27 Disember 2026)
**Keputusan: LULUS syarat beku, tetapi tipis. Guru baharu (guru lama + Qwen2-VL-2B lapisan 7, berat 1) naik +3.50 mata pada DEV; selepas pembetulan pemilihan +3.21 [.34, 6.10]. Tanpa v3, varian ini GAGAL mengalahkan guru lama (+1.79 [−1.94, 5.42]). Pada pasangan yang ada perkataan pecah kepada beberapa token, tiada kenaikan dilihat.**

Semua skor = 100 × Spearman, DEV sahaja: MTurk-287 (236 pasangan) dan SimVerb-dev (376). Sembilan set, final_*, dan data dilindungi tidak dibuka untuk skor. Kos USD 0. Simulator dan chip tidak terlibat; tiada student dilatih.

**Istilah.** *Guru* = vektor perkataan yang akan ditiru oleh model spin. *Lapisan* (layer) = satu blok pemprosesan Qwen. *Token* = kepingan perkataan yang dibaca Qwen; 52% daripada 30,168 perkataan ialah satu token. *OOB (out-of-bag)* = pilih calon terbaik pada pasangan yang dicabut, nilai pada pasangan yang tidak dicabut. *Paired bootstrap* = cabut semula pasangan yang sama untuk guru baharu dan lama.
## Kaedah
- Dibekukan sebelum skor (`.tmp/tracks7/P2/FROZEN.md`): templat `The meaning of the word X is`; vektor pada token terakhir X; lapisan 7, 14, 21; berat .5 dan 1. Model causal, jadi perkataan selepas X tidak mempengaruhi vektor.
- Digabung seperti `base.py`: gnews 1 + v3 1 + wide .7 + Qwen, centred, PCA-300, kuasa .5. Guru lama yang dibina semula sepadan dengan fail (beza cosine ≤ 8e-5).
- Qwen ditulis semula dalam numpy, satu lapisan pada satu masa. Semakan: "The capital of France is" → Paris, "The opposite of hot is" → cold; laluan cache = laluan biasa (beza relatif 5e-7). Tiada bandingan terus dengan kod PyTorch asal kerana torch tiada dalam .venv.
## Peringkat 1: perkataan DEV sahaja (875 perkataan) [ukur]
Vektor bersendirian, lapisan 7 / 14 / 21: 54.8 / **55.5** / 53.6, melepasi had 49.2. Diteruskan.
## Peringkat 2: semua 30,168 perkataan [ukur]
| Guru | MTurk | SimVerb | DEV | beza lawan lama [CI95, belum dibetulkan pemilihan] |
|---|---|---|---|---|
| Lama | 64.0 | 42.6 | 53.32 | 0 |
| Google News sahaja | 59.4 | 39.0 | 49.20 | −4.13 [−7.19, −.79] |
| Qwen sahaja, lapisan 7 / 14 / 21 | 62.9 / 62.4 / 62.7 | 49.2 / 49.6 / 47.7 | 56.07 / 55.99 / 55.22 | +2.75 / +2.66 / +1.90, semua CI merangkumi 0 |
| Lama + lapisan 7, berat .5 | 65.3 | 43.7 | 54.52 | +1.19 [.44, 2.01] |
| **Lama + lapisan 7, berat 1 (dipilih)** | **66.6** | **47.0** | **56.82** | **+3.50 [1.42, 5.84]** |
| Lama + lapisan 14, berat .5 / 1 | 66.1 / 66.3 | 44.0 / 47.3 | 55.02 / 56.81 | +1.70 [.83, 2.66] / +3.48 [1.27, 5.82] |
| Lama + lapisan 21, berat .5 / 1 | 65.9 / 64.9 | 43.9 / 47.1 | 54.94 / 56.03 | +1.61 [.72, 2.57] / +2.71 [.44, 4.97] |
| Lama tanpa v3 | 63.2 | 37.8 | 50.47 | −2.85 [−5.39, −.21] |
| Tanpa v3 + lapisan 7, berat 1 | 65.5 | 44.2 | 54.89 | +1.56 [−.91, 4.35] |
| Tanpa v3 + lapisan 14, berat 1 | 65.3 | 45.6 | 55.42 | +2.09 [−.43, 4.93] |

Tanpa v3 pada berat .5: 51.76 / 52.22 / 51.89 (lapisan 7 / 14 / 21).
## Verdict lawan syarat beku
| Keluarga | OOB, beza [CI95] | MTurk / SimVerb berubah | Verdict |
|---|---|---|---|
| Dengan v3 lawan guru lama | **+3.21 [.34, 6.10]** | +2.6 / +4.4 | **LULUS** |
| Tanpa v3 lawan guru lama | +1.79 [−1.94, 5.42] | +1.2 / +3.0 | **GAGAL** |
| Tanpa v3 lawan guru lama tanpa v3 | +4.62 [.74, 8.84] | +2.1 / +7.8 | lulus (perbandingan sampingan) |
## Semakan tambahan (bukan syarat beku) [ukur]
- OOB dengan tiga seed lain: had bawah .40, .49, .55. Lulus itu stabil terhadap seed.
- Bootstrap atas **perkataan** (pasangan berkongsi perkataan): [−.37, 7.22], merangkumi 0. Jadi bukti itu sederhana, bukan kukuh.
- Pasangan dengan kedua-dua perkataan satu token: MTurk 61.4 → 65.8, SimVerb 39.8 → 45.1. Pasangan dengan perkataan berbilang token: MTurk 69.4 → 68.8 (74 pasangan), SimVerb 53.9 → 54.5 (63 pasangan).
- Sepuluh jiran terdekat: 75% sama dengan guru lama.
## Had
1. DEV condong kepada perkataan satu token (86% lawan 52% dalam vocabulary). Kesan pada 48% perkataan lain hampir tidak diuji.
2. Data pralatihan Qwen tidak boleh diaudit; ia mungkin pernah melihat set benchmark, termasuk DEV. v3 juga pernah melihat pasangan benchmark. Guru baharu mewarisi kedua-duanya.
3. DEV yang sama sudah dipakai banyak kali dalam projek ini. OOB membetulkan pilihan antara enam calon ini sahaja.
4. Lapisan 7 dan 14 seri; "lapisan 7 terbaik" bukan dakwaan. Tiada bukti tentang Rel-122, atau sama ada student spin akan mewarisi kenaikan ini.
## Fail
- Guru: `experiments/w2e/sim9_v3/runs/teacher_v3.npz` (sha256 `3855d577…`) dan `teacher_v3_nov3.npz` (`3bed511f…`), 20.5 MB setiap satu, diabaikan Git. Guru lama tidak diubah.
- Kod: `experiments/w2e/sim9_v3/qwen_rows.py`, `teacher_score.py`, `teacher_save.py`, `teacher_sens.py`. Nombor: `.tmp/tracks7/P2/res_dev.json`, `res_all.json`.
