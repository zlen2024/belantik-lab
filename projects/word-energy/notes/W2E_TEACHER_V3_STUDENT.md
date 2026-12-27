# Student mewarisi guru baharu (27 Disember 2026)
Protokol beku `bbdb7b8` (`experiments/w2e/sim9_v3/PROTOCOL_TEACHER.md`), keputusan `result_teacher.json`. **Momen tepat di laptop, bukan sampel THRML dan bukan chip.** 30,168 × 96, 28M pasangan, seed 1, 2, 3. DEV sahaja.

Skor manusia DEV (100 × Spearman, purata MTurk-287 dan SimVerb-dev):
| Lengan | Guru lama | Guru baharu | Beza [95% CI] | MTurk | SimVerb |
|---|---|---|---|---|---|
| Tanpa rantai + jadual | 54.7 | **57.9** | +3.23 [1.15, 5.27] | +3.9 | +2.6 |
| Dengan rantai | 55.4 | **58.6** | +3.21 [1.42, 4.98] | +2.5 | +4.0 |

**T1 dan T2 lulus.** Guru baharu dipakai untuk latihan akhir.

## Had
- Guru dipilih pada DEV yang sama, jadi kenaikan ini berat sebelah ke atas. Ini saringan, bukan bukti akhir.
- Kenaikan guru hampir tidak kelihatan pada perkataan berbilang token (48% vocabulary). Qwen dan v3 mungkin pernah melihat benchmark (`scale5_tracks/TRACK_P2.md`).
- Sembilan set dan `final_*` tidak dibuka.
