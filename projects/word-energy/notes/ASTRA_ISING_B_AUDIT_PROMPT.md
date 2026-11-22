# Prompt untuk Astra (GPT-6.2): audit kegagalan Ising B (IB) R3

> Salin semua di bawah garisan ke chat Astra.

---

Hai Astra. Ini sambungan kerja Word Energy, sesi Claude Code `e10ef8fd-21f3-4ebc-8f76-b0d511baf489`, cabang `sense-mechanism-gate`. Root projek: `C:\Users\MuhamadDanielHakimiB\Desktop\master\projects\word-energy`. Semua path di bawah adalah relatif kepada root ini.

Aku nak kau **audit secara bebas di mana "kebocoran" berlaku dalam bahagian Ising**, iaitu sebab sebenar model Ising B gagal sedangkan model klasik B lulus pada data dan objektif yang sama. Bezakan dengan jelas antara bug, ketidakpadanan spec dengan kod, pengoptimuman, dan had kapasiti sebenar.

## Ringkasan perjalanan

| Model | Keputusan | Kesimpulan |
|---|---|---|
| Du / Du-f (star Ising6, objektif ramal center) | Frequency hijack dibaiki pada skor center, tetapi posterior hampir sama dengan code center. Pseudoword 50:50 hanya .515 | Center-code bottleneck |
| **B** (campuran klasik sense → cue, Pindaan 9) | **Lulus R1–R4.** Sintetik 50:50 AUC .81–.83 (oracle .99). Pseudoword .580 (Du-f .515). Asal minoriti dikesan | Arah sense → cue berfungsi secara klasik |
| **IB** (Ising B, Pindaan 10) | **R3 GAGAL 0/3** | Ini yang perlu diaudit |

IB = B2 dengan dua perubahan:
- vector cue `e_c·t` (21-d) diganti dengan **code Ising6 per cue**;
- komponen sense diganti dengan **selector spin** `h ∈ {±1}`.

Bentuk modelnya:
- `score(c | w, h) = b_c + logsumexp_u [log q_c(u) + (a_w + h κ_w)·u]`;
- `p(c | w, h) = softmax_c(score)`, dinormalkan secara klasik atas V cue;
- tenaga per blok leaf: `E_j = −(a + hκ)·u − L_c(u)`.

**Keputusan IB R3** (run `c40657b86c924543b02c814518d4d7d6`, data sintetik `949e3308…` yang sama dengan B):

| Ukuran | IB2 | B2 | Oracle / perlu |
|---|---|---|---|
| AUC_bal 50:50 | .62–.66 | .81–.83 | perlu ≥ .747 (oracle .99) |
| CE IB1 − IB2 (dua-sense) | −.004 hingga −.009 | — | perlu > 0 |
| CE IB2 − B2 | +.22 hingga +.24 | — | — |
| CE B1m − IB2 (B1m = K=1 klasik, d = 17) | −.09 hingga −.10 | — | — |
| AUC_bal 90:10 | .94 | .975 | — |
| AUC_bb 90:10 | .84–.89 | .87–.91 | — |
| Penggunaan komponen dominan 50:50 | .71–.80 | — | sebenar .5 |
| ‖κ‖ | 2–4 | — | — |

- CE IB1 − IB2 negatif bermaksud selector tidak membantu ramalan.
- CE B1m − IB2 negatif bermaksud K=1 klasik meramal lebih baik daripada IB2.
- Pada 90:10, IB2 hampir setara B2.

**Amaran sebelum run.** Ujian asap pada generator seed 1 sudah menunjukkan IB2 .535 berbanding B2 .71. Spec tidak diubah kerana itu dikira tuning.

## Fail yang perlu dibaca

**Spec dan keputusan**
- `notes/SENSE_MECHANISM_GATE_PROTOCOL.md`: **Pindaan 10** (spec IB beku, commit `b5155ac`) dan Pindaan 9 (spec B)
- `notes/ISING_B_RESULTS.md`: R1–R3 IB
- `notes/SENSE_B_RESULTS.md`: R1–R4 B
- `notes/DUF_RESULTS.md` dan `notes/DUF_CRITIC.md`: konteks center-code bottleneck
- `notes/ISING_B_CRITIC.md`: critic Claude. **Mungkin masih ditulis**; jika ada, kritik juga dapatannya
- `notes/RESEARCH_SUPPORT_PLAN.md` §5, §7.9–7.11

**Kod**
- `word_energy/ising_selector_b.py`: model IB, termasuk `scores` yang menggunakan exp-matmul dengan anjakan max
- `word_energy/sense_mixture_b.py`: model B
- `word_energy/star_posterior.py` (`states`, `pair_products`, `unary_logits`) dan `word_energy/spin_capacity_lexical.py` (`initial`)
- `scripts/run_ising_b.py`: trainer dan gate R3 IB
- `scripts/run_sense_b.py` dan `scripts/build_sense_b_synthetic.py`
- `tests/test_ising_selector_b.py`: 7 ujian fixture, semuanya lulus

**Lean** (Lean 4.36.0, Mathlib `fc4f59e5`; `cd theory && lake env lean <fail>`)
- `theory/IsingSelectorB.lean`: IB-L1–L3. IB-L2 menyatakan marginal selector star Ising = posterior campuran
- `theory/SenseMixtureB.lean`: B-L4a–c

**MLflow** (SQLite tempatan, eksperimen `word-energy-sense-mechanism-gate`)

| Run | Id |
|---|---|
| Gate R3 IB | `c40657b86c924543b02c814518d4d7d6` |
| Checkpoint IB | `ising-b-r3-{IB2,IB1,B1m}-seed{17,29,43}` |
| Gate R3 B | `0774e3697d4a42f1ac55493b0ea89823` |
| Checkpoint B | `sense-b-r3-B2-seed*` |
| Data sintetik (ada `true_prev` / `true_dist`) | `949e330871cf411db861e4129bcc2eb3` |

## Soalan audit

1. **Bug atau ketidakpadanan.**
   - Adakah kod IB sepadan dengan Pindaan 10? Semak tanda tenaga, orientasi `z = 0 ↔ h = +1`, prior `[π, 0]`, penormalan, mask pad, dan exp-matmul `scores`. Exp-matmul ini selamat daripada underflow pada checkpoint terlatih?
   - Ada perbezaan pelaksanaan yang tidak diisytiharkan? Contohnya `b_c = 0` pada init, kerana `initial()` tiada bias.
2. **Pengoptimuman.**
   - Adakah `tanh` pada `biases`/`internal` code cue tepu?
   - Adakah lr .01, 6000 update dan init `κ = .01` sesuai?
   - Adakah lengkung loss sudah mendatar?
   - Mengapa ‖κ‖ besar (≈ 4) pada perkataan satu-sense, sedangkan CE tidak membaik?
3. **Kapasiti, iaitu soalan utama.**
   - Ciri cue ialah tenaga bebas `F_c(t) = logsumexp_u[log q_c(u) + t·u]` dengan `t = a ± κ ∈ ℝ⁶`. Apakah sekatan keluarga `p(c | h) ∝ exp(b_c + F_c(t_h))` berbanding `exp(b_c + e_c·t_h)` dengan `e_c ∈ ℝ²¹`?
     - Contohnya, F_c ialah fungsi cembung, dan Lipschitz-1 dalam norma ℓ∞ terhadap t kerana |u_i| = 1.
     - Contoh lain: dua cue dengan code yang sama tidak boleh dipisahkan oleh h.
   - Berapa banyak dimensi berkesan yang dipunyai oleh "embedding" Ising6 ini?
4. **Kebocoran pada peringkat mana?**
   - (a) Emisi cue, iaitu code Ising6 (kebocoran maklumat sense ke dalam code yang sempit);
   - (b) selector spin itu sendiri;
   - (c) penormalan klasik atas V;
   - (d) objektif leave-one-out;
   - (e) pengukuran.

   IB-L2 mengatakan bahawa jika emisinya ekspresif, selector setara dengan komponen B. Adakah ini tafsiran yang betul?
5. **Bacaan hipotesis.** Adakah kegagalan R3 menolak "spin selector Ising boleh membawa pemboleh ubah sense", atau hanya "emisi code Ising6 ini tidak mencukupi"? Apakah hipotesis bersaing terkecil, dan apakah ujian yang membezakannya?
6. **Reka bentuk seterusnya.** Cadangkan satu pindaan pradaftar yang paling kecil dan setia kepada laluan THRML. Contoh:
   - lebih banyak spin per code cue (D = 8 / 10);
   - beberapa blok leaf per cue;
   - code cue dengan medan per-cue sahaja (tiada `tanh`);
   - hibrid: emisi klasik `e·t` tetapi posterior selector disampel oleh THRML.

   Nyatakan apa yang hilang dari segi keserasian hardware bagi setiap pilihan, dan kos spin tambahannya.

## Kekangan

- Jangan buka SemCor, termasuk 70 fail outer-reserved, dan jangan sentuh holdout.
- Jangan tune pada data penilaian, dan jangan ubah spec beku.
- Tiada cloud atau hardware.
- Diagnostik post hoc dibenarkan, contohnya fit emisi terus kepada `true_dist` generator, tetapi mesti dilabel post hoc dan tidak boleh mengubah verdict R3.
- Jika kau menyemak claim matematik, gunakan Lean 4 pada claim yang tepat (pola dalam `theory/IsingSelectorB.lean`; `Finset.sum_div` dan `deriv` tidak tersedia) dan laporkan arahan serta `#print axioms`.

Tulis laporan dalam Bahasa Melayu dengan istilah teknikal Inggeris ke `notes/ASTRA_ISING_B_AUDIT.md`. Tag setiap dakwaan sebagai [Ukur], [Lean] atau [Inferens], dan tamatkan dengan satu tindakan seterusnya yang terhad.
