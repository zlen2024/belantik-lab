# R1 dan R4a: bukti Lean dan audit pengukuran checkpoint sedia ada

22 November 2026. Ini langkah 1–2 dalam [RESEARCH_SUPPORT_PLAN.md](RESEARCH_SUPPORT_PLAN.md) §7.4, dan **tiada latihan baharu** dijalankan.

- Spesifikasi dibekukan dalam commit `44a9f7f` sebelum audit dijalankan.
- Run MLflow: `r4a-measurement-audit` (`7c19a1a92eba4efe9502d8e63fa39c26`).
- Skrip: [audit_sense_gate_measurement.py](../scripts/audit_sense_gate_measurement.py).
- SemCor tidak dibaca. Semuanya simulasi CPU klasik (enumerasi tepat 64 state). Tiada THRML, Torx atau hardware.

## 1. R1: claim Lean L1 dan L2

**Fail:** [SenseGateObjectiveAudit.lean](../theory/SenseGateObjectiveAudit.lean).
- **Arahan:** `lake env lean SenseGateObjectiveAudit.lean` menghasilkan exit 0.
- **Persekitaran:** Lean 4.36.0 (commit `611c117`), Mathlib `fc4f59e5`.
- **Semakan:** 8 teorem, tiada `sorry`. `#print axioms` bagi semua 8 hanya memberi `propext`, `Classical.choice` dan `Quot.sound`.

| Teorem | Kandungan |
|---|---|
| `gibbs`, `gibbs_strict` | `Σ p log q ≤ Σ p log p` bagi q positif ternormal. Ketaksamaan ketat jika q ≠ p pada titik dengan jisim p positif |
| `optimal_score_form` | Softmax yang mencapai had entropi memenuhi `s(w) = log p(w) + log Z` (dengan p berliputan penuh) |
| `softmax_log_add` | Sebaliknya, skor `log p + b` memberi softmax = p |
| `frequency_share` | Jika `α log u + f = log(exp(pmi)·u) + c`, maka `f = pmi + (1−α) log u + c` |
| `two_sense_same_ge_half`, `..._eq_half_iff` | `p² + (1−p)² ≥ ½`, dengan kesamaan hanya pada p = ½ |
| `median_le_of_majority` | Jika lebih separuh nilai ≤ ε, setiap titik setengah-atas (termasuk median) ≤ ε |

**Skop.** Lean menyemak **skor bebas** dan ketaksamaan terhingga sahaja. Ia tidak meliputi:
- kapasiti keluarga Ising6;
- dinamik Adam;
- langkah kebarangkalian pensampelan pasangan G2;
- data.

## 2. R4a: audit Du dan V1u (seed 17/29/43)

**Takrif ringkas:**
- `L_uni` ialah unigram add-one daripada center TRAIN sahaja. Nilainya 5.827 pada TRAIN dan **5.849 pada GATE**.
- `W = L_avg − L_real` ialah gain khusus-window.
- `P = L_swap − L_real` ialah kos menggantikan set cue dengan set daripada center lain dalam strata k × decile kekerapan. Liputannya 100%.
- Prior model ialah 0.25·log(count pool + 1). Count pool termasuk window GATE, jadi ada kebocoran yang dilaporkan tetapi tidak diubah.

**Semakan reproduksi.** Nilai TRAIN Du sepadan dengan critic 2:
- `L_real` 5.810 / 5.816 / 5.801;
- `L_avg` 5.851 / 5.858 / 5.850;
- `W` .041 / .042 / .049.

### 2.1 Per seed (nats per window)

| Model:seed | TRAIN W | GATE W | GATE P | GATE `L_real − L_uni` | Cerun bias vs log count TRAIN (r) |
|---|---:|---:|---:|---:|---:|
| Du:17 | .041 | .013 | .089 | +.013 | .771 (.913) |
| Du:29 | .042 | .011 | .104 | +.019 | .768 (.898) |
| Du:43 | .049 | .021 | .089 | −.003 | .680 (.929) |
| V1u:17 | .709 | .357 | .800 | −.282 | .858 (.857) |
| V1u:29 | .694 | .345 | .786 | −.277 | .852 (.860) |
| V1u:43 | .675 | .344 | .744 | −.294 | .816 (.858) |

### 2.2 Bootstrap artikel GATE

540 artikel, 1,000 replikasi, dengan tiga seed dipuratakan dalam setiap replikasi.

| Kuantiti | Du | V1u |
|---|---|---|
| W | .015 [.010, .020] | .349 [.325, .377] |
| P | .094 [.088, .100] | .777 [.748, .807] |
| `L_real − L_uni` | **+.010 [.005, .015]** | −.285 [−.307, −.264] |

### 2.3 W GATE mengikut kuintil kekerapan TRAIN center (jarang → kerap)

| Model:seed | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---:|---:|---:|---:|---:|
| Du:17 | −.056 | −.050 | −.050 | −.024 | +.030 |
| Du:29 | −.092 | −.087 | −.054 | −.016 | +.032 |
| Du:43 | −.056 | −.059 | −.029 | −.006 | +.038 |
| V1u:17 | .668 | .716 | .798 | .863 | .214 |
| V1u:29 | .598 | .725 | .755 | .854 | .206 |
| V1u:43 | .620 | .720 | .769 | .805 | .209 |

## 3. Tafsiran

**[Ukur] Alat ukur berfungsi.**
- Nilai TRAIN critic 2 direproduksi tepat.
- Pertukaran cue meliputi semua window.
- Pengukuran null dan pecahan gain stabil merentas seed.

**[Ukur + Lean] Frequency hijack kini mempunyai sokongan teori yang tepat.**
- Cerun bias Du ialah .68–.77 (Pearson .90–.93).
- Ramalan L1 bagi skor bebas pada α = .25 ialah `1 − α = .75`.
- **[Inferens]** Padanan ini konsisten dengan model yang hampir mencapai pecahan kekerapan optimum. Ia bukan bukti bahawa Du mencapai optimum bebas.
- Cerun V1u (.82–.86) lebih tinggi. Sebabnya belum diketahui [?].

**[Ukur] Pada window GATE yang tidak dilatih, Du tidak mengatasi unigram TRAIN-sahaja.**
- `L_real − L_uni` = +.010 [.005, .015]: Du **lebih teruk** sedikit.
- W GATE = .015, berbanding .04 pada TRAIN.
- V1u pula .285 nats lebih baik daripada unigram.

**[Ukur] Penemuan baharu: medan khusus-window Du merugikan perkataan jarang pada GATE.**
- W negatif bagi kuintil Q1–Q3, dan positif hanya bagi Q5.
- **[Inferens]** Ini menunjukkan overfitting medan konteks bagi perkataan jarang, atau anggaran code yang lemah bagi perkataan dengan sedikit window.
- V1u tidak menunjukkan corak ini. Gainnya positif dalam semua kuintil dan paling rendah bagi Q5.

**[Ukur] P > W bagi Du (.094 berbanding .015).**
- Menukar cue kepada cue center lain lebih merugikan daripada memakai medan purata.
- **[Inferens]** Du memang bergantung pada padanan cue–center, tetapi kebergantungan itu hampir tidak menambah nilai berbanding medan purata.
- Sebab itu **G2 tidak boleh menggantikan W dan P** sebagai ukuran kegunaan konteks.

**Had.**
- Checkpoint sedia ada sahaja.
- GATE ialah data pembangunan yang sudah dipakai berulang kali.
- Prior bocor daripada count pool.
- Pertukaran cue tidak dipadankan mengikut artikel.
- Bootstrap mengukur variasi artikel dalam pool fit dengan tiga seed tetap.

## 4. Implikasi untuk A (Du-f), sebelum pradaftar

1. **Ramalan cerun.** Pada α = 1, cerun bias medan purata terhadap log count TRAIN dijangka ≈ 0 (L1).
   - Rujukan semasa: .68–.77.
   - Jika cerun kekal tinggi, semak pengoptimuman sebelum mentafsir W.
2. **Analisis utama A pada GATE**, kerana W TRAIN terlalu optimistik (.04 berbanding .015 untuk Du, .70 berbanding .35 untuk V1u). Bandingkan dengan `L_uni` TRAIN-sahaja dan V1u(α = 1).
3. **Laporkan W mengikut kuintil kekerapan.** Ramalan tambahan: jika masalah perkataan jarang ialah overfitting kapasiti, ia tidak hilang dengan prior penuh.
4. **Kebocoran prior.** Prior Du-f perlu dipadankan dengan Du (count pool) untuk kontras satu pemboleh ubah (Astra §3). Varian TRAIN-sahaja dilaporkan sebagai analisis kedua.
