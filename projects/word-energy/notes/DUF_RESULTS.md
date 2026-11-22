# Pindaan 8 (Du-f, α = 1): keputusan A1 dan A2

22 November 2026. Langkah 4 dalam [RESEARCH_SUPPORT_PLAN.md](RESEARCH_SUPPORT_PLAN.md) §7.4.

- **Spec:** dibekukan dalam `8bc097f` sebelum latihan ([protokol Pindaan 8](SENSE_MECHANISM_GATE_PROTOCOL.md)).
- **Persekitaran:** semuanya simulasi CPU klasik, dengan enumerasi tepat 64 state. Tiada THRML, Torx atau hardware.
- **Data:** SemCor dan holdout tidak dibaca.

| Run | Id |
|---|---|
| Data pseudoword (pw3b) | `f65d6702dc5e44618f3780a704514fc6` |
| A1 | `62d3841b48694ccebf68964f7f18e4da` |
| A2 | `8815aebebbff491daf5d2a1578350bd7` |
| Keputusan | `29a302b6ef6c48f6aaea46ce96781e86` |

## A1: ramalan kekerapan (Stage 2, GATE) — `F_pass = true`

| Ukuran | Du (α .25) | Du-f (α 1) | V1u | V1u-f |
|---|---|---|---|---|
| Cerun bias vs log count TRAIN (seed 17/29/43) | .771 / .768 / .680 | **−.001 / .002 / −.001** | .86 / .85 / .82 | .10 / .09 / .09 |
| W GATE | .015 [.010, .020] | **.090 [.082, .097]** | .349 | .341 |
| `L_real − L_uni` GATE | +.010 | **−.094** | −.285 | −.302 |
| W kuintil Q1 → Q5 (seed 17) | −.056 … +.030 | **+.054 … +.075** (semua positif) | | |

- **Kontras Du-f − Du:** W = **+.075 [.068, .081]**; `L_real` = −.104 [−.111, −.098].
- **Kontras V1u-f − V1u:** W = −.008 [−.013, −.003].
- **Gate Pindaan 7 (deskriptif, bukan ukuran sense):** Du-f mempunyai G1 ≈ .04 dan `S_native` ≈ .01. λ akhir ≈ 2.3–2.5, berbanding 3.5–3.8 bagi Du.

**[Ukur + Lean L1]** P1 lulus dalam 3/3 seed, dan cerun ≈ 0 tepat seperti ramalan `1 − α`. P2 juga lulus.

**[Inferens]** Frequency hijack menerangkan sebahagian besar kegagalan Du menggunakan konteks. Apabila prior menanggung kekerapan, gain konteks naik enam kali ganda dan perkataan jarang tidak lagi dirugikan. Du-f masih kira-kira ¼ gain model vector.

## A2: pseudoword V3b (pw3b, 3 seed) — `S_pass = true`, tetapi lemah

Nilai ialah AUC makro, dengan had bawah 95% bagi (AUC − null) dalam kurungan. **Tebal** = sel dalam skop (V3b + V2b).

| Kumpulan | Jenis | Kawalan K=2 | Du | Du-f | Du-f − Du | Du-f − K=2 |
|---|---|---|---|---|---|---|
| 50:50 (15) | **bal** | .594 (+.055) | .509 (−.003) | **.515 (+.004)** | +.006 [−.004, .017] | **−.079 [−.124, −.041]** |
| | **aa** | .592 (+.048) | .504 | .515 (−.002) | +.011 [.000, .023] | −.077 |
| | **bb** | .573 (+.023) | .509 | .530 (+.006) | +.022 [−.001, .045] | −.042 [−.098, .020] |
| 70:30 (14) | **bal** | .569 (+.012) | .519 (+.005) | .533 (+.012) | +.014 [−.006, .035] | −.036 [−.081, .001] |
| | **bb** | .598 (+.050) | .501 | .514 (.000) | +.013 | −.084 [−.136, −.033] |
| 90:10 (15) | **bb** | .580 (+.054) | .499 | .509 (−.001) | +.010 | −.071 [−.107, −.039] |
| | bal (deskriptif) | .507 | .517 (+.005) | .523 (+.010) | +.006 | +.016 |
| Kawalan p = .5 / .7 / .9 | bal | .520 / .514 / .474 | .514 / .499 / .489 | .500 / .508 / .495 | | |

**Ramalan beku:**

| Ramalan | Keputusan |
|---|---|
| `S_primary` (had bawah Du-f `bal` 50:50 − null > 0) | **lulus**, tetapi hanya pada +.004 |
| `S_skew`: 70:30 `bal` | lulus |
| `S_skew`: 70:30 `bb` | **gagal** |
| `S_skew`: 90:10 `bb` | **gagal** |
| `S_vs_Du` | **gagal**: Du-f tidak terbukti lebih baik daripada Du |
| g = 0 | lulus |

**Verdict mekanikal:** `hijack_cause_and_sense_signal`.

**[Inferens, menunggu critic]** Label verdict itu terlalu kuat berbanding bukti:
- Pada ujian utama 50:50 `bal`, AUC Du-f .515 mewakili kira-kira **16%** lebihan AUC K=2 di atas null masing-masing. Du-f turut melepasi null pada 50:50 `bb` dan 70:30 `bal`.
- Anggaran titik Du-f lebih rendah daripada K=2 dalam kesemua enam sel skop. Selang 95% bagi beza berpasangan merangkumi sifar pada **50:50 `bb` dan 70:30 `bal`**. [Ulasan akhir Astra](ASTRA_STEP3_REVIEW.md#ulasan-akhir-a2-selepas-keenam-enam-fit-selesai)
- Ia tidak mengesan pemisahan minoriti pada 70:30 dan 90:10.
- Prior penuh tidak terbukti memperbaiki pemisahan berbanding Du.
- Bacaan paling jujur: masalah kekerapan selesai, tetapi star posterior Ising6 hampir tidak memisahkan asal pada skala ini. Ini lebih dekat kepada cabang `hijack_removed_no_sense_signal`, iaitu pindah ke B.
- Kegagalan ramalan pradaftar (`S_vs_Du`, `S_skew`) mencetuskan checkpoint critic (AGENT.md).

**Had:**
- 200k window latihan, manakala kawalan K=2 menggunakan PPMI-SVD daripada **seluruh** PW-TRAIN (Astra §4).
- Kawalan K=2 dalam evaluator berkongsi aliran RNG dengan pensampelan pasangan berlabel (Astra §3). Ini tidak menyentuh checkpoint Ising.
- PW-EVAL dan GATE ialah data pembangunan.

## Tafsiran disemak selepas critic (run `079b5c0bd1744fc6abe3e1793f66312c`)

Butiran penuh dalam [DUF_CRITIC.md](DUF_CRITIC.md). Audit RNG Astra direkod dalam run berasingan `83f88ef8104b4f73854fecb27a21e5c3`. Verdict beku (`29a302b6…`) dan protokol **tidak diubah**. Bahagian ini ialah tafsiran yang disemak, bukan verdict baharu.

**[Ukur]**
- **F disahkan pada skor center:** cerun ≈ 0 dan ΔW = +.075.
- **Isyarat sense star posterior wujud, tetapi kecil secara praktikal:**
  - Du-f − null = +.015 [+.004, +.025];
  - Du-f − Du = +.006 [−.004, +.017];
  - Du-f − K=2 (RNG bebas label) = **−.086 [−.131, −.043]**.
- **Bukan artifak ukuran.** Isyarat tetap lemah apabila setiap penjelasan alternatif diuji:
  - **RNG:** K=2 berubah .594 → .600 sahaja.
  - **Exposure:** K=2 yang dipadankan pada subsampel 200k masih mencapai .586.
  - **Readout:** bacaan 2-arah, cosine min spin dan PC1 semuanya ≤ .53. Medan mesej tanpa code center mencapai .547, masih di bawah K=2.
- **Posterior Du-f hampir sama dengan code center:**
  - median TV ke code center ialah .036, berbanding .171 bagi Du;
  - kebarangkalian state teratas ialah .86.
  - Jadi Du-f **kurang** sensitif konteks dalam posterior berbanding Du, walaupun W naik.

**[Lean]** [DufCritic.lean](../theory/DufCritic.lean) mengandungi 4 teorem (D1–D4). Ia lulus dengan exit 0, tiada `sorry`, dan hanya axiom standard.
- Posterior center tidak berubah apabila pemalar per-center ditambah. Maksudnya, prior α·log count tidak boleh secara langsung mencipta atau menghapus variasi posterior. Ia hanya berkesan melalui latihan.
- Coarse-graining tidak boleh menambah jarak L1.

**[Inferens]**
- Frequency hijack menerangkan kegagalan *skor* Du, tetapi bukan kerataan *posterior* Du.
- Hipotesis bersaing terkecil ialah **center-code bottleneck**. Medan per-dimensi h = g/k ≈ .1–.2 terlalu lemah untuk menggerakkan code center yang tajam.
- Kedua-dua cabang beku membawa kepada B. **Tindakan:** B pada fixture yang sama, tanpa lelaran Du lanjut.
- Kawalan K=2 untuk B mesti menggunakan RNG per-target yang bebas label, serta varian yang dipadankan dari segi exposure.
- Pradaftar B ialah keputusan pengguna yang berasingan.
