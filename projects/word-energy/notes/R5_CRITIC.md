# R5 critic (Pindaan 23): `sampler_not_converged` — mixing atau artifact?

Critic: Opus (focused research critic, AGENT.md "Critic checkpoint"). Tarikh: 29 November 2026.
Dinilai: spec `e64a41f`, kod `1760fa6`, results `397235a`, MLflow `r5-thrml-fixture` = `f6e81d0540a34da8a85b07b1ae34d09c`.
Diagnostik **POST HOC** (bukan run berdaftar): MLflow `r5-critic-diagnostics` = `fb1e29e60cbc4da590f529cd3fcaa614`
(tag `posthoc=true`, `execution_tier=thrml_simulator`, `device_class=cpu_gpu_simulator`, THRML 0.1.4; artifact
`r5_critic_diag.json`, `source_snapshot/r5_critic_diag.py`, `lean/R5Critic.lean`). CPU tempatan, 308 s.
Data: mainan (IB2 init 2026, V = 12) dan slice sintetik P21 sahaja. Tiada SemCor, PW, holdout atau GATE dibaca.
Verdict beku **tidak diubah**.

Label: **[Ukur]** = diukur dalam run ini atau run asal; **[Lean]** = disemak Lean; **[Inferens]** = tafsiran critic.

## Ringkasan

- **Kegagalan mainan ialah sifat matematik sebenar bagi jadual block Gibbs beku, bukan artifact kod.** Autokorelasi
  tepat bagi h di bawah operator sweep yang tepat meramalkan ESS beku 0.05–36 bagi window mainan. Gate memerlukan
  ESS ≥ 400, jadi gate ini **tidak boleh dicapai secara matematik** dengan bajet 5,000 sweep. [Ukur]
- Ramalan tepat itu sepadan dengan THRML pada 4 ujian bebas: kadar flip, ESS realistik, ESS dos-respons dan run
  panjang (ESS 138 diukur lawan 134 diramal). [Ukur]
- Pemacu utamanya ialah **κ (gandingan h–daun)**. Medan daun dan gandingan dalam-daun bukan pemacunya, jadi tafsiran
  awal dalam `ISING_B_RESULTS.md` perlu diperbetulkan sedikit. [Ukur/Inferens]

## 1. Kritik eksperimen dan pengukuran

### 1.1 Semakan kod [Ukur, baca kod dan sumber THRML]

- **Pewarnaan dan urutan blok:**
  - `coloring(k)` memberi `[{h}, {u_{·,0}}, …, {u_{·,5}}]`, dan `valid_coloring` lulus untuk k = 1..4 (ujian).
  - `IsingSamplingProgram(model, blocks, [])` menjadikan setiap `Block` satu superblock. `_run_blocks` mengemas kini
    superblock mengikut susunan spec, jadi ini systematic-scan block Gibbs dengan h dikemas kini dahulu. Ini sama
    dengan spec R5.3.
- **Bacaan h:**
  - `sample_states(..., [blocks[0]])` memulangkan senarai dengan satu array `(n_samples, 1)` bagi setiap chain.
    Di bawah `vmap`, bentuknya menjadi `(C, n_samples, 1)`.
  - `out[..., 0]` → `(C, n_samples)`; bool `True` = +1 → 1.0. Ini betul.
  - Bukti tidak langsung: slice realistik dan kawalan dos s = .25 sepadan dengan brute force (|z| ≤ 1.4 dan .37).
    Jika h terbalik atau tersalah indeks, kedua-duanya akan gagal.
- **`hinton_init`:**
  - Ia mencabut setiap nod dengan `P(s=+1) = σ(β b_i)`. Bagi spin ±1 tanpa gandingan, nilai yang tepat ialah
    `σ(2β b_i)`. Jadi init ini *bukan* marginal yang tepat.
  - Ini hanya menjejaskan keadaan awal, bukan taburan stationary. Ia **bukan** punca kegagalan, tetapi kesan
    sampingannya ialah dalam chain yang terkunci, r̂ menjadi "nisbah chain yang jatuh ke mod +1 semasa transient
    awal", bukan anggaran posterior. [Ukur/Inferens]
- **`chain_stats`:**
  - **R-hat:** formula split-R-hat klasik. R-hat = ∞ apabila W = 0 dan B > 0. Ini betul secara definisi: setiap
    separuh-chain malar, tetapi chain tidak bersetuju. Rerun mengesahkan **32/32 chain tidak pernah flip h** dalam
    window mainan 3–5. [Ukur]
  - **ESS:** batch-means, dengan chain sebagai batch: `var·C/var(min chain)`.
    - Apabila chain terkunci, ESS ≈ C − 1 = 31. Ini ialah **lantai formula**, bukan ESS sebenar: ESS tepat yang
      diramal ialah 0.05–1.4 bagi k = 3.
    - Jadi ESS diukur 31–73 sebenarnya **melebih-lebihkan** kualiti chain. Ia tidak menjejaskan verdict (gagal juga),
      tetapi z = 2.0–2.7 dalam jadual mainan **tidak bermakna** sebagai ujian kesetaraan.
- **Kawalan negatif tanpa Δ (mainan):** r̂ tanpa Δ hampir sama dengan r̂ dengan Δ (contoh .469 lawan .375), kerana
  kedua-duanya terkunci. Kawalan itu tidak informatif pada mainan; hanya beza tepat (.08–.29) yang sah. [Ukur/Inferens]

### 1.2 Autokorelasi tepat di bawah jadual THRML (D2) [Ukur]

**Kaedah:**
- Operator sweep `K f = P₀ P₁ … P₆ f` dibina tepat atas semua 2^(1+6k) keadaan. P_B ialah jangkaan bersyarat
  heat-bath bagi blok B, dan blok 0 dikemas kini dahulu.
- Operator ini digunakan berulang kali pada f = h. Hasilnya ρ(t) yang tepat, kebarangkalian flip setiap sweep, τ_int
  dan ESS stationary yang diramal = 32·2000/τ_sampel.
- Bagi k = 3 mainan, ekor dianggar secara geometri (λ dianggar daripada ρ pada sweep 750–1500).
- **Semakan kewarasan:**
  - J = 0 memberi ρ₁ = 6e-17.
  - Pada graf 7-spin ujian, ρ₁ tepat .298 lawan simulasi numpy Gibbs bebas .296 (2e5 sweep), dan flip .3505 lawan .3517.

| Set | Window (k) | Σ\|κ_w\| | max\|κ\| | max\|medan daun\| | max\|J dalam\| | p_flip/sweep tepat | τ_int (sweep) | ESS beku diramal | ESS diukur (asal; rerun) | Chain tak pernah flip (rerun) |
|---|---|---|---|---|---|---|---|---|---|---|
| mainan | 0 (2) | 6.31 | 3.17 | .34 | .42 | 2.8e-4 | 3,525 | 36 | 73; 58 | 11/32 |
| mainan | 1 (2) | 7.34 | 2.85 | .57 | .57 | 4.1e-5 | 23,872 | 5.4 | 34; 33 | 30/32 |
| mainan | 2 (2) | 6.57 | 2.60 | .29 | .42 | 7.8e-5 | 12,111 | 10.6 | 36; 39 | 22/32 |
| mainan | 0 (3) | 6.31 | 3.17 | .55 | .48 | 7.6e-6 | ~8.9e4 | 1.4 | 32; 31 | 32/32 |
| mainan | 1 (3) | 7.34 | 2.85 | .73 | .34 | 1.9e-7 | ~2.8e6 | .05 | 31; 31 | 32/32 |
| mainan | 2 (3) | 6.57 | 2.60 | .50 | .48 | 6.1e-7 | ~1.6e6 | .08 | 31; 31 | 32/32 |
| realistik | c10 (3) .0013 | 4.68 | 1.39 | 3.54 | 1.72 | 1.7e-3 | 6.5 | 18,003 | 24,166 | — |
| realistik | c10 (3) .0668 | 4.68 | 1.39 | 3.78 | 1.70 | 2.2e-2 | 10.6 | 11,957 | 17,284 | — |
| realistik | c10 (3) .7788 | 4.68 | 1.39 | 4.08 | 1.82 | 1.1e-2 | 60.8 | 2,106 | 1,492 | — |
| realistik | c10 (4) | 4.68 | 1.39 | 3.91 | 1.90 | (2^25 keadaan; tidak dikira) | — | — | 13,530 | — |

Window k = 4 realistik tidak dikira secara tepat: ruang 2^25 keadaan di luar bajet. Ia lulus gate secara empirik sahaja.

**Bacaan:**
- **Ramalan tepat sepadan dengan THRML pada tertib magnitud** dalam semua window. [Ukur]
  - Kadar flip THRML setiap sampel (2 sweep) ialah 4.5e-4, 3.1e-5 dan 1.7e-4 bagi mainan 0–2 (k = 2).
  - Nilai tepat ≈ 2·p_flip ialah 5.6e-4, 8.3e-5 dan 1.6e-4. Kiraan flip mainan 1 kecil (2 chain), jadi ralatnya besar.
- **Pemacunya κ, bukan medan daun atau gandingan dalam-daun.** [Ukur]
  - Medan daun dan J dalam-daun slice realistik ~5× **lebih kuat** daripada mainan, tetapi realistik bercampur.
  - Yang berbeza ialah κ: Σ|κ| 6.3–7.3 dan max 2.6–3.2 dalam mainan, lawan 4.68 dan 1.39 dalam realistik.
  - Bahagian "medan daun 2.5 tanh, J dalam-daun 2 tanh" dalam tafsiran awal mesti dibuang; hanya κ yang menjadi pemacu.
- **Realistik bercampur bukan semata-mata kerana posteriornya ekstrem.** Window .7788 (tidak ekstrem) mempunyai
  τ = 61 sweep dan ESS 2,106 (diramal) / 1,492 (diukur). Sebabnya ialah κ yang lebih lemah. [Ukur]
  - Posterior ekstrem (.0013) memang menjadikan sampling "mudah". τ_int bagi window itu hanya 6.5 sweep, jadi gate
    itu lemah sebagai ujian. Namun window .7788 sudah memberi satu ujian realistik yang tidak remeh. [Inferens]

### 1.3 Dos-respons dan run panjang (D4, D5) [Ukur]

Kawalan sampler sahaja: κ diskala, jadi ini model berbeza, dan setiap satu dibanding dengan brute force graf yang sama.

**Mainan window 4 (k = 3) dengan κ × s:**

| s | r brute | r̂ THRML | z | R-hat | ESS diukur | ESS diramal tepat | Chain tak flip |
|---|---|---|---|---|---|---|---|
| .25 | .3343 | .3357 | .37 | 1.002 | 16,073 | 12,276 | 0/32 |
| .5 | .2704 | .2722 | .08 | 1.096 | 353 | 369 | 0/32 |
| 1 (beku) | .1552 | .500 (rerun) | — | ∞ | 31 | .05 | 32/32 |

**Run panjang, mainan window 1 (k = 2):**
- 101,000 sweep/chain (20× bajet beku).
- R-hat 1.22 dan ESS **138**. Ramalan tepat ialah 32·100,000/23,872 ≈ **134**.
- z = −2.35 dan 2/32 chain masih tidak pernah flip.

**Kesimpulan [Inferens kuat]:**
- Kod THRML, pemetaan dan statistik berkelakuan **betul-betul** seperti yang diramal oleh matematik rantai Markov
  bagi jadual ini.
- Tiada tanda artifact pelaksanaan.
- `sampler_not_converged` ialah keputusan sebenar: systematic-scan block Gibbs pada graf bintang dengan κ kuat
  mempunyai halangan antara dua mod (h = ±1, dengan daun yang sejajar), dan masa relaksasinya meningkat secara
  eksponen dengan k·Σ|κ|.

## 2. Kritik hipotesis

**Hipotesis:** "IB2 boleh dipetakan dengan setia ke THRML."

1. **Pemetaan (graf dan tenaga) tidak disangkal; ia disokong.** [Ukur]
   - M0: brute force lawan formula ≤ 8e-16, dan tenaga THRML berbeza 0.
   - Dengan dos κ yang cukup lemah, THRML sepadan dengan exact.
2. **Kesetiaan *sampling* dengan program block Gibbs naif dan bajet beku tidak diuji dalam regim κ kuat; ia
   ditunjukkan tidak boleh dicapai.** Ini bukan sangkalan pemetaan. [Inferens]
   - Ramalan yang gagal ialah "5,000 sweep dan 32 chain memberi ESS ≥ 400 bagi semua window".
   - Bagi κ ~ 1.5·N(0,1), ramalan itu salah secara matematik (ESS tepat < 1 bagi k = 3).
3. **Hipotesis bersaing terkecil:**
   - **H_mix:** kegagalan dijelaskan sepenuhnya oleh jurang spektrum jadual block Gibbs. Mana-mana sampler yang betul
     dengan jadual yang sama gagal dengan cara yang sama.
   - **H_bug:** kegagalan berpunca daripada ralat dalam kod THRML atau skrip.
   - Bukti D2–D5 menyokong H_mix: empat ramalan kuantitatif bebas sepadan. H_bug tidak menjelaskan mengapa ESS
     sepadan dengan 134 dan 369 lawan 138 dan 353. [Inferens]
4. **Bukti yang akan mengubah kesimpulan:**
   - Jika langkah tambahan yang membetulkan mixing (contohnya parallel tempering antara replika dengan κ atau β diskala,
     dengan swap Metropolis) masih memberi |z| > 4 lawan brute force selepas R-hat ≤ 1.05, ini akan menunjukkan
     masalah selain mixing.
   - Jika ia sepadan, kesetiaan sampling untuk regim κ kuat disokong, *dengan* kos tambahan program.
5. **Makna berkaitan perkakasan (tanpa dakwaan hardware):** [Inferens]
   - Perkakasan block Gibbs melaksanakan operator heat-bath yang sama. Jadi masa relaksasi yang diramal di sini ialah
     sifat **program**, bukan sifat simulator. Jika program yang sama dilaksanakan dengan setia, isu yang sama dijangka.
   - Dalam IB2, h ialah satu spin yang mengawal 6k daun. Apabila k·Σ|κ| besar, keyakinan h meningkat bersama kadar flip
     yang jatuh secara eksponen.
     - Lean: `flip_from_plus_le` memberi kebarangkalian flip ≤ e^{−2x}.
     - Lean: `no_flip_lower_bound` memberi P(tiada flip dalam n sweep) ≥ 1 − nε.
   - Regim yang paling diingini secara semantik, iaitu selector yang yakin, ialah regim yang paling sukar bagi sampler
     tempatan.
   - Pilihan seperti tempering, replica exchange, cluster/collapsed move (contohnya mengemas kini h dan semua daun
     bersama), atau mengawal magnitud κ semasa latihan mungkin diperlukan. Kos dan ketersediaannya pada perkakasan
     belum diperiksa.
   - Slice realistik P21 (κ lebih lemah) bercampur dengan baik. Itu hanya satu center dan tidak menjamin checkpoint lain.

## 3. Lean [Lean]

Fail: `theory/R5Critic.lean`.
- **Arahan:** `lake env lean R5Critic.lean` dari `theory/` (toolchain `leanprover/lean4:v4.36.0`, Mathlib terpin projek).
- **Hasil:** exit 0. Tiada `sorry`, tiada amaran.
- **Import khusus:** `Mathlib.Analysis.SpecialFunctions.Exp`, `Mathlib.Tactic.{FieldSimp,Ring,Linarith}`.
  `Mathlib.Tactic.Positivity` tiada `.olean` dalam build tempatan, jadi dibuang.

| Teorem | Pernyataan | `#print axioms` |
|---|---|---|
| `cond_plus` | `e^x/(e^x + e^{−x}) = 1/(1 + e^{−2x})`, iaitu conditional h ialah logistik 2x, dengan x = b_h + Σ κ_d Σ_j u_{j,d} | propext, Classical.choice, Quot.sound |
| `flip_from_plus_le` | `e^{−x}/(e^x + e^{−x}) ≤ e^{−2x}`: kebarangkalian kemas kini blok 0 membalikkan h daripada +1 | sama |
| `no_flip_lower_bound` | `0 ≤ ε ≤ 1 → 1 − nε ≤ (1 − ε)^n` (Bernoulli) | sama |

**Had:**
- Teorem ini membuktikan identiti dan ketaksamaan yang dikodkan sahaja.
- Ia **tidak** membuktikan kod JAX/THRML, nilai x sebenar dalam run, dinamik daun atau masa mixing seluruh rantai.
- Teorem ketiga menganggap batas ε yang seragam bagi setiap sweep. Itu ialah andaian, bukan sifat yang dibuktikan
  bagi rantai ini.
- Nilai p_flip dalam §1.2 datang daripada pengiraan numerik tepat, bukan Lean.

## 4. Fakta lawan inferens

**Fakta [Ukur]:**
- M0 lulus.
- Gate beku gagal bagi semua 6 window mainan.
- Autokorelasi tepat meramalkan ESS beku < 400 bagi semua window mainan (< 2 bagi k = 3).
- Ramalan tepat sepadan dengan THRML dalam kadar flip, ESS realistik, dos-respons dan run panjang.
- κ mainan lebih kuat daripada realistik, manakala medan daun dan J dalam-daun lebih lemah.

**Inferens:**
- Tiada artifact pelaksanaan.
- Kegagalan berpunca daripada halangan dua-mod yang didorong oleh κ.
- Isu yang sama dijangka bagi program yang sama pada mana-mana pelaksana block Gibbs yang setia.

Verdict beku `sampler_not_converged` kekal. **Tiada dakwaan kesetaraan** dibuat bagi run R5.

## 5. Satu tindakan seterusnya (bounded)

**Tambah kawalan yang dinyatakan:**

1. Pradaftar R5b, dengan pemetaan, fixture mainan 6 window, brute-force oracle, gate dan C = 32 yang sama.
2. Tambah **satu** lengan sampler: parallel tempering atas replika THRML block Gibbs dengan κ diskala
   s ∈ {1, .7, .5, .35, .25}, serta swap Metropolis antara replika jiran, dilaksanakan klasik antara panggilan
   `sample_states`.
3. Laporkan ESS tepat yang diramal (operator sweep D2) sebagai semakan kebolehlaksanaan **sebelum** sampling.
4. Bajet: CPU tempatan, < 10 minit.
5. Jangan ubah verdict R5.

Ini membezakan "kesetiaan sampling boleh dicapai dengan langkah tambahan" daripada "masalah selain mixing".
