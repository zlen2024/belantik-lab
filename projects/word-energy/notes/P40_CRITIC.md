# P40 critic: `p40_mixing_fail` pada window 150

Tarikh: 2026-11-30. Spec P40 `3a1ac4f`, keputusan `28bcb96`, HEAD semasa semakan `e7dfb87` (hanya menambah `TERRA_P40_REVIEW.md`). MLflow `p40-fidelity` `10864095855f4c3aaf7adee2ba78e6f7`.

Skop: CPU tempatan sahaja. Tiada Modal, extro-sim, cloud berbayar atau hardware. Hanya `pw4_*` dibaca (melalui `run_p38.load_pw4`/`make_pw2`). Protocol beku, kod dan keputusan P40 tidak diubah. Semua diagnostik di bawah adalah **eksploratori dan post hoc**. Ia tidak mengubah verdict `p40_mixing_fail`.

Tag: **[Ukur]** = dikira di sini atau dibaca daripada artifak; **[Lean]** = disemak kernel Lean; **[Inferens]** = tafsiran.

## Fail diagnostik (baharu, tidak di-commit)

| Fail | Fungsi |
|---|---|
| `scripts/p40_critic_reconstruct.py` | Bina semula trajektori hibrid seed 17 dari min posterior yang direkod; simpan θ pada awal t = 5, 6 → `.p40_critic_theta.npz` |
| `scripts/p40_critic_landscape.py` → `.p40_critic_landscape.json` | Mapping vs oracle vs gadget, struktur kluster 6-daun, kadar flip h per rung |
| `scripts/p40_critic_basins.py` → `.p40_critic_basins.json` | Penguraian basin exact, r bersyarat basin, profil tenaga minimum mengikut jarak Hamming |
| `scripts/p40_critic_rerun.py` → `.p40_critic_rerun.jsonl` | Jalan semula gadget `pt_state` (kernel, ladder, C = 32 sama) dengan N_SEG / warm lebih panjang, kunci baharu `key(4040)` |
| `theory/P40Critic.lean` | Lean: bias dua-basin dan penyebaran ralat satu posterior |

## 1. Kritik eksperimen

### 1.1 Rekonstruksi θ sah
- [Ukur] Trajektori seed 17 dibina semula daripada `restored_state` dan min gadget yang direkod. Oracle exact semula berbanding medan `oracle` yang disimpan, untuk t = 0..6 (48 posterior setiap langkah): beza maks **≤ 8.9e-16**. θ pada t = 5 dan t = 6 adalah θ yang sama dengan yang dilihat Modal, sehingga ketepatan float.

### 1.2 Bukan ralat mapping atau oracle
- [Ukur] Pada window (t5, w150), untuk S, S\1 dan S\2: brute-force pada graf logik − oracle ≤ 9.4e-16, dan posterior gadget (aux dimarginalkan) − oracle ≤ 1.3e-15. Window (t6, w444) juga ≤ 1.1e-15.
- [Inferens] Taburan stasioner rung sejuk adalah betul. Sisihan berpunca daripada dinamik sampler, bukan mapping.

### 1.3 Mekanisme: basin "kluster terbalik" yang tidak dilembutkan oleh kappa ladder
[Ukur] Kluster 6-daun bagi cue 1716 (bias daun ≈ [.60, .43, −.61, .55, .35, .58], |J dalaman| ≤ 1.12, `a` gadget ≤ 1.47) mempunyai dua basin:
- Basin A ialah A* = [1, 1, −1, 1, 1, 1].
- Basin B ialah keadaan terbalik −A* (jarak Hamming 6). Medan kappa·u ≈ ±1.87 pada h, jadi B hampir memaksa h = +1.

| Posterior (t5, w150) | Jisim exact B | r \| A | r \| B | Halangan single-flip (rung 1 → rung .25) |
|---|---|---|---|---|
| S (53, 1716) | .0315 | .390 | .999 | 11.7 → 13.0 nats |
| S\1 (1716) | .0021 | .024 | .976 | 15.3 → 13.8 nats |
| (t6, w444) S (56, 1285), cue 1285 | .0034 | .182 | .938 | 12.5 → 12.7 nats |

- [Ukur] Halangan itu ialah tenaga minimum mengikut jarak Hamming dari A*, iaitu batas bawah untuk laluan flip satu spin pada graf logik. Halangan **tidak berkurang** sepanjang kappa ladder 1 → .25, kerana ladder hanya menskala kappa. Gandingan dalaman daun dan bias daun tidak berubah.
- [Ukur] Kebarangkalian flip h | daun pada rung sejuk ialah .43. Jadi h sendiri tidak tersekat; yang tersekat ialah kluster daun.
- [Ukur] Penerimaan swap per rung adalah tinggi (.72–.96). PT "bekerja" pada paksi yang salah: rung panas tidak menyeberangi halangan kluster.
- [Lean + Ukur] Daripada `trapped_fraction`, pecahan masa efektif dalam B ialah f = m + (anggaran − exact)/(r_B − r_A). Nilainya:
  - S: f ≈ .0315 + .272/.609 = **.48** (exact .03).
  - S\1: f ≈ **.12** (exact .002).
  - t6: f ≈ **.082** (exact .003).

### 1.4 Jalan semula tempatan: bias menyusut dengan masa, ke arah oracle
[Ukur] Kunci baharu; kernel dan ladder sama; oracle S = .409.

| Posterior | N_SEG | warm | Min | z | R-hat | ESS | τ | converged | Min separuh 1 / 2 |
|---|---|---|---|---|---|---|---|---|---|
| S | 1000 | 200 | .673 | 7.64 | 1.102 | 185 | 173 | tidak | .687 / .659 |
| S (3 kunci) | 4000 | 200 | .536–.599 | 5.1–6.1 | 1.06–1.09 | 249–417 | 307–514 | tidak | .59–.64 / .48–.56 |
| S | 16000 | 200 | .453 | 3.30 | 1.019 | 1427 | 359 | **ya** | .489 / .417 |
| S (2 kunci) | 1000 | **4000** | .458–.469 | 2.0–2.3 | 1.04–1.05 | 363–421 | 76–88 | 1/2 | ≈ sama |
| S\1 (2 kunci, oracle .026) | 4000 | 200 | .061–.081 | 3.7–4.2 | 1.05 | 432–631 | 203–297 | 1/2 | .09–.10 / .03–.06 |
| t6 S (oracle .184) | 4000 | 200 | .197 | 2.55 | 1.005 | 6652 | 19 | ya | .212 / .181 |

[Inferens] Corak yang dilihat:
- Sisihan sentiasa ke arah basin B.
- Sisihan menyusut secara monoton dengan N.
- Separuh kedua larian lebih hampir kepada oracle; pada N 16000, separuh 2 = .417 berbanding oracle .409.
- Warm-up yang panjang menghapuskan kebanyakan sisihan.

Ini tandatangan **transient permulaan + masa lepas dari B yang panjang**, bukan bias kernel atau mapping. Model ringkas f(N) ≈ q(1 − e^{−λN})/(λN) yang dipadankan pada N = 1000/4000 memberi masa lepas 1/λ ~ 10³ segmen dan q ~ .7 rantai berada dalam B selepas warm 200. Ini anggaran kasar daripada 2 titik.

Ia selaras dengan pemerhatian bahawa τ yang dianggar meningkat dengan N (173 → ~300–500): mod paling perlahan tidak dapat diselesaikan pada N = 1000, jadi ESS/τ pada N 1000 terlalu optimistik.

Ujian penentu masih belum dibuat: permulaan stasioner exact berbanding permulaan sedia ada (lihat §4).

### 1.5 Posterior t = 6 (z = 4.90, ditanda converged)
- [Ukur] Jangkaan bilangan |z| > 4.9 secara kebetulan ialah 1728·P(|z| > 4.9) ≈ 1.7e-3 (normal), dan lebih kecil di bawah t₃₁. Jadi kebetulan adalah tidak munasabah.
- [Ukur] Mekanisme yang sama hadir: kluster cue 1285 ada basin terbalik dengan jisim .0034 dan r | B = .94. Window yang sama mempunyai τ 26 (S) dan 41 (S\1), berbanding median 1.07. Pada N 4000, z = 2.55 dan min separuh 2 = .181 ≈ oracle.
- [Inferens] Ini bias transient yang sama dengan magnitud lebih kecil. Ia **bukan** se yang terkurang anggar semata-mata, dan **bukan** kesan susulan langsung (oracle dikira pada θ yang sama). Kesan susulan tidak langsung tetap mungkin: θ selepas t5 telah digerakkan oleh anggaran bias. Ini tidak diuji.
- [Ukur] **Gate R-hat ≤ 1.05 / ESS ≥ 400 terlepas posterior ini** (R-hat 1.020, ESS 1251). Begitu juga S pada N 16000, yang ditanda converged dengan z 3.3. Tanpa oracle, bias ini tidak kelihatan.

### 1.6 Kalibrasi z (isu sekunder)
- [Ukur] sd(z) = 1.11 untuk posterior dengan τ < 2 (n = 1627), dan P(|z| > 3) = .012. Jangkaan untuk t₃₁ ialah sd ≈ 1.03 dan ≈ .005.
- [Ukur] Bagi 30 posterior dengan τ ≥ 5, sd(z) = 2.70.
- [Inferens] se daripada 32 min rantai sedikit terkurang anggar secara umum. Ekor yang lebih berat datang daripada window ber-τ tinggi. Ini tidak menjelaskan z 9.4, tetapi ambang Bonferroni normal (4.53) agak longgar berbanding t₃₁.

### 1.7 Gate kesetiaan berasaskan IID terlalu longgar
- [Ukur] Median se_gadget / se_IID(M = 1000) = **0.18** (p90 .23). Hingar replika IID kira-kira 30× varians hingar gadget.
- [Ukur] Seed 29/43 memberi nisbah .30/.24, iaitu aras hingar gadget. Seed 17, yang membawa satu posterior bias besar dan satu sederhana, memberi .91: ~3–4× aras hingar gadget, tetapi masih jauh di bawah had 3.
- [Ukur] Had 3 × median d_IID membenarkan sisihan sehingga ~16× aras hingar gadget.
- [Ukur] ΔL_dev juga tidak sensitif: seed 17 hibrid .00918 vs exact .00929, dan IID .0093–.0094.
- [Inferens] Gate ini hanya mengesan kegagalan yang jauh lebih besar daripada hingar IID M = 1000. Lulusnya tidak informatif tentang bias jarang seperti ini. Skala d_IID ≈ .37 dikuasai oleh hingar Monte Carlo M = 1000 yang diperkuat oleh Adam (normalisasi per koordinat). Saya tidak mengukur sumbangan Adam secara berasingan.

### 1.8 Penyebaran ke kecerunan
- [Lean] `single_error_sum`: jika hanya posterior j yang salah, ralat minibatch ialah tepat c_j δ_j (D_j·d).
- [Ukur] Pada (17, t5), z_d mencapai 9.51 dan kos .989. Pada t6, z_d = 4.79. Bias satu window (δ = .27, c = −1/16) menghasilkan ralat arah yang besar berbanding MCSE, walaupun kos masih tinggi.

**Jawapan S1:** [Inferens] `p40_mixing_fail` ialah **had mixing sebenar pada window sebenar yang sukar**, iaitu kluster daun dengan basin terbalik. Ia diburukkan oleh tiga pilihan protocol:
1. Ladder yang hanya menskala kappa, jadi halangan dalaman tidak dilembutkan.
2. Warm 200 yang terlalu pendek untuk transient permulaan.
3. Diagnostik R-hat/ESS pada N = 1000 yang tidak dapat melihat mod dengan masa ~10³ segmen.

Tiada bukti ralat mapping/oracle (≤ 1.3e-15) atau ralat pengiraan z. Fail-closed berfungsi untuk t5, tetapi **tidak** untuk t6.

## 2. Kritik hipotesis

- **Ramalan yang gagal:** [Ukur] Sampler beku (kappa ladder, warm 200, N 1000) memberi posterior yang converged dan |z| ≤ 4.53 pada semua 1,728 posterior data sebenar. Ramalan ini gagal pada 2 posterior tidak converged dan 3 posterior |z| > 4.53. Ramalan tersirat bahawa R-hat/ESS mengesan semua posterior bias juga gagal (t6).
- **Apa yang tidak disangkal:** [Ukur] 1,726/1,728 converged. z ber-τ rendah hampir berkalibrasi. Kos ≥ .989. ΔL_dev hibrid ≈ exact. Ketiga-tiga nisbah kesetiaan < 1.
- [Inferens] P40 **tidak** menyangkal hipotesis bahawa kecerunan hibrid gadget-PT boleh melatih IB2 pada data sebenar secara umum. Ia mengenal pasti **mod kegagalan terbatas**: window dengan kluster daun bi-stabil (kira-kira 2/576 window, atau 0.35%, pada trajektori ini). Kegagalan ini menghasilkan bias berarah yang tidak dapat dikesan tanpa oracle dalam kes sederhana.
- [Inferens] Hipotesis "boleh dilatih tanpa pengawasan oracle" **tidak disokong** dengan sampler semasa, kerana gate dalaman (R-hat/ESS) tidak mencukupi.
- **Hipotesis pesaing terkecil:** [Inferens] Bias itu ialah transient permulaan bagi basin kluster-terbalik yang tidak dilembutkan oleh kappa ladder. Dengan permulaan stasioner (atau ladder yang turut menskala gandingan dalaman/bias daun), bias hilang pada N = 1000. Alternatifnya: wujud bias kernel atau statistik lain yang kekal walaupun dengan permulaan stasioner.
- **Bukti yang akan mengubah kesimpulan:**
  1. Permulaan stasioner exact masih memberi |z| > 4 pada S (t5) → audit kernel/statistik, bukan transient.
  2. Kekerapan window bi-stabil meningkat sepanjang latihan lebih panjang (gandingan dalaman tumbuh) → mod kegagalan tidak lagi "jarang".
  3. Sisihan seumpama ini mengubah ΔL_dev melebihi hingar pada horizon lebih panjang → kesan latihan bermakna.

## 3. Lean

[Lean] Fail: `theory/P40Critic.lean`. Toolchain `leanprover/lean4:v4.36.0` (Lean 4.36.0, commit 611c117). Mathlib yang dipin sedia ada; import `Mathlib.Analysis.SpecialFunctions.Log.Deriv`; tiada muat turun.

Pernyataan (aritmetik nyata):
1. `two_basin_bias (f m rA rB : ℝ)`: (f·rB + (1−f)·rA) − (m·rB + (1−m)·rA) = (f − m)(rB − rA).
2. `two_basin_bias_abs_le` (0 ≤ rA, rB ≤ 1): |anggaran − exact| ≤ |f − m|.
3. `trapped_fraction` (rB ≠ rA): f = m + (anggaran − exact)/(rB − rA).
4. `single_error_sum {n} (c r s v₀ v₁ : Fin n → ℝ) (j) (hj : ∀ i ≠ j, s i = r i)`: Σᵢ cᵢ(sᵢ − rᵢ)(v₀ᵢ − v₁ᵢ) = c_j(s_j − r_j)(v₀_j − v₁_j).

Arahan dan keputusan:
- `lake env lean P40Critic.lean` dari `theory/`: **exit 0**.
- Probe sekali pakai (fail + `#print axioms`) melalui `lake env lean`: exit 0. Keempat-empat teorem bergantung hanya pada `[propext, Classical.choice, Quot.sound]`, tanpa `sorryAx`. Probe dipadam.

Had:
- Teorem membuktikan identiti algebra sahaja.
- Andaian "setiap basin disampel dengan betul di dalamnya" dan nilai f **tidak** dibuktikan. f diukur.
- Tiada apa-apa tentang mixing, kod JAX/THRML atau hardware dibuktikan.

## 4. Satu tindakan seterusnya: **tambah kawalan yang ditetapkan** (USD 0, tempatan)

[Inferens] Tindakan ini selaras dengan cadangan Terra (`TERRA_P40_REVIEW.md` §5).

Bekukan dahulu, kemudian jalankan secara tempatan, satu kawalan berpasangan post hoc pada θ t5 yang direkonstruksi (`.p40_critic_theta.npz`, oracle disahkan ≤ 9e-16):
- **Window:** window 150, posterior S dan S\1, serta t6 w444 S.
- **Kernel:** gadget `pt_state`, kappa ladder, C = 32, warm 200, N 1000 kekal.
- **Perbandingan:** permulaan sedia ada (`hinton_init`) berbanding permulaan **stasioner exact** per rung. Keadaan logik disampel daripada enumerasi exact; spin aux disampel bersyarat.
- **Replikasi:** 5 kunci berpasangan bagi setiap lengan.
- **Ukuran:** z vs oracle, R-hat/ESS/τ, dan **pecahan masa dalam basin B berbanding jisim exact**. Ini memerlukan readout keadaan kluster, bukan h sahaja.

Ramalan beku:
- Permulaan stasioner → |z| ≤ 3 pada ≥ 14/15.
- Permulaan sedia ada → sisihan positif ke arah B pada ≥ 12/15.
- Jika permulaan stasioner juga gagal → audit kernel/statistik.

Anggaran masa: ~10–20 s setiap posterior N 1000 secara tempatan; 30 larian ≈ 10 minit. **Modal: tiada (USD 0).**

[Inferens] Untuk rujukan sahaja, dan **tidak** dicadangkan sekarang: mengulang P40 penuh di Modal dengan warm 4000 menambah kira-kira 4.2× segmen setiap job. Anggaran: 1.41 × 4.2 ≈ **USD 5.9 pada 3×** (kadar 0.0000131 + 2 × 0.00000222 per teras-saat, p90 ~62 s/job × 4.2). Ini melebihi baki ~USD 1.27 ke guard 4.75. Sebarang pembaikan sampler mesti disahkan secara tempatan dahulu, dan memerlukan Pindaan baharu serta kelulusan berasingan.
