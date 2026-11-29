# Z1G-PT critic (Pindaan 33): `gadget_pt_partial`

Tarikh: 30 November 2026. Critic: Claude Opus 5.5 (sub-agent). Skop: Pindaan 33 (beku `24e7a7d`), kod `c4156a9`, keputusan `fb7708b`, MLflow `fb379e91115e4e0d82ae268052d24715`.

Tag:
- **[Ukur]** dibaca daripada artifak yang direkod, atau semakan tempatan yang dijalankan di sini.
- **[Lean]** disemak oleh Lean 4.
- **[Inferens]** tafsiran critic.

Semakan baharu dalam nota ini ialah **post-hoc**. Ia tidak dipradaftar, dan tidak mengubah verdict yang beku.

---

## Ringkasan

1. Verdict `gadget_pt_partial` ditranskripsi dengan betul daripada aturan beku.
2. Kegagalan W\* bukan bukti bias. Ia juga bukan bukti ketidak-stasioneran yang kuat. Untuk readout binari ini, split-R-hat `chain_stats` hampir merupakan fungsi tetap bagi masa autokorelasi τ. Maka R-hat ≤ 1.05 dengan h = 1000 bersamaan dengan τ ≲ 103 segmen, atau ESS ≳ 620. Gadget PT pada W\* memberi τ ≈ 106–119 segmen (ESS 601). Ia betul-betul di sempadan; dalam surrogate yang stasioner, R-hat > 1.05 berlaku kira-kira 54% daripada masa.
3. Yang benar-benar diukur ialah τ(h) gadget PT kira-kira **4× lebih panjang** daripada `pt_orig` pada W\* (106 lawan 27 segmen). Hipotesis "PT atas gadget bercampur" **belum diuji pada ketepatan gate** bagi W\*. Ia tidak disangkal.

---

## 1. Kritik eksperimen

### 1.1 R-hat dan ESS bukan dua bukti bebas

**[Ukur]** `run_r5_thrml.chain_stats`:
- membahagi 32 rantai kepada 64 separuh, setiap satu h = 1000 segmen;
- W ialah varians dalam separuh (tidak diperbetul untuk autokorelasi);
- B = h·var(min separuh).

**[Inferens, terbitan]** Untuk rantai stasioner dengan masa autokorelasi bersepadu τ (unit segmen), var(min separuh) ≈ σ²τ/h. Maka

> R̂² ≈ (h−1)/h + τ/h, iaitu R̂ ≈ √(1 + (τ−1)/h).

ESS batch-means pula memberi τ ≈ C·n/ESS = 64000/ESS. Jadi kedua-dua statistik mengukur τ yang sama.

**[Ukur]** Ramalan ini sepadan dengan semua 12 baris yang direkod (skrip scratchpad `z1gpt_rhat2.py`). Contoh:

| Baris | τ daripada ESS | R̂ diramal | R̂ direkod |
|---|---|---|---|
| W\* gadget | 106.5 | 1.0514 | 1.0573 (τ daripada R̂ = 118.9) |
| W\* `pt_orig` | 26.6 | 1.0127 | 1.0130 |
| grid0 gadget | 1.4 | 1.0002 | 1.0002 |

**Akibat [Inferens]:**
- Gate "R-hat ≤ 1.05 **dan** ESS ≥ 400" sebenarnya didominasi oleh syarat τ ≤ ~103 (ESS ≳ 620).
- Syarat ESS ≥ 400 tidak mengikat di sini.
- Ini sifat estimator yang diwarisi daripada R5. Ia bukan kesilapan pelaksanaan Z1G-PT, tetapi ia penting untuk membaca "1.057 lawan 1.05".

### 1.2 Hingar pensampelan R-hat pada C = 32

**[Ukur, post-hoc]** Surrogate: rantai Markov 2-keadaan yang stasioner, dengan p = .0257 (oracle W\*), C = 32, n = 2000, 300 replikasi bagi setiap τ, dan estimator `chain_stats` yang sama.

| τ | R̂ median [90%] | P(R̂ > 1.05) | P(R̂ ≥ 1.0573) | ESS median [90%] |
|---|---|---|---|---|
| 27 | 1.013 [1.009, 1.019] | 0.00 | 0.00 | 2372 [1510, 3907] |
| 60 | 1.029 [1.019, 1.042] | 0.01 | 0.00 | 1152 [709, 1868] |
| 106 | 1.051 [1.031, 1.084] | **0.54** | 0.32 | 655 [418, 1103] |
| 120 | 1.056 [1.035, 1.091] | 0.64 | 0.48 | 609 [337, 1012] |

**[Inferens]**
- Dengan τ seperti yang diukur, R̂ = 1.057 terletak jauh di dalam taburan R̂ bagi rantai yang **betul-betul stasioner**.
- Lulus atau gagal gate pada W\* untuk gadget hampir lambungan duit syiling.
- `pt_orig` (τ ≈ 27) pula lulus dengan selesa. Peluang R̂ > 1.05 untuknya ≈ 0.
- Jadi perbezaan antara arm adalah nyata dari segi τ, tetapi perbezaan "converged/not" hanyalah ambang yang memotong taburan berhingar.

**Had surrogate [Inferens]:**
- Rantai 2-keadaan mengandaikan autokorelasi eksponen tunggal.
- Dinamik metastabil (beberapa rantai terperangkap) akan memberi ekor R̂ yang lebih berat.
- Tanpa trace setiap rantai (lihat 1.6), metastabiliti tidak dapat diasingkan daripada τ yang panjang tetapi seragam.

### 1.3 `pt_label` bukan replikasi bebas; fixture bitwise hampir tautologi

**[Ukur]** Mengikut reka bentuk, kunci Gibbs diikat pada indeks suhu dan uniform swap dikongsi. `pt_state` dan `pt_label` memberi R-hat/ESS/z yang sama secara bit pada 6/6 window.

**[Inferens]**
- `pt_label` ialah pemetaan semula indeks (`holder`/`temp_of`) bagi pengiraan yang sama.
- Fixture 3 menguji bahawa simpan kira gather/scatter/`temp_of` adalah permutasi yang betul. Itu berguna, dan ia lulus.
- Tetapi fixture itu tidak menguji ketepatan PT. Ia juga tidak memberi bukti pensampelan tambahan.
- Aturan 2 ("kedua-dua arm gadget") secara efektif ialah **satu** run gadget dengan satu seed.
- Maka "5/6 bagi setiap arm" sepatutnya dibaca sebagai "5/6, satu run".

### 1.4 Simpan kira `pt_gadget`, tenaga swap, init, readout

**[Ukur]** Bacaan kod `scripts/run_z1gpt.py`:

- **Pasangan DEO** `range(t % 2, Rn−1, 2)` saling asing dalam satu t. Kemas kini `S[i]`/`S[i+1]` selepas swap tidak bertindih dengan pasangan lain. ✓
- **Tenaga swap logik:** fixture 2 memberi |ΔE_full − ΔE_logical| ≤ 2.1e-14 pada 6 window. Lean `Z1GptSwap.lean` membuktikan pembatalan algebra. Fixture 1 memberi invarian bantu dengan beza 0.0. ✓
- **Ketepatan sasaran:** |z| ≤ 1.73 merentas 6 window terhadap oracle tepat. Tiada bukti bias. ✓
- **`hinton_init` per rung** dengan warm 500 segmen, iaitu ≫ τ, walaupun pada W\*. Kesan init boleh diabaikan [Inferens]. ✓
- **Readout:** `gather(0)[0][:, 0]` = blok 0, indeks 0 = h (`gadget_blocks` blok 0 = `[0] + aux`). Untuk `pt_orig`, `states[0][0][:, 0]`. Kedua-duanya membaca h pada suhu κ = 1. ✓
- **Kunci:**
  - Gadget: `fold_in(key(33), wi)`.
  - `pt_orig`: `fold_in(·, 1)` dan `SeedSequence([33, wi, 1])`.
  - Seed berbeza tidak memberi kecondongan, tetapi setiap arm hanya mempunyai satu seed bagi setiap window. Tiada anggaran variasi antara seed bagi τ.

### 1.5 Keadilan perbandingan

**[Ukur]** Setiap segmen ialah 2 sapuan dalam kedua-dua arm. Ladder dan C sama.

**[Inferens]** Perbandingan adil **per sapuan**, tetapi tidak setara per kemas kini spin:
- gadget: 43 spin, 2 warna;
- `pt_orig`: 13 spin, 7 warna.

Pada perkakasan, satu sapuan 2-warna mungkin lebih murah (2 fasa lawan 7). Masa simulator gadget lebih rendah (~21–35 s lawan ~38–47 s), tetapi itu bukan ukuran kos cip dan tidak boleh didakwa.

ESS gadget yang lebih rendah pada grid0/12 (τ 1.4–1.8 lawan 1.0–1.1) tidak bermakna dari segi praktikal. Satu-satunya perbezaan besar ialah W\* (×4).

### 1.6 Jurang rekod pengukuran

**[Ukur]**
- `chain_means` dibuang daripada `.z1gpt_results.json` dan juga daripada artifak MLflow `results.json`, walaupun `run_job` mengembalikannya.
- `cold_flips_per_chain` hanya wujud bagi `pt_orig`. Pada W\*: 6–26 flip setiap rantai, iaitu hanya ~3–13 lawatan ke h = +1 setiap rantai.
- Akibatnya, R-hat tidak boleh dibootstrap semula daripada rekod, dan metastabiliti gadget tidak boleh disemak.
- Run MLflow tiada param atau metrik. Semua maklumat berada dalam tag dan artifak. Ini boleh diterima, tetapi menyukarkan perbandingan.

### 1.7 Transkripsi aturan keputusan

**[Ukur]** `decide_rule`:
1. fixture;
2. gadget yang bertumpu dengan |z| > 4;
3. kesemua 12 baris gadget bertumpu (|z| ≤ 4 tersirat oleh langkah 2);
4. selainnya partial.

Ini sepadan dengan Z1P.3, dan ujian `Decision.test_table` meliputi setiap cabang. Verdict `gadget_pt_partial` adalah betul.

---

## 2. Kritik hipotesis

**Hipotesis:** "PT (swap label suhu) atas gadget Z1 2-warna bercampur pada window IB2 k = 2."

**Apa yang gagal [Ukur]:** hanya ramalan "W\* lulus gate R-hat ≤ 1.05 dalam 2000 segmen". Selain itu:
- z = 1.04 (tiada bias);
- ESS 601 ≥ 400;
- 5 window lain lulus dengan τ ≤ 10;
- toy0–2 berubah daripada R-hat 1.8–5.0 tanpa PT (Z1G) kepada 1.004.

**Kesimpulan [Inferens]:** keputusan ini **tidak menyangkal** hipotesis. Ia membiarkan W\* tidak diputuskan pada ketepatan gate. Bukti yang ada konsisten dengan:

- **H_slow (pesaing terkecil):** gadget PT mensasarkan marginal yang betul, tetapi τ(h) kira-kira 4× lebih panjang daripada graf asal pada window yang mempunyai gandingan daun–daun kuat.
  - Mekanisme yang munasabah [Inferens]: data augmentation melalui spin bantu. Dengan a = ½ arcosh(e^{2|J|}) ≈ |J| + ½ ln 2 untuk |J| besar, daun dan bantu saling "membekukan" dalam sapuan 2-blok berselang. Flip kolektif kluster daun memerlukan beberapa separuh-sapuan tambahan.
  - Ini bukan masalah pengangkutan ladder: round trip hanya berkurang ~8% (695 lawan 758), dan kadar terima swap hampir sama (.83/.92/.88/.82 lawan .85/.93/.90/.83). Jadi kelambatan berlaku dalam rung, bukan antara rung.
- **H_trap (alternatif):** sebahagian rantai gadget terperangkap secara metastabil pada W\*. H_trap meramalkan R-hat yang **tidak** menurun seperti √(1 + τ/h) apabila n bertambah, dan taburan min rantai yang bimodal. Ia tidak boleh diuji dengan rekod sedia ada (1.6).

**Bukti yang akan mengubah kesimpulan:** run W\* yang lebih panjang (lihat tindakan seterusnya).
- Di bawah H_slow, N_SEG = 8000 memberi R̂ ≈ √(1 + 105/4000) ≈ 1.013, ESS ≈ 2400, |z| ≤ 4, dan nisbah τ gadget/asal kekal ≈ 4 merentas seed.
- Jika R̂ kekal > 1.05, atau taburan min rantai bimodal, H_trap disokong dan hipotesis "bercampur" gagal bagi W\*.

**Batasan dakwaan [Inferens]:**
- Kesetaraan state/label dalam simulasi ialah identiti pembukuan.
- Ia menyokong dakwaan "tiada full-state write diperlukan secara matematik". Ia tidak berkata apa-apa tentang kos, kebolehpercayaan atau kelajuan flashing gandingan ~2–3×10⁵ kali pada cip.
- Tiada dakwaan cip.

---

## 3. Lean

**Dakwaan yang diformalkan** (sumber: `scripts/run_z1g.py::gadget`): bagi tepi daun–daun dengan J = σc (σ = ±1, c = |J|), spin bantu t dengan gandingan a ke x dan σa ke y, dan cosh(2a) = e^{2c}:

> Σ_{t=±1} exp(t(a x + σ a y)) = exp(a x + σ a y) + exp(−(a x + σ a y)) = 2 e^{c} · e^{σ c x y},  untuk x, y ∈ {±1}.

Jadi marginal logik gadget = faktor tepi asal e^{Jxy} darab pemalar 2e^{|J|}. Pemalar ini bergantung pada |J| sahaja, dan |J| tidak bergantung pada rung (fixture 1). Teorem kedua memberi bentuk nisbah: (selari)/(anti-selari) = e^{2|J|}.

- **Fail:** `theory/Z1GptCritic.lean` (`WordEnergy.Z1GptCritic.aux_marginal`, `aux_marginal_ratio`).
- **Arahan:** `cd theory && lake env lean Z1GptCritic.lean < /dev/null`, dengan toolchain `leanprover/lean4:v4.36.0` dan Mathlib yang dipin.
- **Keputusan [Lean]:** exit 0, tiada `sorry`. `#print axioms` bagi kedua-dua teorem: `[propext, Classical.choice, Quot.sound]` (standard).
- **Andaian:**
  - spin ±1 sebagai nombor nyata;
  - a diberi melalui hipotesis cosh(2a) = e^{2c} (langkah `arcosh` tidak diformalkan; kod memakai `math.acosh(math.exp(2|J|))`, yang memenuhinya untuk e^{2|J|} ≥ 1);
  - kes J = 0 (a = 0, σa = 0) diliputi oleh c = 0.
- **Apa yang tidak dibuktikan:**
  - bahawa kernel Gibbs 2-warna ergodik atau mempunyai τ tertentu;
  - bahawa kod memakai konvensyen tanda ini (disemak secara numerik oleh Z1G `exact_compare`, TV ≤ 4.7e-15);
  - sebarang keputusan pensampelan.

Bersama `Z1GptSwap.lean` (pembatalan bantu dalam nisbah swap), kedua-dua bukti ini menyokong kesahan **sasaran** PT gadget. Ia tidak menyokong kadar pencampurannya. Persoalan yang dibangkitkan oleh keputusan ini ialah kadar pencampuran, bukan sasaran.

Transkripsi aturan keputusan tidak diformalkan dalam Lean. Ia mudah, dan diliputi oleh ujian unit (1.7).

---

## 4. Tindakan seterusnya (satu)

**Tambah kawalan yang dinyatakan:** pradaftar (pindaan baharu, tanpa mengubah Pindaan 33) satu run lanjutan **W\* sahaja** (grid38:20261224:pure:c10:k2) yang membezakan H_slow daripada H_trap.

- **Arm:** `pt_state` gadget dan `pt_orig`. `pt_label` digugurkan kerana ia identiti bitwise.
- **Seed:** 3 lipatan kunci bebas setiap arm.
- **Jadual:** jadual R5b, tetapi dengan `N_SEG` = 8000.
- **Simpan:** `chain_means`, trace h setiap rantai (dimampatkan) dan `cold_flips_per_chain` untuk kedua-dua arm.
- **Gate dan jangkaan beku:**
  - H_slow disokong jika semua 3 seed gadget memberi R̂ ≤ 1.05, ESS ≥ 400 dan |z| ≤ 4, dengan τ_gadget/τ_orig dalam [2, 8].
  - H_trap disokong jika mana-mana seed memberi R̂ > 1.05 **dan** taburan min rantai bimodal.
- **Kelulusan:** 6 job Modal CPU. Pengguna perlu meluluskan Modal dan anggaran kos. Critic tidak menjalankannya.

Verdict Pindaan 33 kekal `gadget_pt_partial`.
