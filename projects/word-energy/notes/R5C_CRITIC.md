# R5c critic (Pindaan 25): `pt_not_converged_realistic` — kegagalan PT atau gate yang tidak boleh dilepasi?

Critic: Opus (focused research critic, AGENT.md "Critic checkpoint"). Tarikh: 29 November 2026.
Dinilai: spec `a38029f`, kod `b49c103`, results `7212137`, MLflow `r5c-pt-decision` = `db1a0a9c5c6441d0933977a79c2ca4aa`,
`.r5c_results.jsonl` (180 baris).
Diagnostik **POST HOC** (bukan run berdaftar): MLflow `r5c-critic-posthoc-diagnostics` = `ae2d6df2485f46c18c610d65c56a1bca`
(tag `posthoc=true`, `execution_tier=thrml_simulator`, `device_class=cpu_gpu_simulator`, THRML 0.1.4, CPU tempatan;
artifact `r5c_critic_diag.py`, `r5c_critic_onesweep.py`, `hot.json`, `ptrep.json`, `onesweep.json`, `zcase_summary.json`).
Jumlah CPU diagnostik ≈ 4.5 min. Data: checkpoint sintetik P21 (`loo_warm`, seed 17) dan window EVAL sintetik R5c sahaja.
Tiada SemCor, PW-TRAIN/PW-EVAL, holdout atau GATE dibaca. Tiada Modal, cloud, Extropic atau perkakasan.
Verdict beku **tidak diubah**. Tiada commit.

Label: **[Ukur]** = diukur dalam run asal atau diagnostik ini; **[Lean]** = disemak Lean; **[Inferens]** = tafsiran critic.

## Ringkasan

- **Gate degenerasi R5c tidak boleh dilepasi, walaupun oleh sampler sempurna, pada grid ini.** Window
  20261222:pure:c10:k4 mempunyai jisim minoriti exact 5.77e-9. Dengan N = 64,000 bacaan sejuk, P(sekurang-kurangnya
  satu bacaan minoriti) ≤ N·r < 4e-4 bagi *mana-mana* sampler yang setiap bacaannya tepat pada target (union bound,
  tanpa andaian kebebasan). Bagi sampler i.i.d., P(tiada window degenerate langsung) = 2.0e-12. [Ukur + Lean]
- **Sembilan kegagalan PT ialah kegagalan pengukuran, bukan bukti PT salah.** Kesemuanya mempunyai bilangan minoriti
  dijangka 0.0004–1.56 bacaan; PT berada dalam mod majoriti yang betul. [Ukur] Namun ini juga bermakna kadar lawatan
  mod minoriti **tidak diuji**. [Inferens]
- **|z| = 5.37 konsisten dengan hingar pensampelan.** Enam replikat PT baharu pada window yang sama memberi 0–70 bacaan
  minoriti (dijangka 12.7), z plug-in −1.37 hingga 0.42, dan 2/6 replikat **degenerate**. Model lawatan (excursion)
  memberi P(≤ 1 excursion) = 0.58. [Ukur]
- **Replika panas (s = .25) bercampur sendiri** pada semua 12 window keras/ekstrem yang diuji, sepadan dengan exact_s,
  tetapi posterior di s = .25 masih ekstrem (3e-4 hingga 1.1e-2). [Ukur]
- **Isu pelaksanaan: titik mula tersebar tidak berkesan.** h yang dipaksa ditulis ganti pada sweep pertama, kerana h
  dikemas kini dahulu daripada P(h | daun). Ini tidak mengubah verdict. [Ukur]

## 1. Kritik eksperimen dan pengukuran

### 1.1 Bilangan lawatan minoriti yang dijangka [Ukur]

N = 32 chain × 2000 bacaan = 64,000 bacaan slot sejuk bagi setiap job PT. Bilangan minoriti dijangka = N·min(r, 1−r),
dikira daripada exact dalam JSONL:

| Window (PT degenerate) | min(r, 1−r) exact | N·min dijangka | P(0 minoriti), i.i.d. |
|---|---|---|---|
| 20261222:pure:c10:k4 | 5.77e-9 | 0.0004 | 0.9996 |
| 20261223:pure:c10:k4 | 7.21e-8 | 0.0046 | 0.995 |
| 20261221:pure:c10:k4 | 4.27e-7 | 0.027 | 0.973 |
| 20261222:pure:c10:k2 | 6.41e-7 | 0.041 | 0.960 |
| 20261225:mixed:c10:k4 | 2.83e-6 | 0.18 | 0.834 |
| 20261224:pure:c10:k4 | 6.28e-6 | 0.40 | 0.669 |
| 20261223:mixed:c10:k2 | 1.31e-5 | 0.84 | 0.432 |
| 20261223:pure:c10:k2 | 2.25e-5 | 1.44 | 0.236 |
| 20261225:pure:c10:k4 | 2.44e-5 | 1.56 | 0.210 |

- Sebelas daripada 60 window mempunyai N·min < 5. [Ukur]
- Bagi sampler i.i.d. sempurna, P(tiada satu pun daripada 60 window degenerate) = ∏(1 − (1−r_i)^N) = **2.0e-12**. [Ukur]
- Union bound (§3, Lean) tidak memerlukan kebebasan. Autokorelasi positif menghimpunkan bacaan minoriti dalam
  excursion, jadi P(0) biasanya lebih besar, bukan lebih kecil. [Lean bagi bound; Inferens bagi autokorelasi]
- **Pembetulan kecil pada `ISING_B_RESULTS.md`:** dua window degenerate mempunyai beza |PT − exact| = 2.25e-5 dan
  2.44e-5, bukan "≤ 2e-5". Exact bagi 20261225:pure:c10:k4 ialah .999976, iaitu "≥ .99998" hanya selepas pembundaran. [Ukur]

### 1.2 Adakah replika panas bercampur? [Ukur]

Daripada JSONL:
- kadar terima swap setiap edge .53–.99;
- round trip per chain 248–1206 dalam 2500 segmen, pada **setiap** window, termasuk yang degenerate.

Round trip sahaja tidak membuktikan h bercampur di puncak tangga, jadi saya menjalankan Gibbs replika tunggal pada
s = .25 (jadual Base-W, 25,000 sweep) bagi 12 window:

| Window | r_s=.25 exact | min Gibbs s=.25 | flip h | R-hat |
|---|---|---|---|---|
| 20261222:pure:c10:k2 | 3.46e-4 | 4.78e-4 | 214 | 1.001 |
| 20261222:pure:c10:k4 | .99926 | .99920 | 268 (min chain 0) | 1.000 |
| 20261224:pure:c10:k4 | .01097 | .01081 | 4490 | 1.000 |
| 20261223:mixed:c10:k2 | .01098 | .01102 | 6964 | 1.000 |
| 20261222:mixed:c20:k4 | .98319 | .98321 | 10407 | 1.000 |
| 20261224:pure:c10:k2 | .1473 | .1478 | 33654 | 1.001 |

(Semua 12 dalam `hot.json`.)

- Puncak tangga **bercampur** dan sepadan dengan exact_s. Kegagalan bukan berpunca daripada replika panas yang tersekat. [Ukur]
- Tetapi posterior di s = .25 masih ekstrem, 3.5e-4 hingga 1.1e-2 pada window keras. Tangga bukan "cukup panas"
  untuk mengimbangkan mod; jisim minoriti dibawa ke bawah melalui rantai swap dengan kebarangkalian kecil. Ini sah
  bagi PT, tetapi kadar lawatan minoriti di slot sejuk kekal sangat rendah. [Ukur + Inferens]

### 1.3 Titik mula tersebar [Ukur]

- `disperse()` menetapkan h = +1 (ensemble 0–15) dan h = −1 (16–31) dengan betul pada array awal. `test_disperse`
  hanya menyemak array ini.
- **Tetapi h ditulis ganti pada sweep pertama.** `coloring` meletakkan `[h]` sebagai blok pertama, dan h tiada
  gandingan diri, jadi h baharu diambil daripada P(h | daun awal) tanpa bergantung pada h lama.
  - Ujian langsung (`onesweep.json`, 20261222:pure:c10:k4, 2048 chain/kumpulan): P(h = +1) selepas 0 sweep ialah
    1.00 lawan 0.00. Selepas 1 sweep, nilainya .867 lawan .852, dan kekal sama hingga 1000 sweep (terkunci).
  - Dalam run asal, mod akhir chain baseline yang tersekat (R-hat > 1.5) sepadan dengan separuh mula hanya
    **158/320 = 49%**, iaitu peringkat kebetulan.
- **Akibat:** penyebaran sebenar ditentukan oleh daun `hinton_init`, bukan oleh h yang dipaksa. Chain tetap bermula
  dalam kedua-dua mod: baseline yang tersekat mempunyai campuran mod, dan semua chain PT berakhir dalam mod majoriti.
  Itu masih bukti PT mengangkut chain keluar dari mod yang salah. Namun spec R5c.2 tidak dilaksanakan seperti yang
  diisytiharkan. Verdict tidak berubah, kerana aturan 2 bergantung pada degenerasi dan bukan pada penyebaran. [Ukur + Inferens]

### 1.4 Kes |z| = 5.37 (20261222:mixed:c20:k4) [Ukur]

- **Run asal:** satu chain (indeks 10) mempunyai 2 bacaan minoriti dalam satu excursion. SE plug-in = 3.1e-5, dan
  dijangka 12.7 bacaan minoriti.
- **Enam replikat PT baharu** (benih baharu, skema yang sama, `ptrep.json`):

| Rep | bacaan minoriti | excursion (panjang) | z plug-in |
|---|---|---|---|
| 0 | 30 | 3 (22, 6, 2) | −0.76 |
| 1 | 20 | 3 (8, 10, 2) | −0.57 |
| 2 | 10 | 3 (2, 2, 6) | 0.42 |
| 3 | 70 | 5 (16, 2, 2, 38, 12) | −1.37 |
| 4 | 0 | 0 | tidak ditakrif (degenerate) |
| 5 | 0 | 0 | tidak ditakrif (degenerate) |

- **Gabungan 7 run:**
  - 15 excursion, panjang min 8.8;
  - jisim minoriti tergabung 2.95e-4, berbanding exact 1.99e-4;
  - selang anggaran 95% berasaskan kiraan excursion Poisson ialah [1.65e-4, 4.86e-4], yang mengandungi nilai exact.
- **Kadar excursion dijangka** λ = 12.74/8.8 = 1.45 setiap run, jadi P(≤ 1 excursion) = 0.58 dan P(0) = 0.235.
  Diukur: 2/6 replikat baharu degenerate.
- **Kesimpulan:** z = 5.37 ialah artifact SE plug-in yang dianggar daripada sampel yang hampir tidak melihat mod
  minoriti, bukan bukti bias. [Ukur]
- Kes cermin dalam run asal: 20261223:mixed:c10:k4 mempunyai 0.08 bacaan dijangka, tetapi PT melihat 2 (25× lebih
  tinggi), dan ia **lulus** dengan z = 0.96. Gate z plug-in gagal pada kedua-dua arah. [Ukur]

### 1.5 Adakah ESS ≥ 400 pada indicator sesuai dekat 0/1? [Inferens, disokong oleh Ukur]

**Tidak.**
- `chain_stats` mengira ESS daripada varians min chain (32 batch). Apabila 1–3 chain mengandungi semua bacaan
  minoriti, anggaran itu dikuasai oleh beberapa excursion, dan ESS boleh menjadi ~32,000 dengan hanya satu excursion
  (kes z: ESS 32,000, R-hat 1.0005).
- Apabila var(min) = 0, ESS dihadkan kepada C·n, dan bendera degenerate sahaja yang menangkapnya.
- Ralat relatif r̂ dikawal oleh **bilangan excursion** n_exc (~1/√n_exc), bukan oleh ESS indicator.

**Kriteria kejadian jarang yang sah** (cadangan; tidak mengubah verdict beku):
1. **Pengelasan pra-run daripada exact:** window boleh diukur hanya jika N·min(r, 1−r) ≥ τ, contohnya τ = 50. Selainnya
   label `unresolvable_at_budget`: dilaporkan, tetapi tidak menentukan verdict. Ini sah kerana exact memang rujukan R5c.
2. **Bagi window boleh-ukur:** ralat log-odds |logit r̂ − logit r| dengan selang berasaskan excursion (kiraan
   Poisson/regeneratif, atau batch per excursion), bukan z plug-in. Syarat minimum, contohnya n_exc ≥ 30.
3. **Untuk benar-benar menguji jisim minoriti ekstrem:** penganggar merentas replika, contohnya MBAR/BAR sepanjang
   tangga κ bersyarat pada h (h di-clamp, perbezaan tenaga bebas ΔF_s(h) antara rung). Ini memberi
   logit r_sejuk = logit r_panas + Σ_s [ΔF_s(+) − ΔF_s(−)] dengan ralat piawai yang boleh dikira, tanpa memerlukan
   lawatan minoriti di slot sejuk.

Penganggar Rao-Blackwell P(h | daun) sahaja **tidak** mencukupi pada posterior bimodal, kerana ia hanya mengukur flip h
dengan daun tetap, bukan jisim mod minoriti penuh. [Inferens]

### 1.6 Isu pelaksanaan lain [Ukur, baca kod]

- Pemetaan s = 1 lawan R5 dan brute-force lawan formula pada window k = 2 lulus (run asal).
- Swap di host menggunakan tenaga penuh float64 dan menukar semua blok bersama label. Saya tidak menemui ralat.
- Bacaan `states[0][0][:, 0]` ialah h dalam slot sejuk selepas swap, iaitu bacaan yang betul.
- Satu-satunya isu pelaksanaan ialah §1.3.

## 2. Kritik hipotesis

**Ramalan yang gagal:** "Setiap job PT bertumpu (tidak degenerate, R-hat ≤ 1.05, ESS ≥ 400) dan |z| ≤ 4." Ramalan ini
gagal pada 9 window ekstrem (degenerate) dan 1 window (z = 5.37). [Ukur]

**Adakah ia bercanggah dengan "PT berpindah ke checkpoint terlatih"?**
- **Tidak bercanggah.** Pada 9 window ekstrem, ramalan itu tidak boleh berjaya walaupun bagi sampler sempurna (§1.1,
  Lean). Hipotesis itu **belum diuji** untuk jisim minoriti < ~1e-4. [Lean + Inferens]
- Kes z = 5.37 konsisten dengan hingar (§1.4). [Ukur]
- **Bukti positif yang ada:**
  - 50 window lain yang bertumpu mempunyai |z| ≤ 2.2;
  - satu-satunya window keras yang boleh diukur, 20261224:pure:c10:k2 (exact .026, Σ|κ| 9.0), lulus dengan z −0.81 dan
    427 flip, sedangkan Base-W dan Base-T gagal (R-hat 3.0 dan 1.9);
  - pada window ekstrem keras, PT mengangkut semua chain ke mod majoriti yang betul, sedangkan baseline terkunci
    pada campuran mod (min .1–.9).

  [Ukur]
- Namun hanya **satu** window keras yang boleh diukur. Bukti "PT betul pada graf κ kuat" masih nipis. [Inferens]

**Hipotesis bersaing terkecil:** "PT memberi mod majoriti yang betul pada graf κ kuat, tetapi menganggar jisim mod
minoriti dengan faktor ralat yang besar." Ini mungkin, kerana puncak tangga s = .25 masih ekstrem (r_.25 ~ 1e-3) dan
jisim dibawa melalui beberapa swap dengan kebarangkalian kecil. Pada bajet ini, hipotesis ini tidak dapat dibezakan
daripada "PT tepat". [Inferens]

**Bukti yang akan mengubah kesimpulan:**
- ralat log-odds berasaskan excursion atau bridge pada window dengan N·min ≥ 50 dan Σ|κ| ≥ 7;
- atau anggaran ΔF bersyarat-h merentas tangga pada 9 window ekstrem, yang sepadan atau tidak sepadan dengan
  logit exact dalam selangnya.

**Kos dan laluan perkakasan** [Ukur + Inferens; tiada dakwaan perkakasan]:
- Nisbah median ESS/s PT lawan Base-W ialah .08. Tanpa kompil, ia masih .16 (PT 1,928/s lawan 11,898/s). ESS per
  1000 sweep: PT 60, Base-W 145.
- Median itu dikuasai oleh window mudah yang bercampur tanpa tempering. Pada window keras, ESS/s baseline tidak
  bermakna, kerana baseline bias (mod salah), jadi perbandingan ESS/s tidak sah di sana.
- Bagi laluan perkakasan, kos THRML/kompil dan swap di host ialah artifact simulator ini, dan bukan anggaran kos cip.
  Penemuan yang boleh dipindahkan ialah struktur: kebanyakan window tidak memerlukan tempering, dan tempering
  diperlukan hanya pada graf κ kuat. Strategi adaptif ("PT hanya apabila Σ|κ| atau diagnostik baseline menunjukkan
  tersekat") ialah hipotesis yang belum diuji.
- Pada cip, swap memerlukan bacaan keadaan penuh dan pengiraan tenaga merentas replika. Kosnya tidak diukur di sini.

## 3. Lean

Fail: `theory/R5cCritic.lean`, gaya import `R5Mapping.lean`, toolchain `leanprover/lean4:v4.36.0` (pinned). Arahan,
dari `theory/`: `lake env lean R5cCritic.lean`. Build bersih tanpa amaran (≈ 12 s).

| Teorem | Pernyataan |
|---|---|
| `union_bound_minority` | Pada ruang laluan terhingga dengan berat w ≥ 0: jika setiap bacaan t < N berada dalam mod minoriti dengan kebarangkalian tepat r, maka P(∃ bacaan minoriti) ≤ N·r. Tiada andaian kebebasan. |
| `bernoulli_lower` | 0 ≤ r ≤ 1 ⇒ 1 − N·r ≤ (1 − r)^N (P(tiada minoriti), i.i.d.). |
| `plugin_se_zero` | Jika semua min chain sama, jumlah sisihan kuasa dua plug-in = 0, jadi z R5c tidak ditakrif. |
| `instance_window` | 64000 × 5.768e-9 < 4e-4. |

- `#print axioms` bagi keempat-empatnya: `[propext, Classical.choice, Quot.sound]`, iaitu aksiom standard sahaja.
  Tiada `sorry`. [Lean]
- **Had:**
  - Lean menyemak tuntutan yang dikodkan sahaja. Ia tidak menyemak nilai exact 5.768e-9 (dikira oleh `R.exact_posterior`),
    andaian bahawa setiap bacaan PT tepat pada target, kod JAX/THRML atau pensampelan.
  - Percubaan pertama menggunakan `MeasureTheory` disekat kerana modul Mathlib itu tidak dibina dalam persekitaran
    pinned. Saya merumus semula union bound pada ruang terhingga, dan ini mencukupi kerana laluan bacaan binari
    sejuk adalah terhingga.
  - Selang excursion Poisson dalam §1.4 ialah anggaran berangka, bukan teorem Lean.

## 4. Satu tindakan seterusnya

**Repair the measurement.** Pradaftar pindaan baharu yang mengekalkan grid 60 window, tangga dan bajet R5c tanpa
perubahan, dan hanya membaiki pengukuran:
1. Kelaskan window **sebelum run**, daripada exact, sebagai boleh-ukur jika N·min(r, 1−r) ≥ 50. Window lain dilabel
   `unresolvable_at_budget` dan tidak menentukan verdict.
2. Gate window boleh-ukur pada ralat log-odds dengan selang berasaskan excursion, bukan z plug-in.
3. Baiki titik mula tersebar dengan memulakan daun bersyarat pada h yang dipaksa, atau meng-clamp h pada sweep
   pemanasan pertama. Tambah fixture yang menyemak h **selepas** sweep pertama.

Kemudian jalankan semula. Ujian log-odds bridge bersyarat-h bagi window ekstrem ialah langkah berasingan dan
hanya dilakukan jika pengguna menerimanya. Tindakan ini tidak boleh dilaksanakan sebelum primary agent dan pengguna
menerima cadangan ini.
