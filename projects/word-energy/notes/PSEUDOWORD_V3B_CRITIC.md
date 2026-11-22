# Critic checkpoint: kegagalan V2 dalam V3b pseudoword (R4a langkah 3)

22 November 2026. Critic ini dipanggil di bawah peraturan critic checkpoint dalam AGENT.md kerana semakan pra-daftar V2 gagal dalam V3b, jadi `validated = false`.

- **Skop:** baca sahaja. Tiada latihan model Ising atau vector. SemCor, 70 fail SemCor simpanan dan holdout tidak disentuh. Skrip beku tidak diubah. Tiada pilihan kaedah dibuat berdasarkan PW-EVAL.
- **Run yang disemak:** validasi V3b `de1e071003594d52a4f055e71a885cfd` (spec beku `scripts/validate_pseudoword_v3b.py`, commit `eed7326`; keputusan direkod dalam commit `1a8ae9a`).
- **Run critic:** `pseudoword-v3b-critic`. Run id `84eeb2e759ed450dbf0e39be83e36d1f`.
- **Persekitaran:** classical, `cpu_gpu_simulator`. Tiada THRML, Torx atau hardware.
- **Label:** [Ukur] = diukur dalam run ini; [Lean] = kernel-checked; [Inferens] = tafsiran critic.

## 1. Apa yang dijalankan

| Fail (scratch, dilog sebagai artifact) | Data | Tujuan |
|---|---|---|
| `v3b_diagnostics.py` / `.json` / `.log` | `dataset/pseudoword_v3b_windows.npz` daripada run V3b (PW-TRAIN fit, PW-EVAL skor, sama seperti spec) | Reproduksi gelung beku dengan urutan RNG yang sama, kemudian diagnostik null per target, SD pensampelan pasangan, simulasi peraturan V2 di bawah null, kebebasan label kawalan, dan kepekaan strata condong |
| `PseudowordV3bCritic.lean` / `lean_check.log` | — | Claim terhingga tentang bootstrap 3-target (B1–B3) |

**Arahan:**
```
.venv/Scripts/python <scratch>/s5critic/v3b_diagnostics.py <scratch>/s5critic/v3b_diagnostics.json
cd theory && lake env lean <scratch>/s5critic/PseudowordV3bCritic.lean      # exit 0
```

**[Ukur] Reproduksi.** `auc_mssg` (bal, aa, bb) bagi kesemua 53 target yang dimasukkan sepadan dengan `results.json` beku: beza mutlak maksimum **0.0**. Diagnostik baharu menggunakan RNG berasingan (seed 777, 99) dan pensampel pasangan bervektor yang taburannya sama dengan gelung beku (tanpa had 40·N cubaan).

## 2. Keputusan diagnostik utama

**Variasi dalam target.** [Ukur] Bagi setiap target, 1,000 permutasi asal (kiraan dikekalkan) dengan pasangan disampel semula, dan 300 sampel semula pasangan dengan label tetap.

| Ukuran | Nilai |
|---|---|
| SD null per target, AUC_bal (semua 53 target) | .020–.024 (`construction` .041, `based/tech` .034, `although/jordan` .034: sokongan kecil) |
| SD pensampelan pasangan dalam target, label tetap | .011–.022 (≈ .020 bagi target dekat .5) |
| SD bootstrap plug-in bagi purata makro kawalan p=.5 (daripada .504/.501/.505) | **.00085** |
| SD sebenar purata makro p=.5 di bawah null per target | **.0121** (14 kali lebih besar) |

**Peraturan V2 beku di bawah null.** [Ukur] 4,000 simulasi: setiap target kawalan diberi satu AUC yang dicabut daripada bank null permutasinya sendiri, kemudian peraturan beku digunakan (bootstrap persentil 1,000 sampel semula atas 3 target, CI mesti mengandungi .5).

| Kumpulan | Kadar gagal palsu V2 | Pecahan "3 nilai sebelah .5" | Selang null 95% purata makro | Makro diperhati | p dua hujung |
|---|---:|---:|---|---:|---:|
| p=.5 | **.258** | .256 | [.477, .524] | .503 | .82 |
| p=.7 | **.263** | .260 | [.476, .523] | .475 | .043 |
| p=.9 | **.243** | .241 | [.467, .537] | .495 | .80 |
| Sekurang-kurangnya satu kumpulan gagal | **.589** | | | | |

**Kawalan per target.** [Ukur] p dua hujung terhadap null permutasi sendiri: back .83, london 1.00, january .83, up .59, record .73, **did .014** (z = −2.59), made .74, such .95, construction .61. Ambang Bonferroni bagi 9 kawalan ialah .0056, jadi `did` tidak signifikan selepas pembetulan berganda (9 × .014 = .13).

**Kebebasan label kawalan.** [Ukur + kod]
- Dalam `merged_windows`, label kawalan ialah `rng.random() >= p`, dipanggil hanya pada occurrence kawalan. Ia Bernoulli i.i.d. yang tidak bergantung pada konteks, artikel atau pemilihan pasangan. Kebocoran melalui konteks mustahil secara binaan.
- AUC occurrence tunggal posterior cluster lawan label kawalan: .444–.543, semuanya dalam selang permutasi 95% masing-masing (contoh `did` .543 dalam [.438, .561]).
- Ujian chi² label lawan artikel (permutasi, 9 ujian): london p = .004, made p = .016, yang lain ≥ .15. Ini kebetulan kerana label dibina i.i.d. (P(min 9 nilai p ≤ .004) ≈ .035). Pasangan adalah merentas artikel, dan AUC london ialah .501, jadi tiada kesan.
- Arah sisihan p=.7 ialah **di bawah** .5. Kebocoran label melalui konteks akan menaikkan AUC, bukan menurunkannya.

**Kepekaan strata condong.** [Ukur] `lb` = had bawah 95% bootstrap target bagi mssg − null. LOO = keluarkan satu target. Hierarki = sampel semula target, kemudian satu sampel semula pasangan bagi setiap target.

| Strata, jenis | lb beku | lb dikira semula | LOO min (bil. ≤ 0) | lb hierarki | target > q97.5 null sendiri | lb tanpa century, than |
|---|---:|---:|---|---:|---:|---:|
| 50:50 bal | .054 | .053 | .045 (0/15) | .056 | 11/15 | |
| 70:30 bal | .016 | .017 | .009 (0/14) | .012 | 5/14 | .006 |
| 70:30 aa | .007 | .004 | −.003 (4/14) | .001 | 4/14 | −.008 |
| 70:30 bb | .052 | .056 | .046 (0/14) | .052 | 10/14 | .039 |
| **90:10 bal** | **.002** | **.002** | **−.003 (8/15)** | **−.004** | **3/15** | |
| **90:10 aa** | **.001** | **−.001** | **−.003 (11/15)** | **−.005** | **2/15** | |
| 90:10 bb | .043 | .044 | .040 (0/15) | .048 | 8/15; 0/15 di bawah purata null | |

- 90:10 bal bergantung pada beberapa target: `have/german` (z = 5.8), `also/february` (3.0) dan `been/re` (2.9). Enam daripada 15 target berada di bawah purata null sendiri, termasuk `new/dam` .452 (z = −2.1).
- Lulus 70:30 bal tidak runtuh dengan LOO, tetapi ia didorong oleh `century/win` (.873) dan `than/best` (.803). Median lebihan ialah .034.
- **`a_in_v3`:** 15/15 majoriti 90:10 ialah perkataan V3, dan 0/15 dalam 50:50 dan 70:30. "Kecualikan `a_in_v3`" mengosongkan strata 90:10, jadi semakan itu **tidak boleh diuji** dalam fixture ini.
- **Kata fungsi.** Dalam strata lain, 8 target dengan id majoriti < 100 mempunyai purata AUC_aa .589. Spearman id majoriti lawan AUC_aa merentas 44 target rawak ialah ρ = .27, p = .08. Jadi status kata fungsi sahaja tidak jelas menurunkan AUC_aa, tetapi dalam 90:10 ia dikelirukan sepenuhnya dengan kecondongan dan tidak boleh dipisahkan.
- **Siling `probe` bb tidak sah pada kecondongan.** `probe` AUC_bb 90:10 = .475, iaitu di bawah peluang. Logistic regression tanpa pemberat meramalkan majoriti, jadi nisbah kepekaan bb pada 90:10 tidak bermakna sebagai "siling".

## 3. Soalan 1: kritik eksperimen

**[Ukur + Lean] Kegagalan V2 p=.5 ialah artifak kriteria, bukan kebocoran.**
- Ketiga-tiga AUC (.504/.501/.505) berada di atas .5. Mengikut [Lean] B1, setiap purata sampel semula bootstrap kemudian melebihi .5, jadi CI persentil **tidak mungkin** mengandungi .5 walau sekecil mana pun sisihannya. Mengikut [Lean] B2, setiap purata itu juga berada dalam .005 daripada .5.
- Dengan n = 3, SD bootstrap plug-in dianggar daripada sebaran tiga nilai sahaja. Sebaran kebetulan .002 memberi SD .00085, sedangkan SD sebenar di bawah null ialah .012. Bootstrap itu tidak memodelkan hingar pensampelan pasangan dalam target (SD ≈ .02) secara berasingan. Ia hanya melihatnya melalui sebaran yang diperhati, dan sebaran tiga nilai sangat tidak stabil.
- Kadar gagal palsu peraturan beku ialah ≈ 1/4 bagi setiap kumpulan dan **.589** bagi sekurang-kurangnya satu daripada tiga kumpulan. Ini sepadan dengan batas bawah kombinatorik [Lean] B3, iaitu 37/64 = .578. **Peraturan V2 akan gagal lebih kerap daripada lulus walaupun tiada kebocoran langsung.** Kegagalannya tidak bermaklumat.
- Purata makro p=.5 (.503) berada jauh di dalam selang null 95% [.477, .524] (p = .82).

**[Ukur] p=.7 ialah sisihan kecil satu target, dalam arah yang salah untuk kebocoran.**
- Makro .4748 berada tepat di bawah q2.5 null terkumpul (.4757), dengan p dua hujung .043 tanpa pembetulan untuk 3 kumpulan. Dengan Bonferroni (×3) p ≈ .13.
- Ia didorong oleh `did` (.444, p = .014 per target, tidak signifikan selepas pembetulan untuk 9 kawalan). `up` dan `record` (.487, .493) berada dalam null.
- Label dijana i.i.d. (§2), dan AUC di bawah .5 tidak boleh dihasilkan oleh kebocoran konteks ke label.

**[Ukur] Strata condong.**
- **50:50:** teguh terhadap setiap analisis kepekaan.
- **70:30 bal:** teguh secara sederhana (LOO min .009, hierarki .012), tetapi didorong oleh dua target berkesan besar. 70:30 aa rapuh.
- **90:10 bal dan aa: tidak teguh.** lb .002 dan .001 hilang dengan LOO (8/15 dan 11/15 menjadi ≤ 0), dengan bootstrap hierarki (−.004, −.005), malah aa dengan seed bootstrap lain (−.001). Skop "full" bagi 90:10 sah secara mekanikal mengikut peraturan beku, tetapi berada di sempadan keputusan dan tidak patut ditafsirkan sebagai kepekaan majoriti.
- **bb pada 70:30 dan 90:10: teguh** (lb .039–.056 dalam semua analisis, 0/15 target 90:10 di bawah purata null sendiri).
- **Pengeliru.** Dalam 90:10, kecondongan, perkataan V3 dan majoriti kata fungsi dikelirukan sepenuhnya. Kesan bb 90:10 mungkin sebahagiannya mencerminkan "minoriti kata kandungan dalam konteks kata fungsi", iaitu perbezaan konteks yang lebih mudah daripada polisemi sebenar.

**[Inferens] Kesimpulan kritik eksperimen.** Kegagalan V2 disebabkan oleh **kecacatan reka bentuk kriteria V2** (bootstrap persentil atas 3 target), bukan kebocoran label atau topik. p=.7 menunjukkan sisihan kecil yang selaras dengan peluang selepas pembetulan berganda. Status beku `validated = false` kekal. Critic ini tidak mengubahnya dan tidak menggantikan kriteria beku secara retrospektif.

## 4. Soalan 2: tahap hipotesis

**Hipotesis:** "ujian AUC pseudoword dapat mengesan pemisahan sense condong dengan kawalan positif tanpa label".

- **[Ukur] Disokong:** kawalan K = 2 tanpa label mengatasi null pada 50:50 (teguh), dan pada AUC_bb 70:30 dan 90:10 (teguh). Ini kontras dengan V3, di mana 70:30 dan 90:10 gagal. Bezanya, V3 hanya melaporkan AUC seimbang, sedangkan V3b memisahkan aa dan bb.
- **[Ukur] Tidak disokong:** kepekaan majoriti atau seimbang pada 90:10 (bal dan aa tidak teguh). Pemerhatian V3 berulang: K = 2 memotong majoriti.
- **[Inferens] Belum diuji:** sama ada keputusan bb 90:10 dipindahkan ke kecondongan bukan kata fungsi. Pengeliru tidak boleh dipisahkan dalam fixture ini kerana semua majoriti 90:10 ialah kata fungsi atau kata kerap.
- **[Inferens] Status formal:** di bawah peraturan beku, AUC pseudoword masih **tidak boleh ditafsir** (`validated = false`). Bukti critic menunjukkan halangan itu ialah kriteria V2 yang lemah dan bukannya instrumen yang bocor. Namun ini inferens daripada diagnostik selepas melihat data, bukan ujian pra-daftar.
- **Bukti yang akan mengubah kesimpulan:**
  1. Kawalan label rawak baharu dengan bilangan target yang lebih besar dan kriteria berasaskan null yang dipradaftar gagal, iaitu terdapat kebocoran sebenar.
  2. Fixture dengan majoriti 90:10 bukan kata fungsi memberi bb ≈ null.
- **Hipotesis bersaing terkecil:** kesan bb 90:10 datang daripada perbezaan kelas perkataan (kata fungsi lawan kata kandungan), bukan daripada keupayaan umum mengesan sense minoriti.

## 5. Lean

**Fail:** `PseudowordV3bCritic.lean` (scratch, dilog sebagai artifact; tidak ditambah kepada `theory/`). SHA-256 `81b0414a85784098263cb36fddab8bf1e10d884c58c5d5254c5a8a68d1996846`.
- **Persekitaran:** Lean 4.36.0 (commit `611c117`), Mathlib `fc4f59e5`, `import WordEnergy.Boltzmann`. Repo HEAD `1a8ae9a` (tree kotor, fail tidak dijejak; lihat git status).
- **Arahan:** `cd theory && lake env lean <scratch>/s5critic/PseudowordV3bCritic.lean` → **exit 0**, tiada amaran.
- **Semakan:** 8 teorem, tiada `sorry`. `#print axioms` bagi setiap satu memberi `propext`, `Classical.choice` dan `Quot.sound` sahaja (standard, tiada `sorryAx`, tiada `ofReduceBool`).

| Teorem | Kenyataan |
|---|---|
| `resample_mean_gt` | Bagi `n > 0`, `x : Fin n → ℝ`, sebarang sampel semula `idx : Fin n → Fin n`: jika `∀ i, c < x i` maka `c < (∑ i, x (idx i))/n` (B1) |
| `resample_mean_lt` | Simetri: semua di bawah c → setiap purata sampel semula di bawah c (B1) |
| `resample_mean_close` | Jika `∀ i, \|x i − c\| ≤ δ` maka `\|(∑ i, x (idx i))/n − c\| ≤ δ` (B2) |
| `same_side_patterns`, `total_patterns` | Daripada 8 corak tanda `Fin 3 → Bool`, tepat 2 malar (B3) |
| `any_of_three_groups` | `1 − (1 − 2/8)³ = 37/64` (B3) |
| `measured_p05_every_resample_above` / `_close` | Ujian spesifikasi pada nilai diukur .504/.501/.505: setiap purata sampel semula > 1/2 dan dalam .005 daripada 1/2 |

**Skop Lean.**
- B1 menunjukkan bahawa CI bootstrap persentil sentiasa terkandung dalam [min, max] nilai target. Maka V2 gagal secara automatik apabila ketiga-tiga AUC berada sebelah .5. Ini tepat dan bebas data.
- Langkah kebarangkalian dalam B3 (null i.i.d. selanjar simetri → setiap corak berkebarangkalian 1/8, maka gagal palsu ≥ 1/4 dan ≥ 37/64) **tidak** diformalkan. Ia disemak secara numerik: .243–.263 dan .589 (§2).
- Identiti varians bootstrap plug-in (`(1/n)·(1/n)Σ(x − x̄)²`) tidak diformalkan.
- Lean tidak menyemak data, pensampelan, `np.quantile` atau kod Python.

## 6. Satu tindakan seterusnya (bounded)

**Baiki ukuran (repair the measurement): bekukan dan jalankan V2b, iaitu semakan kawalan baharu yang dipradaftar.** V2 beku kekal GAGAL dalam rekod, dan keputusan pasangan rawak V3b tidak dijalankan semula atau diubah.

1. **Kawalan baharu.** Pada split V3b yang sama, ambil 10 perkataan kawalan baharu bagi setiap p ∈ {.5, .7, .9} daripada calon yang belum digunakan (≈ 190 tersedia daripada 274 calon selepas pengecualian, tolak 75 perkataan pasangan baharu dan 9 kawalan V3b). Gunakan seed label baharu. Pilihan dibuat berdasarkan kiraan PW-TRAIN sahaja.
2. **Kriteria dibekukan sebelum run.** Bagi setiap p, purata makro mssg AUC_bal mesti berada dalam selang 95% null terkumpul daripada permutasi per target (purata 10 cabutan null bebas), dengan pembetulan Bonferroni untuk 3 kumpulan (selang 1 − .05/3). Laporkan juga aa dan bb secara deskriptif.
3. **Keputusan.** `validated_v3b2 = V1 ∧ V2b ∧ V3b primary`, dengan V1 dan V3b primary diambil daripada run `de1e0710…` tanpa diubah.
4. **Pelaporan tambahan (deskriptif sahaja, tanpa mengubah peraturan skop).** Labelkan 90:10 bal/aa sebagai "rapuh" mengikut §2, dan nyatakan bahawa siling `probe` bb tidak sah pada 90:10.

Ujian pengeliru kata fungsi (majoriti 90:10 bukan kata fungsi) memerlukan korpus yang lebih besar. Ia bukan sebahagian daripada tindakan ini.

## Penjelasan ringkas

Kita menguji alat ukur dengan "kawalan": perkataan biasa yang diberi label rawak, seperti melambung syiling. Alat ukur yang betul mesti memberi skor kira-kira .5 untuk kawalan ini. Ketiga-tiga kawalan p=.5 memberi .504, .501 dan .505, sangat dekat dengan .5. Masalahnya, peraturan lulus/gagal hanya menggunakan tiga nombor, dan apabila ketiga-tiganya kebetulan berada sedikit di atas .5, peraturan itu pasti gagal (ini dibuktikan dalam Lean). Simulasi menunjukkan peraturan ini akan gagal kira-kira 59% masa walaupun alat ukur sempurna. Jadi kegagalan ini bukan tanda kebocoran. Ia tanda peraturan yang terlalu rapuh. Label rawak dijana tanpa melihat konteks, jadi kebocoran sebenar mustahil. Bagi pasangan rawak, kesan pada 50:50 kukuh. Pada 90:10, kawalan dapat mengenal pasti kemunculan perkataan minoriti, tetapi tidak perkataan majoriti, dan majoriti itu semuanya kata fungsi seperti "have" dan "its", jadi keputusan itu mungkin tidak berlaku pada sense sebenar. Langkah seterusnya ialah semakan kawalan baharu dengan lebih banyak perkataan dan peraturan yang dibekukan lebih awal.

## Artifact

Run MLflow `pseudoword-v3b-critic` (`84eeb2e759ed450dbf0e39be83e36d1f`) dalam eksperimen `word-energy-sense-mechanism-gate`. Ia mengandungi:
- nota ini;
- `v3b_diagnostics.py` / `.json` / `.log`;
- `PseudowordV3bCritic.lean` dan `lean_check.log`.
