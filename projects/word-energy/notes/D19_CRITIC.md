# Critic Diagnostik D19: kontras anchor dalam PW-TRAIN

**Subjek:** `d19-anchor-contrast-pw3b` (`a3adeb54b5b24ff4b305327e8787b451`), semakan sintetik `1bf7fdc95383452ba7dd68581daddd15`, R4 `480712b031e54215bdc4f35ef5ac3bce`. Spec beku ada dalam `SENSE_MECHANISM_GATE_PROTOCOL.md` §D19 (commit `4cee883`), dan kod dalam `scripts/measure_anchor_contrast.py` (commit `dbebed8`). Critic ini bermula pada HEAD `637be7c`.

Run MLflow critic: `d19-critic` = `4315e71099624bf491e91e353d52bd03` (artifact: laporan ini, `lean/D19Critic.lean`, `posthoc/d19_critic_posthoc_results.json`, snapshot skrip).

**Skop critic:** Saya membaca artifact MLflow yang telah dilog. Saya juga menjalankan satu analisis **post hoc** pada PW-TRAIN sahaja (`scripts/d19_critic_posthoc.py`, kira-kira 12 s di CPU). Analisis itu hanya membaca kunci `train_*` V3b dengan hash disemak, dan menggunakan 5 pemisahan artikel beku yang pertama (`SeedSequence([19, s])`, s = 1..5). Saya tidak membuka SemCor, holdout, PW-EVAL atau `eval_*`. Spec dan verdict tidak diubah. Tiada Modal atau cloud digunakan.

Label: **[Ukur]** = diukur daripada artifact atau run post hoc; **[Lean]** = disemak oleh kernel Lean; **[Inferens]** = tafsiran.

## 1. Kod berbanding spec

- [Ukur] `one_direction` memilih c₀/c₁ pada A dengan `d = A0 − A1`. Ia kemudian menilai `r^B` dengan **d yang sama daripada A**, dan dengan `m^B` serta penyebut daripada B. Ini tepat seperti spec ("menggunakan arah `d` daripada A dan `m^B`/penyebut daripada B").
- [Ukur] Perkara berikut juga sepadan dengan spec: ambang ≥ 50 window bagi calon, pengecualian sasaran (ID `b` digabungkan ke `a`, jadi kiraan center `b` ialah 0), 20 × 2 arah, 100 permutasi dan saiz suntikan 100.
- [Ukur] Run R4 yang dirujuk ialah `480712b0…`, dengan n = 44 (`however/haifa` tidak termasuk dalam R4).
- [Inferens] Saya tidak menemui pepijat pelaksanaan. Masalah yang ditemui terletak pada **reka bentuk ukuran yang dibekukan**, bukan pada kod.

## 2. Soalan 1: kritik eksperimen

### 2.1 Pemilihan dan penilaian berkongsi hingar arah d (winner's curse tidak dibuang)

- [Inferens] Tulis `d_A = s + e`, dengan s ialah kontras origin sebenar dan e ialah hingar sampel separuh A. Bagi calon c dengan sisihan stabil `η_c = P_c − m`, nilai `r^A(c)` mengandungi `⟨η_c, e⟩`. Pemilihan argmax/argmin pada A memilih calon yang η-nya sejajar dengan e.
- [Inferens] Profil calon pada B (`P_c^B ≈ P_c^A` bagi perkataan kerap) digunakan bersama **e yang sama** dalam pengangka `r^B`. Akibatnya, penjajaran dengan hingar terbawa ke separuh "nilai".
- [Inferens] Penyebut B, `⟨(B0−B1)/2, d_A⟩ ≈ ‖s‖²/2`, tidak mengandungi `‖e‖²`. Maka R membesar apabila hingar menguasai d.
- [Ukur] Kebolehulangan arah, iaitu `rel = ⟨(B0−B1)/2, d_A⟩ / (‖d_A‖²/2)`:
  - median .39 / .40 / .37 bagi strata 50:50 / 70:30 / 90:10;
  - kira-kira .0 bagi kawalan (median −.018).

  Jadi kira-kira 60% daripada ‖d_A‖² ialah hingar yang tidak berulang pada B.
- [Ukur] |R| beku berkorelasi kuat secara negatif dengan rel merentas 45 sasaran random (Spearman **−.76**, p = 2e−9). Contohnya, `however/haifa` (R = 13.2) mempunyai rel .08, `home/away` (R = 4.5) mempunyai rel .11, dan `based/tech` (R = −5.5) mempunyai penyebut negatif dalam 2/10 arah. R kawalan yang besar (hingga −176) datang daripada rel ≈ 0.
- [Ukur] Dua varian tanpa hingar arah yang dikongsi (post hoc, median per sasaran, 5 pemisahan):
  - **Rind**: calon yang sama, tetapi d dianggar semula pada B. Median strata .28 / .24 / .33. Varian ini teratenuasi kerana penyebutnya mengandungi ‖e_B‖².
  - **R3**: A dibahagi lagi mengikut artikel. Calon dipilih pada A1, arah diambil daripada A2, dan profil dinilai pada B, jadi ketiga-tiganya bebas. Median strata **.39 / .34 / .45** (IQR kira-kira .2–.8).
- [Ukur] Hanya 9/45 sasaran mempunyai R3 > 1, berbanding 27/45 bagi R beku. Kawalan R3 masih tidak stabil (−2.8 / −.27 / .79), kerana penyebut kekal kira-kira 0 apabila tiada kontras.
- [Inferens] Andaikan nilai suntikan beku (kira-kira 1 / .5 / 0) boleh dipindahkan ke R3. Ini munasabah kerana profil suntikan juga bebas daripada arah. Dengan andaian itu, R3 jatuh pada **"separa, setara p75"** (titik tengah ≈ .25–.27 dan ≈ .78–.80), bukan "seperti anchor tulen". Bacaan ini tidak dikalibrasi secara rasmi kerana suntikan tidak diulang dalam skema R3.

### 2.2 Perbandingan jalur tidak setara

- [Inferens] Median R ialah statistik **maksimum terpilih** atas kira-kira 580 calon. Sebaliknya, r_inj ialah nilai center suntikan **tanpa pemilihan**. Membandingkan kedua-duanya membandingkan dua kuantiti yang berlainan.
- [Ukur] Semakan sintetik lulus (pure 1.01, p75 .49, mixed .15). Namun ia tidak menguji keadaan pw3b, iaitu rel kira-kira .4, V = 2000 dan kira-kira 4 cue setiap window.

### 2.3 R > 1 dan Lean

- [Lean] `r_mixture`: bagi sebarang fungsi linear f (termasuk ⟨·, d⟩ dengan d bising), campuran `p•P0 + (1−p)•P1` memberi r = 2p − 1 tepat, dengan syarat f(P0 − P1) ≠ 0.
- [Lean] `abs_r_mixture_le_one`, `not_mixture_of_one_lt_abs` dan `abs_R_le_one_of_mixtures` membuktikan: |r| > 1, atau R > 1, bermakna sekurang-kurangnya satu calon **bukan** campuran tepat bagi P0 dan P1 pada separuh itu.
- [Inferens] Teorem ini mengenai profil **tepat**. Profil sampel perkataan sebenar hampir tidak pernah menjadi campuran tepat bagi profil sampel B0/B1. Bagi campuran populasi dengan sisihan sampel η, r = 2p − 1 + ⟨η, d⟩/penyebut, dan nilai ini tidak terbatas.
- [Inferens] Oleh itu, bacaan awal bahawa calon terpilih "lebih ekstrem sepanjang d daripada origin itu sendiri" **tidak terbukti**. R > 1 diterangkan secukupnya oleh penjajaran η dengan hingar d_A, ditambah penyebut yang kecil (§2.1).

### 2.4 Calon yang dipilih: perkataan "outlier profil" generik, bukan stopword

- [Ukur] Cue sudah mengecualikan 30 perkataan teratas (`stop = words[:30]`). Pangkat kekerapan calon terpilih mempunyai median 523, dan hanya 1.8% < 100. Jadi ia bukan kesan stopword secara langsung.
- [Ukur] Perkataan yang sama dipilih berulang kali merentas sasaran yang tidak berkaitan. Daripada 1080 pilihan (54 sasaran × 10 arah × 2), kiraannya ialah: `does` 128, `york` 69, `rather` 51, `mph` 45, `battalion` 44, `either` 40, `tour` 40.
  - Contoh: `however/haifa` memilih `does` 10/10 kali.
  - `new/dam` memilih `times`.
  - Kawalan juga memilih `york`, `does` dan `rather`.
- [Inferens] Perkataan ini mempunyai profil cue yang tertumpu, seperti york → "new" dan does → "not". Norma ‖P_c − m‖ yang besar memberi unjuran besar pada hampir semua arah. Ia bukan anchor khusus sasaran.
- [Ukur] Spec menyatakan "perkataan tidak berkaitan → r ≈ 0". Itu tidak berlaku: median |r^B| atas **semua** calon ialah .12–.93 bagi sasaran random dan 1.1–16 bagi kawalan.
- [Inferens] Banyak pasangan V3b terdiri daripada perkataan fungsi dan perkataan kandungan (one/project, have/german, not/further, its/among). Arah d itu sebahagian besarnya paksi sintaksis/POS.

### 2.5 Kebocoran artikel

- [Ukur] Pemisahan 135/135 tidak bertindih. Ini disemak oleh fixture, dan kod membina profil calon dan sasaran dari artikel separuh masing-masing.
- [Inferens] Tiada kebocoran **artikel**. Kebocoran sebenar datang daripada **arah** d_A (§2.1).

### 2.6 Suntikan

- [Ukur] Liputan pure1 (origin minoriti) ialah 12/15, 6/15 dan 5/15. Median pure1 bagi 70:30 (.85 dipulihkan) dan 90:10 hanya berasaskan 5–6 sasaran.
- [Ukur] Kadar pure dipulihkan ialah .05–.28 (kecuali .85 di atas). Median R^A terpilih (½ beza) ialah .50–.64.
- [Inferens] Pada A, r^A suntikan pure dijangka kira-kira rel ≈ .4, kerana penyebut A mengandungi ‖e_A‖². Sebaliknya, calon sebenar mendapat r^A tambahan daripada penjajaran hingar. Inilah sebab center suntikan jarang dipilih.
- [Inferens] Jadi kadar dipulihkan mengukur **persaingan pemilihan dengan hingar**, bukan ketulenan perkataan sebenar.

### 2.7 Null permutasi dan pengesanan

- [Ukur] Pengesanan G (21/45 random berbanding 0/9 kawalan) menggunakan prosedur pilih/nilai yang sama di bawah null, jadi winner's curse turut dikira dalam null. Kawalan 0/9 konsisten dengan kadar 5% (P(0/9 | .05) ≈ .63). **Ujian ini sah secara dalaman.**
- [Inferens] Ujian ini hanya menyoal sama ada origin boleh ditukar ganti. Bagi dua perkataan yang berbeza, H0 itu hampir pasti palsu, jadi pengesanan ialah ukuran **kuasa** ("ada calon yang condong sepanjang kontras"). Ia tidak mengukur ketulenan anchor.
- [Inferens] Permutasi merentas artikel memecahkan pengelompokan origin mengikut artikel. Kawalan, yang berlabel iid, tidak menguji kesan itu. Kesannya pada G mungkin konservatif kerana hingar artikel yang tidak berulang melemahkan d̂ sebenar, tetapi ia belum diuji.

### 2.8 Korelasi R4

- [Ukur] Bagi AUC_bal IB2s, sisihan piawai antara 3 seed mempunyai median .019, berbanding sisihan antara sasaran .083. Jadi hingar sebelah AUC kecil, dan masalah utama ada pada sebelah R.
- [Ukur] R beku dikuasai oleh 1/rel: ρ(R, ‖P0 − P1‖) = −.51 dan ρ(|R|, rel) = −.76. Maka ρ(R, AUC) = −.11 tidak boleh ditafsir.
- [Ukur] Korelasi post hoc (n = 44):

  | Ukuran | IB2s | B2 | IB2s − B2 |
  |---|---|---|---|
  | G mentah | +.30 (p = .05) | +.17 | −.02 |
  | R3 | +.10 | +.06 | +.03 |
  | Rind | +.09 | — | — |

- [Ukur] Strata dicampur. Julat AUC_bal 90:10 sempit (.48–.62). Dalam strata, ρ(G, IB2s) ialah +.07 (50:50), +.48 (70:30, n = 14) dan +.12 (90:10).
- [Inferens] Tiada ukuran yang meramal **kelebihan khusus IB** (IB2s − B2). Ramalan mekanisme anchor P17/P18 sepatutnya khusus kepada IB, kerana B2 tidak memerlukan anchor dalam P17.

**Verdict eksperimen [Inferens]:**
- Bacaan beku "seperti anchor tulen" ialah **artifak reka bentuk ukuran**. Arah d dikongsi antara pilih dan nilai, penyebut tidak stabil (rel ≈ .4), dan statistik terpilih dibandingkan dengan suntikan yang tidak dipilih.
- Pengesanan G sah, tetapi hanya menunjukkan wujudnya kecondongan, bukan ketulenan.
- Ukuran tanpa kebocoran (R3) memberi kira-kira .34–.45, iaitu "separa", tetapi ia belum dikalibrasi secara rasmi.
- Korelasi R4 dengan R beku tidak bermaklumat.

## 3. Soalan 2: kritik hipotesis

- **Ramalan yang gagal [Ukur]:** ρ(R, AUC IB2s) > 0. Nilai yang diperhatikan ialah −.11.
- [Inferens] Ramalan ini gagal pada ukuran yang tidak sah (§2.1, §2.8). Jadi ia **tidak menyangkal** penjelasan kontras marginal anchor P17/P18. Penjelasan itu **masih belum diuji** dalam pw3b.
- [Inferens] Ukuran post hoc yang lebih bersih (R3, Rind) juga tidak menunjukkan kaitan khusus IB: ρ dengan IB2s − B2 ialah kira-kira .03, n = 44. Ini isyarat lemah yang **tidak menyokong** hipotesis, bukan sangkalan. Kuasa ujian rendah, R3 masih bising, dan D19 mengukur kewujudan kontras dalam korpus, bukan sama ada IB menggunakannya (spec melarang dakwaan itu).
- **Hipotesis pesaing terkecil [Inferens]:** kejayaan R4 IB2s per sasaran mengikut **keterpisahan origin generik**, iaitu sejauh mana konteks a dan b berbeza (contohnya pasangan perkataan fungsi dan perkataan kandungan). Keterpisahan ini dikongsi dengan B2, dan tidak memerlukan center lain yang tulen.
  - [Ukur] Petunjuk: G berkorelasi dengan IB2s (+.30) dan B2 (+.17), tetapi tidak dengan IB2s − B2 (−.02). ‖P0 − P1‖ berkorelasi dengan B2 (+.35) dan dengan IB2s − B2 (−.28).
- **Bukti yang akan mengubah kesimpulan [Inferens]:** ukuran anchor yang dibaiki, bebas kebocoran dan dikalibrasi dengan suntikan yang melalui pemilihan yang sama, yang meramal IB2s − B2 per sasaran (ρ > 0 dengan CI tidak merangkumi 0). Bukti yang lebih kuat ialah intervensi PW-TRAIN yang mengeluarkan atau meneutralkan center anchor teratas, lalu menurunkan R4 IB tetapi bukan B2.

## 4. Lean

- Fail `theory/D19Critic.lean` (sha256 `c57963572cdb52aaa5a76d0601164a59debb866bea71bd49aec9d003fff2defc`). Lean 4.36.0, Mathlib `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`.
- Import: `Mathlib.Analysis.SpecialFunctions.Log.Basic`, `Tactic.FieldSimp`, `Ring` dan `Linarith`. `import Mathlib` penuh tidak dibina dalam `.lake`. Percubaan pertama menggunakannya dan gagal dengan "Mathlib.olean does not exist", jadi import khusus digunakan.
- Arahan:
  - `cd theory && lake env lean D19Critic.lean`: **exit 0**, tanpa amaran.
  - Probe `{ cat D19Critic.lean; echo '#print axioms …'; } | lake env lean --stdin`: exit 0.
- Teorem: `r_mixture`, `abs_r_mixture_le_one`, `not_mixture_of_one_lt_abs`, `abs_R_le_one_of_mixtures`, `r_smul_dir` (r tidak berubah apabila d diskalakan) dan `r_den_zero` (penyebut sifar memberi 0 dalam Lean, tetapi NaN dalam kod). Ada juga satu contoh berjawapan diketahui, r = 5.
- Axiom untuk keenam-enam teorem: `propext`, `Classical.choice`, `Quot.sound`. Tiada `sorryAx`, dan tiada `sorry` dalam fail.
- **Skop [Lean/Inferens]:** algebra linear tepat atas ℝ, dengan f arbitrari yang mewakili ⟨·, d⟩. Ia tidak membuktikan apa-apa tentang hingar sampel, pemilihan, floating point, R4 atau hardware. Status: teorem yang disemak kernel di bawah andaian yang dilaporkan.

## 5. Tindakan seterusnya (satu, terbatas)

**Baiki pengukuran (repair the measurement).** Pradaftar D19b pada PW-TRAIN sahaja, tanpa latihan. Kandungannya:
- **Pemisahan artikel tiga hala:** pilih pada A1, arah pada A2, nilai pada B.
- **Median, bukan purata, atas arah.**
- **Suntikan yang melalui prosedur pemilihan yang sama,** dengan jalur ditentukan oleh R terpilih bagi suntikan, atau R terpilih di bawah null.
- **Laporan rel per sasaran,** dengan ambang rel beku untuk kelayakan.
- **Kawalan tambahan berlabel origin berkelompok mengikut artikel.**

Tafsiran hubungan dengan R4 hanya dibuat pada IB2s − B2.
