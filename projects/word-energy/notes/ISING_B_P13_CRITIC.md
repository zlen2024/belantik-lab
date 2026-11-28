# Critic Pindaan 13 R3 (lengkung kebergantungan guru, IB2-distill)

- **Tarikh:** 28 November 2026. **Branch:** `sense-mechanism-gate` (HEAD `b1789d4`, tree kotor: hanya fail baharu critic ini dan fail tidak dijejak sedia ada).
- **Peranan:** critic skeptikal (AGENT.md "Critic checkpoint"), dipanggil kerana kawalan (IB P10 dari awal) kelihatan sepadan dengan isyarat yang didakwa.
- **Dibaca:** protokol §13 (`64596d7`), `scripts/run_ising_b_teacher_curve.py` (`d3659b3`), `tests/test_ising_b_teacher_curve.py`, `word_energy/ising_selector_b.py`, `word_energy/sense_mixture_b.py::init_params`, `notes/ISING_B_RESULTS.md` (bahagian Pindaan 13), `notes/ISING_B_P12_CRITIC.md`, run keputusan `b1c68f1bdedf4e0eaeeba86da6018a34`, 15 run titik `ising-b-r3-tcurve-U{U}-seed{s}` (teacher/init/checkpoint, hash disemak), gate P10 `c40657b8…`.
- **Persekitaran:** rujukan klasik CPU (enumerasi tepat). Bukan THRML, bukan hardware.
- **Diagnostik post hoc** (scratch `p13critic\`, run MLflow `ising-b-r3-p13-critic`): tidak membaca SemCor, holdout atau window EVAL beku. Nilai EVAL hanya diambil daripada `results.json` yang sudah dilog. Ukuran baharu menggunakan **window generator segar** (seed 99991, 300/center, binaan sama seperti critic terdahulu). Latihan baharu hanya 12 pelajar IB2d0 dengan draw κ alternatif pada guru tetap (resipi beku, TRAIN). **Verdict beku `ib_adds_beyond_teacher` tidak diubah.**

## 1. Kritik eksperimen: adakah verdict itu artefak reka bentuk?

**Kesimpulan ringkas: ya, sebahagian besarnya. Tiada bug dalam `point()`/`curve()`, tetapi tombol "bilangan update guru" menghasilkan guru pada peluang dengan split yang tidak berkaitan sense, jadi aturan beku pada 12/15 titik hanya menguji keupayaan pelajar sendiri. Keupayaan itu lebih rendah daripada IB dari awal (P10).**

### 1a. Semakan bug `point()` / `curve()` — tiada bug
- [Ukur] **Identiti draw pasangan:** `A_T` pada U = 6000 (.8292 / .8125 / .8341) sama tepat dengan min per-center AUC_bal 50:50 B2 dalam gate P10 (.8292 / .8125 / .8341). Jadi `curve()` menghasilkan semula draw pasangan P10.
- [Ukur] **Arm IB2d0:** bagi 15 titik, `init.npz` mempunyai κ = draw P10 `.01·N` (sama tepat) dan π = 0. Hash `teacher.npz`, `init.npz` dan `checkpoint.npz` sepadan dengan `results.json`.
- [Ukur] **Guru vs pelajar:** `A_T` dikira dengan `fB` pada parameter B2_U, `A_S` dengan `fI` pada checkpoint IB, kedua-duanya posterior selector yang sama ditakrif (z = 0 ↔ h = +1). AUC berasaskan TV posterior, jadi simetri tanda tidak relevan. Takrif konsisten.
- [Ukur] Nilai pada window segar mengulangi EVAL dengan rapat (contohnya 17:U100 pelajar .606 vs EVAL .595; 43:U400 .669 vs .654). Keputusan bukan kebetulan sampel EVAL.
- Kosmetik: bagi U < 6000, `teacher_run = student_run` dalam baris (guru dan pelajar dalam satu run). Tiada kesan.

### 1b. Tombol pelemahan: early stopping memberi guru "split rawak", bukan guru "sense lemah"
| U | A_T EVAL (julat seed) | TV komponen 50:50 | \|corr\| posterior guru vs oracle (segar) |
|---|---|---|---|
| 100 | .497–.505 | .05–.06 | .13–.17 |
| 200 | .496–.505 | .14–.16 | .16–.17 |
| 400 | .500–.507 | .21–.24 | .15–.21 |
| 800 | .503–.572 | .38–.40 | .24–.34 |
| 1600 | .601–.645 | .52–.60 | .37–.49 |
| 6000 | .813–.834 | .75 | .72–.73 |

- [Ukur] Pada U = 400, guru sudah mempunyai split bermagnitud TV ≈ .22, tetapi AUC = .50. Bandingkan dengan tombol **shrink** post hoc pada guru penuh: mengecutkan split ke TV .22 (λ = .75) masih memberi AUC .83, dan TV .045 (λ = .95) masih .81 (`p13_knob.json`). Jadi AUC_bal hampir tidak berubah dengan magnitud split. Ia bergantung pada **arah** split.
- [Lean] `equivariant_fix_iterate`: jika langkah kemas kini komut dengan swap komponen, init dengan `t_1 = t_0` tepat tidak akan berpecah. Satu-satunya pemecah simetri dalam B2 ialah offset `.01 ε` (`init_params`). [Inferens] Split awal ialah perturbasi seed yang membesar melalui ketakstabilan, dengan arah yang belum sejajar dengan sense. Ia bukan versi lemah split sense yang akhirnya ditemui. Guru U ≤ 400 berfungsi seperti guru **R0** (split tidak berkaitan sense) dalam critic P12, bukan seperti guru separa.
- [Ukur] Metrik makro juga **bimodal per center**: setiap center 50:50 sama ada diselesaikan (AUC > .8, kebanyakannya ≈ .95–.99) atau berada ≈ .5. B2 penuh menyelesaikan 7/10 center bagi setiap seed. Jadi A_T ≈ .5 + .047 × (bilangan center diselesaikan). Satu center tambahan ≈ +.045, iaitu lebih kurang sama dengan margin .03 + bunyi.

### 1c. "Menambah nilai" di atas guru peluang = keupayaan pelajar sendiri, yang lebih rendah daripada IB dari awal
- [Lean] `chance_teacher_rule`, `chance_teacher_sign`: jika setiap titik guru lemah mempunyai `A_T = c`, syarat min Δ ≥ m setara dengan min `A_S ≥ c + m`, dan Δ > 0 setara dengan `A_S > c`. Dengan c = .5, aturan beku menjadi "pelajar sendiri mempunyai AUC ≥ .53 dan di atas peluang dalam ≥ 2/3 titik". Tiada sebutan guru yang tinggal. [Ukur] 12/15 titik lemah mempunyai A_T .496–.572 (min .511), jadi keadaan ini hampir tepat berlaku.
- [Ukur] **Kawalan (IB2 P10 dari awal, κ draw yang sama):** EVAL .624 / .617 / .664.

| Kumpulan titik (EVAL) | n | min A_T | min A_S | gain vs guru (CI90 bootstrap kluster seed) | gain vs IB2 P10 (CI90) |
|---|---|---|---|---|---|
| Guru peluang (U ≤ 800) | 12 | .511 | .558 | **+.046** [+.018, +.075] | **−.077** [−.105, −.049] |
| Guru separa (U = 1600) | 3 | .616 | .649 | +.032 [+.018, +.047] | +.014 [−.002, +.030] |
| Guru kuat (U = 6000, P12) | 3 | .825 | .806 | −.019 [−.039, +.001] | +.171 [+.140, +.203] |
| Semua lemah (aturan beku) | 15 | .532 | .576 | +.043 [+.019, +.068] | **−.059** [−.088, −.032] |

- [Ukur] Pelajar daripada guru peluang berada **di bawah** IB2 dari awal sebanyak ≈ .08. Distill kepada guru yang hampir tanpa split sense (codes hampir marginal) memberi titik mula yang lebih teruk daripada init P10. Ini konsisten dengan kawalan M0/R0 critic P12 (.51–.62, .52–.53).
- [Ukur] Center yang diselesaikan (segar, AUC > .8): pada U ≤ 800, pelajar menyelesaikan 0–4 center yang **bukan** center yang diselesaikan oleh IB2 P10 (S ∩ P10 = 0 dalam 10/12 titik). Penemuan pelajar sendiri tidak stabil merentas guru (lihat 1d), bukan struktur yang boleh diulang.

### 1d. Bunyi Δ
- [Ukur] SD Δ atas 15 titik lemah = .047; SD seed IB2 P10 = .025; SD seed B2 penuh = .011. Satu center bimodal = ±.045.
- [Ukur] **Bunyi pelajar pada guru tetap** (2 draw κ alternatif × 3 seed × U ∈ {100, 1600}, resipi beku, window segar, `p13_noise.json`): julat makro antara draw ≤ .006 (contohnya 17:U100 .606 / .606 / .607; 43:U1600 .665 / .670 / .666), dan set center yang diselesaikan sama dalam 5/6 guru (43:U1600: center ambang .79–.84 bertukar). Jadi hasil pelajar hampir **deterministik terhadap draw κ** dan ditentukan oleh code/`a` distill, iaitu oleh guru.
- [Ukur] Sebaliknya, merentas U pada guru peluang (A_T sama ≈ .5), A_S berubah .50–.67 dan set center pelajar berubah tanpa corak (contohnya seed 17: U100 menyelesaikan {12, 13}, U200 dan U400 tiada, U800 tiga center). [Inferens] Bunyi Δ yang dominan ialah kepekaan pelajar terhadap code permulaan yang diperoleh daripada guru tanpa maklumat sense, bukan bunyi pengoptimuman. "Keupayaan sendiri" pelajar ialah fungsi kacau titik mula, sama seperti P10.
- [Inferens] Margin .03 lebih kecil daripada SD Δ satu titik (.047) dan satu center (±.045). Ia hanya bermakna sebagai purata atas banyak titik bebas, dan titik dalam seed yang sama berkorelasi (TRAIN dan susunan batch yang sama).

**Jawapan 1:** Verdict `ib_adds_beyond_teacher` ialah **artefak reka bentuk**. (i) Tombol early stopping tidak menghasilkan julat .6–.8 yang diperlukan; 12/15 guru lemah berada pada peluang dengan split yang tidak berkaitan sense. (ii) Pada A_T ≈ .5, aturan beku secara matematik menjadi ujian pelajar sahaja (Lean), dan pelajar itu lebih lemah daripada kawalan IB dari awal. Kawalan sepadan dengan, malah melebihi, isyarat yang didakwa. Verdict beku kekal tercatat, tetapi ia tidak boleh dibaca sebagai H_add.

## 2. Kritik hipotesis: H_copy vs H_add

**Anggaran gain pelajar sebagai fungsi A_T** [Ukur, 3 seed, EVAL]:

| A_T | gain vs guru | gain vs IB dari awal |
|---|---|---|
| ≈ .51 (U ≤ 800) | +.046 [+.018, +.075] | −.077 [−.105, −.049] |
| ≈ .62 (U = 1600) | +.032 [+.018, +.047] | +.014 [−.002, +.030] |
| ≈ .83 (U = 6000) | −.019 [−.039, +.001] | +.171 [+.140, +.203] |

- Gain berbanding guru **menurun** apabila A_T meningkat dan menjadi sifar atau negatif pada guru kuat. Ini corak "pelajar = salinan guru + keupayaan asas kecil sendiri, dengan siling di bawah guru", bukan penguatan.
- **Penguatan guru separa?** [Ukur] Pada U ≤ 1600, guru menyelesaikan 9 center (pool atas seed); pelajar menyelesaikan 7 daripadanya (78%). Center "pelajar sahaja" pada U = 1600: 1 / 0 / 2, setanding kadar penemuan sendiri pada guru peluang (≈ .9 center/titik). Pada U = 6000, pelajar menyelesaikan 7/7, 6/7, 6/7 center guru, dan **0** center tambahan. [Inferens] **Tiada bukti** IB menguatkan guru separa. IB menyalin kebanyakan center guru, kadang-kadang kehilangan satu, dan menambah penemuan sendiri yang tidak stabil merentas guru pada kadar yang tidak meningkat dengan kualiti guru.
- Cerun OLS .78 (tanpa U = 6000: .77) dan corr(A_S, A_T) atas titik lemah .64 adalah konsisten dengan H_copy + pintasan.

**Status:** H_copy (dengan keupayaan asas kecil) **disokong** [Ukur + Inferens]. H_add **tidak disokong**: isyaratnya sepenuhnya diterangkan oleh keupayaan pelajar sendiri pada guru peluang, dan hilang pada guru kuat.

**Hipotesis pesaing terkecil (H_copy+b):** `A_S ≈ .5 + α (A_T − .5) + b(codes)`, dengan α ≈ .8–1 (salinan center guru) dan b ≈ +.04–.06 (penemuan sendiri yang bergantung pada titik mula, ≈ 1 center), b lebih kecil apabila codes distill hampir marginal. Ramalan diskriminatif berbanding H_add: pada guru dengan A_T .65–.80 dan split **arah-sense**, H_copy+b meramalkan Δ menurun hampir linear daripada ≈ b ke ≈ 0 (atau negatif) apabila A_T naik dari .6 ke .8, kerana center yang tinggal untuk ditemui semakin sedikit dan salinan tidak sempurna; H_add meramalkan Δ ≥ .03 merentas julat itu.

**Ujian diskriminatif yang dicadangkan (perlu pradaftar; tidak dijalankan):** tombol **putaran split label-free**. Bagi guru B2 penuh, per center `m_w = (t_w0 + t_w1)/2`, `Δ_w = (t_w0 − t_w1)/2`, `u_w = Δ_w/|Δ_w|`, `r_w` vektor unit rawak ortogon kepada `u_w`; guru `t_wz = m_w ± |Δ_w|(cos θ u_w + sin θ r_w)`. Magnitud split dan TV komponen dikekalkan (TV .75–.84), hanya kandungan sense dicampur dengan split rawak. Kebolehlaksanaan [Ukur, guru sahaja, window segar]: θ = 0/30/45/60/75/90° memberi A_T ≈ .84 / .83 / .78 / .68 / .57 / .51 (3 seed, julat ≤ .03), jadi θ ∈ {45, 55, 65, 75}° merentas .55–.80 secara berterusan. Shrink (λ) **tidak** sesuai: A_T kekal .81–.84 hingga TV .045. Cadangan: 3 seed × 4 θ, distill + IB2d0 resipi beku, tambah IB2 P10 sebagai garis dasar. Aturan dicadangkan: H_add hanya jika min (A_S − A_T) ≥ .03 **dan** min (A_S − max(A_T, A_IB2-scratch)) ≥ .03 atas titik A_T ∈ [.6, .8].

## 3. Implikasi untuk R4 (pseudoword)

- R4 **boleh** diteruskan dengan IB2-distill hanya sebagai ujian **pemindahan guru**, bukan ujian latihan Ising-asli. Dakwaan yang dibenarkan: "dengan code Ising6 yang distill daripada guru klasik label-free B2, selector Ising mengekalkan (≈ 80–100%) pemisahan sense guru". Dakwaan "IB menambah nilai melebihi guru" atau "IB belajar sense sendiri" **tidak** dibenarkan oleh P13.
- Pradaftar R4 mesti merangkumi (selain §3 critic P12: IB2d0 penentu, kawalan M0/R0, laporan guru): (a) **nisbah A_S/A_T** atau Δ sebagai ukuran utama, dengan aturan yang dijangka H_copy (contohnya lulus jika A_S ≥ A_T − .03 dan M0 gagal); (b) IB2 P10 dari awal sebagai garis dasar yang dilaporkan; (c) bilangan center diselesaikan dan pertindihan center pelajar–guru sebagai deskriptif, kerana metrik makro bimodal.
- Wording ISING_B_RESULTS bagi P13 (melalui pindaan bertulis, bukan menulis semula): "verdict beku `ib_adds_beyond_teacher` dicatat, tetapi post hoc ia artefak guru peluang; pelajar berada di bawah IB dari awal pada guru peluang (−.08) dan tidak melebihi guru kuat; data menyokong H_copy dengan keupayaan asas kecil".
- R5 (THRML): tiada perubahan daripada critic P12; tandakan `trained_with_classical_teacher = true`.

## Lean 4

- **Fail:** `theory/IsingBP13Critic.lean` (sha256 `9b2abbca…85ee`). Lean 4.36.0, Mathlib pinned projek (`lake-manifest.json` rev `fc4f59e5…`). Status: kernel-checked di bawah andaian yang dilaporkan.
- **Kenyataan:**
  - Q1 `equivariant_fix_iterate`: bagi `σ step : X → X` dengan `∀ y, step (σ y) = σ (step y)` dan `σ x = x`, maka `∀ n, σ (step^[n] x) = step^[n] x`.
  - Q2a `chance_teacher_rule`: bagi `Finset S`, `s t : ι → ℝ`, jika `∀ i ∈ S, t i = c`, maka `∑ (s i − t i) ≥ m·|S| ↔ ∑ s i ≥ (c + m)·|S|`. Q2b `chance_teacher_sign`: `a − c > 0 ↔ a > c`. Contoh tidak vakum: pelajar .60/.52/.58 dengan guru .5 memenuhi syarat min (m = .03).
- **Arahan:** `lake env lean IsingBP13Critic.lean` dalam `theory/` → exit 0, tiada diagnostik. Probe dengan `#print axioms` (salinan scratch `probe13.lean`) → exit 0: Q1 `[propext, Quot.sound]`; Q2a, Q2b `[propext, Classical.choice, Quot.sound]`. Tiada `sorryAx`.
- **Skop:** Q1 ialah lemma iterasi abstrak; **andaian** bahawa langkah Adam/clip B2 equivariant terhadap swap komponen tidak dibuktikan dalam Lean. Q2 ialah identiti aritmetik tentang aturan keputusan. Lean tidak meliputi AUC, sampel terhingga, dinamik latihan atau saiz keupayaan pelajar.

## Fail scratch dan run
Skrip dan output dalam `C:\Users\MUHAMA~1\AppData\Local\Temp\claude\f923afe8f7ff3cb5\e10ef8fd-21f3-4ebc-8f76-b0d511baf489\scratchpad\p13critic\` (`p13_lib.py`, `p13_diag.py`, `p13_noise.py`, `p13_knob.py`, `p13_stats.py`, `*.json`, `*.log`, `lean_check.log`, `probe13.lean`, `log_p13_critic.py`), dilog sebagai artifact run MLflow `ising-b-r3-p13-critic`.

## Satu tindakan seterusnya (terhad)
**Revise the explanation:** tambah pindaan bertulis pada bahagian Pindaan 13 dalam ISING_B_RESULTS.md bahawa verdict beku ialah artefak guru peluang dan data menyokong H_copy dengan keupayaan asas kecil (pelajar −.08 di bawah IB dari awal pada guru peluang; tiada penguatan guru separa). Selepas itu, jika pengguna mahu menguji H_add secara sah, pradaftar ujian putaran split θ (§2) sebelum sebarang R4.

## Ringkasan bahasa mudah
Ujian ini cuba melemahkan "guru" klasik dengan melatihnya sekejap sahaja, kemudian melihat sama ada model Ising mengatasi guru itu. Masalahnya, guru yang dilatih sekejap hampir tidak tahu apa-apa (tekaan rawak). Jadi "mengatasi guru" hanya bermaksud model Ising lebih baik sedikit daripada tekaan rawak, dan ia sebenarnya lebih teruk daripada model Ising yang dilatih tanpa guru langsung. Apabila guru separa pandai atau sangat pandai, model Ising hanya menyalin kebanyakan apa yang guru tahu dan tidak pernah melebihinya. Jadi kesimpulannya: model Ising menyalin guru, ia tidak menambah kepandaian sendiri yang bermakna.
