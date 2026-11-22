# R4a langkah 3: fixture pseudoword dan pengesahan ujian AUC

22 November 2026. **Tiada latihan model Ising atau vector.** SemCor tidak dibaca.
- Spesifikasi dibekukan dalam commit `0642a49`.
- Pembaikan bug seeding k-means++ dalam commit seterusnya: `1 − cos` diclip ke ≥ 0. Spesifikasi tidak berubah.
- Run MLflow: fixture `1bc4d785bb8a4ca2a92fbf596a5b59c1`, validasi `12450c5e37a9481893b2be0da2ece40f`.
- Skrip: [build_pseudoword_fixture.py](../scripts/build_pseudoword_fixture.py), [validate_pseudoword_auc.py](../scripts/validate_pseudoword_auc.py).

## Fixture

- **Artikel:** 540 artikel fit dibahagi 270 PW-TRAIN / 270 PW-EVAL. Bilangan window: 574,640 / 539,627.
- **Pseudoword:**
  - 15 pasangan "sukar" (kosinus PPMI-SVD tinggi), contohnya united/states, road/highway, km/miles, two/four;
  - 30 pasangan rawak (10 bagi setiap strata 50:50, 70:30 dan 90:10, mengikut kiraan PW-TRAIN).
- **Kawalan label rawak:** 9 perkataan tunggal dengan label rawak, p = .5, .7 dan .9.
- **Had:** tiada POS dan WordNet. Pasangan sukar ialah proksi distributional, dan kebanyakannya ialah kolokasi atau kata fungsi. Pasangan rawak 90:10 sering menggabungkan kata fungsi kerap dengan kata kandungan.

## Keputusan (AUC makro; null = permutasi label dalam target)

| Kumpulan | n | Oracle | Blind | ctx_cos | MSSG (K=2) | MSSG − null, CI 95% | Median TV G2 oracle |
|---|---:|---:|---:|---:|---:|---|---:|
| rawak 50:50 | 9 | 1 | .5 | .549 | **.584** | [.055, .116] | .333 |
| rawak 70:30 | 10 | 1 | .5 | .555 | .524 | [−.005, .055] | 0 |
| rawak 90:10 | 10 | 1 | .5 | .581 | .507 | [−.014, .032] | 0 |
| sukar 50:50 | 5 | 1 | .5 | .509 | .496 | [−.036, .025] | 0 |
| sukar 70:30 | 4 | 1 | .5 | .496 | .510 | [.006, .017] | 0 |
| sukar 90:10 | 5 | 1 | .5 | .500 | .512 | [−.016, .035] | 0 |
| kawalan p = .5 | 3 | 1 | .5 | .511 | .507 | [−.006, .020] | 0 |
| kawalan p = .7 | 3 | 1 | .5 | .512 | .491 | [−.036, .011] | .333 |
| kawalan p = .9 | 3 | 1 | .5 | .498 | .516 | [−.009, .060] | 0 |

**Semakan beku:**
- **V1 (oracle = 1, blind = .5): lulus.**
- **V2 (kawalan rawak mengandungi .5): lulus.**
- **V3 (MSSG > null dalam ketiga-tiga strata rawak): GAGAL.** MSSG lulus hanya pada 50:50.
- Oleh itu `validated = false`. Mengikut spesifikasi, ujian AUC **belum boleh ditafsir** dengan kawalan positif ini.

## Tafsiran

- **[Ukur] Alat ukur AUC sendiri berkelakuan betul.** Oracle = 1 dan blind = .5 dalam semua kumpulan. Kawalan label rawak memberi ≈ .5. Null tertumpu sekitar .50 (q97.5 ≈ .51–.54).
- **[Ukur] G2 median disahkan gagal secara empirik**, selaras dengan Lean L2. Malah oracle yang **sempurna** mendapat median TV = 0 pada 70:30 dan 90:10, dan hanya ⅓ target 50:50 mendapat median 1.
- **[Ukur] Kawalan positif MSSG (k-means K=2) lemah, dan gagal pada sense condong.**
  - AUC .58 pada 50:50, tetapi ≈ null pada 70:30 dan 90:10.
  - Sebaliknya, `ctx_cos` (tanpa clustering) **naik** dengan kecondongan: .55 → .58.
- **[Inferens]** Dua punca yang mungkin:
  1. k-means K=2 cenderung memisahkan data kepada dua bahagian bersaiz hampir sama. Ia tidak menangkap sense minoriti 10%.
  2. Vector PPMI-SVD daripada 270 artikel lemah, dan pasangan rawak kerap melibatkan kata fungsi yang konteksnya kabur.
- **[Ukur] Pasangan sukar** ≈ .5 untuk semua kaedah. Ia memang sukar, atau proksi distributional memilih pasangan yang konteksnya tidak boleh dibezakan.

**Keputusan menurut protokol:** semakan pra-daftar gagal, jadi checkpoint critic dipanggil (AGENT.md). Reka bentuk A (Du-f) dan B ditangguhkan sehingga ada kawalan positif yang sah atau tafsiran yang disemak.

## Keputusan critic (run `93c51a94849a49f6883d7771950378ce`)

Butiran penuh dalam [PSEUDOWORD_V3_CRITIC.md](PSEUDOWORD_V3_CRITIC.md).

**Alat ukur AUC sah.** Kegagalan V3 berpunca daripada kawalan positif k-means K=2 yang lemah, bukan daripada ralat pengukuran.

**Bukti:**
- **k-means sentiasa membahagi hampir sama rata.** Cluster besarnya memegang .57–.60 occurrence, berbanding prevalens sebenar .52/.69/.87. ARI dengan asal ialah .14/.05/.01.
- **Pembahagian sebenar bukan optimum k-means.** Objektif k-means bagi pembahagian sebenar lebih rendah daripada bagi pembahagian yang k-means temui.
- **Vector memang membawa isyarat.** Probe logistik berlabel PW-TRAIN mencapai AUC .64/.67/.74. Ini siling diskriptif dengan maklumat oracle, bukan kawalan positif.
- **Kenapa AUC runtuh pada sense condong.** Pada 90:10, 98% pasangan asal-sama ialah pasangan majoriti–majoriti.
- **Kenapa `ctx_cos` naik dengan kecondongan.** Strata 90:10 bercampur dengan jenis perkataan, kerana kata fungsi mendominasi strata itu.

**Lean:** [PseudowordV3Critic.lean](../theory/PseudowordV3Critic.lean) mengandungi 7 teorem. Ia lulus dengan exit 0, tiada `sorry`, dan hanya axiom standard.

**V3 kekal GAGAL.** Tindakan seterusnya yang dicadangkan ialah V3b yang dipradaftar:
- pasangan dan split baharu;
- AUC majoriti-pasangan dan minoriti-pasangan bagi setiap strata;
- probe PW-TRAIN sebagai siling diskriptif.

## V3b: pengukuran dibaiki dan dipradaftar (run `de1e071003594d52a4f055e71a885cfd`)

**Spec.** Dibekukan dalam [validate_pseudoword_v3b.py](../scripts/validate_pseudoword_v3b.py), commit `eed7326`, sebelum run.
- Split baharu `pseudoword-split-v3b:`.
- Seed 20261126.
- 15 pasangan rawak bagi setiap strata. Semua perkataan V3 dikecualikan, kecuali ahli majoriti 90:10.
  - **Pengecualian itu ditetapkan sebelum skor dikira**, berdasarkan kiraan PW-TRAIN sahaja. Pasangan 90:10 memerlukan majoriti ≥ ~1,140 kemunculan, dan kesemua 17 perkataan sekerap itu sudah dipakai oleh V3.
  - Akibatnya, kesemua 15 majoriti 90:10 ialah perkataan V3 dan kata fungsi/kerap (one, have, not, its, been…).
- AUC dilaporkan dalam tiga bentuk: seimbang (`bal`), `aa` (majoriti–majoriti lawan `ab`) dan `bb` (minoriti–minoriti lawan `ab`).
- Probe berlabel ialah siling deskriptif sahaja.

**[Ukur] Keputusan.** MSSG − null dilapor dengan had bawah 95%.

| Kumpulan | n | prevalens | MSSG bal | had bawah | MSSG aa | had bawah | MSSG bb | had bawah | probe bal | `ctx_cos` bal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rawak 50:50 | 15 | .53 | .597 | .054 | .585 | .040 | .587 | .034 | .661 | .550 |
| rawak 70:30 | 14 | .72 | .569 | .016 | .565 | .007 | .602 | .052 | .669 | .579 |
| rawak 90:10 | 15 | .88 | .520 | .002 | .516 | .001 | .568 | .043 | .696 | .556 |
| kawalan p=.5 | 3 | .50 | .503 (CI [.5014, .5049]) | | .490 | | .490 | | .497 | .495 |
| kawalan p=.7 | 3 | .71 | .475 (CI [.444, .493]) | | .488 | | .497 | | .514 | .504 |
| kawalan p=.9 | 3 | .90 | .495 (CI [.476, .505]) | | .483 | | .499 | | .510 | .481 |

- Null bagi setiap kumpulan ialah .498–.502.
- `however/haifa` dikecualikan kerana ada 0 kemunculan minoriti dalam PW-EVAL.

**Semakan beku:**
- V1 **lulus**.
- V3b primary (50:50) **lulus**.
- V2 **GAGAL**. Kawalan p=.5 (AUC per target .504/.501/.505) dan p=.7 (.487/.493/.444) mempunyai CI bootstrap target yang tidak merangkumi .5.

Jadi `validated = false`. Skop strata secara mekanikal ialah `full` untuk ketiga-tiga strata, tetapi peraturan beku menyatakan **AUC pseudoword belum boleh ditafsir** apabila `validated` palsu.

**[Inferens, menunggu critic]**
- Sisihan kawalan sangat kecil (≤ .006 pada p=.5), dan semuanya jauh di bawah q97.5 null permutasi (.52).
- Bootstrap atas 3 target hanya mengambil kira variasi antara target. Variasi pensampelan pasangan dalam target diabaikan, jadi CI-nya terlalu sempit.
- Ini kelihatan seperti kecacatan kriteria V2, bukan kebocoran. Namun ia belum disahkan.
- Kontras dengan V3: 70:30 dan 90:10 kini lepas null, dan AUC_bb paling jelas (.602 dan .568). Kesan `bal` 90:10 pula sangat kecil (had bawah .002) dan dikelirukan dengan majoriti kata fungsi.

Critic checkpoint dipanggil (AGENT.md). Rujuk [PSEUDOWORD_V3B_CRITIC.md](PSEUDOWORD_V3B_CRITIC.md).

## Critic V3b dan V2b: ujian pseudoword kini sah, dengan had

**Critic** (run `84eeb2e759ed450dbf0e39be83e36d1f`, [PSEUDOWORD_V3B_CRITIC.md](PSEUDOWORD_V3B_CRITIC.md)):
- **[Ukur] Kegagalan V2 berpunca daripada kriteria, bukan kebocoran.**
  - Bootstrap atas 3 target mengabaikan hingar pensampelan pasangan. SD bootstrapnya .00085, sedangkan SD null sebenar ialah .012.
  - Di bawah null tulen, peraturan V2 beku akan gagal ~59% masa sekurang-kurangnya satu daripada tiga kumpulan.
- **[Lean]** 8 teorem (B1–B3) dalam [PseudowordV3bCritic.lean](../theory/PseudowordV3bCritic.lean): exit 0, tiada `sorry`, axiom standard sahaja.
  - Jika ketiga-tiga AUC kawalan berada pada sisi yang sama dengan .5, V2 gagal secara automatik.
  - Kebarangkalian sekurang-kurangnya satu kumpulan gagal ialah 37/64.
- **[Ukur] Kekukuhan.**
  - 50:50 `bal` dan 90:10 `bb` kukuh: leave-one-out dan bootstrap hierarki masih > 0.
  - 70:30 `bal` sederhana.
  - 90:10 `bal` dan `aa` **rapuh**: had bawah hierarki < 0.
  - Probe bukan siling sah bagi `bb` pada 90:10 (.475).

**V2b** (spec beku `acc1ca9`, run `1bfefd214c84410fb1b8d9357bb88fde`):
- Kawalan ialah 10 perkataan baharu bagi setiap p. Kriterianya: makro AUC mesti berada dalam selang null permutasi pusat (1 − .05/3).

| p | n | MSSG makro | selang null | p dua hujung |
|---|---:|---:|---|---:|
| .5 | 10 | .497 | [.484, .513] | .66 |
| .7 | 10 | .501 | [.484, .516] | .90 |
| .9 | 9 (`guitar` dikecualikan) | .502 | [.479, .521] | .82 |

V1c lulus dan V2b lulus, jadi **`validated_v3b_v2b = true`**. V2 asal kekal direkod sebagai GAGAL.

**Skop yang boleh dipakai untuk model seterusnya (Du-f, B):**

| Strata | Boleh dilapor | Status |
|---|---|---|
| 50:50 | AUC `bal`, `aa`, `bb` | sah |
| 70:30 | `bal` dan `bb` sah; `aa` rapuh | `bal` sederhana |
| 90:10 | **`bb` sahaja** sebagai bukti kepekaan; `bal` dan `aa` hanya deskriptif (rapuh) | majoriti semuanya kata fungsi (dikelirukan) |

Model mesti dibanding dengan kawalan K=2 k-means pada fixture V3b yang sama. Model yang memisahkan sense dijangka sekurang-kurangnya menyamai kawalan ini.
