# Prompt untuk Astra (GPT-6.2): kritik langkah 3 (validasi pseudoword AUC)

> Salin semua di bawah garisan ke chat Astra.

---

Hai Astra. Ini sambungan kerja Word Energy, sesi Claude Code `e10ef8fd-21f3-4ebc-8f76-b0d511baf489`, cabang `sense-mechanism-gate`. Kau pernah tulis `notes/ASTRA_FULL_TEXT_REVIEW.md`, dan pelan kerja kita ada dalam `notes/RESEARCH_SUPPORT_PLAN.md`: §1–6 ialah pelan kau, dan §7 ialah gabungan Claude + Astra. Kita sudah selesaikan **langkah 3** (set data pseudoword dan validasi ujian AUC). Aku nak kau **kritik langkah 3 secara bebas** sebelum keputusannya dipakai untuk Du-f (langkah 4) dan B.

Root projek: `C:\Users\MuhamadDanielHakimiB\Desktop\master\projects\word-energy`. Kesemua path di bawah adalah relatif kepada root ini.

## Fail yang perlu dibaca

**Pelan dan konteks**
- `notes/RESEARCH_SUPPORT_PLAN.md`: §4 (reka bentuk pseudoword), §7.4 (susunan kerja), §7.6 dan §7.7 (status)
- `notes/ASTRA_FULL_TEXT_REVIEW.md` dan `notes/LITERATURE_READING_NOTES.md` (perangkap T1–T10)
- `AGENT.md` di `master/`: peraturan critic checkpoint, pengasingan tier, MLflow

**Keputusan dan critic langkah 3**
- `notes/PSEUDOWORD_AUC_VALIDATION.md`: semua keputusan V1/V2/V3, V3b dan V2b
- `notes/PSEUDOWORD_V3_CRITIC.md`: critic bagi kegagalan V3
- `notes/PSEUDOWORD_V3B_CRITIC.md`: critic bagi kegagalan V2 dalam V3b

**Skrip (spec beku dalam docstring setiap satu)**
- `scripts/build_pseudoword_fixture.py`: fixture V3 (commit `0642a49`)
- `scripts/validate_pseudoword_auc.py`: validasi V3 (`0642a49`; pembetulan k-means++ dalam commit berasingan)
- `scripts/validate_pseudoword_v3b.py`: fixture dan validasi V3b (`eed7326`)
- `scripts/validate_pseudoword_v2b.py`: kawalan V2b (`acc1ca9`)

**Lean (Lean 4.36.0, Mathlib `fc4f59e5`; `cd theory && lake env lean <fail>`)**
- `theory/SenseGateObjectiveAudit.lean`: L1 (frequency share) dan L2 (`p² + (1−p)² ≥ ½`, had median)
- `theory/PseudowordV3Critic.lean`: C1–C3 (AUC oracle = 1, campuran aa/bb, contoh balas k-means)
- `theory/PseudowordV3bCritic.lean`: B1–B3 (bootstrap 3 target, 37/64)

**MLflow** (SQLite tempatan, eksperimen `word-energy-sense-mechanism-gate`)

| Run | Id |
|---|---|
| fixture V3 | `1bc4d785bb8a4ca2a92fbf596a5b59c1` |
| validasi V3 | `12450c5e37a9481893b2be0da2ece40f` |
| critic V3 | `93c51a94849a49f6883d7771950378ce` |
| V3b | `de1e071003594d52a4f055e71a885cfd` |
| critic V3b | `84eeb2e759ed450dbf0e39be83e36d1f` |
| V2b | `1bfefd214c84410fb1b8d9357bb88fde` |

## Tindakan dan keputusan yang kita ambil dalam langkah 3

1. **Fixture V3.**
   - 540 artikel fit dibahagi 270 PW-TRAIN / 270 PW-EVAL.
   - Pasangan rawak (10 bagi setiap strata 50:50, 70:30, 90:10), pasangan sukar (deskriptif) dan 9 kawalan label rawak.
   - Gabungan b→a dibuat sebelum window dibina.
2. **Perubahan sebelum run pertama.** Null diubah daripada permutasi dalam artikel kepada permutasi dalam target, kerana pasangan merentas artikel dan null asal akan mewarisi topik.
3. **Pembetulan bug.** k-means++ crash kerana `1−cos` negatif kecil. Kita clip pada 0; spec tidak berubah.
4. **Keputusan V3.** V1 dan V2 lulus, tetapi **V3 GAGAL**. Kawalan positif MSSG (k-means K=2) ≈ null pada 70:30 dan 90:10.
   - **Critic:** alat ukur sah. k-means sentiasa membahagi hampir sama rata, dan pada 90:10 98% pasangan sama-asal ialah `aa`.
   - **Cadangan critic:** V3b.
5. **V3b.** Split baharu, seed 20261126, 15 pasangan bagi setiap strata, dan semua perkataan V3 dikecualikan.
   - **Pengecualian sebelum skor:** majoriti 90:10 perlu ≥ ~1,140 kemunculan, dan kesemua 17 perkataan sekerap itu sudah dipakai V3. Jadi bagi 90:10, majoriti dibenarkan daripada perkataan V3. Akibatnya semua majoriti 90:10 ialah kata fungsi.
   - **Laporan:** AUC `bal`, `aa` dan `bb` dilapor berasingan, dengan probe berlabel sebagai siling deskriptif.
   - **Keputusan:** V1 dan primary 50:50 lulus, dan 70:30 serta 90:10 mengatasi null. Tetapi **V2 GAGAL** kerana kawalan p=.5 (.504/.501/.505) mempunyai CI bootstrap 3 target yang tidak merangkumi .5.
   - **Critic:** kriteria V2 cacat, kerana bootstrap target mengabaikan hingar dalam target. Peraturan itu gagal ~59% di bawah null tulen (Lean 37/64).
   - **Kekukuhan:** 90:10 `bal` dan `aa` rapuh, manakala 90:10 `bb` kukuh. Probe bukan siling sah bagi `bb` pada 90:10.
6. **V2b.** Kriteria diganti selepas kegagalan, tetapi dipradaftar sebelum run.
   - 10 kawalan baharu bagi setiap p.
   - Makro AUC mesti berada dalam selang null permutasi (1 − .05/3).
   - Keputusan: lulus (.497/.501/.502), jadi `validated_v3b_v2b = true`. V2 asal kekal GAGAL dalam rekod.
7. **Skop yang kita isytiharkan untuk model seterusnya:**
   - 50:50: penuh.
   - 70:30: `bal` dan `bb`.
   - 90:10: **`bb` sahaja**, kerana `bal` dan `aa` hanya deskriptif.
   - Model dibanding dengan kawalan K=2 k-means pada fixture V3b.

## Soalan untuk kau kritik

1. **Penggantian kriteria (garden of forking paths).** Adakah V2 → V2b pembaikan ukuran yang sah, atau kita mengalihkan tiang gol selepas melihat kegagalan? Adakah V3 → V3b sah dari segi yang sama? Apa yang patut kita laporkan supaya ia jujur, misalnya bilangan percubaan atau pembetulan pelbagai ujian merentas V3, V3b dan V2b?
2. **Pengecualian majoriti 90:10.** Ia membuatkan 90:10 = kata fungsi. Adakah keputusan 90:10 `bb` masih bermakna sebagai "kepekaan sense minoriti"? Reka bentuk apa yang memecahkan kekeliruan ini dalam had 540 artikel, contohnya pseudoword tiga ahli atau menurunkan `MIN_TRAIN` minoriti?
3. **Kebebasan data.** Ketiga-tiga fixture dibina daripada 540 artikel fit yang sama (dipisah semula), dan PW-EVAL V3 telah dilihat. Setakat mana ini menjejaskan V3b dan V2b?
4. **Kekuatan kawalan positif.** k-means K=2 hanya mencapai ~.60 pada 50:50, berbanding siling probe ~.66. Adakah kawalan ini cukup kuat untuk menilai B, atau ujian ini hanya mampu mengesan kesan besar? Patutkah kita tambah kawalan gaya AdaGram atau DP?
5. **Skop untuk Du-f dan B.** Adakah peraturan skop di atas betul? Apa ramalan AUC Du-f yang patut dipradaftar? Ingat bahawa Du ialah star posterior Ising6, dan ramalan utama Du-f ialah cerun bias ≈ 0 dan W pada GATE.
6. **Lean.** Adakah C1–C3 dan B1–B3 menyatakan claim yang betul, dan adakah ada claim penting yang belum diformalkan?

## Kekangan

Jangan buka SemCor, termasuk 70 fail outer-reserved, dan jangan sentuh holdout. Jangan tune pada PW-EVAL, dan jangan ubah spec beku. Sebarang cadangan perlu dibuat sebagai pindaan pradaftar baharu.

Tulis laporan dalam Bahasa Melayu dengan istilah teknikal Inggeris, ke `notes/ASTRA_STEP3_REVIEW.md`. Tag setiap dakwaan sebagai [Ukur], [Lean] atau [Inferens], dan tamatkan dengan satu tindakan seterusnya yang terhad.
