# Keputusan Stage 1 gate mekanisme sense: TIDAK LULUS (peraturan berhenti terpicu)

22 November 2026. Protokol: [SENSE_MECHANISM_GATE_PROTOCOL.md](SENSE_MECHANISM_GATE_PROTOCOL.md), Pindaan 1–4, branch `sense-mechanism-gate`. Semua keputusan ialah simulasi CPU klasik pada data synthetic. Split test synthetic **tidak dibuka**, SemCor tidak disentuh, dan tiada THRML atau hardware digunakan. Kesemua 45 run latihan dan run semakan berada dalam MLflow experiment `word-energy-sense-mechanism-gate`.

## Ringkasan tiga larian

| Larian | Generator / bajet | Ringkasan MLflow | Lulus (H/A/B/C/D, daripada 3) | Status |
|---|---|---|---|---|
| v1 | eksklusif, 600 update | `0400e5e6791443b6b3b78dcf5e5e44d5` | 0/0/0/0/0 | Tidak sah dari segi reka bentuk ([critic](SENSE_GATE_STAGE1_CRITIC.md)): objective lebih memilih penyelesaian buta-sense |
| v2 | kluster dikongsi dengan anchor, N_POLY=8, 600 update | `081f8dce544948ddbd473c8c9c56bb2a` | 0/0/0/0/1 | Sah. C/D belum dilatih secukupnya ([critic](SENSE_GATE_STAGE1_V2_CRITIC.md)) |
| v2x6k | v2, 6000 update | `5d8017953c164ee29fcccef0c4bbbbe3` | 0/0/0/0/1 | Sah. Rung reproduksi max abs = 0 dalam 15/15 run |

Semakan pra-latihan v2 (`bf81a580c5314d439bbe85b5e79a8225`):
- Oracle .981.
- Witness Bi: `S_poly` .597, sense .981.
- Pada λ=5.5, Bi mengalahkan U_own, U_merge dan U_merge3 (CI < 0).
- Pada λ=1.4, unimodal menang, seperti yang diramal.

## v2x6k: checkpoint akhir (validation)

| Arm | Seed | λ | Loss learned | Loss Bi (`g` sama) | U_merge3 | `S_poly` beku | Median `S_poly` atas 100 pensampel | Target dengan TV antara sense ≥.1 (/8) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C (O0) | 17 | 5.99 | .1772 | .1904 | .2216 | .0045 | .005 | 3 |
| C | 29 | 5.99 | .2014 | .1971 | .2303 | 2e-5 | .000 | 3 |
| C | 43 | 5.99 | .1897 | .1980 | .2305 | 1e-5 | .000 | 3 |
| D (O1) | 17 | 6.00 | 1.1548 | 1.1063 | 1.3323 | .0108 | .011 | 3 |
| D | 29 | 6.00 | 1.1222 | 1.1180 | 1.3368 | .0004 | .000 | 3 |
| D | 43 | 6.00 | 1.1529 | 1.1019 | 1.3212 | **.1741 (lulus)** | .173 | 5 |
| H | 43 | 1.50 | .7170 (O0) | .7895 | .7390 | .0896 | .116 | 5 |

Arm lain (H17/29, A dan B): `S_poly` ≤1.5e-4, dan loss learned di bawah kedua-dua Bi dan U_merge3.

## Fakta yang diukur

1. **Ramalan berdaftar** "A, B dan H gagal" **dipenuhi** pada gate. Ramalan "C dan/atau D lulus dalam ≥2/3 seed" **gagal**. C mendapat 0/3 dan D 1/3. Seed D yang lulus berubah antara larian: seed 17 pada 600 update (`S_poly` .214, merosot ke .011 pada 6000), dan seed 43 pada 6000.
2. **Mengikut jadual tafsiran beku Pindaan 4:**
   - **C → (ii).** Pada 2/3 seed, loss learned berakhir **di bawah** Bi sementara `S_poly` ≈0. Objective menemui penyelesaian buta-sense (atau separa-sense) yang lebih baik daripada Bi, dan penyelesaian itu tiada dalam senarai U. Semakan keutamaan Pindaan 3 (Bi lawan senarai U terhingga) **tidak mencukupi**.
   - **D → (iii).** Loss learned kekal di atas Bi pada 3/3 seed, dan masih menurun perlahan. Tidak konklusif.
3. **Pemisahan separa.** Dalam setiap run C/D, 3–5 daripada 8 target mempunyai TV antara sense ≥.1. Gate median memerlukan sekurang-kurangnya separuh target, jadi ia gagal. Model memisahkan sense bagi sebahagian center sahaja.
4. **H43** (pasangan k=1 tanpa `/k`, λ≤1.5) memisahkan 5/8 target. Ia hampir lulus (beku .0896; median pensampel .116). Ramalan "unimodal menang pada λ≤1.5" diturunkan daripada konvensyen window `g/k`. Bagi H, pengaruh pasangan setiap cue tidak dibahagi dengan k, jadi ramalan itu tidak tepat untuk H.
5. Gate sense (ridge) hampir tidak mendiskriminasi. Ia bernilai .78–.96 dalam semua arm walaupun `S_poly` ≈1e-6. Ini mengesahkan Pindaan 1: hanya G2 yang membawa syarat anjakan bermakna.

## Tafsiran (inferens)

- **W (bajet coupling):** λ≤1.5 dengan `/k` konsisten dengan kegagalan, dan ini sudah diramal oleh semakan keutamaan. λ≈6 perlu tetapi **tidak cukup** dengan trainer ini. Ambang λ\* berpunca daripada kesesakan kod dalam 64 state. Ia bukan sifat umum pemisahan sense (Lean, critic v2).
- **O (objective):** belum dapat dibezakan. Bagi C, O0 menemui penyelesaian dengan loss di bawah Bi tanpa memisahkan sense. Bagi D, O1 tidak sampai ke Bi. Kedua-duanya gagal dengan cara yang berbeza.
- **Gambaran umum:** objective ramalan center tanpa label, bersama kod 6-spin, memberi tekanan pemisahan sense yang lemah dan tidak stabil. Hasilnya pemisahan separa (3–5/8 target) yang bergantung pada seed. Di bawah peraturan berhenti yang dibekukan, ini bukan bukti bahawa mekanisme sense terbentuk.

## Status dan apa yang tidak dibuat

- **Peraturan berhenti Pindaan 4 terpicu** oleh keputusan (ii) dan (iii). Latihan synthetic dihentikan: tiada v3, dan tiada perubahan LR, init, λ awal, bajet atau N_POLY.
- **Stage 2 tidak dimulakan**, dan test synthetic tidak dibuka.
- Keputusan seterusnya ialah milik pengguna.

## Pilihan untuk pengguna (bukan cadangan yang dilaksanakan)

1. **Ujian P (histeresis λ):** λ awal 5.5, supaya kod tidak terkunci semasa λ<λ\*. Ini ujian satu pemboleh ubah yang dinamakan critic v2.
2. **Gate per-target dan bukan median:** contohnya bilangan target dengan TV antara sense ≥.1. Ini perubahan definisi gate, dan mesti dipra-daftar sebagai eksperimen baharu, bukan ditukar retroaktif.
3. **Kapasiti kod:** lebih banyak spin, atau coupling padat/bertanda, untuk mengurangkan kesesakan kod. Ini mengubah seni bina dan graph (kesan pada laluan THRML).
4. **Objective dengan tekanan sense eksplisit** (contohnya latent mixture / EM per center), atau kembali kepada model vector dan Gaussian sebagai baseline.
5. **Hentikan cabang Ising-sense** dan rekod keputusan negatif ini.

## Jejak

Kod dan protokol berada dalam commit `8efbcde`, `09be72d`, `d5dd4b0`, `4a7e9bb` dan `0df2969`. Rekod MLflow:
- critic: `2fba13ea05504e1bbb1b069486d0d737` (v1), `ceed0662362d4515ab21e6939780a84f` (v2);
- audit asal: `63ba435a0478407193b1b63bb90d59d7`;
- oracle/witness v1: `625db83cad404377b51cfaf038fd7429`.

Fail Lean daripada ketiga-tiga critic dilampirkan pada rekod tersebut. Setiap fail Lean menyemak pernyataan model ideal yang dikodkan; ia tidak mengesahkan kod, tingkah laku optimizer atau semantik.

## Kemas kini: ujian P, λ awal 5.5 (Pindaan 5, pilihan pengguna) — **LULUS 6/6**

Ringkasan MLflow `0d9cb658bfb144058ee541297602b1bd`, commit beku `65743ff`. Ujian ini sama dengan v2x6k, kecuali λ awal 5.5 dan bukan 0.8. Hash param awal bukan-`a` sama dengan run v2x6k yang sepadan. Keputusan berikut ialah pada validation, checkpoint update 6000:

| Arm | Seed | `S_poly` beku | Median pensampel | Target terpisah (/8) | G1 | Sense | Loss learned | Bi | U_merge3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C (O0) | 17 | .268 | .218 | 5 | .625 | .944 | .1913 | .1915 | .2200 |
| C | 29 | .369 | .370 | 8 | 1.0 | .978 | .1745 | .1892 | .2203 |
| C | 43 | .196 | .202 | 5 | .625 | .938 | .2035 | .1919 | .2248 |
| D (O1) | 17 | .289 | .277 | 6 | .75 | .972 | 1.0985 | 1.1039 | 1.3279 |
| D | 29 | .207 | .319 | 6 | .75 | .966 | 1.0985 | 1.1049 | 1.3225 |
| D | 43 | .246 | .320 | 6 | .75 | .972 | 1.1213 | 1.1049 | 1.3287 |

`S_mono` ialah 4e-6 hingga 2e-5 dalam semua run, jadi syarat selektiviti dipenuhi dengan selesa.

**Fakta diukur:**
- Mengikut tafsiran beku (a), **P disokong bagi C dan D**.
- Berbanding v2x6k pada bajet dan seed yang sama, perubahan λ awal sahaja menaikkan bilangan lulus C daripada 0/3 kepada 3/3, dan D daripada 1/3 kepada 3/3. Bilangan target terpisah naik daripada 3–5 kepada 5–8.
- Loss akhir D juga lebih rendah: 1.10–1.12, berbanding 1.12–1.15 dalam v2x6k.
- Loss learned berada dalam ±.015 daripada Bi, dan jauh di bawah U_merge3.

**Inferens dan had:**
- Kegagalan v2x6k bagi C/D berpunca daripada **laluan λ (histeresis)**. Kod center yang terbentuk semasa λ < λ\* terkunci dalam lembangan buta-sense.
- Dalam model dan generator ini, **W ialah syarat perlu yang bergantung pada laluan**. Kekuatan coupling mesti sudah tinggi semasa kod terbentuk, bukan sekadar mencapai nilai tinggi pada akhir latihan.
- **O tidak membezakan:** O0 dan O1 kedua-duanya lulus.
- Ini keputusan synthetic, pada set validation yang sudah dipakai dalam beberapa pusingan (v2 dan v2x6k). Ujian P dibuat selepas kegagalan, jadi ia eksploratori walaupun dibekukan sebelum larian.
- λ\* dan N_POLY=8 berkait dengan kesesakan kod dalam generator ini.
- Split test synthetic **belum dibuka**. Mengikut Pindaan 5, ia dibuka sekali sahaja dengan keputusan pengguna.
- Stage 2 (teks semula jadi) belum dimulakan.
- Semuanya simulasi CPU klasik. Tiada THRML, Torx atau hardware.

## Test synthetic (dibuka sekali, keputusan pengguna) — **LULUS 6/6**

Run MLflow `4d2ee9411a254f088c16ee9638d16fa5`, evaluator beku `c70ff6d`. Checkpoint akhir `stage1v2p` dinilai pada split test v2 (N_POLY=8). Readout di-fit pada train, gate sama seperti §5.4. Evaluator menolak larian kedua.

| Arm | Seed | `S_poly` test (validation) | `S_mono` | G1 | Sense test | Sense g=0 |
|---|---:|---|---:|---:|---:|---:|
| C | 17 | .137 (.268) | 6e-6 | .625 | .963 | .50 |
| C | 29 | .278 (.369) | 6e-6 | 1.0 | .984 | .50 |
| C | 43 | .115 (.196) | 6e-6 | .625 | .925 | .50 |
| D | 17 | .159 (.289) | 6e-6 | .75 | .956 | .50 |
| D | 29 | .240 (.207) | 5e-6 | .75 | .972 | .50 |
| D | 43 | .255 (.246) | 1.5e-5 | .75 | .988 | .50 |

**Fakta:**
- C 3/3 dan D 3/3 lulus pada test.
- `S_poly` pada test lebih rendah daripada validation bagi 4/6 run. Dua run C (.137 dan .115) hampir dengan ambang 0.10.
- Kawalan g=0 memberi sense .50 tepat, seperti yang dijangka.

**Skop:** keputusan ini mengesahkan, pada window synthetic yang belum dilihat, bahawa mekanisme pemisahan sense terbentuk apabila λ bermula tinggi, dalam generator v2 ini. Ia **bukan** bukti untuk teks semula jadi, kerana Stage 2 belum dibuat, dan **bukan** bukti pada THRML atau hardware. Test synthetic kini sudah dipakai, jadi ia tidak boleh dipakai lagi untuk pemilihan.

## Stage 2: teks semula jadi WikiText (Pindaan 6), 22 November 2026

**Run MLflow:**
- Data: `3ee7af80e7734913a622d451a349a6c0`.
- Ringkasan gate: `2355fddcbd1d47eba2ceef9e02a10225`, dengan `gate_passing_arms = []`.
- Critic: `4b87b63bca1348b691cccaafe2e35b6f`.

| Arm | Seed | λ | G1 | `S_native` (G2, ambang .10) | G3 `S_zero` | Loss awal → akhir |
|---|---:|---:|---:|---:|---:|---|
| C | 17 | 5.83 | .988 | .0016 | 2e-19 | .926 → .556 |
| C | 29 | 5.71 | .976 | .0018 | 3e-19 | .908 → .687 |
| C | 43 | 5.83 | .986 | .0011 | 2e-19 | .938 → .618 |
| D | 17 | 6.00 | .9995 | .036 | 3e-18 | 6.98 → 6.25 |
| D | 29 | 6.00 | .9995 | .046 | 4e-18 | 6.95 → 6.47 |
| D | 43 | 6.00 | .9995 | .017 | 2e-18 | 6.98 → 6.39 |

**Vector baseline** (tiada gate):
- V0 mencapai loss .31–.38, lebih rendah daripada C.
- V1 mencapai loss 5.29–5.47, lebih rendah daripada D.

**Keputusan:** C 0/3 dan D 0/3. Mengikut Pindaan 6, Stage 2 berhenti dan SemCor **tidak dibuka**. Evaluator `evaluate_sense_gate_stage2_semcor.py` tidak dijalankan.

**Ringkasan critic** (butiran dalam [SENSE_GATE_STAGE2_CRITIC.md](SENSE_GATE_STAGE2_CRITIC.md)):
- Pengukuran sah, kerana `S_native` dikira semula secara bebas dan sepadan.
- Kegagalan disebabkan code center yang tajam dan sejajar dengan medan konteks tipikal. Cue yang rata bukan puncanya.
- G2 lemah sebagai saringan positif, kerana parameter awal yang belum dilatih sudah memberi `S` ≈ .15.
- Hipotesis bersaing terkecil ialah R (role-tying). Satu code per perkataan dipakai untuk dua peranan, iaitu prior center dan mesej cue, dan konflik peranan ini menghalang anjakan.
- Lean: tiga lemma, dengan `window_tv_le` membataskan TV antara window. Semuanya kernel-checked dan tiada `sorry`.

**Tafsiran:** keputusan ini menolak setup ini (code kongsi + objektif ramalan center) pada teks semula jadi. Ia **tidak** menguji polisemi secara langsung, kerana tiada label dipakai.

**Cadangan seterusnya (belum diterima pengguna):** cabangkan hipotesis dengan arm D-u yang dipradaftar. D-u sama dengan D kecuali code center dan code cue diasingkan. Laporkan `S` pada parameter awal dan vector arm bersama-sama. SemCor kekal tertutup.

## Pindaan 7: arm Du (code center dan cue diasingkan), 22 November 2026

**Run MLflow:** ringkasan `cd0730d5504c42969a63c7c2ffe186fe`, **verdict: ambiguous**.

| Arm | Seed | λ | G1 | `S_init` | Trajektori `S` (update 0, 1000, …, 6000) | `S_native` akhir | `S_uniform_center` | Loss (purata 100 terakhir) |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| Du | 17 | 3.68 | .159 | .156 | .156 .112 .082 .067 .060 .060 .064 | .064 | .228 | 5.81 |
| Du | 29 | 3.83 | .174 | .152 | .152 .136 .085 .078 .056 .086 .100 | .100 | .242 | 5.82 |
| Du | 43 | 3.54 | .121 | .149 | .149 .099 .056 .066 .055 .067 .088 | .088 | .211 | 5.82 |

**Loss perbandingan** (purata 100 terakhir, seed 17/29/43):

| Arm | Loss |
|---|---|
| D | 6.34 / 6.35 / 6.39 |
| V1 | 5.44 / 5.44 / 5.47 |
| V1u | 5.34 / 5.34 / 5.38 |

**Keputusan:**
- 0/3 seed lulus.
- Median `S` = .088, iaitu antara .05 dan .10, jadi keputusan "ambiguous" mengikut peraturan beku.
- Dalam semua seed, `S` akhir < `S_init`: latihan sendiri mengurangkan anjakan konteks.
- Du mencapai loss lebih rendah daripada D, tetapi masih lebih tinggi daripada V1u.
- λ menurun daripada 5.5 ke sekitar 3.7.
- SemCor kekal tertutup. Critic punca dipanggil (`stage2-du-critic`), dan literatur dirujuk dalam [LITERATURE_POLYSEMY_AND_TYING.md](LITERATURE_POLYSEMY_AND_TYING.md).
