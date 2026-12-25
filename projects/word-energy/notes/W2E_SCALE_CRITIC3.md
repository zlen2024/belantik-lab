# Kritikan 3: sebelum protokol v2c dibekukan

26 Disember 2026. Critic: Claude Opus 5.6. Disemak: [matlamat](W2E_SCALE_GOAL.md), [protokol v2c](W2E_SCALE_PROTOCOL.md), [kritikan 2](W2E_SCALE_CRITIC2.md), track A, B, E, dan kod dalam `experiments/w2e/sgns_scale_v1/`.

[Ukur-C] = diukur oleh critic pada CPU, dengan FIT dan DEV v1 lama atau data sintetik. [Inferens] = tafsiran. DEV/TEST baharu, TEST v1, SemCor, holdout, GATE dan PW-EVAL tidak dibuka. Tiada run Modal. Simulator, bukan chip.

## Verdict: BOLEH DIBEKUKAN SELEPAS 3 PEMBAIKAN

Tiada kebocoran formula tepat ditemui dalam lengan sampel, RNG lulus ujian, dan pick.py / test_final.py memberi keputusan yang betul pada data sintetik. Yang perlu dibaiki ialah peraturan "TEST sekali", skop G9, dan rekod beku.

## Mesti dibaiki

| # | Perkara | Pembaikan |
|---|---|---|
| M1 | `test_final.py:20` mencetak skor TEST setiap lengan, tetapi `test_result.json` hanya ditulis di baris 31. Dalam ujian sintetik yang terhenti, 9 lengan sudah dicetak tanpa fail keputusan, jadi skrip boleh dijalankan semula. | Cipta fail kunci (mod `"x"`) selepas semakan `miss` dan `edge`, sebelum gelung baris 16. Jangan cetak sehingga semuanya ditulis. Jika terhenti, sambung hanya dengan kod dan lr yang sama, dan laporkan. |
| M2 | G9 (`test_final.py:27`) membandingkan K = .5 dan K = 0 pada lengan **tepat** sahaja. Dakwaan utama ialah latihan daripada **sampel**. | Tambah lengan sampel K = 0, D = 32, atau hadkan G9 secara bertulis kepada "dengan gradient tepat". |
| M3 | Folder `sgns_scale_v1/` dan protokol belum di-commit (git status pada permulaan sesi). Tiada bukti apa yang dibekukan. | Commit kod dan protokol dahulu. `test_final.py` patut menyimpan SHA-256 bagi data, `lr_choice.json`, kod dan fail embedding yang diskor. |

## 1. Adakah lengan sampel bebas daripada formula tepat?

**Ya bagi gradient, setakat bacaan kod.** `rw_fast.sampled_grad` hanya memakai kiraan spin: `clamped_moments` (dua fasa) dan `free_hub_mean`. Ia tidak memanggil `log_R`, `marginals` atau `readout`. `train_many.py:26` memilih fungsi itu bagi `arm="sampled"`.

Kuantiti tepat yang masih masuk:
- `field_f` dan pemalar gadget `Q`: pemalar reka bentuk, tidak bergantung pada perkataan atau label.
- Permulaan rantai: Bernoulli(σ(2f)) dijana oleh host. Bagi fasa −1 (warm-up 0), sampel pertama ialah cabutan host itu, dengan taburan yang betul.
- **Pemilihan lr dan semua skor gate memakai P̄ tepat.** Jadi "dilatih dengan sampel sahaja" betul; "dilatih dan dinilai dengan spin" tidak.

**Adakah coupling membuat kerja?** Ya. Dengan J = 0 sampel, slope gradient ialah −.001 (`check_final.jsonl`).

**Adakah fasa bebas, dan suis di dalamnya, perlu?** Ini soalan baharu, kerana suis kini hanya disampel di situ. Aku menggantikan P̄ dengan pemalar 1/6 dalam peraturan tepat [Ukur-C, D = 8, DEV lama]:

| | Gain |
|---|---|
| P̄ bebas, lr .4, seed 0 | .0612 |
| P̄ = 1/6, lr .02 hingga .2, seed 0–2 | .0004 hingga .0030 |
| P̄ = 1/6, lr .4, seed 0 | .0022 |

Jadi pembelajaran gagal tanpa bacaan hub. Ini bukti terkuat bahawa suis diperlukan. Had: diukur dengan gradient tepat, D = 8 sahaja.

## 2. Program semula s–a dan t–b

**Sah sebagai "site dan edge yang sama, program berlainan".** Bukti:
- Gadget sebenar, dijumlahkan atas a, b, c: hub +1 memberi coupling 1.0 dan field baki 0; hub −1 memberi 0 dan 0 [Ukur-C].
- Lean (bahagian 8): dengan syarat itu, taburan (s, t) sama dengan satu edge J, dan replika bertukar (g, h) juga sama.
- Setiap edge s–a dan t–b wujud dalam graf tersusun D = 8 [Ukur-C].

**Tetapi kod tidak menyampel graf penuh dalam fasa terkunci.** `clamped_moments` membina graf kecil 4D spin tanpa c, hub dan relay. Kesetaraan bergantung pada coupling yang ditetapkan tepat 0, dan J serta field yang ditulis semula bagi setiap fasa. Ketepatan dan kos penulisan itu pada chip tidak diukur.

| Boleh didakwa | Tidak boleh didakwa |
|---|---|
| Tiga program pada satu penempatan yang sama | "Satu Hamiltonian tetap dengan hub dikunci" |
| Suis dan rantai menentukan P̄, iaitu ralat | "Momen E_on − E_off datang melalui suis" |
| E_on datang daripada satu edge fizikal J = 1 | "Gadget tiga spin dilatih hujung ke hujung" |

## 3. Kawalan J = 0

- **Lengan tepat: kosong maknanya.** Gradientnya sifar; embedding bergerak 1.5e-8 sahaja, jadi yang diukur ialah embedding permulaan [Ukur-C]. Laporkan sebagai semakan kod, bukan bukti.
- **Lengan sampel: berguna tetapi sempit.** Ia menguji sama ada noise, label atau field sahaja boleh memberi gain. Cabang khas `free_hub_mean` (baris 145–146) munasabah, kerana `Q` dikira untuk J = 1 dan gadget tidak boleh mewakili J = 0 tanpa dikira semula.
- Ia mematikan edge terus dan suis serentak, jadi tidak mengasingkan suis. Kawalan P̄ = 1/6 mengisi jurang itu.
- Ambang .01 selamat: gain embedding permulaan mempunyai sisihan antara seed .0014 (D = 8) dan .0012 (D = 32), 24 seed.

## 4. xoshiro

Penggunaannya disokong ujian. State disambung daripada warm-up ke sampel dalam THRML (`block_sampling.py:476–485`), dan setiap langkah di-seed semula daripada key JAX.

Ujian [Ukur-C]: D = 8, 768 pasangan digandakan sebagai dua config dengan field sama, 48 key latihan berturutan, 256 sampel. Korelasi ralat:

| | Hub +1 | Hub −1 | Ralat piawai |
|---|---|---|---|
| Replika s lawan b | −.0010 | .0006 | .0013 |
| Config 1 lawan config 2 | .0005 | .0014 | .0009 |
| Langkah r lawan r + 1 | −.0031 | .0006 | ~.001 |
| Varians diukur / tepat (s; b) | .999; .995 | .999; .998 | |

Nilai −.0031 melebihi dua ralat piawai, tetapi sel berkongsi rantai (s dan a berkorelasi .91), jadi ralat piawai itu terlalu kecil [inferens]. Saiznya tidak bermakna bagi latihan. Fasa bebas: bias −.0003 ± .0004; korelasi config .002 ± .005.

## 5. pick.py dan test_final.py

Kod sebenar dijalankan dalam folder sementara dengan data dan embedding sintetik.
- Semua 25 lengan dipadankan, kawalan memakai lr lengan induk, dan lr di hujung grid ditolak.
- Embedding NaN pada satu seed: lr itu tidak dipilih.
- Kawalan sintetik tanpa isyarat memberi |gain| ≤ .0024.
- **Lulus secara tidak sengaja:** nisbah dua gain negatif boleh melebihi .90. Contoh sintetik: −.0201 / −.0202 = .996, had bawah .988. Tambah syarat gain Word2Vec dan gain tepat ≥ .03 dalam `good` dan G6 (`test_final.py:26, 30`).
- Kawalan diuji pada purata 3 seed sahaja; laporkan juga setiap seed.
- Bootstrap artikel tidak memasukkan variasi seed; tiga seed terlalu sedikit untuk mendakwa ketidakpastian latihan.
- TEST-A dan TEST-B diskor dalam run yang sama, jadi TEST-B bukan pengesahan yang ditangguhkan.
- Protokol menjanjikan skor daripada kiraan hub, tetapi `test_final.py` tidak mengiranya.

## 6. Adakah lr adil kepada Word2Vec?

**Ya bagi lr.** Titik grid sama jarak, data dan seed sama, dan peraturan hujung sama. Lengan sampel mendapat 3 titik, lebih sedikit daripada Word2Vec (5–6), jadi berat sebelah pemilihan tidak memihak kepadanya. Had yang patut ditulis:
- J, K, α, f, c dan jadual dipilih pada DEV lama; Word2Vec hanya mendapat lr. Permulaan N(0, .1) dan offset −log 5 tidak ditala untuknya.
- 600k pasangan ialah kira-kira .28 epoch FIT. Dakwaan terhad kepada bajet ini.

## 7. Bantahan reviewer yang paling kuat

> "Hasilnya ialah formula tanh yang dianggar dengan spin. Host mempurata hub, berkongsi ralat, mendarab momen dan menilai skor. Apa yang dibuat oleh graf bersambung?"

Jawapan setakat ini, DEV lama, lr sama:

| D = 32, lr .28, seed 0–2 [Ukur-C] | Baca K = .5 | Baca K = 0 |
|---|---|---|
| Latih K = .5 | .0633, .0634, .0628 | .0636, .0631, .0628 |
| Latih K = 0 | .0602, .0598, .0598 | .0607, .0600, .0602 |

- Kesan K (~.003, 5%) datang daripada **latihan**, bukan cara membaca skor. Itu menyokong hipotesis rantai, tetapi hanya untuk gradient tepat dan pada satu lr.
- Eksperimen termurah yang menjawab bantahan: **lengan sampel K = 0, D = 32** (M2). Hipotesis pesaing: dengan noise sampel, faedah K hilang, dan wheel bebas dengan ralat dikongsi host sudah cukup.

**Skor yang dibaca daripada spin** [Ukur-C, embedding sampel D = 8 (config index 3), 8,000 pasangan]: tepat .0514; 1,024 sampel .0443 (86%); 128 sampel .0328 (64%). Jangan tulis "chip-native score" (docstring `rw.readout`) tanpa angka ini.

## 8. Semakan Lean 4

`.tmp/critic_scale3/DirectEdge.lean` (SHA-256 `b93fe0ca…bcfcfd9`), Lean 4.36.0, dari `theory/`: `lake env lean ../.tmp/critic_scale3/DirectEdge.lean`. Exit 0, tiada `sorry`. Axiom: `propext`, `Classical.choice`, `Quot.sound`.
- `direct_edge_same_law`: jika berat pembantu ialah C·exp(J s t) dengan C > 0, taburan ternormal (s, t) sama dengan satu edge J.
- `swapped_replica`: menukar field (g, h) dan peranan spin memberi taburan yang sama.

Andaian C·exp(J s t) bagi gadget sebenar disemak secara numerik (`e_gadget.py`), bukan dalam Lean. Lean tidak membuktikan mixing, RNG atau pembelajaran.

## 9. Eksperimen dan hipotesis

- **Eksperimen:** tiada ralat tanda, kebocoran atau pasangan salah ditemui. Risiko tinggal: M1–M3, tiga seed, dan reka bentuk yang ditala pada DEV lama.
- **Hipotesis:** "wheel boleh dilatih daripada sampel spin" disokong pada D = 8, DEV lama. "Rantai diperlukan apabila dilatih daripada sampel" **belum diuji**. "Scale" disokong untuk degree dan penempatan ideal; G8 kekal bukti lemah bahawa dimensi tambahan digunakan.

## Tindakan seterusnya (satu)

Baiki M1 dan M3, tambah lengan sampel K = 0 pada D = 32 (tiga seed, grid lr sama) ke dalam protokol dan G9, kemudian bekukan. Run itu di Modal mesti kekal dalam had USD 5 yang diluluskan.

Skrip: `.tmp/critic_scale3/`. Belum dilog ke MLflow.
