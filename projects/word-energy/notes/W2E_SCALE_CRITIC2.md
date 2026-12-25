# Kritikan 2: rantai wheel dengan ralat bersama

25 Disember 2026. Critic: Claude Opus 5.6. Disemak: [matlamat](W2E_SCALE_GOAL.md), [kritikan 1](W2E_SCALE_CRITIC1.md), [protokol v2 draf](W2E_SCALE_PROTOCOL.md), `experiments/w2e/sgns_scale_v1/`.

[Ukur-C] = diukur oleh critic pada CPU, dengan DEV v1 lama sahaja. [Inferens] = tafsiran. DEV/TEST baharu, SemCor, holdout, GATE dan PW-EVAL tidak dibuka. Latihan sampel di bawah menggunakan sampler Gibbs dua warna critic atas `rw.graph` yang sama, bukan THRML dan bukan chip.

## Verdict: JANGAN BEKUKAN

1. **G7 dijangka gagal dengan jadual sampel sekarang.** Latihan sampel sebenar, D = 8, seed 0, lr .4: gain **.0248**, lawan .0588 bagi gradient tepat (nisbah **.42**, syarat .90). Pada lr .2: .0257.
2. **K = 0 dijangka lulus G6.** Graf terputus mendapat .94 (D = 8) dan .91 (D = 32) daripada Word2Vec. Jadi G6 tidak membuktikan "satu graf bersambung".
3. Peraturan ralat bersama sah sebagai peraturan pembelajaran, tetapi bukan gradient satu loss, dan perkongsiannya dibuat oleh host.

## 1. Peraturan ralat bersama

Tulis S = Σ_b log R_b. Update ialah (P̄ − label)·∇S.

**Apa yang dioptimumkan**
- Bagi setiap pasangan, tanda (P̄ − label) sama dengan tanda ralat SGNS, jadi arahnya sentiasa menurunkan loss SGNS atas S untuk pasangan itu (Lean, bahagian 5).
- Jika skor setiap pasangan bebas, titik tetapnya ialah P̄ = kebarangkalian label 1. Sasarannya sama seperti SGNS, tetapi melalui P̄, bukan sigmoid(S).
- Ia bukan gradient mana-mana loss atas bukti wheel, kecuali P̄ bergantung pada jumlah bukti sahaja (Lean). Syarat itu tidak dipenuhi pada K terhingga.
- Dengan embedding dikongsi antara pasangan, tiada jaminan umum ia menumpu [Inferens].

**Divergence dan nasib**
- |P̄ − label| < 1 dan beza momen terhad, jadi setiap langkah terhad. Kegagalan yang dijangka ialah ketepuan, bukan NaN [Inferens].
- Gradient tepat stabil merentas 3 seed: D = 8 .0532–.0588; D = 32 .0611–.0617 [Ukur-C]. Tiada tanda ia bergantung pada nasib.

**Loss tepat pada kos chip yang sama:** `own_grad`, iaitu −log P(semua y_b = label). Ia memakai tiga rantai yang sama; host cuma tidak mempurata hub. Harganya ialah gain:

| Purata 3 seed, lr terbaik antara .2/.28/.4 [Ukur-C] | D = 8 | D = 32 |
|---|---|---|
| Word2Vec (.14/.2) | .0580 | .0636 |
| Ralat bersama, K = .5 | .0559 (.96) | .0614 (.97) |
| Ralat bersama, K = 0 | .0543 (.94) | .0581 (.91) |
| Ralat sendiri (loss tepat), K = .5 | .0534 (.92) | .0558 (.88, lr di hujung grid) |

Syor: kekalkan ralat bersama sebagai lengan utama dan namakannya "peraturan tempatan dengan ralat global". Laporkan loss tepat sebagai lengan rujukan. Aku tidak menemui loss tepat yang sama murah dan sama baik.

**Readout P̄.** Formulanya betul, tetapi `evaluate.py` mengiranya secara tepat di CPU. Itu bukan skor yang dibaca daripada spin. Dengan noise setara 32 sampel, gain embedding yang sama jatuh [Ukur-C, noise Gaussian]:

| | P̄ tepat | P̄ + noise 32 sampel |
|---|---|---|
| D = 8, lr .4 | .0559 | .023 |
| D = 32, lr .28 | .0614 | .034 |

Laporan mesti menulis "skor dinilai dengan formula tepat". Frasa "chip-native score" belum disokong pada 32 sampel.

## 2. Satu graf, atau wheel yang disatukan oleh host?

- Graf spin bersambung: degree maksimum 10, dan sijil 16 wheel (366 spin, 557 edge) ada dalam `periodic_c4_L3.json`. Critic menjalankan `periodic.verify` semula: D = 8, 64 dan 256 lulus, degree 9, 10 dan 10; D = 256 ialah 1,470 spin dan 2,237 edge.
- **K memberi kesan kecil yang konsisten pada D = 32:** +.0033 (kira-kira 6%), positif pada ketiga-tiga seed. Pada D = 8 kesannya +.0016, dan satu seed hampir sifar (+.0002).
- **Perkongsian oleh host lebih penting daripada K.** Pada D = 32, ralat bersama tanpa coupling (.0581) mengatasi coupling tanpa ralat bersama (.0558).
- Ayat jujur: "satu graf bersambung; coupling antara wheel menambah sedikit; host mempurata semua hub dan menghantar satu ralat kepada semua wheel".
- Bahagian "Had" dalam draf menyebut P̄ − label, tetapi tidak menyebut bahawa purata itu ialah laluan utama maklumat antara wheel. Host juga mendarab ralat dengan beza momen dan menetapkan semula field bagi setiap pasangan.

## 3. Adakah semakan sampel menyokong G5 dan G7?

**G5: ya, setelah diukur dengan lebih banyak cabutan.** `check_trained_K0.5.json` memberi slope .84–1.06 daripada satu cabutan atas 96 pasangan; itu terlalu bising untuk ambang ±.03. Ulangan critic, 500 pasangan [Ukur-C]:

| | D = 8 (40 ulangan) | D = 64 (12 ulangan) |
|---|---|---|
| Slope gradient, warm-up bebas 32 | .992 (60 ulangan) | .996 |
| Slope momen (on − off) | .987 | .991 |
| Slope P̄ merentas pasangan, warm-up 32 | 1.016 | .972 |
| Bias P̄, warm-up 32 | −.0004 ± .0015 | **+.0111 ± .0013** |
| Bias P̄, warm-up 64 | −.0001 ± .0014 | +.0010 ± .0018 |
| Noise P̄, 32 sampel | .186 | .095 |

Pada D = 8, slope gradient ialah .990–.992 bagi warm-up 32, 64 dan 128.

**Permulaan rantai berat sebelah.** Hub bermula dengan P(+1) ≈ .95–.97, sedangkan sasarannya ≈ .17, kerana `draw` memakai field node tanpa mengambil kira spin pembantu. Pada D = 64 bias selepas warm-up 32 ialah .011, kira-kira 18% daripada sebaran P̄ (.060). Ia tidak menggagalkan slope G5. Pada D = 8, menambah bias .012 pada latihan tepat hanya menurunkan gain dari .0559 ke .0546. Warm-up 64 menghapuskan bias yang dapat diukur. Protokol dan `train.py` memakai 32; default `rw.sampled_grad` ialah 64.

**G4.** Tau 26.9 (D = 8) dan 44.8 (D = 64) memberi nisbah 1.67, jadi lulus ≤ 2, tetapi ia masih naik pada setiap D yang diuji. Anggaran itu satu rantai setiap pasangan tanpa selang keyakinan. Jangan tulis "malar".

**G7: tidak. Puncanya noise momen, bukan bias atau tau hub.**
- Apabila hub dikunci +1, varians purata spin ialah 12–14 kali ganda varians sampel bebas. 32 sampel bernilai kira-kira 2–3 sampel bebas. Bagi hub −1, gandaannya 3.4–3.7.
- Latihan sampel sebenar, D = 8, jadual protokol, 600k pasangan: lr .4 memberi .0248 (h rms 1.13) dan lr .2 memberi .0257.
- Surrogate noise (D = 8) mengasingkan punca: noise P̄ sahaja .0530; noise momen sahaja .0146.
- Surrogate dengan varians mengikut spin, dua seed, lr terbaik:

| Sampel setiap fasa | Gain | Nisbah kepada .0560 (dua seed sama) |
|---|---|---|
| 32 | .021 | .38 |
| 128 | .042 | .75 |
| 512 | .0545 | .97 |

Latihan sampel sebenar pada lr .2 memberi .0257 (h rms .79), jadi mengecilkan lr tidak menyelamatkannya. Nisbah terhadap gradient tepat terbaik seed 0 (.0592) ialah .43.

Surrogate pada 32 sampel (.019 pada lr .4) hampir dengan run sebenar (.025), jadi skalanya munasabah. Angka 128 dan 512 ialah **ramalan**, bukan latihan spin. Dalam jadual itu sampel P̄ turut ditambah.

Slope 1 dalam G5 tidak meramalkan G7: estimator boleh hampir tidak bias tetapi terlalu bising untuk belajar.

## 4. Mesti dibaiki sebelum beku

| # | Perkara | Sebab ia mengubah kesimpulan |
|---|---|---|
| M1 | Tukar jadual sampel fasa terkunci (terutama hub +1) dan tunjukkan satu latihan sampel penuh pada DEV lama dengan nisbah ≥ .90. | Jadual sekarang memberi .42–.43. TEST-A akan terbuang untuk G7 yang sudah dijangka gagal. |
| M2 | Tetapkan peraturan K = 0 sebelum TEST: beza berpasangan K = .5 − K = 0 pada D = 32, had bawah bootstrap artikel > 0, dan positif pada setiap seed. Jika gagal, dakwaan "satu graf" digugurkan. | K = 0 dijangka lulus G6. Ayat sekarang ("tidak lebih teruk") tiada ambang. |
| M3 | Pilih lr lengan sampel pada DEV sendiri, bukan diwarisi. | Dengan noise, lr optimum boleh berubah; dalam surrogate 32 sampel, .2 mengatasi .4. |

Tidak menghalang beku, tetapi betulkan teks: warm-up bebas 64 atau permulaan hub yang lebih baik; "skor tepat oleh CPU"; peranan host dalam perkongsian ralat. Kritikan 1 (P2) masih terpakai: Word2Vec D = 8 sudah mencapai 91% gain D = 32, jadi G8 bukan bukti kuat bahawa dimensi tambahan digunakan.

## 5. Semakan Lean 4

`.tmp/critic_scale2/SharedError.lean` (SHA-256 `013fb8d1…87d1af`), Lean 4.36.0, dari `theory/`: `lake env lean ../.tmp/critic_scale2/SharedError.lean`. Exit 0, tiada `sorry`. Axiom: `propext`, `Classical.choice`, `Quot.sound`.

- `shared_error_potential_imp_sum`: bagi dua wheel, jika ralat g yang dikongsi ialah gradient suatu potensi atas (u₁, u₂), maka g(x, y) = g(x + y, 0).
- `shared_error_sign`: bagi p, q dalam (0, 1), ralat bersama dan ralat SGNS bertanda sama untuk kedua-dua label.
- `shared_error_fixed_point`: q(p − 1) + (1 − q)p = 0 jika dan hanya jika p = q.

Bahawa P̄ sebenar tidak bergantung pada jumlah sahaja ialah hujah di luar Lean: pada K = 0, purata dua sigmoid pada (1, 1) ialah .731, dan pada (2, 0) .690. Lean tidak membuktikan penumpuan, sampling atau pembelajaran.

## 6. Kritikan eksperimen dan hipotesis

- **Eksperimen:** formula tepat, graf dan sampler sepadan dalam had semakan ini. Masalahnya jadual sampel terlalu pendek dan gate yang boleh dilulusi oleh graf terputus.
- **Hipotesis:** "rantai wheel boleh belajar" disokong untuk gradient tepat. "Boleh belajar daripada sampel" belum disangkal, hanya gagal pada 32 sampel. Hipotesis pesaing terkecil: *ralat bersama oleh host sudah cukup, dan K tidak diperlukan*. Ia ditolak jika M2 lulus pada TEST.

## 7. Had kritikan

DEV lama sudah banyak kali dilihat; critic memakai 40,000 pasangan dan 5 negatif daripadanya, jadi angka berbeza sedikit daripada `runs/arch*.jsonl`. Run sampel sebenar hanya D = 8 dan satu seed. D = 32 dengan sampel tidak diuji. Skrip dan log ada di `.tmp/critic_scale2/`; belum dilog ke MLflow.

## Tindakan seterusnya (satu)

**Jalankan satu latihan sampel pada DEV lama, D = 8, seed 0, lr .2 dan .4, dengan 512 sampel bagi hub +1, 128 bagi hub −1, dan warm-up bebas 64.** Jika nisbah sampel / tepat ≥ .90, masukkan jadual itu bersama M2 dan M3, kemudian bekukan. Jika tidak, baiki gadget (tau fasa +1) dahulu.
