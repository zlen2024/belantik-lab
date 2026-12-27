# Gate seimbang dan bacaan sehaluan: lawan Word2Vec dengan guru yang sama
27 Disember 2026. [Peraturan dan pindaan](../experiments/w2e/sim10_v1/RULES.md), [keputusan](../experiments/w2e/sim10_v1/result_exact.json). Simulator dan laptop, bukan chip. Kos latihan THRML kira-kira USD 0.87 (bil belum disemak).

**Keputusan G1: KALAH, tipis.** Dengan formula tepat, spin baharu mencapai 98.9% skor Word2Vec. 

**Keputusan G2 (sampel THRML sahaja): KALAH.** 95.9% skor Word2Vec, naik daripada 81.4% bagi model THRML lama. [Keputusan](../experiments/w2e/sim10_v1/result_thrml.json), [record](../experiments/w2e/sim10_v1/model_record_thrml.json).

Ukuran: korelasi dengan guru pada pasangan yang tidak pernah dilatih, 2,000 perkataan UJI, 30,168 perkataan x 96, 56M pasangan, purata 3 seed.

| Model | rho | top-10 sama dengan guru |
|---|---|---|
| Word2Vec, lr ditala semula | **.6143** | **.683** |
| Spin baharu, formula tepat | .6076 | .680 |
| **Spin baharu, sampel THRML** | **.5891** | .665 |
| Spin lama, formula tepat | .5444 | .640 |
| Spin lama, sampel THRML | .5000 | .596 |

Spin baharu - Word2Vec: rho -.0067 [-.0070, -.0064], ketiga-tiga seed negatif; top-10 -.0030 [-.0052, -.0010]. Spin baharu - spin lama (formula): +.0631 [.0624, .0638]. Selang ialah bootstrap perkataan, bukan seed.

Sampel THRML - Word2Vec: rho -.0252 [-.0258, -.0246], per seed -.0251 / -.0242 / -.0262; top-10 -.0186 [-.0215, -.0157]. Sampel baharu - sampel lama: +.0891 [.0883, .0899]. Coupling dimatikan (seed 1, 4.67M pasangan sahaja): rho -.0001.

Skor manusia pada dua set DEV (bukan ujian, purata 3 seed): THRML 58.1, Word2Vec 57.8, formula 57.5. THRML - Word2Vec +.3 [-1.2, 1.9]: **tidak dapat dibezakan**. Set DEV pernah digunakan semasa pembangunan projek, jadi ini bukan bukti menang.

Resipi THRML memakai G = .5 dan resipi formula G = 1, jadi beza .0185 antara kedua-duanya bukan kesan noise semata-mata.

## Apa yang berubah
1. **Gate seimbang:** hub +1 memberi +J, hub -1 memberi -J (dahulu +J / 0). Tepat pada graf wheel yang sama; disemak dengan semua 65,536 keadaan satu wheel.
2. **Lookup logistik**, bukan lengkung rantai K = 1.25. Pada seed 1: .517 -> .593 (beta 32, bacaan hub).
3. **Bacaan sehaluan:** skor dikira daripada berapa kerap s = t dalam fasa +J dan -J.
4. lr lebih tinggi. Word2Vec turut naik (.6067 -> .6126, seed 1, PILIH).
Gate seimbang dengan lookup lama TIDAK membantu (.517 lawan .541). Sumbangan setiap perubahan tidak diasingkan sepenuhnya.

## Had yang mesti disebut
- **Hub tidak lagi membuat keputusan semasa latihan.** Dalam versi sampel, 384 spin membentuk 192 pasangan berasingan (degree 1); y dikepit, dan CPU menukar kiraan kepada kebarangkalian. Ini lebih dekat dengan Word2Vec daripada graf wheel yang asal. Lihat `graph_agreement.png`.
- Sebelum latihan, model noise menganggarkan .586 (seed 1, PILIH). Sampler THRML disemak: kecerunan skor 1.00, korelasi kemas kini .997-.999. Jadual kecil 500 baris rekaan: sampel .917, formula .911, coupling dimatikan -.002.
- Ukuran ialah kesetiaan kepada guru, bukan skor manusia. Skor manusia DEV seed 1-3: spin 58.3 / 56.3 / 58.0, Word2Vec 57.9 / 56.7 / 58.8. Tiada set manusia baharu dibuka.
- Resipi dipilih pada satu seed. Word2Vec mendapat 9 larian (termasuk seed 2 dan 3); lengan spin lebih banyak kerana reka bentuknya turut dicari.
- Baseline Word2Vec dalam `sim9_final` memakai lr .35, sedikit di bawah terbaik yang dijumpai sekarang. Kekalahan spin di situ jadi mungkin sedikit dikecilkan, bukan dibesarkan.
- Pepijat XLA (jax 0.12.0.1, CPU): `log1p(x) - log1p(-x)` dikompil menjadi 0 pada batch besar. Larian terjejas diasingkan dan tidak digunakan.

## Tafsiran
Spin mendekati Word2Vec apabila field kecil, kerana skornya menjadi hampir hasil darab titik. Jadi laluan ini dijangka menyamai Word2Vec dari bawah, bukan mengatasinya.
