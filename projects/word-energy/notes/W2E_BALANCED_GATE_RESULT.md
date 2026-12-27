# Gate seimbang dan bacaan sehaluan: lawan Word2Vec dengan guru yang sama
27 Disember 2026. [Peraturan dan pindaan](../experiments/w2e/sim10_v1/RULES.md), [keputusan](../experiments/w2e/sim10_v1/result_exact.json). Simulator dan laptop, bukan chip. Kos USD 0.

**Keputusan G1: KALAH, tipis.** Dengan formula tepat, spin baharu mencapai 98.9% skor Word2Vec. Versi THRML untuk reka bentuk baharu ini **belum dilatih** pada saiz penuh.

Ukuran: korelasi dengan guru pada pasangan yang tidak pernah dilatih, 2,000 perkataan UJI, 30,168 perkataan x 96, 56M pasangan, purata 3 seed.

| Model | rho | top-10 sama dengan guru |
|---|---|---|
| Word2Vec, lr ditala semula | **.6143** | **.683** |
| Spin baharu, formula tepat | .6076 | .680 |
| Spin lama, formula tepat | .5444 | .640 |
| Spin lama, sampel THRML | .5000 | .596 |

Spin baharu - Word2Vec: rho -.0067 [-.0070, -.0064], ketiga-tiga seed negatif; top-10 -.0030 [-.0052, -.0010]. Spin baharu - spin lama (formula): +.0631 [.0624, .0638]. Selang ialah bootstrap perkataan, bukan seed.

## Apa yang berubah
1. **Gate seimbang:** hub +1 memberi +J, hub -1 memberi -J (dahulu +J / 0). Tepat pada graf wheel yang sama; disemak dengan semua 65,536 keadaan satu wheel.
2. **Lookup logistik**, bukan lengkung rantai K = 1.25. Pada seed 1: .517 -> .593 (beta 32, bacaan hub).
3. **Bacaan sehaluan:** skor dikira daripada berapa kerap s = t dalam fasa +J dan -J.
4. lr lebih tinggi. Word2Vec turut naik (.6067 -> .6126, seed 1, PILIH).
Gate seimbang dengan lookup lama TIDAK membantu (.517 lawan .541). Sumbangan setiap perubahan tidak diasingkan sepenuhnya.

## Had yang mesti disebut
- **Hub tidak lagi membuat keputusan semasa latihan.** Dalam versi sampel, 384 spin membentuk 192 pasangan berasingan (degree 1); y dikepit, dan CPU menukar kiraan kepada kebarangkalian. Ini lebih dekat dengan Word2Vec daripada graf wheel yang asal. Lihat `graph_agreement.png`.
- **Anggaran THRML .586 (seed 1, PILIH) datang daripada model noise, bukan sampel.** Sampler THRML disemak: kecerunan skor 1.00, korelasi kemas kini .997-.999. Jadual kecil 500 baris rekaan: sampel .917, formula .911, coupling dimatikan -.002.
- Ukuran ialah kesetiaan kepada guru, bukan skor manusia. Skor manusia DEV seed 1-3: spin 58.3 / 56.3 / 58.0, Word2Vec 57.9 / 56.7 / 58.8. Tiada set manusia baharu dibuka.
- Resipi dipilih pada satu seed. Word2Vec mendapat 9 larian (termasuk seed 2 dan 3); lengan spin lebih banyak kerana reka bentuknya turut dicari.
- Baseline Word2Vec dalam `sim9_final` memakai lr .35, sedikit di bawah terbaik yang dijumpai sekarang. Kekalahan spin di situ jadi mungkin sedikit dikecilkan, bukan dibesarkan.
- Pepijat XLA (jax 0.12.0.1, CPU): `log1p(x) - log1p(-x)` dikompil menjadi 0 pada batch besar. Larian terjejas diasingkan dan tidak digunakan.

## Tafsiran
Spin mendekati Word2Vec apabila field kecil, kerana skornya menjadi hampir hasil darab titik. Jadi laluan ini dijangka menyamai Word2Vec dari bawah, bukan mengatasinya.
