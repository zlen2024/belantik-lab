# sim10_v1: gate seimbang lawan Word2Vec, guru sama (beku sebelum latihan pertama, 27 Disember 2026)
**Soalan:** bolehkah model spin menyamai atau mengalahkan Word2Vec yang belajar daripada guru, pasangan, dimensi (96) dan seed yang sama?

**Diagnosis (tanpa latihan):** field student lama tepu: 49% (formula) dan 63% (THRML) melebihi 1, lawan 0.1% bagi Word2Vec. Gate lama hidup (+J) atau mati (0): skor satu dimensi terhad kepada [-1.43, +.57].
**Perubahan utama:** gate seimbang. Hub +1 memberi +J, hub -1 memberi -J antara s dan t. Skor satu dimensi = log((1 + t a b)/(1 - t a b)), t = tanh J, a = tanh h, b = tanh g. Graf dan tapak Z1 sama; nilai coupling tetap sahaja berubah.

## Ukuran
1. **Utama: persetujuan guru pada pasangan yang tidak pernah dilatih** (10% pasangan mengikut hash): Spearman bagi setiap perkataan pertanyaan, dan top-10. PILIH: 500 perkataan pertanyaan (seed 3). UJI: 2,000 perkataan lain (seed 77), dibuka sekali selepas resipi beku.
2. Kedua: skor manusia pada dua set DEV. Dilaporkan, tidak digunakan untuk memilih.
Tiga set `final_*` dan sembilan benchmark TIDAK disentuh. Jadi tiada dakwaan baharu "menang benchmark manusia" boleh dibuat daripada kajian ini; itu perlukan set manusia baharu.

## Carian yang adil
- Saringan 14M pasangan, seed 1, momen tepat. Pemilihan akhir pada 56M, seed 1. Kemudian seed 2 dan 3.
- Word2Vec mendapat carian lr dan s (kecerunan sasaran) sekurang-kurangnya sebanyak lengan spin. Teknik umum (contohnya purata jadual) mesti diberi kepada kedua-dua pihak.
- Semua lengan yang dicuba direkod dalam `runs/dev.jsonl`, termasuk yang gagal.
## Syarat
- **G1 (formula tepat):** spin - Word2Vec pada UJI, purata 3 seed, bootstrap perkataan: CI > 0 menang, CI < 0 kalah, selain itu tidak dapat dibezakan.
- **G2 (sampel THRML):** perbandingan sama, latihan daripada kiraan THRML sahaja. Ini yang menentukan jawapan kepada soalan. Latihan berbayar perlu kelulusan pengguna dahulu.

**Pindaan 1 (27 Disember 2026):** semua larian gate seimbang pertama tidak sah. JAX/XLA 0.12.0.1 pada CPU mengkompil `log1p(x) - log1p(-x)` menjadi 0 pada batch besar, jadi P(hub) terkunci pada 1/6. Dikesan kerana dua tetapan lookup memberi jadual sama bit demi bit. Dibetulkan dengan `2 arctanh(x)` dan ujian "compiled = plain" bagi setiap lengan. Lengan lama (lookup, rantai, Word2Vec) diuji dan tidak terjejas. Fail tidak sah disimpan dalam `runs/invalid_xla_bug/`.

**Pindaan 2 (sebelum larian berkenaan):** saringan sah pertama, 14M, seed 1: gate seimbang terbaik .388 (J .5, lr .4), gate lama .414, Word2Vec .424 (lr .45). Gate seimbang dengan lookup lama tidak membantu. Pusingan seterusnya menguji bentuk lookup: P = sigmoid(beta x - log 5), x = bukti purata hub; bagi gate lama dan gate seimbang.

**Pindaan 3 (sebelum larian berkenaan):** pada 56M, tiga seed lama: Word2Vec .6077, formula .5419, THRML .4974 (rho, 500 perkataan PILIH; julat seed kira-kira .002). Jurang tidak kelihatan pada 14M, jadi saringan dipindahkan ke 56M seed 1. Skala lr bagi gate seimbang dipadankan dengan Word2Vec .35: lr = .35 / (2 tanh J).

**Pindaan 4 (sebelum larian berkenaan):** 56M seed 1, formula: gate seimbang + logistik beta 32: .5933; beta 16: .5789; J .5 beta 16: .5717; beta 8: .5456; gate lama + logistik 8: .5450; gate seimbang + lookup lama: .5173. Beta besar menguatkan noise kiraan hub (anggaran beberapa unit logit), jadi cara bacaan kedua diuji.
**Bacaan sehaluan:** skor = kiraan s_d = t_d dalam sampel fasa +J dan -J yang sama jenis dengan yang dipakai untuk gradient: E_on[st] + E_off[st] = 2 ab (1 - t^2)/(1 - t^2 a^2 b^2). P = sigmoid(G * jumlah ab/(1 - (t a b)^2) - log 5); G ditetapkan oleh CPU. Pertukaran yang mesti dilaporkan: spin hub y tidak lagi disampel bebas semasa latihan; ia hanya dikepit pada +1 dan -1, dan CPU membuat keputusan daripada kiraan. Word2Vec juga mendapat lr tambahan (.42).

**Pindaan 5 (sebelum larian berkenaan):** 56M seed 1: Word2Vec lr .42 .6122; sehaluan J .5: G .5 lr .5 .5970, G 1 lr .38 .5948, G .5 lr .38 .5846, G .25 .5620; J 1 G .5 .5880. Kedua-dua pihak dicari lagi pada lr lebih tinggi. Lengan `surr` ialah model noise untuk merancang sahaja, bukan keputusan.

**Pindaan 6: resipi dibekukan (sebelum seed 2, 3 dan sebelum UJI dibuka).** Seed 1, PILIH: Word2Vec lr .46 .6126 (.42: .6122); sehaluan J .5 G 1 lr .5 .6051 (.6: .6018); G .5 lr .5 .5970; model noise: G .5 .5864, G 1 .5782.
- G1 (formula): `agr0.5_1.0` lr .5 lawan `w2v` lr .46, seed 1-3, `judge.py`, 2,000 perkataan UJI (seed 77, tidak bertindih dengan PILIH), sekali.
- G2 (THRML): jika dilatih, G .5 lr .5 (terbaik di bawah noise), LSB 2^-21, 256 sweep setiap fasa.

**Pindaan 7 (sebelum latihan THRML dilancarkan; pengguna meluluskan maksimum USD 2):** G2 = `judge_thrml.py`, sekali, 2,000 perkataan UJI yang sama seperti G1. Tiga seed `agree:sampled` (J .5, G .5, lr .5, 256 sweep setiap fasa) lawan Word2Vec lr .46. CI > 0 menang, CI < 0 kalah. Jangkaan sebelum latihan: kalah, sekitar .586. Kawalan tanpa coupling: 4.67M pasangan, seed 1. Tiada seed ganti jika larian gagal.
