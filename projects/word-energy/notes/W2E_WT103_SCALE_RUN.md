# Word2Energy 128 spin pada WikiText-103

Tujuan ialah mengukur jurang daripada Word2Vec 300 tempatan, MRR@10 .181567, pada panel WordNet dan 150k calon yang sama. Run tunggal seed 17, 128 medan Ising bebas per perkataan dengan parameter perkataan dikongsi antara peranan. Gunakan head diagonal tetap dengan 64 coupling +.7 dan 64 coupling −.7. Skor ialah log nisbah partition bersama dan partition individu, dibuang satu pemalar yang sama untuk semua pasangan. Sahkan formula closed-form terhadap transfer exact sedia ada sebelum GPU menjalankan latihan.

Gunakan split artikel WT103 train sama seperti Word2Vec 300. ID vocab 150k dan sempadan span mengekalkan pemisah bagi OOV. Resipi menggunakan subsampling .001, window rawak maksimum 5, 5 negatif kuasa .75, SGD batch 2048 dan lima pass. Untuk mengehadkan compute, ambil 4% calon pasangan yang terjana bagi setiap pass. Ini membandingkan dua resipi model pada corpus dan panel yang sama dengan exposure dan compute berbeza. WordNet hanya digunakan pada penilaian tempatan.

L4 tunggal, 2 CPU dan RAM 8 GiB dengan had fungsi 45 minit. Anggaran compute nominal jika menggunakan tempoh penuh ialah USD .68 sebelum storage atau pindahan. Checkpoint per pass disimpan pada Volume word2energy-wt103-scale. Endpoint utama MRR@10 menggunakan Hellinger antara taburan spin, dengan ranking log Bhattacharyya yang setara. Lapor Hit@10, Recall@10, exposure dan paired bootstrap per anchor terhadap Word2Vec 300.

App Modal ap-rEpih92qyC5EgkKWfpVsMW. Fail training yang disediakan mengandungi 79,770,058 token dalam vocab dan mempunyai SHA-256 295ca5d31b739e9c780ef356deef21c478ed50faf8817c17cf8051ee0c3cfee3. Fail output pada Volume ialah j0_128_s17_295ca5d31b73/fields.npz.

## Hasil dan keputusan susulan

Run selesai lima pass dengan 69,644,288 pasangan pada L4. Word2Energy mendapat MRR@10 0.120761 dan Hit@10 14/60. Word2Vec 300 mendapat 0.181567 dan 20/60 pada panel yang sama. Beza MRR@10 ialah −0.060807 dengan had bootstrap kluster L95 −0.119167 dan U95 +0.004862 pada 47 kluster. Selang merangkumi sifar, jadi run satu seed ini belum menunjukkan kesetaraan. MLflow: 91e0877b9e804f878620679ed73f7d03.

Keputusan ialah sediakan satu ujian selector ala IB2 pada Modal sebagai ablation. Kekalkan split WT103, 128 medan daun, seed 17, stream pasangan dan negatif, panel dan readout Hellinger. Dengan 21 blok enam daun dan dua ciri bebas, beza seni bina ialah medan selector dan coupling selector–daun. Sebelum run, semak fixture exact untuk partition dua selector dan enam pasangan daun. Pastikan skor kembali ke model bebas apabila coupling selector–daun diset sifar. Bekukan metrik utama sebagai beza MRR@10 berpasangan lawan 128 spin bebas. Word2Vec 300 ialah rujukan sekunder. Sahkan runtime pada batch kecil sebelum menggunakan satu job L4 dengan had masa dan kos.
