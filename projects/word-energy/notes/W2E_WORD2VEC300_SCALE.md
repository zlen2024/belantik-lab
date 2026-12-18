# Word2Vec 300 pada seluruh split latihan WikiText-103

Objektif ialah mendapatkan baseline Word2Vec tempatan yang cukup kuat untuk dibandingkan dengan Word2Energy. Jalankan satu model Gensim 4.4.0 pada CPU, seed 17, dimensi 300, skip-gram dengan 5 negatif, kuasa noise .75, window maksimum 5 dengan saiz efektif rawak, min_count 5, subsampling .001 dan lima epoch dengan learning rate .025 → .0001. Satu seed memberi anggaran awal bagi resipi ini. Latihan multithread tidak dijangka bitwise deterministik.

Gunakan artikel WikiText-103 train yang telah tersedia, dengan tokenizer projek dan pengecualian artikel WikiText-2 train serta artikel dev WT103 mengikut aturan hash sebelumnya. Gunakan baris teks sebagai sempadan konteks. Vocabulary model dibina daripada teks latihan. Panel WordNet, 150k calon, aturan OOV dan metrik MRR@10 kekal seperti eksperimen WT103, dengan hasil setiap anchor. WordNet digunakan pada evaluator sahaja. Angka .118 ialah ambang pembangunan asal berasaskan separuh daripada MRR@10 Word2Vec pretrained. Laporkan gain berpasangan lawan frekuensi juga.

Run ini mengukur resipi Word2Vec berskala secara keseluruhan. Dimensi, exposure, preprocessing dan optimizer berbeza daripada custom SGNS 100, jadi perubahan hasil tidak mengasingkan kesan dimensi. Untuk ujian Word2Energy, gunakan split dan panel sama serta rekod exposure, parameter dan compute.

Arahan daripada root projek ialah `.venv/Scripts/python.exe -B scripts/w2e_word2vec300.py`. Artifak berada di `experiments/w2e/corpus103/word2vec300_standard`.

Lean 4.36.0 mengesahkan dua teorem dalam theory/W2ESGNSOffset.lean. Dengan prior target \(p>0\), kebarangkalian sampling negatif \(q>0\) dan \(k>0\) negatif, logit tetap \(\log(p/q)-\log k\) memberikan odds \(p/(kq)\) dan kebarangkalian kelas positif \(p/(p+kq)\). Arahan lake env lean W2ESGNSOffset.lean selesai dengan exit 0. Audit aksiom bagi kedua-duanya melaporkan propext, Classical.choice dan Quot.sound.

Corpus yang distream ke Gensim mengandungi 80,315,054 token daripada 27,548 artikel latihan. SHA-256 teks ialah 47846968d0b6633b3605933e42b646f6da544f441b8dcb7788eae04dc9a1175d. Run menggunakan 6 CPU worker tempatan.
