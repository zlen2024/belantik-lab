# Hasil liputan vocab WordNet (8 Disember 2026): gate GAGAL, latihan tidak dijalankan

Pradaftar: `W2E_VOCAB_COVERAGE_PREREG.md`. Skrip: `scripts/w2e_vocab_cov.py`; modul `word_energy/w2e/wn.py`; output `experiments/w2e/vocabcov/{panel,coverage}.json`. WordNet 3.0 `WNdb-3.0.tar.gz` sha256 `658b1ba1…046dc8` (`data/wordnet3/SOURCE.json`). Kiraan: 450 artikel FIT sahaja (1,257,609 token, 53,136 jenis). Panel: 60 anchor (20 setiap tertil), 476 gold asal, kumpulan 3,260 anchor.

## Liputan gold asal [Ukur] (gate: ≥ 0.80 dan ≥ 60 anchor layak)

| V | min count di V | liputan gold asal | daripada gold yang wujud dalam FIT | anchor layak | gold dalam vocab dengan kiraan < 20 |
|---|---|---|---|---|---|
| 2k | 76 | 0.176 | 0.232 | 13 | 0% |
| 5k | 27 | 0.284 | 0.373 | 37 | 0% |
| 10k | 10 | 0.439 | 0.577 | 53 | 24% |
| 20k | tiada | tidak tersedia (hanya 16,799 jenis dengan kiraan ≥ 5) | | | |

Tiada V pradaftar lulus, jadi keputusan ialah **gate coverage GAGAL**. Mengikut syarat kelulusan, Word2Vec pretrained tidak dimuat turun dan tiada latihan SGNS/Word2Energy dijalankan.

## Diagnosis [Ukur, deskriptif, di luar gate]
- Semua jenis dengan kiraan ≥ 5 (16,799): 0.542 (0.713 daripada yang wujud); 38% gold dalam vocab itu bernilai < 20 kali.
- Tanpa min_count (vocab 20k/30k/53k, min count 3/2/1): 0.571 / 0.668 / 0.761.
- **Siling ialah 0.761 pada seluruh FIT**: 24.0% gold WordNet tidak pernah muncul dalam 450 artikel; 45.8% muncul < 5 kali.
- Jadi liputan 80% tidak boleh dicapai dengan membesarkan vocab pada corpus ini. Punca ialah saiz corpus (1.26M token) dan gold semua-sense WordNet yang memasukkan sinonim jarang; bukan saiz vocab sahaja. Pada vocab yang liputannya tinggi, kebanyakan gold hampir tak pernah dilihat, jadi ia tidak boleh dipelajari.
- Sebelum 10k, anchor layak tertil rendah ialah 0 (2k) kerana anchor kekerapan rendah sendiri tiada dalam vocab.

## Dibenarkan / tidak
Dibenarkan: kombinasi WikiText-2 FIT + gold WordNet semua-sense tidak boleh menguji soalan sinonim dengan liputan ≥ 80%. Tidak dibenarkan: sebarang dakwaan tentang Word2Energy lawan Word2Vec; pretrained tidak diuji; latihan tidak dijalankan.

## Had
- Teks lesen WordNet tidak disimpan (laman rasmi 403 kepada fetch automatik; arkib tiada fail lesen). Arkib tidak boleh diedar semula sehingga notis ditambah daripada pelayar.
- Peraturan gold (semua sense, semua pos) dipilih saya sebelum liputan; peraturan lebih ketat (sense dominan, lemma lazim) boleh menaikkan liputan tetapi ialah panel baharu dan pradaftar baharu.
- Corpus FIT sahaja digunakan; 150 artikel dev tidak dibaca.

## Tindakan terhad seterusnya
Pilih satu: (a) corpus lebih besar dengan vocab 10–20k (perlukan keizinan muat turun, mis. WikiText-103), atau (b) panel baharu yang dipradaftar dengan gold lebih sempit dan lazim (tanpa muat turun). Pretrained Word2Vec hanya selepas salah satunya lulus gate 80%.
