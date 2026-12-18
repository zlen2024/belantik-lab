# Pradaftar: liputan vocab, panel WordNet, kawalan Word2Vec pretrained (8 Disember 2026)

Dibekukan **sebelum** sebarang liputan, ranking atau latihan. Kelulusan pengguna: muat turun WordNet 3.0 dan satu Word2Vec pretrained; CPU tempatan; tiada cloud berbayar/upload; kekalkan sekatan split (FIT sahaja; 150 artikel dev, SemCor, holdout, GATE, PW-EVAL tidak dibaca).

## 1. Sumber
- WordNet 3.0 `WNdb-3.0.tar.gz` daripada `wordnetcode.princeton.edu/3.0/`. Hash dan notis lesen disimpan dalam `data/wordnet3/` (`SOURCE.json`, `LICENSE_NOTICE.txt`). Lesen Princeton membenarkan penggunaan dengan notis hak cipta dan disclaimer dikekalkan.

## 2. Panel (tidak bergantung pada saiz vocab)
- Kiraan perkataan = 450 artikel FIT, tokenisasi projek (`[a-z]+`).
- Sinonim gold anchor = semua lemma satu perkataan huruf kecil `[a-z]+` yang berkongsi sekurang-kurangnya satu synset (semua pos dan sense) dengan anchor, tanpa anchor sendiri. Polisemi: n_synsets direkod; tidak ditapis.
- Kumpulan anchor = lemma dengan kiraan FIT ≥ 20, ≥ 1 gold yang muncul dalam FIT, bukan demo (bank, rock, spring, music).
- 60 anchor: 3 tertil kekerapan FIT bagi kumpulan itu, 20 setiap tertil, disusun mengikut `sha256("w2e-vocabcov-2026|"+anchor)`.
- Gold asal tetap sama untuk semua V. OOV tidak dibuang daripada penyebut liputan.

## 3. Liputan
V ∈ {2k, 5k, 10k, 20k}: V perkataan paling kerap dalam FIT dengan kiraan ≥ 5 (peraturan sedia ada; jika bilangan jenis < V, V itu ditandakan tidak tersedia, tiada kelonggaran). Metrik utama (gate): liputan gold asal = gold dalam vocab / semua gold panel. Sekunder: gold-in-vocab lawan gold yang wujud dalam FIT; anchor dalam vocab; anchor layak (≥1 gold dalam vocab); kekerapan FIT bagi gold dalam vocab (median, p10, bahagian < 20 dan < 50).
- **Gate vocab:** V terkecil dengan liputan utama ≥ 0.80 **dan** ≥ 60 anchor layak. Jika tiada, tamat dengan diagnosis (sebab: kekangan corpus/min_count lawan bentuk gold); latihan tidak dipaksa.

## 4. Kawalan pretrained (hanya jika gate §3 lulus)
- Satu model Word2Vec pretrained dengan sumber dan terma yang disahkan. Calon dan anchor sama dengan vocab terpilih; ranking cosine pada calon itu sahaja. Lapor OOV model.
- Baseline kekerapan: ranking calon mengikut kiraan FIT (anchor bukan faktor).
- Metrik MRR@10, Hit@10, Recall@10, miss = 0, bootstrap kluster (kunci 20261208, 10,000).
- **Kejayaan beku:** L95(pretrained − baseline kekerapan) pada MRR@10 > 0 **dan** MRR@10 pretrained ≥ 0.10. Jika gagal: diagnosis panel/ranking, tiada latihan.

## 5. Latihan (hanya jika §4 lulus)
Pradaftar berasingan sebelum sebarang latihan; di luar skop dokumen ini.
