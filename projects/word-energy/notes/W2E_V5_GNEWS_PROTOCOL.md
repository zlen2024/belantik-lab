# Word2Energy v5 (komponen Google News): protokol beku (23 December 2026)

Dibekukan sebelum sebarang skor v5.

## Had yang dikekalkan (keserasian Z1 bersyarat, sama seperti v3/v4)

900 unary spin, J = 0, |h| ≤ 0.5, E(s) = −h·s, β = 1, readout exact log-BC, `graph.json` sama, inference hanya perlukan checkpoint sendiri. Tiada dakwaan execution pada Z1.

## Komponen

- `G`: GoogleNews-vectors-negative300 (fail sedia ada di `data/word2vec_gnews/`). Padanan token huruf kecil; jika tiada, bentuk huruf besar pertama. Perkataan yang tiada diisi dengan ridge map (λ=1) daripada v2-wide, difit pada baris FIT yang ada. Baris dinormalkan × 0.866, kemudian rotation (seed 17).
- v3 dan v2-wide diprojek dan di-rotate seperti E1b.

## Grid (18 konfigurasi)

Blok G sentiasa 300 spin, skala λg ∈ {0.5, 1, 2}. Baki 600: (v3, wide) ∈ {(600,0), (300,300), (0,600)}; λw ∈ {0.5, 1} (diabaikan apabila wide=0, jadi 15 konfigurasi unik). Skala v3 = 1. Field > 0.5 → tidak layak.

## Pemilihan

Dev sama seperti v4 (SimVerb-500-dev, MTurk-287). Dua peraturan diisytiharkan: **v5** = purata dua set; **v5r** = MTurk-287 sahaja (relatedness).

## Pelaporan

Sembilan benchmark lama dan tiga set final v4 **sudah dilihat**: keputusan v5 padanya adalah exploratory, bukan ujian bebas. Tidak digunakan untuk memilih. Baseline wajib: cosine Google News 300D pada pasangan sama, supaya sumbangan vektor pretrained jelas.
