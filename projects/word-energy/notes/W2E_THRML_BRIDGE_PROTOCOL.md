# Word2Energy THRML bridge — checkpoint fixture

[Inferens] Matlamat seterusnya ialah mendekati Word2Vec 300 (.18157 MRR@10) sambil menguji sama ada energy embedding boleh dilatih melalui sampling THRML. Checkpoint selector .12115 merupakan titik mula. Pengiraan score dan label contrastive kekal exact pada host untuk percubaan ini. Kecerunan score terhadap parameter spin dikira daripada beza momen sampel antara graf pasangan dan dua graf perkataan bebas.

Untuk parameter theta, score = log Z_pair − log Z_left − log Z_right − C, dengan C bebas daripada theta. Maka ∇score = E_pair[T] − E_independent[T], dengan T terdiri daripada spin yang kelihatan, hasil darab selector-leaf dan spin selector. Ini mengekalkan objective skip-gram contrastive yang sedia ada.

## Fixture F1

- Data daripada fail train-only WT103 yang sudah disediakan. Pilih dua pasangan berturutan yang sah pada posisi rawak daripada aliran train dan satu pasangan negatif yang dipilih mengikut count^.75. Seed pemilihan 1801. Tiada panel sinonim dibuka.
- Graf penuh 298 spin, 380 edge, dua blok warna. Beta = 1, encoding {-1,+1}. Untuk pembanding bebas, cross coupling diset sifar sementara semua bias dan coupling selector kekal.
- Bagi setiap pasangan dan setiap graf, 32 chain dengan init rawak bebas, 128 warm-up sweep, 1024 bacaan, satu sweep setiap bacaan. RNG berbeza antara dua graf dan antara pasangan.
- Bandingkan momen gradient sampled dengan autodiff score exact. Gate setiap pasangan ialah RMSE ≤ .015, max absolute error ≤ .06 dan max split R-hat bagi momen bervariasi ≤ 1.05. Mana-mana momen konstan dilapor berasingan. Nilai ini ialah toleransi diagnostik awal untuk gradient dan mixing.
- Jika lulus, laluan berikutnya ialah matched short-run exact versus hybrid dengan input training dan checkpoint sama. Pemeriksaan trajectory perlu membandingkan loss train, magnitud gradient dan dev retrieval pada checkpoint yang telah dibekukan. Sebarang pemilihan model berasaskan panel development hendaklah direkod sebelum ujian bebas yang baharu.
- Hanya CPU tempatan untuk fixture ini.

## Pilot F2 (ditetapkan selepas F1, sebelum F2)

- Empat update SGD pada kadar .02, setiap update satu pasangan positif dengan lima negatif. Center dipilih daripada empat quartile frekuensi jenis perkataan pada satu juta token train pertama. Seed 1802.
- Dua trajectory bermula daripada checkpoint yang sama. Arm exact mengira gradient menggunakan autodiff. Arm hybrid menggunakan host untuk score contrastive exact dan THRML untuk semua gradient score sebanyak 24 pasangan. Bias global dikemas kini secara exact pada kedua-dua arm.
- Setiap pasangan mesti lulus gate gradient F1 pada checkpoint semasa. Jika gagal, hentikan pilot sebelum update berkenaan. Rekod ralat relatif gradient pada parameter hybrid semasa dan ralat trajectory relatif terhadap perubahan exact kumulatif. Pilot ini mengukur kebolehlaksanaan kemas kini gradient. Empat update tidak mempunyai kuasa untuk menilai peningkatan sinonim.
- Simpan baris parameter yang disentuh dan bias bagi kedua-dua arm sebagai patch kepada checkpoint asal. Jangan overwrite checkpoint asal.

Sumber permulaan [handoff](W2E_HANDOFF_SGNS100_TO_SELECTOR_Z1.md), [model selector](../word_energy/w2e/scale_selector.py), [manifest checkpoint](../experiments/w2e/corpus103/baseline_checkpoint_manifest.json).
