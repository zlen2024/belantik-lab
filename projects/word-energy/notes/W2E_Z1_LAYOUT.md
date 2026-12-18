# Word2Energy mengikut topologi Z1

## Dua sasaran pemetaan

1. **Checkpoint J0 128 spin.** Skor satu pasangan perkataan mempunyai 128 coupling sepadan antara dua salinan vektor spin. Susun pasangan ke tapak `(6c,6r)` dan `(6c,6r+1)` dengan 16 kolum dan 8 baris pasangan. Sijil executable mengira 256 tapak dalam kotak 91×44, 128 edge, darjah maksimum aktif 1, dan tiada edge tambahan antara tapak terpilih. Pembolehubah parameter kekal medan mengikut perkataan dan satu coupling simetri setiap pasangan spin. Klasifikasi calon vocabulary dan pengiraan normalizer masih perlu dijadualkan.
2. **Cadangan konteks daripada IB2.** Gunakan selector setempat di `(0,0)` dengan enam daun pada `(±1,0)`, `(0,±1)`, `(2,1)` dan `(-2,-1)`. Sijil mengira 7 tapak dan tepat 6 edge, kotak 5×3. Kata lain boleh mempengaruhi selector melalui bias atau isyarat daun yang ditetapkan dalam reka bentuk lanjut. Susunan star ialah blok konteks baharu. Model IB2 penuh menggunakan interaksi tambahan dan hasil latihannya mempunyai protokol sendiri.
3. **Dua blok selector dengan interaksi perkataan.** Astra 6.3 menemui susunan dua hub enam daun dengan enam coupling antara pasangan daun. Ini memberi dua selector setempat, 12 daun dan 18 edge, dengan darjah maksimum 6. Gunakan modul ini sebagai calon seni bina berikutnya untuk menguji kesan korelasi antara sebahagian daripada spin dalam satu perkataan. Pasang beberapa modul bebas apabila perlu menambah kapasiti. Pemfaktoran mengikut modul membenarkan oracle exact setiap modul. Susunan tersebut ialah model baharu dengan coupling selector yang perlu dilatih.

Sijil menggunakan empat offset terbitan dan putaran 90 darjah. Jumlah koordinat untuk setiap offset ganjil, jadi nod bersebelahan berwarna bertentangan pada checkerboard. Jalankan fixture dengan `.venv/Scripts/python.exe -B scripts/w2e_z1_layout.py`.

Astra 6.3 membuktikan injektiviti koordinat, persamaan edge fizikal dengan matching yang dimaksudkan, dan had 91×44 dalam `theory/W2EZ1Layout.lean`. Teorem star menguji semua 196 pasangan tapak bertertib untuk blok dua selector dan mengesahkan tepat edge hub–daun serta edge daun sepadan. Arahan `lake env lean W2EZ1Layout.lean` selesai dengan exit 0. Audit bagi keseluruhan set hanya melaporkan propext, Classical.choice dan Quot.sound. Untuk varian 128 ciri, 21 blok 6 ciri dan dua pasangan bebas akan menggunakan 298 p-bit dan 380 edge per pasangan perkataan. Angka gabungan itu ialah kiraan model. Penempatan keseluruhan bagi varian blok tersebut belum disahkan dalam Lean.

## Syarat sebelum dakwaan perkakasan

Sijil menguji graf offset ideal. Backend perlu sahkan kotak fizikal muat dalam satu core, konfigurasi tapak terpilih boleh memutuskan pengaruh p-bit jiran tidak terpilih, dan semua bias dan coupling diperlukan boleh diprogram dalam range serta resolusi yang boleh diterima. Untuk taburan Ising yang sama, dua arah pada setiap edge ditetapkan simetri.

Untuk langkah THRML atau backend perkakasan, guna oracle partition kecil yang sedia ada sebagai rujukan. Bandingkan marginal, skor pasangan dan ranking selepas pengkuantuman. Ukur juga kos pemuatan bias, sinkronisasi, readout dan jumlah calon yang boleh diproses. Run Modal L4 ialah latihan dan eval klasik. Penggunaan Z1 sebenar memerlukan pengesahan backend dan ukuran tersendiri.

Rujukan: [Thermalizing Stochastic Programs, §II.2 dan §II.2.1](https://arxiv.org/html/2608.01615v2#S2.SS2.SSS1) dan [Z1T, Extropic](https://extropic.ai/writing/z1t).
