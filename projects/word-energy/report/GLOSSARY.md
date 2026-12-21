Status: DRAF — hasil akhir (G4) belum siap. HEAD: d03b12b. Dikemas kini: 2026-12-01

# Glosari (bahasa mudah)

| Istilah | Maksud ringkas |
|---|---|
| **Spin** | Pembolehubah yang hanya boleh bernilai +1 atau −1, seperti magnet kecil yang menghala ke atas atau ke bawah. |
| **Model Ising** | Sekumpulan spin yang saling mempengaruhi. Setiap susunan spin diberi "tenaga"; susunan bertenaga rendah lebih kerap muncul. |
| **Tenaga (E)** | Skor keserasian. Di sini ia kuantiti tanpa unit (β = 1), **bukan** joule. Rendah = lebih serasi. |
| **EBM (Energy-Based Model)** | Model yang mentakrif kebarangkalian melalui tenaga: `p ∝ exp(−E)`. |
| **h (medan / bias)** | Dorongan pada satu spin supaya condong ke +1 atau −1. Dalam laporan ini `h` juga nama **spin selector** sense (lihat bawah); medan per spin ditulis `a`, `π` atau "bias". |
| **Spin selector `h`** | Satu spin bagi setiap perkataan center yang memilih antara dua makna (sense). |
| **Spin daun (leaf)** | 6 spin yang mewakili satu cue (perkataan konteks). |
| **J (gandingan / coupling)** | Kekuatan dua spin "mahu" sama arah (J > 0) atau berlawanan (J < 0). |
| **κ (kappa)** | Gandingan antara selector `h` dan spin daun; menentukan betapa kuat konteks mempengaruhi pilihan sense. |
| **Code Ising6** | Cara mewakili perkataan cue sebagai taburan atas 64 keadaan 6 spin. |
| **Emisi** | Kebarangkalian sesuatu cue muncul diberi perkataan center dan sense: `p(c | w, h)`. |
| **Normalizer `Z_w(h)`** | Jumlah atas semua perkataan cue supaya kebarangkalian emisi berjumlah 1. Dikira di komputer biasa (host). |
| **Posterior `r(h | ...)`** | Kebarangkalian setiap sense selepas melihat cue konteks. |
| **Leave-one-out (LOO)** | Sorokkan satu cue, ramal ia daripada cue lain; ulang untuk setiap cue. Ini objektif latihan. |
| **IB2 / B2 / B2-d6 / B1w** | IB2 = model Ising kita; B2 = campuran klasik dua komponen; B2-d6 = B2 dengan dimensi kontras 6; B1w = baseline yang tidak memakai konteks. |
| **k** | Bilangan cue konteks yang diklamp dalam satu window. Laluan Z1 hanya untuk k ≤ 2. |
| **Clamp** | Tetapkan nilai spin (contohnya cue yang diketahui) supaya tidak berubah semasa pensampelan. |
| **Gibbs sampling / block Gibbs** | Kemas kini spin satu kumpulan pada satu masa mengikut kebarangkalian bersyarat. "Block" = semua spin yang tidak bersambung dikemas kini serentak. |
| **Dua-warna (bipartite)** | Graf yang spinnya boleh dibahagi kepada dua kumpulan tanpa tepi dalam kumpulan sendiri. Z1 begini; segi tiga menghalangnya. |
| **K7** | Graf 7 nod yang semuanya bersambung antara satu sama lain (mengandungi segi tiga). |
| **Darjah (degree)** | Bilangan jiran satu nod. Z1 ≈ 16. |
| **Gadget auxiliary** | Spin bantu yang menggantikan tepi daun–daun supaya graf menjadi dua-warna, tanpa mengubah taburan spin asal. |
| **Offset Z1** | Peraturan sambungan fizikal Z1: (1,0), (2,1), (2,3), (4,1) dengan putaran. |
| **PT (parallel tempering)** | Jalankan beberapa salinan (replika) pada "suhu" berbeza dan tukar antara mereka, supaya rantai tidak tersekat di satu lembah. |
| **Ladder κ** | Set replika PT di mana κ diskala; replika "panas" mempunyai κ lebih lemah. |
| **CF (cluster-flip)** | Cadangan untuk menterbalikkan kesemua 6 spin daun satu cue (dan spin bantunya) sekali gus, diterima atau ditolak dengan peraturan Metropolis. Langkah host. |
| **MH (Metropolis–Hastings)** | Peraturan terima/tolak yang memastikan pensampel mengekalkan taburan sasaran. |
| **Basin** | "Lembah" keadaan yang sukar ditinggalkan; contohnya keadaan dengan 6 daun satu cue terbalik. |
| **Hybrid training** | Host mengira emisi, normalizer dan Adam; sampler hanya menyampel `h`. |
| **Oracle / exact** | Jawapan tepat yang dikira dengan enumerasi semua keadaan — digunakan untuk menyemak sampler. |
| **R-hat** | Diagnostik sama ada beberapa rantai bersetuju. ≈ 1 baik; > 1.05 dianggap tidak bertumpu di sini. |
| **ESS (effective sample size)** | Bilangan sampel "bebas" yang setara; rantai berkorelasi memberi ESS kecil. |
| **τ (autocorrelation time)** | Berapa lama rantai "ingat" keadaan lamanya; τ besar = bercampur perlahan. |
| **z** | (anggaran − exact) / ralat piawai. |z| besar = kemungkinan bias. |
| **z̄** | Purata z atas beberapa kunci rawak. |
| **AUC_bal** | Ukuran pemisahan dua sense (0.5 = rawak, 1.0 = sempurna). |
| **CE (cross-entropy)** | Ukuran ralat ramalan; lebih rendah lebih baik. |
| **Pseudoword** | Dua perkataan sebenar digabung menjadi satu "perkataan palsu", supaya kita tahu sense sebenar. |
| **Pindaan (P)** | Satu eksperimen yang dipradaftar (spec dibekukan sebelum dijalankan). |
| **Preregistration / spec beku** | Peraturan keputusan ditulis dan di-commit **sebelum** data dilihat. |
| **Fail-closed** | Jika sesuatu semakan tidak lengkap atau tidak sah, keputusan menjadi "invalid", bukan "pass". |
| **Lean** | Pembantu bukti matematik; "[Lean]" bermakna pernyataan tertentu dibuktikan secara formal. |
| **THRML** | Simulator JAX Extropic untuk block Gibbs pada model Ising. |
| **Modal** | Perkhidmatan CPU awan yang digunakan untuk menjalankan simulator dari jauh (`remote_simulator`). |
| **extro-sim** | Simulator jauh Extropic; belum dibenarkan dalam projek ini. |
| **Z1** | Cip pensampel Ising Extropic (sasaran jangka panjang; belum digunakan). |
| **MLflow** | Sistem rekod eksperimen tempatan projek ini. |
| **W\*** | Window sintetik yang sangat sukar dicampur, digunakan sebagai ujian tekanan. |
