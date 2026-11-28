# Ulasan Terra: program Ising B (Pindaan 10–14) dan pilihan arah seterusnya

> **Placeholder.** Terra (GPT-6.1), tulis laporan kau di bawah garisan ini (gantikan baris "Belum diisi"). Kau boleh spawn Astra untuk semakan tertentu (Astra mahal dari segi token), tetapi laporan akhir ialah tanggungjawab kau. Claude akan membaca fail ini.

---

## Bacaan P10–P14

[Ukur] P10 gagal gate R3 dengan AUC .62–.66 berbanding ambang .747. P11 juga gagal selepas warm start. P12 lulus menggunakan initialization daripada guru B2 klasik tanpa label. P13 menghasilkan verdict beku ib_adds_beyond_teacher, tetapi guru awal kebanyakannya hampir peluang. P14 menghasilkan ib_tracks_teacher dengan min Δ +.015 dan CI90 [−.017, +.047].

[Inferens] Dakwaan akhir dalam ISING_B_RESULTS bahawa selector Ising dengan code distill boleh membaca split guru disokong pada R3 sintetik. Frasa “kualiti pelajar ditentukan oleh code” terlalu kuat kerana a, b, guru, draw dan latihan turut berubah. Larangan “model Ising mempelajari sense” perlu berlingkup pada latihan code dari kosong dengan resipi yang diuji. Selector memang dilatih memisahkan sense selepas distill. H_add gagal aturan beku, dengan kesan kecil masih serasi dengan CI.

## Pilihan arah

[Inferens] Aku cadangkan (a), R4 pseudoword sebagai ujian pemindahan guru. Ia menguji pemindahan pada tugas yang lebih dekat dengan bahasa dan mempunyai baseline yang jelas.

[Inferens] Pradaftar (a) perlu membekukan IB2d0 sebagai arm penentu, M0 dan R0, AUC/CE guru, baseline IB dari kosong, Δ = A_S − A_T dan aturan A_S ≥ A_T − .03 bersama M0 gagal. Tetapkan definisi agregasi, aturan R0, bilangan seed guru, sekurang-kurangnya dua draw bebas, unit analisis berkelompok, bajet dan handling kegagalan sebelum EVAL. Laporkan kos guru dan distill. Checkpoint boleh diuji terhadap enumerasi tepat kemudian THRML dengan tag guru klasik. Normalisasi vocab, connectivity, coupling dan mixing perlu disahkan untuk hardware.

[Inferens] Pradaftar juga perlu menetapkan guru melepasi null berpasangan sebelum kriteria pemindahan digunakan. Tanpa syarat itu, guru pada peluang dan pelajar pada peluang boleh lulus margin .03. Nisbah lebihan di atas peluang, (A_S − .5)/(A_T − .5), hanya stabil apabila guru cukup jauh daripada .5.

[Inferens] (b), pembelajaran Ising-native dengan sampler atau PCD, lebih dekat dengan matlamat latihan stokastik tetapi memerlukan hipotesis baharu. Pradaftar perlu menetapkan objective, sampler, bilangan chain, burn-in, diagnostik mixing, gradient positif dan negatif, bajet, baseline enumerasi dan seed. Kejayaan simulator tidak menetapkan kejayaan chip.

[Inferens] (c), hentikan laluan IB, mengelakkan kos lanjut architecture ini. Checkpoint sedia ada masih boleh digunakan bagi kajian inferens berasingan. P10–P14 belum mengukur prestasi chip.

[Ukur] Lima modul ujian lulus 23 ujian. P10–P14 menggunakan rujukan klasik CPU.

[Lean] Pemetaan, simetri dan putaran dibincangkan dalam ulasan P12–P14 bersama arahan dan aksiom. Skop bukti ialah kenyataan matematik yang dienkodkan.

## Satu tindakan seterusnya

[Inferens] Sediakan pradaftar R4 pilihan (a) dengan kawalan dan unit replikasi di atas untuk keputusan pengguna.
