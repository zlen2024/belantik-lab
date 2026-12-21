# Terra — kontrak calon driver IB2 dan replay (belum beku)

[Inferens] Kontrak ini ialah kerja penyediaan dan bukan protokol eksperimen atau bukti bahawa G4 sedia dijalankan. Ia tidak mengubah Pindaan 50 atau verdict lama. Sol 6.2 menyemak keperluan secara read-only; pelaksanaan dan validasi masih belum lengkap.

## Input dan sampler

[Ukur] `run_p40.restored_state`, digunakan semula oleh laluan P44, membina state dengan 500 langkah optimizer. Maka ia tidak sesuai dipanggil ketika sekatan tiada latihan. Untuk perbandingan P38 yang sebenar, checkpoint θ dan seluruh state Optax bagi setiap seed mesti dieksport dan identitinya disahkan terlebih dahulu; ketiadaannya ialah blocker, bukannya alasan memulakan semula Adam.

[Ukur] P44/P40 memilih minibatch dengan namespace seed `[40, seed, t]`, berbeza daripada P38 `[38, seed, t]`. P44 PT merujuk konfigurasi warm 200, N_SEG 1000, sementara struktur diagnostik Terra menggunakan 32 × 100 bacaan. Sebelum sebarang run, spesifikasi perlu menetapkan susunan tepat batch, 48 triple dan pekali, kernel, jadual ladder, init, warm, bilangan draw dan sama ada perbezaan bajet adalah disengajakan.

[Inferens] Gunakan input batch immutable dan sumber posterior dengan receipt. Adapter PT mesti memelihara byte trace 0/1 atau count kanonik beserta hash dan oracle input, bukan hanya ringkasan z lama. Perubahan adapter mesti disahkan terhadap kernel asal; jangan menganggap kesetaraan tanpa ujian. Jangan buka data terlarang atau memanggil loader/trainer lama secara automatik.

## State dan keputusan

[Inferens] Bagi setiap langkah, kira gradient dan dua hypothetical update daripada θ dan state Adam candidate yang sama. `gradient_fail` atau `update_fail` bermakna tiada commit. Jika lulus, satu pasangan parameter/state yang sudah dinilai dipublish secara atomik; jangan panggil optimizer kali kedua untuk commit. Trajectory exact berasingan mempunyai θ dan state Adam sendiri, dengan batch sama. `trajectory_fail` diperhatikan selepas satu commit yang sah dan menghentikan langkah seterusnya.

[Inferens] Hash state kanonik perlu merangkumi struktur/tree path, dtype, shape dan byte little-endian bagi parameter serta count/mu/nu optimizer. Setiap state selepas langkah mesti sama identiti dengan state sebelum langkah seterusnya. Hash yang dibekalkan oleh caller tidak membuktikan kandungan state melainkan dikira semula daripada state yang dipercayai.

## RNG, replay dan semakan

[Inferens] Manifest immutable mesti mengenal pasti protokol, stage, backend, versi JAX/NumPy, x64, jenis PRNG, hash batch dan kod. Asingkan dan sahkan ID substream sebenar bagi Gibbs/init JAX, swap PT NumPy, cluster flip NumPy dan binomial IID; jangan hanya merekod SeedSequence yang adapter mungkin tidak guna.

[Inferens] Gunakan dua bentuk replay: (1) replay RNG pada backend/versi yang sama untuk membina semula trace/count; (2) replay aritmetik daripada trace/count yang disimpan untuk membina semula oracle, gradient, keputusan dan state. Simpan artifact immutable dahulu, kemudian publish penanda commit atomik; artifact tanpa penanda ialah incomplete, dan tiada retry/resume tersirat.

[Inferens] Ujian software sintetik perlu meliputi 3 seed × 8 langkah, batch immutable, urutan kunci, laluan lulus, kegagalan gradient dan update sebelum commit, kegagalan trajectory selepas satu commit, serta pengesanan nonce/manifest/trace/state yang diubah dan rekod separa. Ini hanya dry-run perisian; ia tidak menggantikan calibration IID, canary atau sensitivity yang diperuntukkan secara bebas.

## Status Modal

[Ukur] Pada 3 Disember 2026 pengguna mengesahkan satu fixture T4 sintetik maksimum 120 saat dengan anggaran kos di bawah USD 0.50. Arahan pelancaran dan arahan read-only untuk menyemak senarai app tidak mengeluarkan sebarang output dan dihentikan di sisi tempatan; DNS dan sambungan TCP 443 ke api.modal.com berjaya dalam semakan berasingan. Belum diketahui sama ada app/job berjaya dicipta atau dikenakan caj. Jangan menghantar job kedua sehingga status disahkan; tiada hasil fixture boleh didakwa.
