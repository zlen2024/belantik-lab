# Word2Energy v4 E1b: pindaan beku (23 December 2026)

Ditulis selepas melihat keputusan dev E1 (`W2E_V4_E1_DEV_RESULT.md`) dan **sebelum** sebarang skor E1b. Set final masih belum diskor. Data, pemilihan, λ per arm dan had field .5 kekal seperti `W2E_V4_E1_PROTOCOL.md` kecuali yang berikut.

## Perubahan

1. **Pembahagian spin.** `k` spin untuk v2-wide, `900−k` untuk v3, k ∈ {132, 300, 450, 600}. Setiap blok diprojek dengan SVD uncentred pada baris FIT (v3 tidak diprojek apabila k=132).
2. **Ratakan magnitud.** Setiap blok yang diprojek didarab rotation orthogonal rawak (QR, seed 17), supaya field tidak tertumpu pada beberapa kolum.
3. **Grid λ:** {0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4}. `(k, λ)` dipilih bersama pada purata dev; seri → k lebih kecil, kemudian λ lebih kecil.
4. **Kawalan** mendapat grid yang sama: `random` (projection rawak orthonormal untuk blok v2-wide, rotation yang sama) dan `cosine_sgns` (SGNS menggantikan v2-wide, cosine). `sum1800` tidak berubah daripada E1 selain grid λ.
5. **Kriteria final** (menggantikan yang lama), semua mesti dipenuhi:
   - v4 − v3 pada MTurk-771: CI95 di atas 0;
   - point estimate v4 tidak lebih 1 mata di bawah v3 pada SimVerb-test dan pada RW;
   - purata tiga set final, v4 − v2-wide: CI95 di atas 0.

Had: 32 konfigurasi dipilih pada dev kecil, jadi skor dev arm terpilih optimistik. CI dev ialah deskriptif (selepas pemilihan).
