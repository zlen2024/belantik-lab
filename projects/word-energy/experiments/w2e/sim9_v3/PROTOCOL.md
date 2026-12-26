# sim9_v3: rantai lawan jadual carian, kedua-duanya disampel THRML (beku sebelum run berbayar, 27 Disember 2026)
**Soalan:** adakah rantai hub masih berguna apabila jadual carian CPU juga menerima kiraan spin sebenar, bukan momen tepat? Simulator THRML, bukan chip.
**Lengan baharu:** K = 0, tiada rantai, 32 bacaan × 32 hub (8 + 31 × 8 = 256 sweep), kemudian satu jadual integer tetap 1,025 nilai (`sim9_v1/pool_lut.py`). Seed 1, 2, 3.
**Pembanding:** tiga run rantai sedia ada `soft_*` (K 1.25, 8 bacaan, 1,408 sweep), seed 1, 2, 3. Pasangan latihan, sasaran s 1.2, LSB 2^-17, fasa clamped dan jumlah pasangan (28M dicabut) sama. Yang berbeza: rantai, jadual, bilangan bacaan dan sweep.
**Semakan sebelum bayar (`slope.json`):** slope update lawan momen tepat 1.004 [.984, 1.024] pada jadual terlatih, .971 [.960, .983] pada permulaan rawak. Had .95–1.05: lulus.
**Ukuran utama:** persetujuan guru pada DEV (`sim9_v2/arms.py`, kelas `Dev`), purata 3 seed, bootstrap pasangan 4,000. **Kedua:** skor manusia DEV, dilaporkan sahaja. Sembilan benchmark dan `final_*` tidak dibuka.
| Keputusan | Peraturan (d = rantai − lookup THRML) |
|---|---|
| Rantai lebih baik pada tetapan ini | CI d > 0 **dan** d > 0 pada setiap seed |
| Lookup menggantikan rantai dengan 5.5× kurang sweep | had atas CI d < +1 |
| Tidak dapat ditentukan | selain itu |

Jika kedua-dua baris pertama berlaku serentak, laporkan: rantai lebih baik tetapi beza < 1 mata.
Turut dilaporkan: lookup THRML / lookup tepat (jangkaan ≥ .95). Run yang gagal dikira tiada hasil; tiada seed ganti.
**Tidak boleh didakwa:** kelajuan atau tenaga chip; kos bacaan lawan sweep pada chip belum diukur. Rantai dan lookup berbeza pada bacaan dan sweep, jadi ini perbandingan dua reka bentuk, bukan kesan coupling sahaja. Coupling di dalam setiap wheel digunakan oleh kedua-duanya.
**Kos:** dalam baki had USD 5 fasa ini. `modal_sim.py --part lut`.
