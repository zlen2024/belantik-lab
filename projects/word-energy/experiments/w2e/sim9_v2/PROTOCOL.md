# sim9_v2: sasaran lebih lembut (beku sebelum latihan, 27 Disember 2026)
Hipotesis (critic, post hoc selepas sembilan set dibuka): s = .7 terlalu tajam. Resipi baharu s 1.2, lr .8; semua yang lain sama dengan `sim9_v1`. Simulator; peringkat ini momen tepat di laptop, 30,168 × 96, 28M pasangan, seed 1, 2, 3.
**Lengan:** spin baharu; spin beku v1 (s .7, lr .4); lookup host s 1.2, lr .8; Word2Vec s 1.2, lr .5; K = 0 (siling .5, separuh .3), dipilih pada seed 0 daripada {s 1.8 lr .8, s 2.5 lr 1.6, s 1.8 lr 1.6 (v1)} mengikut ukuran utama.
**Ukuran utama:** persetujuan guru = 100 × Spearman(cosine student, cosine guru) pada pasangan DEV, purata MTurk-287 dan SimVerb-dev; pasangan itu tidak dilatih. **Kedua:** skor manusia DEV. CI: bootstrap pasangan 4,000.
| Syarat | Peraturan |
|---|---|
| A1 | spin baharu − spin beku ≥ +2 dan CI > 0 pada **setiap** seed |
| A2 | skor manusia DEV, purata seed: tidak turun lebih 1 mata |
| A3 (dakwaan rantai) | spin − lookup: CI > 0 bagi purata seed; jika tidak, tiada dakwaan rantai |
A1 dan A2 lulus: 3 run THRML K 1.25 (LSB 2^-17) di Modal dalam had fasa USD 5. Gagal: laluan ini ditutup dan hasil v1 kekal.
**Pandangan kedua:** jika run THRML sampai ≥ 95% versi tepat, sembilan set diskor sekali lagi dengan lock baharu, dilabel "pandangan kedua, exploratory", dan diterbitkan bersebelahan dengan v1. Syaratnya dibekukan berasingan sebelum skor.
