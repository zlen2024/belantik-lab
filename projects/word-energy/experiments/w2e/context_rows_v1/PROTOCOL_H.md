# H: penilaian manusia RAW-C (dibekukan 26 Disember 2026 sebelum skor manusia dibuka)
**Data.** RAW-C (Trott & Bergen 2021, repo `seantrott/raw-c`, tree `235ba238`; `raw-c.csv` SHA-256 `73bdbe7b…ac0`). 672 pasangan ayat, 112 perkataan kabur, skor kaitan makna oleh manusia. **Repo tidak menyatakan lesen:** guna lokal untuk penilaian, tidak di-commit atau diedar semula. Skrip mengasingkan ayat tanpa memaparkan skor atau label makna. README (dengan pautan dan abstrak) dibaca.
**Liputan.** 530 pasangan, 100 perkataan. Dibuang: 12 perkataan (tiada guru atau < 100 konteks) dan ayat tanpa perkataan konteks boleh guna. Kebanyakan ayat hanya ada **satu** perkataan konteks.
**Model.** Resipi beku, k = 2, skala konteks 2, bias kedalaman, D = 48, K = 1.25. Tambahan: 134 perkataan konteks di luar jadual 5,000 mendapat **satu baris** dengan resipi latihan yang sama; 23 perkataan sasaran juga di luar jadual. Semua baris dilatih oleh sampel THRML di Modal, 3 seed. Host memilih lembah dan mengira skor (formula tepat).
**Skor model.** cos(m₁, m₂), m = purata vector tanda dua lembah, ditimbang oleh kedalaman (kebarangkalian) dalam ayat itu.
**Ukuran.** Spearman dengan `mean_relatedness`; purata 3 seed; bootstrap 95% atas perkataan (4,000).

| Gate | Lulus jika |
|---|---|
| H1 | rho ≥ .10, had bawah > 0, setiap seed > 0 |
| H2 makna, bukan sebarang dua baris | rho − rho(kluster rawak, sampel): had bawah > 0 |
| H3 konteks, bukan identiti perkataan | rho selepas purata setiap perkataan ditolak: had bawah > 0 |
| H4 berasingan | rho − rho(konteks jadual spin sahaja): had bawah > 0 |

LULUS = H1–H3. Lawan yang dilaporkan: konteks sahaja (PCA-48, spin), dua vector PCA-48 (pilihan lembut b = 5, 10, 20 dan keras), penambahan PCA-48 ×1, ×2, ×4, serta BERT dan ELMo yang diterbitkan bersama data. Lawan yang menang masuk tajuk. Juga dilaporkan: subset tanpa perkataan yang pernah diuji, dan subset jadual 5,000 sahaja.
Sampel/tepat dilaporkan. Skor dibuka **sekali**; tiada penalaan selepas itu.
