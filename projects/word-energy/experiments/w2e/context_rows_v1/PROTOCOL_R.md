# R: perkataan sebenar, tanpa label manusia (dibekukan 26 Disember 2026 sebelum kod menyentuh data)
Reka bentuk: critic Opus, `notes/W2E_CONTEXT_ROWS_CRITIC.md` §5. Simulator THRML, bukan chip.

**Soalan.** Adakah lembah yang dipilih oleh **separuh kiri** ayat lebih sesuai dengan **separuh kanan** ayat yang sama, berbanding separuh kanan ayat lain bagi **perkataan yang sama**?
**Perkataan.** Rank 300–4,999, ada guru; buang 800 perkataan panel pseudo-word dan 12 perkataan prereg. Hash menentukan DEV (100) dan TEST (300), ikut turutan hash. Perlu ≥ 500 konteks latihan dan ≥ 8 kemunculan skor daripada artikel berbeza (guna ≤ 16); ≥ 3 perkataan konteks boleh guna pada setiap sisi. Perkataan TEST baharu, tetapi artikelnya sudah dibuka untuk panel pseudo-word.
**Model.** Resipi `PROTOCOL.md` tidak berubah: k = 2 bagi **semua** perkataan, k-means konteks PCA-200 oleh host, 1,920 pasangan setiap baris, skala konteks 2, bias kedalaman. Asas = vector guru perkataan itu sendiri. Perkataan yang diuji dikeluarkan daripada pasangan latihan.
**Ukuran.** U = P[cos(tanda lembah terdalam | kiri_i, konteks kanan_i) > cos(lembah itu, konteks kanan_j)], j ≠ i, perkataan sama; seri dikira separuh. Konteks kanan = purata idf, ditolak purata konteks latihan, dalam jadual kaedah itu sendiri. Satu baris memberi .5. Purata 3 seed; bootstrap 95% atas perkataan.

| Gate | Lulus jika |
|---|---|
| R1 ayat | U − .5 ≥ .03, had bawah > 0, setiap seed > 0 |
| R2 bukan topik sahaja | U − U(kiri daripada 100–400 token jauh, artikel sama): had bawah > 0 |
| R3 makna, bukan sebarang dua baris | U − U(kluster rawak): had bawah > 0 |
| R4 landscape bertukar | lembah minoriti paling dalam dalam ≥ 20% kemunculan bagi ≥ 50% perkataan |
| R5 berasingan | U − U(penambahan, jadual spin sama; λ ∈ {1, 2, 4} terbaik pada DEV): had bawah > 0 |

LULUS = R1–R4. Dilaporkan: dua vector (PCA-48, jadual spin), penambahan ×1, ×2, ×4, **konteks sahaja tanpa perkataan**. Jika mana-mana menang, ia masuk tajuk. Shortlist tidak terpakai kerana ia tidak menghasilkan vector.
Atribusi: baris K = 0 pada jadual K = 1.25. Manfaat rantai tidak didakwa jika had bawah bezanya ≤ 0.
**Aliran.** DEV tepat di laptop. R1–R4 gagal pada DEV → berhenti, tiada resipi kedua. Lulus → TEST: baris utama dan kluster rawak dilatih oleh sampel THRML (3 seed setiap satu, Modal, had USD 1); sampel/tepat bagi U − .5 dilaporkan. TEST dibuka sekali.
