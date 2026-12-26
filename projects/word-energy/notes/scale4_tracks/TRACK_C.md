# Track C: panel pseudo-word bersih

26 Disember 2026. Verdict: **boleh dibina.** Panel DEV siap dan lulus semakan. Skrip TEST ditulis, **tidak dijalankan**. Tiada model spin diskor. Semua nombor [measured] kecuali dilabel lain.
Pseudo-word = dua perkataan tidak berkaitan yang digabung menjadi satu token; makna sebenar diketahui tanpa manusia.

## 1. Cara guna
```python
import sys; sys.path.insert(0, "C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks4/C")
from load import dev, metrics
D = dev(); tr, ev, key = D["tr"], D["ev"], D["key"]
tr["pair"], tr["ctx"]     # (200000,), (200000, 16): LATIHAN, tanpa label
ev["pair"], ev["ctx"]     # (3200,), (3200, 16): kemunculan untuk skor
key["cand"]               # (3200, 30) SKOR SAHAJA: 0-9 makna benar, 10-19 makna lain, 20-29 konteks sahaja
key["orig"], key["side"]  # SKOR SAHAJA: [perkataan benar, perkataan lain]; sisi 0/1
metrics(D, s, orig=so)    # s (3200, 30), so (3200, 2) -> SENSE, TOPIC, M, AB dengan CI bootstrap atas pasangan
```
- `ctx` = 8 token kiri + 8 token kanan, ID global `vocab.npz`. 65535 = luar vocabulary **atau perkataan asal yang disembunyikan**; 65534 = luar baris. ID boleh ≥ 5,000: tapis dahulu. Perkataan "boleh guna" = rank 100–4,999 dengan baris guru; setiap baris ada ≥ 4.
- Fail bernama `SCORE_ONLY` mengandungi identiti. Jangan baca semasa melatih. Fail kunci latihan (`dev_train_key_SCORE_ONLY.npz`) hanya untuk mengukur ketulenan blok.
- `key["cand"]` mengandungi jiran makna: jangan guna sebagai negatif latihan.

## 2. Binaan
| | DEV (dibina) | TEST (belum dibina) |
|---|---|---|
| Pasangan | 100 (50 seimbang, 50 condong) | 300 (150 / 150) |
| Perkataan layak dalam kumpulan | 643 | 1,646 (perlu 600) |
| Latihan | 12,000 artikel TRAIN lama, 2,000 kemunculan setiap pasangan | sama |
| Skor | 3,302 tajuk simpanan, 9.80 juta token | 9,749 tajuk simpanan |
| Kemunculan skor | tepat 16 setiap makna, 3,200 baris | sasaran 16, minimum 8 |

- Perkataan: rank 300–2,999, > 3 huruf. Dibahagi DEV/TEST dengan hash perkataan, jadi tidak berkongsi. Perkataan yang dipakai probe pelan (λ, β, ×3 dipilih padanya) **dilarang dalam TEST**; 20 daripada 200 perkataan DEV ada dalam probe itu.
- Tidak berkaitan: cosine Google News (purata ditolak) < .05 dan 30 jiran terdekat tidak bertindih.
- Nisbah kekerapan dalam baris latihan: seimbang .50–.57; condong .68–.82 (median .735). Had condong datang daripada julat rank; **90:10 tidak diuji**. Kemunculan skor sentiasa 50:50.
- Skor: paling banyak dua kemunculan setiap artikel bagi setiap perkataan; tetingkap yang sama dengan latihan dibuang.
- Calon konteks sahaja: jiran Google News bagi 3 (jika perlu 5 atau 8) perkataan konteks paling jarang, tolak konteks sendiri dan 30 jiran kedua-dua makna.

## 3. Semakan (`check.py`)
| Semakan | Hasil |
|---|---|
| Perkataan asal (semua 200) dalam tetingkap latihan / skor / calon | 0 / 0 / 0 |
| Kedudukan memegang perkataan yang dinyatakan | 100% latihan dan skor |
| 300 tetingkap dibina semula dengan kod lain | 0 berbeza |
| Tajuk DEV dalam 12,000 latihan / DEV lama / TEST lama | 0 / 0 / 0 |
| Baris skor berkongsi 5 token berturut dengan latihan (tiga offset sahaja) | 4.5% |
| Tetingkap skor mengandungi perkataan seakar dengan asal (contoh play–players) | 8.1% |
| Calon seakar dengan asal | 8.8% |
| Calon berada dalam tetingkapnya sendiri: benar / lain / konteks | 1.2% / .2% / .2% |
| log10 kekerapan calon: makna / konteks | 3.36 / 3.37 |

Saiz: 6.3 MB. SHA-256 setiap fail dalam `manifest_dev.json`.
Kebocoran seakar **tidak dibuang**. SENSE tanpa calon yang ada dalam tetingkap: .668, sama dengan .668.

## 4. Status artikel simpanan: dakwaan pelan perlu dibetulkan
- Benar: garisan SGNS (`sgns_vocab5k_v1`) tidak men-tokenise artikel ke-12,001 dan seterusnya.
- **Tidak benar bahawa rujukan tidak menyentuhnya.** `meaning_v2/reference.py` membaca **semua** 13,051 artikel itu (hash tajuk serupa) untuk kiraan PPMI V = 5,000. Rujukan itu menilai embedding V = 5,000; ia bukan input latihan `distill.py`.
- Garisan lama (`corpus103`) men-tokenise WikiText-103 train kecuali artikel WikiText-2 train. `word2vec300` / `sgns300` dilatih atas 27,548 artikel. Keahlian setiap artikel tidak disemak satu per satu; [inferred] hampir semua artikel simpanan termasuk.
- v3 mengambil tetingkap latihan daripada WikiText-103 (README v3). Jadual `gnews+v3` mewarisi pendedahan itu.
- Jadi sebut: "**artikel tidak digunakan untuk melatih field pseudo-word**", bukan "artikel yang tidak pernah dilihat". Google News sahaja tidak dilatih atas set ini.
- Teks TEST: baris mentah dilalui untuk mencari tajuk artikel, tetapi tidak di-tokenise, dikira atau dicetak di sini.

## 5. Bolehkah panel diselesaikan? (guru Google News 300D sahaja, bukan model kita)
| Rujukan | SENSE | TOPIC | M | A lawan B |
|---|---|---|---|---|
| Tanpa konteks | .500 | .991 | .745 | .500 |
| Konteks dikocok (konteks sahaja) | .493 | .496 | .494 | .486 |
| Konteks sahaja | .668 | .146 | .407 | .747 |
| Satu vector + .25 konteks | .546 | .976 | .761 | – |
| Satu vector + .5 konteks | .581 | .931 | .756 | .746 |
| Satu vector + 1 konteks | .622 | .743 | .683 | – |
| **ORACLE** dua vector benar, β = 5 | .721 | .983 | **.852** | .747 |
| **ORACLE** dua vector benar, β = 50 | .748 | .886 | .817 | .747 |

λ dan β dilihat pada DEV yang sama, jadi ini rujukan, bukan keputusan.
1. Isyarat ada, tetapi terhad: konteks memilih perkataan betul kira-kira 75%. Rujukan ORACLE ini mencapai SENSE ~.75, bukan 1. (Bukan had atas yang terbukti; encoder lebih baik mungkin lebih tinggi.)
2. **Syarat C1 (SENSE ≥ .58) terlalu lemah.** Penambahan vector guru sudah mencapai .581–.622. C1 tidak menunjukkan gating; C3 yang menentukan. Cadangan: nilai SENSE pada TOPIC yang setara, atau guna M.
3. TOPIC tanpa konteks ialah .991 kerana calon datang daripada guru yang sama. Dalam ruang guru, TOPIC hanya boleh turun; ia ialah penalti, bukan ukuran manfaat.
4. Seimbang dan condong sama sukar bagi konteks sahaja (SENSE .671 lawan .666).
5. Kuasa [inferred]: SD beza berpasangan M ORACLE lawan penambahan ialah .04–.05, SENSE .05–.07. Dengan 300 pasangan, beza ~.008 (M) dan ~.012 (SENSE) boleh dikesan pada kuasa 80%. Beza dua model spin mungkin lebih bising.

## 6. TEST
`python panel.py count` hanya mencetak kiraan perkataan layak (sudah dijalankan). `python panel.py test --frozen <commit>` membina TEST sekali; tanpa commit ia menolak (diuji), kali kedua ia gagal kerana fail lock.
Lock ditulis sebelum pemilihan pasangan: jika binaan gagal di tengah, punca mesti direkod sebelum lock dibuang.
**Belum disahkan:** pemilihan 300 pasangan TEST tidak dicuba. Bukti tidak langsung: 118 pasangan dapat dipilih daripada kumpulan DEV (37% perkataan; TEST perlu 36%).
Sebelum beku: salin `panel.py`, `load.py` dan manifest dari `.tmp` ke folder eksperimen dan commit. Laluan dalam skrip (`parents[3]`) perlu dibetulkan selepas disalin.

## 7. Had
- Pseudo-word dua perkataan tidak berkaitan lebih mudah daripada polisemi sebenar; pasangan boleh berlainan kelas kata (contoh distance/featuring), jadi sintaks mungkin membantu.
- Guru yang sama memilih pasangan, calon dan calon konteks; ini memihak kepada kaedah berasaskan Google News.
- Kemunculan pasangan lain dalam panel turut disembunyikan, purata .3 slot setiap tetingkap.

Fail: `.tmp/tracks4/C/{panel,load,check,ceiling}.py`, `manifest_dev.json`, `dev_*`.
