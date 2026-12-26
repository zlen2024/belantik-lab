# TRACK B: adakah kiraan THRML pada ladder M = 32 memberi gradient yang tidak bias?

26 Disember 2026. Claude Opus 5.6. Simulator THRML pada CPU, bukan chip. Tiada latihan, Modal, TEST atau label makna.
Kod dan nombor mentah: `.tmp/tracks4/B/{lib,mix,statn,prod,prod2,cert,show}.py`, `mix.jsonl`, `prod.jsonl`, `prod2.jsonl`.

**Keputusan: LULUS, dengan dua syarat.**
1. **Tetapan lama tidak cukup untuk K = 1.25.** Warm-up 512 memberi gradient 4–6% terlalu kecil. Guna **1,024 sweep, jarak bacaan 128**. Pada K = 1: **512 sweep, jarak 64**.
2. **Jangan guna bacaan hub yang sama untuk margin/gate dan untuk update.** Itu menghapuskan gradient konteks (slope ~.04–.07, bukan 1).

## 1. Persediaan
- Gradient §4 pelan: Δh = n(v⁺)·d(v⁺) − n(v⁻)·d(v⁻). n = 8 bacaan hub; d = kiraan on − off (S = 128 sampel).
- Wheel genap = (w, konteks); wheel ganjil = (w, calon). Jadual: distilled seed 0 (|field| maksimum 2.4), tidak ditolak purata, seperti `probe3.py`.
- Konteks = purata idf daripada `tok_dev`. v⁺ = jiran w dalam jadual; v⁻ = jiran perkataan rawak. Ini ujian sampler, bukan ujian makna.
- "Tepat" = transfer matrix (`rw.logZ`). Slope = regresi nombor sampel atas nombor tepat (1 = tidak bias). ± = SE jackknife atas perkataan.
- Enjin sama seperti latihan (`eng.patched`, uniform 16-bit). Satu seed data bagi setiap ujian; 512 perkataan, 4–8 ulangan.

## 2. Selepas seimbang, sampler betul [THRML, warm-up 2,048, 4,096 sweep, 768 perkataan, K = 1.25]
| M | enjin | slope P(hub) | bias |
|---|---|---|---|
| 16 | 16-bit | 1.036 ± .033 | −.001 ± .002 |
| 16 | 24-bit | 1.032 ± .030 | +.001 ± .002 |
| 32 | 16-bit | 1.005 ± .022 | +.001 ± .003 |
| 32 | 24-bit | .978 ± .024 | +.004 ± .003 |

Graf, gadget dan pembundaran 16-bit tidak memberi bias yang dapat dikesan. Masalahnya hanya warm-up.

## 3. Autocorrelation dan warm-up [THRML]
tau = masa autocorrelation (sweep). n8 = bacaan bebas setara daripada 8 bacaan. Lajur 256/512/1,024 = slope / bias P(hub) sekitar sweep itu.
| Tetapan | tau | n8 jarak 64 | n8 jarak 128 | 256 | 512 | 1,024 |
|---|---|---|---|---|---|---|
| M 16, K 1.25 (rujukan, tanpa konteks) | 169 | 3.5 | 5.0 | 1.27 / −.13 | 1.19 / −.03 | .98 / .00 |
| M 32, K 1, konteks ×1 | 121 | 4.2 | 5.9 | .93 / −.05 | 1.02 / −.005 | 1.00 / −.002 |
| M 32, K 1, konteks ×3 | 106 | 4.5 | 6.3 | .95 / −.04 | .99 / −.003 | 1.01 / +.003 |
| M 32, K 1.25, konteks ×1 | **293** | 2.6 | 3.7 | .83 / −.21 | 1.00 / **−.08** | 1.02 / −.013 |
| M 32, K 1.25, konteks ×3 | 260 | 2.7 | 4.0 | .83 / −.17 | .99 / −.06 | .99 / −.008 |
| M 32, K 1.25, semua field ×2 | 210 | 3.1 | 4.5 | 1.04 / −.14 | 1.06 / −.04 | 1.03 / −.005 |

- Hub bermula hampir semuanya −1, sedangkan jawapan sebenar tinggi (purata P = .50 pada K = 1, .68 pada K = 1.25). Jadi bacaan awal terlalu rendah.
- tau 293 di sini lawan 111 dalam `scale3 TRACK_E` (D = 96, field lain). [Inferens] Jadual tidak ditolak purata, jadi hub lebih kerap +1 dan blok hub lebih lambat bertukar.
- Hub konteks dan hub calon bercampur sama laju (291 dan 290). tau hub paling perlahan: 357.

## 4. Gradient penuh [THRML, 8 bacaan, S = 128, 512 perkataan]
"r satu" = korelasi satu update dengan nombor tepat. "Kontras" = v⁺ tolak v⁻.
| Tetapan (warm / jarak) | slope n | kontras, hub konteks | r satu | kontras, hub calon | r satu | field w (dua salinan) |
|---|---|---|---|---|---|---|
| M 16, K 1.25, 512 / 128 | 1.000 ± .004 | – | – | .996 ± .003 | .90 | – |
| M 32, K 1.25, 512 / 128 | **.956 ± .005** | **.944 ± .008** | .67 | .960 ± .003 | .85 | .958 ± .004 |
| **M 32, K 1.25, 1,024 / 128** | .997 ± .005 | **.996 ± .008** | .69 | 1.000 ± .005 | .86 | .999 ± .005 |
| M 32, K 1.25, konteks ×3, 512 / 128 | .976 ± .006 | .964 ± .010 | .77 | .979 ± .005 | .87 | .976 ± .006 |
| M 32, K 1, 256 / 64 | .960 ± .006 | .949 ± .015 | .58 | .973 ± .004 | .82 | .967 ± .005 |
| **M 32, K 1, 512 / 64** | 1.004 ± .005 | **.998 ± .011** | .59 | .994 ± .004 | .82 | .995 ± .006 |
| M 32, K 1, konteks ×3, 256 / 64 | .978 ± .003 | .963 ± .009 | .67 | .982 ± .003 | .84 | .980 ± .003 |

- Slope d (on − off) = .999–1.000 dalam semua kes; r satu .92–.96.
- **Gradient S(v|w,c) sendiri** (tolak fasa tanpa calon, g_v = 0): hub konteks .995 ± .008, hub calon .994 ± .004 pada K = 1.25, 1,024 / 128. Pada K = 1, 512 / 64: 1.005 ± .015 dan .996 ± .006.
- Isyarat hub konteks ialah **beza dua bacaan**, jadi ia paling lemah: noise satu update / isyarat = 1.07 (K = 1.25) dan 1.40 (K = 1), berbanding .58 dan .68 pada hub calon.
- Tetapan disyorkan (1,024 dan 512) belum diuji dengan konteks ×3 dalam hasil darab; pada bacaan hub ×3 lebih mudah daripada ×1.

## 5. Kebebasan apabila dua kiraan didarab
| Ujian | Hasil |
|---|---|
| Kovarians n dan d merentas ulangan, chain dan key bebas (7 run) | korelasi ≤ .0024; z antara −1.4 dan +1.8 |
| Fasa v⁺ dan v⁻ dalam batch yang sama (7 run) | z antara .16 dan .79, satu run −2.6; perhatikan, belum bukti masalah |
| Key PRNG yang sama untuk tiga fasa | korelasi −.002, slope .956; tiada kesan dikesan. Kekalkan key berasingan |
| **d(w, c) dikongsi antara v⁺ dan v⁻** | tetap tidak bias (.996 ± .008); noise turun .096 → .080, r satu .69 → .75. **Guna ini**; ia juga menjimatkan satu kiraan |

**Gate/margin (contoh: update hanya jika bacaan hub calon v⁺ − v⁻ < .1).** Slope lawan gate × gradient tepat:
| Gate dibaca daripada | hub konteks K 1.25 | hub calon | hub konteks K 1 | hub calon |
|---|---|---|---|---|
| ulangan **bebas** | .98 ± .04 | 1.02 ± .02 | 1.04 ± .07 | .99 ± .02 |
| **bacaan yang sama** | **.04 ± .04** | .95 ± .02 | **.07 ± .02** | .91 ± .02 |

Gate terbuka hanya 9% (K = 1.25) dan 12% (K = 1) daripada masa. Sebab [inferens]: rantai menghubungkan hub calon dan hub konteks. Gate memilih ulangan yang kebetulan rendah bagi v⁺, dan beza hub konteks dalam ulangan itu turut rendah. Loss boleh kelihatan baik sedangkan konteks tidak belajar. Penyelesaian: kira margin tepat pada host, guna chain bebas untuk gate, atau clip field sahaja. Satu ambang diuji (.1). Lajur `gate_*` dalam `prod.jsonl` **tidak sah** (pemberat berkongsi noise dengan sasaran); guna `prod2.jsonl`.

## 6. Kos
Satu triple (w, c, v⁺, v⁻) = 2 chain bebas × graf 2× = 4 unit pasangan D = 48.
| Tetapan | CPU, saat bagi 1M triple | T4, saat bagi 1M triple [inferens] |
|---|---|---|
| K 1.25, 1,024 / 128 | kira-kira 11,600 CPU-s (12,400 s dinding) | ~270 |
| K 1.25, 512 / 128 (bias 4–6%) | tidak diukur dalam keadaan bersih | ~220 |
| K 1, 512 / 64 | kira-kira 11,200 CPU-s (terhad oleh job lain; had atas) | ~175 |

- CPU berubah hingga 2.5× untuk run yang sama kerana track lain berjalan serentak. Ambil sebagai anggaran kasar. S = 128 tetap; jadual S latihan (512 → 32) berbeza.
- Asas T4 [Ukur, `sgns_distill_v1/runs`]: 251–256 s bagi 4.67M pasangan berlabel, K = 1.25; 99–102 s pada K = 0. Beza itu dianggap masa rantai dan diskala mengikut sweep; saiz graf diskala 2×. Kompilasi dan memori T4 pada M = 32 belum diukur.
- Pada harga T4 kira-kira USD .59 sejam (daripada ingatan, sahkan dahulu): ~USD .03–.05 setiap lengan 1M triple. Selaras dengan S4 pelan.

## 7. Graf dan certificate [Ukur, kod]
- M = 32: **543 spin, 830 edge**, degree 2 / 3.06 / 8. Peranan: s 96, t 96 (48 konteks + 48 calon), pembantu a/b/c 288, hub 32, relay 31. Semua edge tetap; hanya field dilatih. Dua warna: 224 / 319.
- `certificate()` **lulus**: 543 tapak unik, 830 edge, tiada edge hilang atau lebih, degree maksimum 8, kotak **194 × 78**, digest `8a39a8f6…58ca0`.
- M = 16: lulus semula, 271 / 414, kotak 98 × 46, digest sama seperti rekod lama.
- Ini grid Z1 **ideal, bukan run chip**. Sempadan core, precision dan julat J belum disahkan. Lebar 194 tapak mesti disemak dengan saiz core sebenar.
- Rajah: `.tmp/tracks4/B/graph_M32.png`; graf: `graph_M32.json`.

## 8. Cadangan kepada resipi dan S4
1. K = 1.25: warm 1,024, jarak 128. K = 1: warm 512, jarak 64. K = 1 lebih murah setiap update, tetapi isyarat konteksnya lebih kecil (SD .059 lawan .090); kecekapan setiap sweep hampir sama [inferens].
2. Kongsi d(w, c) antara v⁺ dan v⁻. Key dan chain berasingan untuk n(v⁺), n(v⁻), on dan off.
3. Tiada gate daripada bacaan yang sama. Ini juga merangkumi sebarang pemberat bukan linear daripada n [inferens].
4. Ulang ujian §4 pada field yang benar-benar dilatih sebelum membayar S4.

## 9. Tidak disahkan
- Field rawak kecil pada permulaan pseudo-word, field dibahagi dua blok, dan field selepas latihan tepat (Track A).
- Sama ada latihan sampel mencapai ≥ .90 daripada latihan tepat (syarat C5). Gradient tidak bias ialah syarat perlu, bukan bukti C5.
- K > 1.25, c lain, lebih daripada satu jadual, dan kelajuan sebenar T4.
