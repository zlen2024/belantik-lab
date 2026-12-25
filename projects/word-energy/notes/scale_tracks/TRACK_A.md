# Track A: gadget dan mixing

26 Disember 2026. Skrip dan log: `.tmp/tracks/A/`. DEV lama v1 sahaja. Tiada latihan THRML penuh dijalankan.

**Verdict:** fasa hub = +1 tidak memerlukan mediator. Letak s dan t pada dua site yang **sudah bersambung terus** (edge s–a), dan salinan kedua pada edge t–b. Noise setiap sweep turun **6.0×** (diukur dengan THRML), tanpa mengubah graf atau placement. Ramalan gain latihan: seri dengan jadual 1024/512/128, pada kira-kira separuh kos. Gadget suis yang lebih baik tidak ditemui.

## Idea

Fasa terkunci (hub ditetapkan, jadi suis tidak diperlukan) sekarang memprogram site s–a–t: a ialah mediator (spin perantara) dengan 1.344 setiap edge. Program baharu pada sel yang sama:

| Site | s | a | t | b | c, hub, relay |
|---|---|---|---|---|---|
| Field | h (perkataan tengah) | g (konteks) | g | h | 0, tidak dipakai |

Coupling s–a = t–b = J = 1; s–b, t–a, c dan hub = 0. Ini dua replika bebas bagi pasangan (h, g). Purata kedua-duanya diambil. Site s, t satu warna dan a, b satu warna lagi, jadi block Gibbs dua warna kekal sah. Bagi hub −1, program sama dengan J = 0.

## Inflasi varians (exact, transfer matrix; purata 400 pasangan field)

Inflasi = varians purata rantai ÷ varians sampel bebas. "Noise/isyarat" = varians satu sweep ÷ (E_on − E_off)².

| Field sd .6 | J .5 | J .75 | J 1 | J 1.25 |
|---|---|---|---|---|
| Inflasi mediator | 2.69 | 4.71 | 8.20 | 14.11 |
| Inflasi 2 mediator | 2.89 | 5.21 | 9.30 | 16.28 |
| Inflasi edge terus | 1.34 | 1.84 | 2.73 | 4.22 |
| Noise/isyarat mediator | 68 | 60 | 70 | 93 |
| Noise/isyarat edge terus × 2 replika | 17 | 12 | 11 | 14 |

- Formula edge terus: (1+λ)/(1−λ), λ = [σ(2(g+J))−σ(2(g−J))]·[σ(2(h+J))−σ(2(h−J))]. Sepadan dengan matriks penuh hingga 3e-15. Angka 3.8 hanya berlaku pada field sifar.
- J = .75 dan J = 1 hampir seri, jadi **kekalkan J = 1**. Gain pembelajaran pada J lain tidak diuji di sini.

## Semakan THRML

D = 8, embedding terlatih `arch_wheel_c4_K0.5_D8_lr0.4.npy`, 384 pasangan (kumpulan 1 FIT + 5 negatif):

| | Mediator | Edge terus × 2 |
|---|---|---|
| Slope momen lawan formula | .998 | 1.000 |
| Varians × sweep ÷ varians bebas (12 ulangan) | 8.16 | **1.36** |

Nisbah 6.0× setiap sweep; 4.5× setiap kemas kini spin (4 spin lawan 3). Field rawak sd .6: 8.55 lawan 1.41.

| Gradient penuh (8 ulangan) | Slope | Noise²/isyarat² | Masa langkah, N = 384 |
|---|---|---|---|
| Lama 1024/512/128 | 1.005 | .170 | .80–.88 s |
| A, on 512/128, bebas 128, off tengah dikongsi | 1.001 | .150 | .32 s |
| A, on 1024/256, bebas 64 (resipi) | 1.009 | .226 | .37 s |

Baris akhir lebih bising kerana P̄ (kiraan hub) memakai separuh sampel. Dalam surrogate, noise P̄ hampir tidak menjejaskan gain, jadi jumlah noise gradient **bukan** peramal gain yang baik.
Masa diukur ketika laptop dikongsi; anggap kasar.

## Surrogate (gradient tepat + noise Gaussian), D = 8

Angka on/off ialah (positif/negatif); on dalam sweep, off dalam sampel; semua angka gain pada DEV lama.

| Purata seed 0, 1, 2 | Kos spin | lr .28 | lr .4 | Setiap seed, lr .4 |
|---|---|---|---|---|
| Tepat, tanpa noise | – | 0.0590 (1.00) | 0.0594 (1.00) | 0.0616, 0.0569, 0.0596 |
| Mediator 1024/1024, off 512/512, bebas 128 | 1.00 | 0.0569 (0.96) | 0.0570 (0.96) | 0.0582, 0.0555, 0.0574 |
| **Edge terus 1024/256, off 256/256, bebas 64** | **.54** | 0.0558 (0.95) | 0.0581 (0.98) | 0.0583, 0.0594, 0.0566 |
| Edge terus 512/128, off 128/128, bebas 128 | .41 | 0.0560 (0.95) | 0.0576 (0.97) | 0.0578, 0.0575, 0.0574 |

Dalam kurungan: nisbah kepada lengan tepat pada lr sama. **Seri:** beza antara jadual (≤ .0011) lebih kecil daripada beza antara seed. Jangan dakwa edge terus belajar lebih baik; dakwaannya ialah gain setara pada kos lebih rendah.

- **P̄ bukan masalah utama:** noise P̄ 128 sampel sahaja memberi .0609/.0599 (seed 0).
- **Agihan mengikut label:** ralat |P̄ − label| ≈ .83 bagi positif dan ≈ .17 bagi negatif, jadi sweep patut lebih banyak pada positif. Pada kos sama (seed 0), 512/128 lawan 192 rata: .0574/.0578 lawan .0576/.0558. Kesannya kecil dan tidak konsisten pada satu seed.
- **Kongsi sampel off perkataan tengah antara 6 pasangan:** tiada kelebihan jelas (.0578/.0566 lawan .0574/.0578). Tidak disyorkan.
- **Reweighting:** host mengira E_on daripada sampel off, E_on[s] = (E[s] + T·E[t]) / (1 + T·E[st]), dengan 64 sampel sahaja: .0536 (lr .4). Murah, tetapi J fasa +1 menjadi formula host, bukan coupling fizikal. **Tidak disyorkan**, kerana melemahkan dakwaan "coupling benar-benar digunakan".

## Gadget suis fasa bebas: hasil negatif

Carian exact (3 pembantu, setiap satu bersambung hanya ke s, t, y; 15 parameter; marginal (s,t,y) dipaksa tepat; satu seed carian, 150 s):

| | tau hub, 2 dimensi | tau hub, 4 dimensi | ralat marginal | \|parameter\| maks |
|---|---|---|---|---|
| Kini (α 1.2) | 3.07 | 6.63 | 0 | 1.46 |
| Terbaik ditemui | 2.82 | 6.09 | 7e-7 | 1.88 |

Hanya 8% lebih baik, dengan coupling lebih besar. Tidak berbaloi. Ini bukan bukti bahawa tiada gadget lebih baik: 4 pembantu dan edge antara pembantu tidak dicari. Graf s–t berlawanan warna untuk fasa **bebas** juga tidak dicari; edge s–t bersama pembantu yang menyentuh kedua-duanya membentuk segi tiga, jadi ia memerlukan relay tambahan.

## Tidak diuji atau tidak selesai

- Latihan penuh dengan sampel THRML menggunakan resipi ini.
- Rantai pendek dimulakan semula: tidak diukur. Ia tidak dijangka membantu, kerana purata rantai panjang sudah hampir tidak bias dan warm-up menambah kos [inferens].
- Membaca mediator: tidak diukur; dengan edge terus, mediator tiada lagi.
- D = 32: hanya noise diukur (THRML, embedding terlatih D = 32), bukan pembelajaran. Varians momen 6.23 → 1.11 (5.6×), slope gradient .994, noise²/isyarat² .122 lawan .087, masa langkah 1.78 lawan 4.13 s.

## Resipi

`rw_dir.sampled_grad(K=.5, c=4, L=3, on=(1024,256), off=(128,128), free=64, share=False, warm_on=16, warm_free=64)`, J = 1, lr .28 dan .4.
- on/off = sweep bagi (positif, negatif); setiap sweep memberi 2 sampel bagi setiap spin perkataan, jadi off 128 sweep = 256 sampel.
- Batch mesti tersusun 1 positif diikuti 5 negatif, seperti dalam `train.py`.
- Kos (surrogate, kemas kini spin setiap positif, D = 8): 135k lawan 252k bagi 1024/512/128, iaitu .54×. Masa langkah THRML kira-kira .45×.
- Host: menetapkan field dan J setiap fasa, mempurata dua replika dan hub, mendarab ralat dengan beza momen, mengemas kini jadual. Host **tidak** mengira tanh atau formula momen.

## Graf dan Z1

Graf, degree maksimum (10), dua warna dan sijil placement **tidak berubah**, kerana tiada site atau edge baharu. Skrip mengesahkan setiap edge s–a dan t–b wujud dalam graf tersusun dan warnanya betul (D = 8). Syarat baharu: J boleh ditetapkan 0 bagi edge yang tidak dipakai, dan field h, g boleh ditulis pada site a dan b. Grid Z1 ideal, bukan run chip.

## Risiko

- Surrogate boleh terlalu optimistik: bagi 512/128/64 ia memberi .0540 (lr .4) dan .0567 (lr .28), sedangkan THRML sebenar .0535 dan .0522.
- Surrogate mengabaikan korelasi noise antara s dan t, dan memakai varians P̄ yang tetap.
- "Dua replika" menggandakan sampel dengan memakai site yang tadinya melahu. Jika chip boleh memuatkan lebih banyak sel, bandingkan ikut kemas kini spin (4.5×), bukan sweep (6.0×).

## Apa yang menyangkalnya

Latihan THRML D = 8 dengan resipi ini, seed 0 dan 1: jika gain < 90% lengan tepat, atau lebih rendah daripada run 1024/512/128 melebihi beza antara seed, resipi ditolak.
