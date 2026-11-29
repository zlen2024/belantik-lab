# Semakan bebas dakwaan topologi Z1 (pengguna, Terra, Astra)

Tarikh: 30 November 2026. Rujukan: `notes/TERRA_Z1_TOPOLOGY_REVIEW.md` (HEAD `b2806a3`).

Semakan ini oleh Claude: aritmetik dan enumerasi CPU tempatan, serta bacaan sumber melalui ejen web-fetch. Tiada data projek dibuka, tiada latihan, dan tiada cloud atau hardware. Ia post hoc dan tidak mengubah sebarang spec atau verdict.

## 1. Graf R5 tidak boleh dipasang terus pada Z1 — **disahkan**

- [Ukur, kod] `run_r5_thrml.mapping` menyambung h ke 6 daun bagi setiap cue, dan setiap daun ke 5 daun lain dalam cue yang sama (15 tepi). Jadi h dan 6 daun membentuk **K7** apabila semua gandingan bukan sifar.
  - K7 mengandungi segi tiga, jadi graf ini bukan dua-warna.
  - Darjah h ialah 6k, iaitu 12 / 18 / 24 bagi k = 2 / 3 / 4.
- [Ukur, sumber] Kertas 2608.01615v2 §II.2 menyatakan Z1 "mostly regular with degree 16", kurang di sempadan, dan "2-colorable". Peraturan sambungan dalam §II.2.1 ialah (1,0), (2,1), (2,3), (4,1) dengan putaran. Semua ayat ini dibaca verbatim oleh ejen web-fetch.
- [Lean, Terra] Segi tiga tidak boleh dua-warna. Bagi k = 3, darjah 18 > 16.
- [Inferens] Kesimpulan pengguna dan Terra betul untuk **pemasangan terus**: k = 1, 2 gagal kerana segi tiga, dan k ≥ 3 gagal kerana segi tiga dan darjah. Hasil simulator R5–R5g tidak terjejas; yang terjejas ialah skop kesimpulan hardware.

## 2. Gadget auxiliary (Astra) — **identiti disahkan**

- [Ukur] Tepi daun–daun J digantikan dengan spin bantu t, disambung ke x dan y dengan gandingan a dan sign(J)·a, di mana a = ½ arcosh(e^{2|J|}).
  - Identiti Σ_t exp(a·x·t + b·t·y) = 2·e^{|J|}·e^{J·x·y}: ralat relatif maksimum **8.5e-16** pada 121 nilai J dalam [−3, 3], merangkumi kedua-dua tanda dan J = 0.
- [Ukur] **Enumerasi penuh K7**, iaitu 7 spin logik dengan medan dan gandingan rawak (skala 1.2), dan semua 15 tepi daun digantikan dengan 15 spin bantu (2^15 keadaan bantu dimarginalkan secara brute-force bagi setiap keadaan logik):
  - TV taburan bersama logik, asal lawan gadget: **1.3e-15**;
  - P(h = +1) sama tepat (.13487).
- [Inferens] Gadget mengekalkan **taburan** logik dengan tepat dalam aritmetik ideal. Ia tidak mengekalkan dinamik, pencampuran atau bilangan sapuan; ini sama seperti kaveat Terra.
- **Kos graf gadget** bagi setiap window:

  | k | spin | tepi | darjah h |
  |---|---|---|---|
  | 1 | 22 | 36 | 6 |
  | 2 | 43 | 72 | 12 |
  | 3 | 64 | 108 | 18 |

  Darjah daun ialah 6, dan darjah bantu ialah 2. Gandingan bantu boleh besar: a ≈ 2.35 bagi |J| = 2. Ini relevan untuk julat dan ketepatan.

## 3. Penempatan gadget pada offset Z1 — **wujud untuk k = 1 dan k = 2 (soalan terbuka Terra/Opus §3)**

- [Ukur] Carian dengan h pada (0, 0), daun dipilih antara 16 jiran h, dan setiap pasangan daun dalam satu cue diberi tapak bantu yang berbeza, iaitu jiran sepunya kedua-dua daun yang tidak dipakai. Padanan bipartit dibuat dengan laluan augmentasi, menggunakan peraturan offset Z1 yang diterbitkan.
  - **k = 1:** penempatan wujud. Contoh daun: (−4,−1), (−3,2), (−2,−3), (−2,−1), (−1,0), (−1,2). Setiap 15 pasangan daun mendapat tapak bantu sendiri.
  - **k = 2:** penempatan wujud (12 daun dan 30 tapak bantu yang berbeza). Ia dijumpai pada partition kedua yang dicuba.
- [Inferens] **Had penempatan ini:**
  - ia mengandaikan grid dalaman, tanpa sempadan atau sempadan teras;
  - ia mengandaikan setiap gandingan tepi fizikal boleh diprogram secara bebas dan simetri. Kertas menyebut J_v^u ≠ J_u^v dibenarkan, jadi mod simetri perlu ditetapkan;
  - semua tepi fizikal tambahan antara tapak yang dipakai mesti boleh ditetapkan kepada 0, dan tapak jiran yang tidak dipakai mesti diasingkan;
  - julat dan ketepatan J (a ≈ 2.35 untuk |J| = 2) dan bias masih **tidak diketahui**.
- [Inferens] Jadi "placement k ≤ 2 wujud secara kombinatorik pada offset yang diterbitkan" kini **disokong**. Itu tidak sama dengan "muat Z1 secara fizikal".

## 4. Perkara yang tidak disahkan atau menjadi soalan baharu

- [Ukur] Angka **215,904 parameter gandingan** daripada nota tempatan `torx/references/hardware-facts.md` (sumber blog) **tidak dijumpai** dalam teks kertas yang dibaca. Jika betul, ia jauh lebih kecil daripada bilangan tepi (≈ 2.0–2.16 juta), dan ini mungkin bermaksud gandingan **dikongsi atau diikat**, bukan boleh diprogram setiap tepi.
  - Ia akan menjejaskan gadget (setiap tepi memerlukan J sendiri) dan model asal.
  - Ia **risiko yang tidak disebut** oleh Terra/Astra, dan perlu disahkan dengan pemegang backend.
- [Ukur] Kertas menerangkan bacaan state, flashing gandingan dan clamping (verbatim §II.2.2), tetapi **tiada operasi tulis state penuh** dan tiada parallel tempering dalam teks yang dibaca. Kos bacaan ialah ~10²–10³ lelaran Gibbs.
  - Ini menyokong kaveat bahawa PT pada cip belum ada laluan yang terbukti.
  - Kira-kira 84k aksara kertas (termasuk §IV.4) tidak dibaca verbatim.
- [Inferens] Normalizer emisi Δ_w tetap dikira di host. Gadget tidak mengubah keperluan ini.

## 5. Ringkasan penilaian dakwaan

| Dakwaan | Oleh | Status |
|---|---|---|
| Graf R5 tidak boleh dipasang terus pada Z1 | pengguna, Terra | **Disahkan** (K7 / segi tiga; darjah 6k) |
| Z1 darjah 16, dua-warna, offset (1,0)(2,1)(2,3)(4,1) | Terra (kertas) | **Disahkan verbatim** |
| Gadget auxiliary mengekalkan taburan logik dengan tepat | Astra / Terra | **Disahkan** (1e-15) |
| Pemalar gadget terbatal dalam posterior | Astra / Terra | **Disahkan** (P(h) sama tepat) |
| Penempatan k ≤ 2 pada Z1 belum dibuktikan | Terra | **Kini dijumpai secara kombinatorik**, dengan andaian §3 |
| k ≥ 3 masih melanggar darjah h | Astra / Terra | **Disahkan** (18 > 16 dalam gadget) |
| PT on-chip tersedia | — | **Tidak disokong** oleh teks yang dibaca |
| Gandingan boleh diprogram setiap tepi | (andaian tersirat) | **Belum disahkan**; nota blog 215,904 parameter menimbulkan keraguan |
