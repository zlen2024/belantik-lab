# Nota produksi

## Alat

| Kerja | Alat |
|---|---|
| Animasi 37 babak | Manim CE 0.21.0, TinyTeX untuk formula |
| 12 kad bab | HyperFrames (laluan `general-video`), `cards/index.html` |
| Narasi | Gemini TTS (S0101 hingga S0802), VoxCPM2 di Modal (S0803 hingga S1203) |
| Semakan sebutan dan masa perkataan | faster-whisper `small`, secara tempatan |
| Cantuman, kuat suara, sarikata, penanda bab | ffmpeg |

Animasi selector lama (`results/word2energy_selector_480p.mp4`) tidak diguna semula. Graf yang sama dibina semula supaya warna, label dan masanya seragam.

## Dua sumber suara, satu warna suara

- **S0101 hingga S0802:** Gemini TTS, `gemini-3.1-flash-tts-preview`, suara Charon.
- **S0803 hingga S1203 (mulai 29:29):** VoxCPM2 (`openbmb/VoxCPM2`, `voxcpm` 2.0.3) pada Modal L4. Suaranya diklon daripada 18.5 saat pertama S0101 (`audio/ref.wav`).

Kuota percuma Gemini 3.1 habis selepas 21 babak. Versi pertama menggunakan Gemini 2.5 untuk bakinya, tetapi nadanya jelas lebih rendah (median kira-kira 110 Hz). Pengguna kemudian meminta suara diseragamkan dan membenarkan model tempatan di Modal. Jadi narasi ini bukan lagi Gemini TTS sepenuhnya.

| Ukuran | Babak Gemini 3.1 | Gemini 2.5 (dibuang) | VoxCPM2 |
|---|---|---|---|
| Persamaan dengan rujukan (WavLM-SV, kosinus) | .957 hingga .971 (4 babak) | .919 dan .949 (2 babak) | .958 ke atas bagi setiap beat |
| Nada median setiap babak | 114 hingga 178 Hz | 102 hingga 113 Hz (3 babak) | 141 hingga 164 Hz |

Ukuran ini menunjukkan suaranya dekat, bukan bahawa telinga tidak akan perasan bezanya. Kos Modal: USD 1.22.

Kelajuan dan nada suara tidak diubah selepas dijana. Klip VoxCPM2 dicantum dengan jeda .55 saat dan kuat suara setiap beat disamakan. Pada cantuman akhir, setiap babak mendapat satu gain tetap.

## Semakan fail akhir

- Tempoh 54:38, 1280×720, 24 fps, H.264 dan AAC, 12 bab, 779 sarikata tanpa pertindihan.
- Kuat suara −17.0 LUFS, puncak −2.1 dB, tiada senyap melebihi 5 saat.
- Transkrip automatik 103 klip VoxCPM2 dibandingkan dengan skrip. Turutan nombor diperiksa, dan yang meragukan ditranskrip semula dengan Whisper `medium`. Empat klip ditukar kepada seed lain.
- Beza median sarikata dengan suara paling tinggi .14 saat pada lima bahagian MP4 yang diuji.
- Helaian bingkai bagi semua babak diperiksa. Tiada nilai credential ditemui dalam folder ini.
- Belum dibuat: pendengaran oleh manusia, dan tontonan penuh tanpa henti.

## Rekod asal yang berbeza daripada storyline

Video mengikut rekod asal dalam setiap kes ini.

1. **Rekod terbaharu ialah Wikilex V1**, bukan E1-R. MRR@10 .200787, Hit@10 22/60 (`notes/W2E_WIKILEX_RESULT.md`, 20 Disember 2026). CI beza lawan E1-R masih merentas sifar.
2. **P30** dilaporkan dengan CI [−.0292, −.0003]. Critic mengulang dengan 10,000 cabutan dan mendapat [−.0292, +.0004], jadi video menyebutnya rapuh.
3. **P16**: nisbah 90:10 turut dikongsi dalam keadaan "shared", jadi dakwaan sebab-akibat dilembutkan.
4. **P13**: verdict positifnya samar kerana 12 daripada 15 guru hampir rawak.
5. **P33** converge 5/6. Larian lebih panjang pada **P34** converge 3/3.
6. **Pembundaran A0**: rekod menyebut .126944 di satu tempat dan .126945 di tempat lain. Video memaparkan .1269.
7. **Grid learning rate SGNS50**: .001 memberi .051 (deskriptif), .003 memberi .018 (dipilih), .01 memberi 0. Nilai yang dipilih ialah .018.

## Nilai yang dikira untuk paparan

- Bar P10, P11, P12 dan B2 ialah purata tiga seed yang direkodkan, berlabel "purata 3 seed".
- Skor pasangan shut–closed dan carta 900 medan dikira dengan formula sedia ada pada checkpoint sedia ada. Lihat [SOURCE_LEDGER.md](SOURCE_LEDGER.md).
- Landscape, taburan dan nilai vector contoh ialah ilustrasi dan dilabel begitu pada skrin.

## Sempadan

- Tiada model atau eksperimen baharu dijalankan.
- SemCor, holdout, GATE, PW-EVAL dan data eval terlindung tidak dibuka.
- Fail eksperimen, protokol dan keputusan tidak diubah.
- Tiada commit, push atau upload.
- Teks narasi dihantar kepada Gemini API dan Modal untuk TTS. Credential dibaca semasa proses itu sahaja dan tidak ditulis ke mana-mana fail.
