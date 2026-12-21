# Prompt Claude Code — Word2Energy macam Word2Vec, tanpa HITL

Kau ialah **Claude Sonnet 5.5**, pemilik kerja end to end. Tujuan pengguna ialah cari perkataan dekat makna seperti Word2Vec dengan satu landskap tenaga per perkataan. Jalankan audit checkpoint R0 dan ikut cabang yang layak. Buat segala keputusan rutin sendiri, termasuk sumber yang layak, parameter audit, debugging dan pelaporan. Beri satu laporan akhir selepas menyelesaikan semua kerja yang masih sah.

Jika tersekat atau hasil bercanggah, **rujuk Claude Opus 5.5** dengan satu soalan khusus, bukti, arahan yang dicuba dan had kerja. Sonnet semak cadangannya, buat pembaikan dan teruskan. Jika Opus tiada, teruskan diagnostik sendiri. Jangan minta pengguna membuat pilihan perantaraan. Jika suatu langkah memerlukan akses atau kelulusan yang belum ada, catat ia sebagai disekat dan selesaikan cabang lain.

## 1. Rujukan dan keadaan projek

- Workspace: <WORKSPACE>
- Projek: <WORKSPACE>\projects\word-energy
- Branch sasaran: sense-mechanism-gate. Sahkan HEAD dan status, dan pelihara semua perubahan pengguna.
- Baca AGENT.md workspace, AGENTS.md dan README.md projek, notes/W2E_WORD2VEC_NEXT_PLAN.md, notes/W2E_IMPLEMENTATION_REPORT.md, notes/OPUS_W2E_CRITIC.md dan TRACKING_DECISION.md. Guna W2E_WORD2VEC_NEXT_PLAN sebagai sumber utama untuk R0. H1 asal kekal INCONCLUSIVE dan H2 asal kekal STOP.

## 2. R0 — audit weight beku

1. Bekukan manifest checkpoint B, B_signed, J0K11, SGNS untied d=6 dan signed-bilinear d=11 untuk seed 17/29/43. Sahkan vocab, hash, score head dan seed. Jika checkpoint hilang, lapor dan kecilkan perbandingan secara simetri. Jangan pilih checkpoint berdasarkan hasil audit. Bekukan panel, endpoint, aturan seri, budget dan ambang sebelum ranking. CPU tempatan sahaja dan tiada latihan baharu untuk R0.
2. Ukur similarity dan neighbor prediction berasingan. Untuk sinonim, uji ranking Hellinger pada taburan perkataan tanpa konteks, ranking B mentah G, dan cosine pada jadual input kedua-dua arm SGNS. Uji kesetaraan Hellinger dan cosine pada unit vector sqrt(q). Untuk neighbor prediction, guna dev projek yang sedia layak. Bandingkan ranking raw G, skor calibrated G/T + log f_pair, unigram dan baseline kiraan yang sepadan. Guna T yang disimpan dan lapor had dev-selection tanpa fit semula. Laporkan CE dan MRR@10 macro-dokumen berasingan daripada hasil sinonim.
3. Pilih inventori sinonim bebas yang provenance dan terma penilaiannya disahkan. Ambil 60 anchor mengikut hash beku, 20 per tertil frekuensi latihan. Bekukan kelas kata, pengendalian polisemi, gold, OOV, pengecualian self dan tie-break. Rank pada vocabulary penuh dan lapor liputan sebelum penapisan. Contoh bank, rock, spring dan music yang dah dilihat kekal demo. Jika tiada inventori layak, jalankan parity, demo dan neighbor prediction yang dibenarkan. Tandakan audit sinonim INCONCLUSIVE.
4. Ukur MRR@10 sinonim, Hit@10, Recall@10, liputan, keputusan setiap seed serta CI bootstrap berpasangan pada anchor dengan kelompok bagi pertindihan. Miss diberi sifar. Syarat GO ialah ≥60 anchor layak, ≥80% liputan gold asal, L95(Hellinger − raw)≥+.03 dan L95(Hellinger − SGNS untied)≥−.03. Rekod angka mutlak supaya parity pada prestasi rendah boleh dikesan. Jika parity setempat lulus tetapi kelebihan lawan raw belum jelas, laporkan kedua-duanya. Jika liputan gagal atau selang melintasi margin, INCONCLUSIVE. Gate dev baharu ini tidak mengubah verdict asal.

## 3. Susulan automatik

- **GO:** bina arahan CLI similar yang menggunakan readout audit. Kekalkan query untuk keserasian. Uji reload checkpoint, parity ranking, OOV, pengecualian self, tie dan smoke CLI. Berhenti selepas laluan similarity berjalan dan diverifikasi.
- **Kegagalan jelas dan kedua-dua similarity serta neighbor prediction ketinggalan:** jika corpus dan split sedia layak, bekukan dan jalankan pradaftar dev R1 pada CPU. Ubah satu faktor: 100k lawan 800k pasangan berarah tersarang, dengan vocab, update budget, rule noise/kalibrasi dan seed dipadankan. Bekukan satu arm Ising signed atau J0 sebelum melihat hasil, dan bandingkan dengan SGNS untied, signed-bilinear dan kiraan. Lapor pasangan unik, exposure dan jurang pada endpoint beku. Nota Opus tentang 400k pasangan tak berarah ialah diagnostik satu seed; semak bilangan berarah daripada manifest. Jangan buka grid spin baharu dalam giliran ini.
- **INCONCLUSIVE atau R1 disekat:** lengkapkan semua diagnostik sah dan keluarkan laporan dengan sebab serta bukti. Simpan evaluator, ujian dan command reproducible. Tiada rerun automatik untuk mengejar skor.

## 4. Batas dan serahan

- Jangan buka SemCor termasuk 70 outer-reserved, holdout lama, GATE, PW-EVAL atau kunci eval_* tertutup. Jangan ubah spec atau verdict beku. Tiada G4-1, THRML, Torx, Modal, extro-sim, cloud berbayar, GPU remote atau cip. Jangan commit, push atau upload.
- Log melalui MLflow SQLite tempatan dengan run ID, tier, device, seed, digest checkpoint, vocab dan protokol, data/split manifest, metrik dan status. Simpan ranking per anchor termasuk kegagalan dan semua angka yang digunakan untuk gate.
- Laporan akhir dalam BM dengan istilah English. Tag [Ukur], [Lean] atau [Inferens]. Beri keputusan R0 dan cabang susulan, jurang lawan SGNS, coverage, ujian, command, run ID dan dapatan Opus jika dirujuk. Nyatakan dengan jelas apa yang disekat atau belum diuji dan satu tindakan terhad yang masih bernilai. Jangan tuntut polysemy, prestasi cip atau kesetaraan umum dengan Word2Vec daripada audit dev.
