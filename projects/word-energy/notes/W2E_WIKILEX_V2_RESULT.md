# Word2Energy Wikilex V2 — keputusan rank, radius dan capacity

**Keputusan:** V1 .200787 kekal checkpoint utama. V2 tidak meningkatkan MRR historical secara konsisten dan belum mencapai .50. 21 training jobs Modal siap; protokol sebelum hasil `W2E_WIKILEX_V2_PROTOCOL.md`, SHA256 c77d41510274c6bf06d35c4c7599edbb982a58d97dd0f872e1af169cef1cfc9f.

## Kritik dan reka bentuk

[Ukur] V1 tiga seed exact mempunyai mean field drift .277923/.277237/.277489 dengan radius .28. PCA192 meliputi .82146 variance. Astra GPT-6.3 HIGH mencadangkan dua ujian bebas. Pertama, rank-aware loss untuk kedudukan sinonim pertama dengan soft rank r=1+Σ sigmoid(t_j), loss .5(1−1/r)+.5 softplus(logsumexp(t_j)). Kedua, radius .55 dengan PCA192 yang sama dan full-space 900 dimensi (hidden GELU 384) sebagai perbandingan capacity. Semua mula E1-R yang sama. Tiga seed bagi setiap konfigurasi dan shuffled control, serta tiga quadratic full-space controls. Enam epoch dan ukuran validation sama dengan V1.

[Ukur] Data Wiktionary V1 dan fixed 40-candidate per-anchor list dikekalkan. Hash label 6ebce65f7e6fcb1913caf9501b7f364f418b8e0796729131102ed180bb1ccc4c, list e28a0498753ec4bcdb3db7ae4064f4f6b1a64d9d5f43aa57676c023d8fc4f602, initial b2cda48a19e00d39c10a9c11c8b7129b65b840fa092f08893fad6f893fc7f5e2. Semua job menyemak positive membership, distinct negatives, family veto dan pemisahan family FIT–validation. Historical gold tidak dihantar ke trainer dan hanya digunakan selepas checkpoint selection. Validation 512 anchor yang sama digunakan semula; historical panel 60 anchor juga development yang diketahui. Risiko sumber leksikal bersama, exposure korpus dan adaptive development masih ada. SemCor, holdout dan PW-EVAL tidak dibuka.

[Lean] `cd theory; lake env lean W2EWikilexV2.lean`, toolchain projek 4.36.0. Exit 0 selepas membetulkan simplification bentuk id dan division. `reciprocal_rank_derivative` membuktikan derivative 1−1/r ialah 1/r² untuk r>0. `rank_at_least_one` membuktikan 1+s≥1 bagi s≥0. Kedua-dua `#print axioms` hanya propext, Classical.choice, Quot.sound; tiada sorryAx. Gradient numerical finite-difference untuk rank PCA, original PCA dan original full masing-masing 1.60e-10, 7.08e-11, 2.97e-10. Identity initialization dan radius cap lulus fixture. Bukti bukan proof terhadap transfer ranking atau hardware.

## Keputusan

[Ukur] 21 job Modal L4 siap, 1493.25 s jumlah masa worker dilapor (kos billing sebenar tidak diukur). App ap-qStty0VMxOyYK03Pg6P9JQ. Validation fixed epoch6, purata 3 seed, 461 connected family clusters dan 20,000 bootstrap.

| Konfigurasi | Exact validation epoch6 | Shuffled epoch6 | Exact delta vs V1, CI95 |
|---|---:|---:|---|
| V1 original .28 192 | .059132 | .049789 | reference |
| Rank .28 192 | .059604 | .048381 | +.000471 [−.003575,+.004582] |
| Wide .55 192 | .042691 | .028857 | −.016441 [−.025490,−.008125] |
| Full .55 900 | .029713 | .029291 | −.029419 [−.042318,−.017737] |

[Ukur] Rank true−shuffled +.011223 [+.004446,+.018205]; interaction berbanding V1 +.001880 [−.002546,+.006487]. Full−wide −.012978 [−.022056,−.004570]. Full true−shuffled +.000422 [−.007652,+.007992]. Semua wide dan full true memilih epoch0; ketiga-tiga rank true memilih epoch6. Rank config dipilih mean validation, seed17 dipilih validation tertinggi .060608, SHA selection e0b1c6c283165682a308de100c3b512ff26accd9845ff9254a879c2a9da30d02 sebelum historical ranking.

| Checkpoint | Historical MRR@10 full | Hit@10 (60) |
|---|---:|---:|
| Word2Vec 300 | .18157 | 20 |
| E1-R start | .191243 | 20 |
| V1 exact seed17 | **.200787** | 22 |
| V2 rank seed17 (primary) | .193148 | 21 |
| V2 rank seed29 (secondary) | .203862 | 22 |
| V2 rank seed43 (secondary) | .198862 | 24 |
| V2 wide, full, quadratic full, rank shuffled (selected epoch0) | .191243 | 20 |

[Ukur] Primary delta vs V1 −.007639 [−.014784,+.001757]. Secondary seed29 +.003075 [−.009735,+.012800], tidak dipilih kerana pemilihannya berdasarkan historical akan memperkenalkan tuning. Seed43 memberi 24 hits (fixed shortlist 25) tetapi primary MRR tidak naik. Model V1 kekal pilihan. Tiada .50.

## Penjelasan dan kritik selepas keputusan

[Ukur] V1 exact FIT loss akhir sekitar 6.27. Wide turun ke 4.26 dan Full sekitar 1.93, sementara validation jauh lebih rendah. Hub concentration: max kemunculan satu candidate pada 512×10 rankings ialah 8 pada init, 10–13 rank, 60–78 wide, 180–202 full. Unique retrieved words: 4585 init, 4294–4319 rank, 3171–3237 wide, 2635–2746 full. Mean field norm epoch6 rank .764–.769, wide .655–.658, full .782–.792. Fraction near cap rank .879–.906, wide .300–.317, full .819–.828.

[Inferens, Astra] FIT loss rendah disertai kelemahan unseen lexical family menyokong penjelasan poor transfer/overfitting. Hub concentration menyediakan mekanisme pesaing yang boleh diuji, kerana semakin sedikit calon mendominasi banyak query; diagnosis kausal belum dibuktikan. Ranking loss hampir sama dengan V1. Pembesaran ruang parameter sahaja bukan laluan yang disokong. 900 unary fields sebagai representasi belum disangkal.

[Inferens, Astra] Satu langkah seterusnya: gunakan sehingga 32 konteks WikiText FIT deterministik per word (target masked), encode purata field konteks kiri/kanan daripada E1-R beku, train shared attention pooling residual dengan .28 cap, V1 loss dan tiga seed, tanpa historical/validation lexical family dalam FIT targets atau context features. Compile unseen words daripada konteks unlabeled mereka sendiri ke 900 field hanya selepas training; tiada encoder diperlukan semasa inference. Kawalan frequency-matched shuffled context menilai sama ada maklumat konteks menyumbang. Kriteria kemajuan: paired family-cluster lower bound >0 vs V1 dan shuffled context pada validation sebelum historical ranking. Ini hipotesis baharu tentang input evidence, bukan jaminan .50. Belum dijalankan.

## Checkpoint dan Z1

[Ukur] Primary V2 tersimpan `experiments/w2e/wikilex_v2/exact_selected.npz`, SHA 8b11af25b782e7f93cad4f8002ad2d3d755468d20c649992bb8938071b86bd28, field-only 149459×900, finite, max drift .28000006, max field .15332389. V1 tidak diganti. `E.layout()` verify 900 spin isolated, degree0, 146×146 span berdasarkan ideal Z1 offset graph. Lean proof stride_no_neighbor lama terus terpakai. Keperluan programmable field range, resolution, inactive-site isolation, backend layout dan host readout masih belum diukur. THRML CPU bank–money satu pair: exact −.08777768, sample −.08645113, chain SE .00359120, 8 chains, 1024 samples, 8 quadrature nodes. Ini simulation fixture sahaja.

[Ukur] MLflow 33d40a1fdb90450cb5d4246581d827c7, artifacts di `experiments/w2e/wikilex_v2/`, semua parameter map dan selected checkpoint di volume `/wikilex_v2/`. Per-anchor RR, seed, loss, checkpoints dan diagnostics dilog. Tiada push/HF/cip.
