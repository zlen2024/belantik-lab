# Storyboard mengikut bab

Setiap baris ialah satu paparan. Tahap bukti ialah label yang muncul di kanan atas skrin.

## Bab 1: Daripada spring ke perkataan

Kad bab 4 saat: *Bolehkah makna dijumpai melalui tenaga?*

| Masa | Babak | Paparan | Visual | Tahap bukti | Sumber | Idea narasi |
|---|---|---|---|---|---|---|
| 00:04 | S0101 | Satu perkataan, dua kawasan makna | kad perkataan, lengkung tenaga | ilustrasi | — | Cuba fikir perkataan Inggeris bank. |
| 00:34 | S0101 | Nombor yang kita akan fahami | carta bar | CLASSICAL | W2E_WORD2VEC300_SCALE.md · W2E_E1_RANK_RESULT.md · W2E_WIKILEX_RESULT.md | Di hujung cerita ada beberapa nombor. |
| 01:08 | S0102 | Kenapa projek ini bermula? | formula | — | WORD_ENERGY_RESEARCH_VIDEO_STORYLINE.md · arXiv:1310.4546 | Komputer AI hari ini banyak bekerja dengan senarai nombor. |
| 02:02 | S0102 | Hardware probabilistic berfikir dengan cara lain | spin | Z1 topology/target | Z1_CLAIMS_CHECK.md | Setiap p-bit hanya bersambung dengan beberapa jiran. |
| 02:35 | S0103 | Tenaga sebagai bentuk lembah | formula, lengkung tenaga | ilustrasi | report/GLOSSARY.md · idea reka bentuk pemilik projek | Mula dengan spring. |
| 03:19 | S0103 | Keserasian = kawasan rendah yang bertindih | lengkung tenaga, formula | ilustrasi | fungsi hand-chosen, bukan checkpoint | Bila kita tambah tenaga dua perkataan dan cari titik paling rendah, bank dengan river memberi sifar. |
| 04:09 | S0103 | Cara membaca video ini | teks dan bentuk | — | — | Kami juga pisahkan tiga jenis kenyataan. |

## Bab 2: Daripada landscape ke IB2

Kad bab 4 saat: *Bagaimana suis kecil memilih makna?*

| Masa | Babak | Paparan | Visual | Tahap bukti | Sumber | Idea narasi |
|---|---|---|---|---|---|---|
| 04:26 | S0201 | Ising: tenaga daripada suis kecil | spin, formula | CLASSICAL | report/GLOSSARY.md | Untuk membina lembah yang boleh dikira, kami guna model Ising. |
| 05:27 | S0201 | Enam spin = 64 konfigurasi | spin | ilustrasi | report/GLOSSARY.md | Sebelum jalur utama, ada beberapa eksperimen awal. |
| 05:36 | S0201 | Eksperimen awal, November 2026 | jadual | CLASSICAL, THRML simulator | TEXT8_LEXICAL_DEVELOPMENT_RESULTS.md · THRML_*_RESULTS.md · LEARNABLE_W_* | THRML ialah simulator daripada Extropic untuk spin seperti ini. |
| 05:55 | S0202 | Pintu pertama: buktikan dahulu pada data buatan | kad perkataan | CLASSICAL | SENSE_GATE_STAGE1_RESULTS.md | Kami letak satu peraturan. |
| 06:36 | S0202 | P1–P5: coupling mesti kuat sejak awal | jadual | CLASSICAL | SENSE_GATE_STAGE1_RESULTS.md | Topik diubah, latihan dipanjangkan sepuluh kali ganda dalam P4. |
| 07:13 | S0202 | P6–P9: teks sebenar dan model rujukan | jadual | CLASSICAL | SENSE_GATE_STAGE1_RESULTS.md · DUF_RESULTS.md · SENSE_B_RESULTS.md | P6 gagal pada WikiText. |
| 07:41 | S0203 | IB2: suis makna di dalam perkataan | spin, formula | ilustrasi | word_energy/ising_selector_b.py · ISING_B_RESULTS.md R1–R2 | Model itu kami panggil IB2. |
| 08:41 | S0203 | Tiga tombol yang dilatih | formula | CLASSICAL | SENSE_MECHANISM_GATE_PROTOCOL.md P10 | Cara menilai suis ini ialah AUC. |

## Bab 3: Ujian makna IB2

Kad bab 4 saat: *Adakah model belajar, atau meniru?*

| Masa | Babak | Paparan | Visual | Tahap bukti | Sumber | Idea narasi |
|---|---|---|---|---|---|---|
| 09:14 | S0301 | P10: formula sah, pembelajaran gagal | kad run | CLASSICAL | ISING_B_RESULTS.md P10 (R1–R3) | P10 ialah ujian sebenar pertama IB2. |
| 09:55 | S0301 | P11 dan P12: cari punca | carta bar | CLASSICAL | ISING_B_RESULTS.md P10–P12 · purata 3 seed | Loss latihan turun, tetapi AUC jatuh ke sekitar 0.54. |
| 10:43 | S0302 | P13–P15: adakah murid hanya meniru guru? | kad perkataan | CLASSICAL | ISING_B_RESULTS.md P13–P15 · ISING_B_P13_CRITIC.md … P15 | Tiga run menguji soalan itu. |
| 11:11 | S0302 | P13–P15: adakah murid hanya meniru guru? | jadual, kad perkataan | CLASSICAL | ISING_B_RESULTS.md P13–P15 · critic P13–P15 | P14 menunjukkan murid memang cenderung mengikut guru. |
| 11:54 | S0302 | P15 · R4: semua model bertumpu di tempat yang sama | carta bar | CLASSICAL | ISING_B_RESULTS.md P15 · 15 pseudoword 50:50 | Jadi pemindahan daripada guru tidak terbukti perlu. |

## Bab 4: Anchor dan prior

Kad bab 4 saat: *Kenapa suis terkunci terlalu awal?*

| Masa | Babak | Paparan | Visual | Tahap bukti | Sumber | Idea narasi |
|---|---|---|---|---|---|---|
| 12:21 | S0401 | Petunjuk pertama: perkataan anchor | kad perkataan | ilustrasi | ISING_B_RESULTS.md P16–P17 | Untuk menjawab teka-teki tadi, kami lihat perkataan di sekeliling. |
| 12:46 | S0401 | P16 dan P17: ketulenan anchor mengubah segalanya | carta bar | CLASSICAL | ISING_B_RESULTS.md P16–P17 · min AUC, data synthetic, 5 generator | P16 mengubah cara data buatan dijana, supaya anchor dikongsi antara perkataan. |
| 13:48 | S0402 | P20: suis yang terkunci terlalu awal | carta paksi, formula | ilustrasi | ISING_B_RESULTS.md P20 · sigmoid(π) | Perhatian beralih kepada pi, iaitu prior. |
| 14:12 | S0402 | P20 dan P21: buka kunci dahulu | carta bar | CLASSICAL | ISING_B_RESULTS.md P20–P22 · AUC mixed, data synthetic | AUC untuk keadaan bercampur naik dari 0.575 ke 0.856. |
| 15:22 | S0403 | Run lain dalam jalur penjelasan ini | jadual | CLASSICAL | ISING_B_RESULTS.md P18, P19, D17a, D19, D19b, D23 · SYNTHESIS_P17_P22.md | Di antara run besar itu, ada ujian kecil untuk menyingkirkan penjelasan lain. |

## Bab 5: THRML dan masalah mixing

Kad bab 4 saat: *Bagaimana sampel boleh tersangkut?*

| Masa | Babak | Paparan | Visual | Tahap bukti | Sumber | Idea narasi |
|---|---|---|---|---|---|---|
| 16:25 | S0501 | Daripada mengira kepada mengambil sampel | kad perkataan, spin | CLASSICAL, THRML simulator | SYNTHESIS_HARDWARE_R5.md · skill thrml/torx | Sampai sini, semua dikira tepat dengan menjumlah setiap keadaan. |
| 17:20 | S0501 | Masalah mixing: tersangkut dalam satu lembah | lengkung tenaga | ilustrasi | ISING_B_RESULTS.md P23 | Itulah masalah mixing. |
| 17:40 | S0502 | P24: Parallel Tempering | lengkung tenaga | THRML simulator | ISING_B_RESULTS.md P24 · theory/R5bSwap.lean | Penyelesaiannya bernama Parallel Tempering, atau PT. |
| 18:39 | S0502 | P25 hingga P29: guna model yang sudah dilatih | jadual | THRML simulator | ISING_B_RESULTS.md P25–P29 · R5C_CRITIC.md | P25 hingga P29 membawa PT ke model terlatih. |

## Bab 6: Topology Z1

Kad bab 4 saat: *Adakah graf ini muat pada chip?*

| Masa | Babak | Paparan | Visual | Tahap bukti | Sumber | Idea narasi |
|---|---|---|---|---|---|---|
| 19:27 | S0601 | P30 dan P31: adakah Ising memberi kelebihan makna? | carta bar | CLASSICAL | ISING_B_RESULTS.md P30–P31 · 35 pseudoword | Sebelum pergi lebih jauh ke hardware, kami tanya soalan semantik yang jujur. |
| 20:20 | S0602 | Kekangan chip: jiran terhad dan dua warna | spin | Z1 topology/target | Z1_CLAIMS_CHECK.md · arXiv:2608.01615 | Sekarang bentuk chip. |
| 21:02 | S0602 | P32: gadget, spin pembantu di tengah | spin, formula, carta bar | CLASSICAL, LEAN | ISING_B_RESULTS.md P32 · [Lean] mapping gadget | Bila pembantu itu dijumlah atas kedua-dua arahnya, kesannya sama tepat dengan sambungan asal. |
| 21:26 | S0603 | P33 dan P34: gadget + PT pada simulator | kad run | THRML simulator | ISING_B_RESULTS.md P33–P34 · theory/Z1GptSwap.lean | P33 menjalankan graf gadget dengan Parallel Tempering. |
| 22:13 | S0603 | Apa yang mesti disahkan untuk Z1 | teks dan bentuk | belum diuji | Z1_CLAIMS_CHECK.md · TERRA_Z1_SPEED_CLAIM_REVIEW.md | Tiada satu pun jawapan ini datang daripada chip. |

## Bab 7: Training hibrid G1 hingga G4-0

Kad bab 4 saat: *Bolehkah sampel menggantikan kiraan tepat?*

| Masa | Babak | Paparan | Visual | Tahap bukti | Sumber | Idea narasi |
|---|---|---|---|---|---|---|
| 22:29 | S0701 | Dua kembar: exact dan hybrid | kad perkataan | CLASSICAL, THRML simulator | ISING_B_RESULTS.md P35–P37 | Seterusnya, bolehkah kita melatih model menggunakan sampel, dan bukan kiraan tepat? |
| 23:35 | S0701 | P38 dan P39: kembar yang tepat pun gagal | carta bar | CLASSICAL | ISING_B_RESULTS.md P38–P39 · WikiText-2 FIT, 3 seed | P39 mencari puncanya. |
| 23:52 | S0702 | P40–P42: satu window yang degil | jadual | THRML simulator | ISING_B_RESULTS.md P40–P42 · P40_CRITIC.md · P41_CRITIC.md | P40 menjalankan 1,728 posterior. |
| 24:42 | S0702 | P43: balikkan seluruh kumpulan serentak | spin, carta bar | THRML simulator, LEAN | ISING_B_RESULTS.md P43 · theory (involusi cluster flip) | P43 menambah langkah baharu: cluster flip. |
| 25:22 | S0703 | P46–P49: bersedia untuk run panjang | jadual | THRML simulator | ISING_B_RESULTS.md P46–P49 · P48_CRITIC.md | Untuk latihan yang lebih panjang, kami perlukan kelajuan dan peraturan yang lebih ketat. |
| 26:13 | S0703 | G4-0: 900 update tanpa tersasar | teks dan bentuk | THRML simulator, CLASSICAL | G4_0_RUN2_RESULT.md · 6 Disember 2026 | Run pertama G4-0 dibatalkan kerana isu operasi. |

## Bab 8: Kenapa Word2Energy?

Kad bab 4 saat: *Bagaimana kita mengukur sinonim?*

| Masa | Babak | Paparan | Visual | Tahap bukti | Sumber | Idea narasi |
|---|---|---|---|---|---|---|
| 27:01 | S0801 | Satu simpang: kembali kepada soalan asas | kad perkataan | — | W2E_IMPLEMENTATION_REPORT.md · G4_0_RUN2_RESULT.md | Di sini kami berhenti seketika. |
| 27:42 | S0801 | Belajar daripada jiran | kad perkataan | ilustrasi | arXiv:1310.4546 · contoh ayat ilustrasi | Perkataan rawak seperti kereta dan nasi ialah contoh negatif. |
| 27:59 | S0802 | MRR@10 dan Hit@10, dengan contoh | formula | ilustrasi | word_energy/w2e/wn.py · contoh kiraan ilustrasi | Sekarang kita perlukan ujian. |
| 29:02 | S0802 | Panel pembangunan: 60 anchor | teks dan bentuk | CLASSICAL | W2E_WORD2VEC300_SCALE.md · W2E_CORPUS_SCALE_RESULT.md | Enam puluh itu sedikit. |
| 29:30 | S0803 | Percubaan pertama berada di lantai | carta bar | CLASSICAL | W2E_IMPLEMENTATION_REPORT.md · W2E_R0_RESULT.md | Versi pertama Word2Energy menggunakan enam spin setiap perkataan, dan corpus kecil WikiText-2. |
| 30:01 | S0803 | Adakah jawapan itu ada dalam teks? | carta bar | CLASSICAL | W2E_VOCAB_COVERAGE_RESULT.md · W2E_CORPUS_SCALE_RESULT.md | Kemudian kami periksa perkara paling asas: adakah sinonim itu wujud dalam vocabulary model? |

## Bab 9: Baseline yang adil dan 128 spin

Kad bab 4 saat: *Berapa kuat lawan yang mesti dikejar?*

| Masa | Babak | Paparan | Visual | Tahap bukti | Sumber | Idea narasi |
|---|---|---|---|---|---|---|
| 31:22 | S0901 | Teknikal 1: bagaimana Word2Vec 300 dilatih | kad perkataan, formula | CLASSICAL | W2E_WORD2VEC300_SCALE.md · arXiv:1310.4546 | Kita masuk bahagian teknikal, perlahan-lahan. |
| 32:50 | S0901 | Resipi dan hasil Word2Vec 300 | jadual, formula | CLASSICAL | W2E_WORD2VEC300_SCALE.md · Gensim 4.4.0 · seed 17 | Selepas latihan, kita hanya guna vector pusat. |
| 33:22 | S0902 | Teknikal 2: Word2Energy 128 spin | spin, formula | CLASSICAL | word_energy/w2e/scale_independent.py · W2E_WT103_SCALE_RUN.md | Sekarang tukar vector kepada tenaga. |
| 34:32 | S0902 | Readout: pertindihan taburan | lengkung tenaga, formula | ilustrasi | W2E_WT103_SCALE_RUN.md · taburan contoh | Selepas kira-kira 69.6 juta pasangan positif, model ini mendapat 0.12076, dengan 14 hit. |
| 34:54 | S0903 | Selector v1: 149 spin setiap perkataan | formula | CLASSICAL, Z1 topology/target | W2E_IB2_SELECTOR_RUN.md · W2E_Z1_LAYOUT.md | Kemudian suis IB2 dibawa masuk. |
| 35:50 | S0903 | Selector v1: hasil dan contoh sebenar | carta bar, jadual | CLASSICAL | W2E_IB2_SELECTOR_RUN.md · W2E_HANDOFF_SGNS100_TO_SELECTOR_Z1.md | Ini contoh sebenar daripada checkpoint itu. |

## Bab 10: Recipe dan readout

Kad bab 4 saat: *Kenapa latihan lebih lama tidak membantu?*

| Masa | Babak | Paparan | Visual | Tahap bukti | Sumber | Idea narasi |
|---|---|---|---|---|---|---|
| 36:38 | S1001 | Word2Energy dengan sampling THRML | kad perkataan, carta bar | THRML simulator, CLASSICAL | W2E_THRML_BRIDGE_RESULT.md · W2E_THRML_SCALE_S1.md · W2E_THRML_SCALE_S4_RECIPE.md | Soalan seterusnya: bolehkah Word2Energy dilatih dengan sampel daripada THRML? |
| 37:45 | S1001 | Kenapa latih lebih lama tidak semestinya membantu? | carta paksi | ilustrasi | W2E_THRML_SCALE_S4_RECIPE.md | Ini intuisi pentingnya, dilukis sebagai ilustrasi. |
| 38:14 | S1002 | Mengubah bentuk model, dan cara membacanya | carta bar, spin | CLASSICAL | W2E_PLAN_A_RESULT.md · W2E_JOINT_READOUT_REPLICATION.md | Plan A mencuba tiga reka bentuk, setiap satu dengan 65.5 juta pasangan. |
| 39:16 | S1002 | Cubaan selepas A0 | jadual | CLASSICAL | W2E_OBJECTIVE_ALIGNMENT_RESULT.md · GAUGE · JOINT_FRESH_PASS · JOINT_DISTILL | Menyelaraskan objektif latihan dengan cara bacaan kedengaran logik, tetapi markahnya turun. |

## Bab 11: E1: medan tenaga

Kad bab 4 saat: *Bagaimana 900 nombor menjadi 900 spin?*

| Masa | Babak | Paparan | Visual | Tahap bukti | Sumber | Idea narasi |
|---|---|---|---|---|---|---|
| 40:03 | S1101 | Teknikal 3: E1, vector menjadi medan tenaga | kad perkataan, formula | CLASSICAL | W2E_ISING_ENSEMBLE_RESULT.md | Idea baharu bernama E1. |
| 41:18 | S1102 | Daripada medan kepada skor serasi | formula, jadual, carta paksi | CLASSICAL, LEAN | W2E_ISING_ENSEMBLE_RESULT.md · [Lean] W2EIsingEnsemble.lean | Langkah tiga, membandingkan dua perkataan. |
| 42:35 | S1102 | Konfigurasi bukan makna | kad perkataan | CLASSICAL | W2E_ISING_ENSEMBLE_RESULT.md | Kerana spinnya bebas, taburan E1 ringkas. |
| 43:06 | S1103 | Hasil E1: maklumat guru terpelihara | carta bar | CLASSICAL, THRML simulator | W2E_ISING_ENSEMBLE_RESULT.md · 60 anchor | E1 mendapat 0.18106 dengan 21 hit. |
| 43:48 | S1103 | Teknikal 4: E1-D, latih medan h secara terus | formula | CLASSICAL, LEAN | W2E_E1_DIRECT_RESULT.md · [Lean] W2EE1Direct.lean | E1-D menggunakan satu petunjuk daripada teks. |
| 44:47 | S1104 | E1-D Wide: melepasi titik 0.181567 | carta bar, plot CI | CLASSICAL | W2E_E1_DIRECT_RESULT.md · W2E_E1_SCALE_RESULT.md | Hasilnya. |
| 45:43 | S1104 | Lebih lama dan lebih luas | jadual | CLASSICAL | W2E_E1_SCALE_RESULT.md | Kedua-duanya menurunkan markah. |
| 46:09 | S1105 | Teknikal 5: E1-R, belajar menyusun | kad perkataan, formula | CLASSICAL, LEAN | W2E_E1_RANK_RESULT.md · [Lean] W2EE1Rank.lean | E1-R perlukan contoh sinonim, tetapi tanpa melihat kamus ujian. |
| 47:24 | S1105 | E1-R: naik, tetapi belum pasti | carta bar, plot CI | CLASSICAL | W2E_E1_RANK_RESULT.md · 60 anchor, 47 cluster, 20,000 bootstrap | Selang keyakinan untuk kenaikan itu sangat lebar, dari negatif 0.041 hingga positif 0.070. |
| 47:59 | S1106 | E1-L: label manusia, dan kawalan yang jujur | kad perkataan, carta bar | CLASSICAL | W2E_E1_LEXICAL_RESULT.md · W2E_E1_LEXICAL_CAP_PROTOCOL.md | E1-L mencuba label sebenar, daripada data penggantian perkataan oleh manusia: 1,896 anchor dan 5,219 pasangan positif. |
| 48:59 | S1106 | Wikilex V1: rekod terbaharu, 20 Disember 2026 | jadual, plot CI | CLASSICAL | W2E_WIKILEX_RESULT.md · Wiktionary CC BY-SA 4.0 | Run paling baharu menggunakan jauh lebih banyak label: 104,066 pasangan daripada Wiktionary, kira-kira 20 kali ganda. |
| 49:44 | S1107 | Apa yang model sebenarnya jawab | jadual | CLASSICAL | rankings.json: ising_ensemble_v1, e1_rank_v1, wikilex_v1 | Mari lihat jawapan sebenar daripada fail ranking yang direkodkan, dan bukan contoh rekaan. |

## Bab 12: Laluan ke chip dan kesimpulan

Kad bab 4 saat: *Apa yang sudah terbukti, dan apa yang belum?*

| Masa | Babak | Paparan | Visual | Tahap bukti | Sumber | Idea narasi |
|---|---|---|---|---|---|---|
| 50:38 | S1201 | Teknikal 6: classical → THRML → chip fizikal | teks dan bentuk | CLASSICAL, THRML simulator, belum diuji | Z1_CLAIMS_CHECK.md · W2E_ISING_ENSEMBLE_RESULT.md | Sejauh mana semua ini daripada chip? |
| 51:28 | S1201 | Susun atur ideal E1 pada topology Z1 | teks dan bentuk | Z1 topology/target, LEAN | graph.json · [Lean] W2EIsingEnsemble.lean | Satu perkara yang perlu diakui. |
| 51:54 | S1201 | Siapa buat apa | jadual | belum diuji | G4_0_RUN2_RESULT.md · Z1_CLAIMS_CHECK.md | Jadi sebelum mendakwa apa-apa tentang Z1, kami perlukan jawapan backend untuk enam perkara ini. |
| 52:09 | S1202 | Bukti matematik, ujian program, dan bukti eksperimen | teks dan bentuk | LEAN | theory/*.lean · AGENT.md | Sepanjang projek, kami menggunakan tiga jenis bukti, dan setiap satu menjawab soalan yang berbeza. |
| 52:48 | S1203 | Di mana kita berada | carta bar | CLASSICAL | W2E_*_RESULT.md · MRR@10, 60 anchor, reused dev | Jadi, di mana kita sekarang? |
| 53:33 | S1203 | Langkah seterusnya | teks dan bentuk | belum diuji | W2E_E1_DIRECT_RESULT.md · W2E_WIKILEX_RESULT.md | Empat langkah seterusnya jelas. |
| 54:01 | S1203 | Kembali ke soalan asal | spin, lengkung tenaga | ilustrasi | WORD_ENERGY_RESEARCH_VIDEO_STORYLINE.md · Motivasi | Kami bertanya, bolehkah makna perkataan hidup dalam tenaga, supaya satu hari nanti ia boleh berjalan secara semula jadi pada mesin seperti itu, tanpa memaksa matrix yang padat masuk ke graf yang jarang? |
