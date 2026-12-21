from kit import *


class S1201(Doc):
    chap = "Bab 12 · Teknikal 6: laluan ke chip"

    def construct(self):
        self.head("Teknikal 6: classical → THRML → chip fizikal", "Z1_CLAIMS_CHECK.md · W2E_ISING_ENSEMBLE_RESULT.md", ["classical", "thrml", "none"])
        self.say("Sejauh mana semua ini daripada chip? Bayangkan tiga tangga. Tangga pertama, pengiraan klasik. Formula, gradient dan ranking penuh sudah dikira tepat di sini.")
        st = VGroup(*[VGroup(box(4.1, h, c, r=.1), T(a, 23, c, True), P(b, 3.6, 18, align=ORIGIN)) for a, b, c, h in [("1 · Classical", "latihan E1, ranking 149,459 perkataan: selesai", CLS, 1.9), ("2 · THRML simulator", "IB2 G4-0 lulus; E1 disemak pada satu pasangan", SIM, 2.5), ("3 · Z1 fizikal", "belum pernah dijalankan", NON, 3.1)]]).arrange(RIGHT, buff=.3, aligned_edge=DOWN).move_to([0, .9, 0])
        for x in st: x[1].move_to(x[0].get_top() + DOWN * .45); x[2].move_to(x[0].get_center() + DOWN * .2)
        self.show(st[0])
        self.say("Tangga kedua, simulator THRML. Untuk IB2, kami melatih 900 update dengan sampel. Untuk E1, kami hanya menyemak satu pasangan perkataan, dan belum menjalankan ranking penuh melalui sampel.")
        self.show(st[1])
        self.say("Tangga ketiga, chip sebenar. Kotaknya kelabu kerana tiada apa-apa pernah dijalankan di situ.")
        self.show(st[2]); self.note("Tiada run ID, peranti, masa atau tenaga daripada Z1 dalam projek ini", NON, y=-1.6)
        self.say("Apa yang sudah disemak ialah susun atur. 900 spin E1 boleh diletakkan dalam grid 30 kali 30, dengan jarak lima langkah, supaya tiada dua spin yang bersentuhan. Lean mengesahkan jarak itu untuk topology ideal.")
        self.head("Susun atur ideal E1 pada topology Z1", "graph.json · [Lean] W2EIsingEnsemble.lean", ["chip", "lean"])
        d = VGroup(*[Square(.075, stroke_width=0, fill_color=LINE, fill_opacity=.7).move_to([-5.7 + i * .115, 2.6 - j * .115, 0]) for i in range(36) for j in range(36)]); hi = VGroup(*[Square(.1, stroke_width=0, fill_color=CHIP, fill_opacity=1).move_to([-5.7 + i * .115, 2.6 - j * .115, 0]) for i in range(0, 36, 5) for j in range(0, 36, 5)])
        self.play(FadeIn(d), run_time=.4); self.play(FadeIn(hi), run_time=.5); self.show(T("sebahagian grid; jingga = spin yang digunakan", 16, DIM).move_to([-3.7, -1.75, 0]))
        t = VGroup(*[T(s, 22, c, True) for s, c in [("30 × 30 = 900 spin", CHIP), ("jarak 5 → rentang 146 × 146", INK), ("coupling digunakan: 0", INK), ("perlu 900 bias boleh program", GOLD)]]).arrange(DOWN, aligned_edge=LEFT, buff=.3).move_to([3.4, 1.4, 0]); self.show(*t, lag=.3, rt=1.3)
        self.say("Satu perkara yang perlu diakui. E1 tidak menggunakan coupling langsung, jadi ia belum memanfaatkan interaksi yang menjadi kekuatan chip. Dan spin yang tidak digunakan mesti benar-benar dapat didiamkan.")
        self.note("E1 paling mudah dipetakan, tetapi paling sedikit menggunakan kelebihan mesin Ising", GOLD, y=-2.6)
        self.say("Banyak kerja juga masih pada host, iaitu komputer biasa di sebelah chip: menyimpan vocabulary, mengubah weight, mengira normalizer, dan menyusun ranking.")
        self.head("Siapa buat apa", "G4_0_RUN2_RESULT.md · Z1_CLAIMS_CHECK.md", "none")
        r = self.table(["Komponen", "Di mana sekarang", "Soalan untuk Z1"], [["Sampel spin", "THRML, CPU/GPU", "Adakah taburannya sepadan?"], ["Normalizer, cluster flip", "Host klasik", "Boleh dibuat pada chip?"], ["Adam, gradient akhir", "Host klasik", "Kekal pada host?"], ["Vocabulary dan ranking", "Host klasik", "Berapa kali program bias ditukar?"], ["Ketepatan h dan J", "float64 / float32", "Berapa bit, berapa julat?"], ["Masa dan tenaga", "Tiada ukuran chip", "Mesti diukur pada backend"]], [4.2, 3.8, 5.2], size=20, pad=.12); self.row(*r, rt=1.4)
        self.say("Jadi sebelum mendakwa apa-apa tentang Z1, kami perlukan jawapan backend untuk enam perkara ini. Kos tenaga dan kelajuan mesti diukur, bukan dianggar daripada simulator.")


class S1202(Doc):
    chap = "Bab 12 · Tiga jenis bukti"

    def construct(self):
        self.head("Bukti matematik, ujian program, dan bukti eksperimen", "theory/*.lean · AGENT.md", "lean")
        self.say("Sepanjang projek, kami menggunakan tiga jenis bukti, dan setiap satu menjawab soalan yang berbeza.")
        c = VGroup(*[VGroup(box(4.2, 3.5, k), T(a, 25, k, True), P(b, 3.7, 19, align=ORIGIN), P(d, 3.7, 18, DIM, align=ORIGIN)) for a, b, d, k in [
            ("Lean", "Adakah formula ini benar, untuk semua nilai?", "Contoh: terbitan log Z, formula suis, gadget", OK), ("Ujian program", "Adakah kod mengira formula itu?", "Contoh: enumeration, gradient, ralat ~10⁻¹⁶", CLS), ("Eksperimen", "Adakah model benar-benar belajar makna?", "Contoh: MRR@10, seed, kawalan, CI", GOLD)]])
        for x in c: x[1].move_to(x[0].get_top() + DOWN * .5); x[2].move_to(x[0].get_center() + UP * .25); x[3].move_to(x[0].get_center() + DOWN * 1.05)
        c.arrange(RIGHT, buff=.35).move_to([0, 1, 0])
        self.say("Lean membuktikan satu pernyataan matematik sentiasa benar. Ujian program menyemak kod kami mengira pernyataan itu dengan betul.")
        self.show(c[0], c[1], lag=.4, rt=1)
        self.say("Hanya eksperimen boleh memberitahu sama ada model belajar makna. P10 contoh terbaik: lima teorem Lean lulus, tujuh fixture lulus, dan modelnya tetap gagal belajar.")
        self.show(c[2]); self.note("P10: Lean 5/5, fixture 7/7, pembelajaran 0/3. Ketiga-tiganya benar serentak.", GOLD, y=-1.9)
        self.say("Sebab itu setiap angka dalam video ini membawa label tempat ia dikira, saiz panelnya, dan fail asalnya.")


class S1203(Doc):
    chap = "Bab 12 · Penutup"

    def construct(self):
        self.head("Di mana kita berada", "W2E_*_RESULT.md · MRR@10, 60 anchor, reused dev", "classical")
        self.say("Jadi, di mana kita sekarang? Ini perjalanan Word2Energy pada satu panel yang sama. Bermula hampir sifar, kemudian 0.121, 0.160, 0.181, 0.191, dan 0.201.")
        it = [("R0: 6 spin, corpus kecil", .002, NON), ("Selector v1: 149 spin", .12115, GOLD), ("A0 joint readout", .16028, GOLD), ("E1: encoding Word2Vec", .18106, GOLD), ("E1-R: latihan ranking", .19124, OK), ("Wikilex V1", .20079, OK)]
        b = self.bars(it, .25, y=2.1, h=.4, gap=.24, fmt="{:.3f}", w=6, labw=4.4, ref=("Word2Vec 300: .1816", .18157))
        for x in b: self.grow(x, rt=.45)
        self.say("Ini kemajuan point estimate. Kelebihan terhadap Word2Vec belum terbukti, kerana selang keyakinan merentas sifar dan panelnya digunakan semula. Sasaran 0.5 masih jauh.")
        self.note("Belum terbukti: superioriti, kelebihan khusus Ising, makna berbilang, atau prestasi chip", BAD, y=-2.5)
        self.say("IB2 pula memberi kami cara mewakili suis makna, dan sampler yang boleh dipercayai dalam simulator. Ia belum menunjukkan kelebihan semantik.")
        self.head("Langkah seterusnya", "W2E_E1_DIRECT_RESULT.md · W2E_WIKILEX_RESULT.md", "none")
        s = ["Panel sinonim bebas yang belum pernah dilihat", "Latih membezakan sinonim daripada perkataan berkaitan", "Bawa kembali coupling dan selector ke dalam E1", "Uji satu program kecil pada backend Z1"]
        g = VGroup(*[VGroup(Circle(.28, color=GOLD).set_fill(PANEL, 1), T(str(i + 1), 20, GOLD, True), T(x, 24)) for i, x in enumerate(s)])
        for i, x in enumerate(g): x[0].move_to([-5.4, 2 - i * .95, 0]); x[1].move_to(x[0]); x[2].move_to([-4.8, 2 - i * .95, 0], aligned_edge=LEFT)
        self.say("Empat langkah seterusnya jelas. Satu ujian bebas. Latihan yang membezakan sinonim daripada perkataan yang hanya berkaitan. Mengembalikan coupling dan suis makna. Kemudian satu program kecil pada chip sebenar.")
        self.show(*g, lag=.5, rt=3)
        self.say("Mari kembali ke soalan asal. Komputer hari ini mendarab senarai nombor, dan ia melakukannya dengan sangat baik. Komputer probabilistic bekerja dengan spin, bias dan sambungan yang terhad.")
        self.head("Kembali ke soalan asal", "WORD_ENERGY_RESEARCH_VIDEO_STORYLINE.md · Motivasi", "illus")
        v = VGroup(*[Square(.4, color=CLS, stroke_width=1.4).set_fill(CLS, .2 + .06 * (i * 7 % 10)) for i in range(10)]).arrange(RIGHT, buff=.05).move_to([-3.6, 2.1, 0]); sp = VGroup(*[spin(1 if i % 3 else -1, .2) for i in range(10)]).arrange(RIGHT, buff=.07).move_to([3.6, 2.1, 0]); self.show(v); self.play(GrowArrow(Arrow([-1.2, 2.1, 0], [1.2, 2.1, 0], color=GOLD)), FadeIn(sp))
        self.say("Kami bertanya, bolehkah makna perkataan hidup dalam tenaga, supaya satu hari nanti ia boleh berjalan secara semula jadi pada mesin seperti itu, tanpa memaksa matrix yang padat masuk ke graf yang jarang?")
        ln = curve(lambda z: .12 * (z * z - 4) ** 2, (-2.9, 2.9), 0, -2, 1.7, 1.1, GOLD); self.play(Create(ln), run_time=1.5); self.show(T("bank", 24, GOLD, True).move_to([0, .55, 0]), T("river", 22, CLS, True).move_to([-3.4, -2.4, 0]), T("money", 22, OK, True).move_to([3.4, -2.4, 0]))
        self.say("Jawapan setakat ini: representasi tenaga boleh menyimpan maklumat Word2Vec, dan boleh dilatih secara terus. Sama ada ia lebih baik, atau lebih jimat pada chip, masih soalan terbuka.")
        d = Dot([-3.4, -1.85, 0], radius=.13, color=INK); self.play(FadeIn(d)); self.play(d.animate.move_to([3.4, -1.85, 0]), path_arc=-1.3, run_time=1.6)
        self.say("Setiap kegagalan, pembetulan dan angka dalam cerita ini ada rekodnya, supaya orang lain boleh menyemaknya. Terima kasih kerana menonton.")
        self.note("Word Energy · rekod penyelidikan November–Disember 2026", GOLD, y=-3.05)
