from kit import *


class S0901(Doc):
    chap = "Bab 9 · Teknikal 1: Word2Vec 300"

    def construct(self):
        self.head("Teknikal 1: bagaimana Word2Vec 300 dilatih", "W2E_WORD2VEC300_SCALE.md · arXiv:1310.4546", "classical")
        self.say("Kita masuk bahagian teknikal, perlahan-lahan. Langkah pertama ialah membina lawan yang adil: Word2Vec 300 dimensi, dilatih dari kosong pada corpus kami sendiri.")
        st = ["teks", "pasangan", "skor", "kebarangkalian", "ranking"]; ch = VGroup(*[word(s, CLS, 22) for s in st]).arrange(RIGHT, buff=.55).move_to([0, 2.55, 0])
        ar = VGroup(*[Arrow(ch[i].get_right(), ch[i + 1].get_left(), buff=.05, color=DIM, max_tip_length_to_length_ratio=.3) for i in range(4)]); self.show(*ch, lag=.2, rt=1.2); self.play(FadeIn(ar), run_time=.3)
        self.say("Rajah lima langkah ini akan kita ulang untuk setiap model. Teks menjadi pasangan. Pasangan diberi skor. Skor menjadi kebarangkalian. Akhirnya kita susun perkataan mengikut skor.")
        self.play(LaggedStart(*[Circumscribe(c, color=GOLD, buff=.04) for c in ch], lag_ratio=.5), run_time=2.4)
        self.say("Setiap perkataan mempunyai dua vector semasa latihan: satu sebagai pusat, u, satu sebagai konteks, v. Skornya dot product. Katakan u ialah 1 dan 2, v ialah 0.5 dan 1. Skornya 0.5 tambah 2, iaitu 2.5.")
        f = M(r"u\cdot v=(1)(0.5)+(2)(1)=2.5", 40).move_to([0, 1.3, 0]); self.play(Write(f)); lb = T("contoh kecil 2 dimensi", 17, DIM).move_to([0, .75, 0]); self.show(lb)
        self.say("Fungsi sigmoid menukar skor itu menjadi kebarangkalian. 2.5 menjadi kira-kira 0.92. Maksudnya model cukup yakin pasangan ini benar-benar berjiran.")
        s = M(r"\sigma(2.5)=\frac{1}{1+e^{-2.5}}\approx 0.92", 40, GOLD).move_to([0, -.05, 0]); self.play(Write(s))
        self.say("Objektifnya bernama skip-gram dengan negative sampling. Bagi satu pasangan benar, kita tambah lima pasangan rawak sebagai negatif. Loss turun bila pasangan benar mendapat skor tinggi dan pasangan rawak mendapat skor rendah.")
        l = M(r"\mathcal{L}=-\log\sigma(u_c\cdot v_o)-\sum_{k=1}^{5}\log\sigma(-u_c\cdot v_{n_k})", 40).move_to([0, -1.5, 0]); self.play(Write(l), run_time=1.2)
        self.show(T("pasangan benar", 18, OK, True).move_to([-1.7, -2.35, 0]), T("lima pasangan rawak", 18, BAD, True).move_to([2.5, -2.5, 0]))
        self.say("Run sebenar menggunakan 80,315,054 token daripada 27,548 artikel. Lima pusingan penuh. Tetingkap konteks sehingga lima perkataan. Ia siap dalam kira-kira 22 minit pada CPU.")
        self.head("Resipi dan hasil Word2Vec 300", "W2E_WORD2VEC300_SCALE.md · Gensim 4.4.0 · seed 17", "classical")
        r = self.table(["Tetapan", "Nilai"], [["Corpus", "WikiText-103, 80,315,054 token, 27,548 artikel"], ["Vocabulary", "158,796 perkataan"], ["Dimensi · window · negatif", "300 · ≤ 5 · 5"], ["Pusingan · learning rate", "5 · .025 → .0001"], ["Kekerapan", "subsample .001, kuasa .75"]], [4.6, 7.6], size=21, pad=.13); self.row(*r, rt=1.2)
        self.say("Selepas latihan, kita hanya guna vector pusat. Untuk mencari perkataan serasi, kita kira cosine, iaitu dot product selepas panjang kedua-dua vector dijadikan satu. Ia mengukur arah, bukan panjang.")
        self.show(M(r"\cos(u,v)=\frac{u\cdot v}{\lVert u\rVert\,\lVert v\rVert}", 36).move_to([-3, -1.7, 0]))
        o = [3, -2.5, 0]; v1, v2 = Arrow(o, [5.2, -1.95, 0], buff=0, color=CLS), Arrow(o, [4.6, -1.3, 0], buff=0, color=OK); self.play(GrowArrow(v1), GrowArrow(v2), Create(Angle(Line(o, v1.get_end()), Line(o, v2.get_end()), radius=.6, color=GOLD)))
        self.say("Hasilnya MRR@10 0.181567, dan 20 daripada 60 anchor mendapat sekurang-kurangnya satu sinonim. Ini rujukan yang mesti dikejar, pada corpus dan panel yang sama.")
        self.note("Word2Vec 300 tempatan: MRR@10 = .181567 · Hit@10 = 20/60 · seed 17", CLS, y=-3.05)


class S0902(Doc):
    chap = "Bab 9 · Teknikal 2: 128 spin"

    def construct(self):
        self.head("Teknikal 2: Word2Energy 128 spin", "word_energy/w2e/scale_independent.py · W2E_WT103_SCALE_RUN.md", "classical")
        self.say("Sekarang tukar vector kepada tenaga. Setiap perkataan mendapat 128 spin. Setiap spin ada bias, iaitu h, yang dipelajari daripada teks.")
        q = VGroup(*[spin(1 if i % 3 else -1, .2) for i in range(10)]).arrange(RIGHT, buff=.25).move_to([0, 2.1, 0]); k = VGroup(*[spin(1 if i % 2 else -1, .2) for i in range(10)]).arrange(RIGHT, buff=.25).move_to([0, .7, 0])
        self.show(q, T("perkataan Q", 20, CLS, True).move_to([-4.6, 2.1, 0]), T("… 128", 20, DIM).move_to([4.0, 2.1, 0]))
        self.say("Bila dua perkataan dibandingkan semasa latihan, spin pada kedudukan yang sama disambung dengan coupling lambda. Ada coupling positif, ada coupling negatif.")
        ed = VGroup(*[edge(a, b, OK if i % 2 else BAD, 3) for i, (a, b) in enumerate(zip(q, k))]); self.show(k, T("perkataan K", 20, OK, True).move_to([-4.6, .7, 0]), T("… 128", 20, DIM).move_to([4.0, .7, 0])); self.play(Create(ed), run_time=.8)
        self.say("Skornya membandingkan partition function. Z bersama, bila dua perkataan berinteraksi, dibahagi Z masing-masing, bila mereka bersendirian. Nisbah besar bermaksud pasangan itu serasi.")
        f = M(r"\mathrm{skor}(q,k)=\log\frac{Z_{qk}}{Z_q\,Z_k}=\sum_{i=1}^{128}\log\frac{Z_{qk,i}}{Z_{q,i}Z_{k,i}}", 38).move_to([0, -.75, 0]); self.play(Write(f), run_time=1.2)
        self.say("Dua kuasa 128 keadaan terlalu banyak untuk disenarai. Tetapi setiap pasangan spin bebas daripada pasangan lain, jadi jumlah besar itu pecah kepada 128 kiraan kecil. Skornya tepat, tanpa sampling.")
        self.note("Loss latihan sama bentuk dengan Word2Vec. Dot product digantikan oleh skor partition function.", GOLD, y=-2.2)
        self.say("Selepas latihan, kita perlu cara membaca keserasian. Kita bandingkan dua taburan kebarangkalian, dan ukur pertindihannya. Ukuran ini bernama Bhattacharyya coefficient, atau BC. Nilai satu bermaksud dua taburan itu sama.")
        self.head("Readout: pertindihan taburan", "W2E_WT103_SCALE_RUN.md · taburan contoh", "illus")
        ax = Line([-5, -1.1, 0], [5, -1.1, 0], color=LINE); g1 = curve(lambda z: 2.2 * math.exp(-(z + 1) ** 2), (-4, 3), 0, -1.1, 1.2, 1, CLS); g2 = curve(lambda z: 2.2 * math.exp(-(z - .6) ** 2), (-3, 4), 0, -1.1, 1.2, 1, OK)
        self.add(ax); self.play(Create(g1), Create(g2), run_time=.8)
        xs = np.linspace(-3.2, 3.2, 80); ov = Polygon(*[[1.2 * x, -1.1 + 2.2 * min(math.exp(-(x + 1) ** 2), math.exp(-(x - .6) ** 2)), 0] for x in xs], [1.2 * 3.2, -1.1, 0], [-1.2 * 3.2, -1.1, 0], stroke_width=0, fill_color=GOLD, fill_opacity=.6); self.play(FadeIn(ov))
        self.play(Write(M(r"\mathrm{BC}(P,Q)=\sum_s\sqrt{P(s)\,Q(s)}", 38, GOLD).move_to([0, 2.2, 0])))
        self.say("Selepas kira-kira 69.6 juta pasangan positif, model ini mendapat 0.12076, dengan 14 hit. Buat pertama kali, model tenaga kami menjumpai sinonim dengan jelas. Tetapi ia masih di bawah 0.1816.")
        self.note("J0 128: MRR@10 = .12076 · 14/60   |   Word2Vec 300: .18157 · 20/60", GOLD, y=-2.4)


class S0903(Doc):
    chap = "Bab 9 · Teknikal 2: selector v1"

    def construct(self):
        self.head("Selector v1: 149 spin setiap perkataan", "W2E_IB2_SELECTOR_RUN.md · W2E_Z1_LAYOUT.md", ["classical", "chip"])
        self.say("Kemudian suis IB2 dibawa masuk. 128 spin dibahagi kepada 21 kumpulan enam, dan setiap kumpulan mendapat satu selector. Dua spin selebihnya bebas. Jumlahnya 149 spin setiap perkataan.")
        rng = np.random.default_rng(8); mods = VGroup()
        for i in range(21):
            cx, cy = -5.4 + (i % 7) * 1.1, 2.0 - (i // 7) * 1.25; c = Dot([cx, cy, 0], radius=.11, color=GOLD)
            lv = VGroup(*[Dot([cx + .38 * math.cos(t), cy + .38 * math.sin(t), 0], radius=.07, color=CLS) for t in np.linspace(0, TAU, 7)[:-1]]); mods.add(VGroup(*[edge(c, x, LINE, 1.6) for x in lv], lv, c))
        self.play(LaggedStart(*[FadeIn(m) for m in mods], lag_ratio=.04), run_time=1.4); fr = VGroup(Dot([2.4, 2.0, 0], radius=.07, color=CLS), Dot([2.4, 1.6, 0], radius=.07, color=CLS)); self.show(fr)
        t = VGroup(*[T(s, 19, c, True) for s, c in [("21 × 6 + 2 = 128 spin", CLS), ("21 selector", GOLD), ("149 spin setiap perkataan", INK), ("pasangan: 298 spin, 380 edge", INK), ("maksimum 6 jiran, 2 warna", CHIP)]]).arrange(DOWN, aligned_edge=LEFT, buff=.2).move_to([4.75, 1, 0]); self.show(*t, lag=.2, rt=1.2)
        self.say("Berbeza daripada IB2 asal, daun di sini tidak disambung sesama sendiri. Jadi tiada segi tiga. Graf ini dua warna, dengan paling banyak enam jiran. Atas kertas, ia muat dalam topology Z1.")
        self.note("Susun atur ideal sepasang perkataan: 80 × 36. Pemetaan graf sahaja, belum ada run pada chip.", CHIP, y=-1.9)
        self.say("Skornya masih boleh dikira tepat. Untuk setiap kumpulan, kita hanya perlu mencuba empat gabungan dua selector, kemudian jumlahkan.")
        self.show(M(r"(h_q,h_k)\in\{++,\,+-,\,-+,\,--\}", 34).move_to([0, -2.85, 0]))
        self.say("Hasilnya 0.12115 dengan 13 hit. Hampir sama dengan model tanpa selector. Selang keyakinannya merentas sifar, jadi kami tidak boleh mengatakan selector membantu.")
        self.head("Selector v1: hasil dan contoh sebenar", "W2E_IB2_SELECTOR_RUN.md · W2E_HANDOFF_SGNS100_TO_SELECTOR_Z1.md", "classical")
        b = self.bars([("Selector v1 · 13/60", .12115, GOLD), ("J0 tanpa selector · 14/60", .12076, GOLD), ("Word2Vec 300 · 20/60", .18157, CLS)], .22, y=2.2, h=.42, gap=.22, fmt="{:.5f}", w=6); self.grow(*b)
        self.show(T("Selector − J0 = +.00039, 95% CI [−.00850, +.00721], satu seed", 18, DIM).move_to([0, .35, 0]))
        self.say("Ini contoh sebenar daripada checkpoint itu. Shut memberi closed di tempat pertama. Teaching memberi instruction. Nevertheless memberi nonetheless.")
        r = self.table(["Anchor", "Jawapan #1", "Penilaian"], [["shut", "closed", "sinonim"], ["teaching", "instruction", "sinonim"], ["nevertheless", "nonetheless", "sinonim"], ["happy", "scared", "berkaitan emosi, tetapi bukan sinonim"]], [3.2, 3.2, 5.6], y=-.05, size=20, pad=.09, colors={(0, 1): OK, (1, 1): OK, (2, 1): OK, (3, 1): BAD}); self.row(*r[:3])
        self.say("Dan ini kegagalannya. Happy memberi scared. Kedua-duanya emosi, dan muncul dalam ayat yang serupa. Model yang belajar daripada jiran memang mudah keliru antara berkaitan dan sama makna.")
        self.row(r[3])
        self.say("Di laptop, satu carian mengambil 12.8 milisaat untuk Word2Vec, dan 77.4 milisaat untuk selector dengan cache. Jadi pada komputer biasa, model tenaga ini kira-kira enam kali lebih perlahan. Kelajuan pada chip belum diukur.")
        self.note("CPU i5-1335U, 149,459 calon: 12.8 ms lawan 77.4 ms (cache 808 MB). Chip: belum diukur.", NON, y=-3.05, size=19)
