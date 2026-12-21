from kit import *


class S0101(Doc):
    chap = "Bab 1 · Idea asal"

    def construct(self):
        self.head("Satu perkataan, dua kawasan makna", tier="illus")
        self.say("Cuba fikir perkataan Inggeris bank. Ia boleh bermaksud tebing sungai. Ia juga boleh bermaksud tempat simpan duit.")
        b = word("bank", GOLD, 40); r = word("river", CLS, 30).move_to([-4.3, 1, 0]); m = word("money", OK, 30).move_to([4.3, 1, 0])
        bn = word("banana", NON, 22).move_to([5.4, -2.2, 0])
        self.show(b); self.show(r, m); self.play(Create(edge(b, r, CLS)), Create(edge(b, m, OK)), FadeIn(bn), run_time=.7)
        self.say("Soalan kami mudah disebut, tapi susah dijawab. Bolehkah komputer menjumpai makna melalui tenaga?")
        l = curve(lambda z: .08 * (z * z - 4) ** 2, (-2.9, 2.9), 0, -2.9, 1.4, 1.1, GOLD)
        self.play(Create(l), run_time=1.2)
        d = Dot([-2.8, -2.75, 0], color=INK, radius=.12); self.play(FadeIn(d)); self.play(d.animate.move_to([2.8, -2.75, 0]), run_time=1.2, path_arc=-1.2)
        self.say("Dokumentari ini menceritakan perjalanan projek Word Energy: idea, eksperimen, kegagalan, pembaikan, dan keputusan terkini.")
        self.head("Nombor yang kita akan fahami", "W2E_WORD2VEC300_SCALE.md · W2E_E1_RANK_RESULT.md · W2E_WIKILEX_RESULT.md", "classical")
        bs = self.bars([("Word2Vec 300 tempatan", .18157, CLS), ("Word Energy E1-R", .19124, GOLD), ("Word Energy Wikilex V1", .20079, OK)], .24, y=1.6, h=.6, gap=.5, fmt="{:.5f}", size=24)
        self.say("Di hujung cerita ada beberapa nombor. Word2Vec yang kami latih sendiri mendapat 0.182.")
        self.grow(bs[0])
        self.say("Model tenaga kami mendapat 0.191, dan run paling baharu 0.201. Nampak macam menang, tetapi cerita sebenarnya lebih berhati-hati.")
        self.grow(bs[1], bs[2])
        self.say("Semua nombor ini diukur pada panel pembangunan yang sama, yang sudah dipakai berulang kali. Kami akan terangkan kenapa itu penting.")
        self.note("Metrik: MRR@10 · 60 anchor WordNet · panel dev yang digunakan semula · bukan ujian bebas", y=-2.6)


class S0102(Doc):
    chap = "Bab 1 · Motivasi"

    def construct(self):
        self.head("Kenapa projek ini bermula?", "WORD_ENERGY_RESEARCH_VIDEO_STORYLINE.md · arXiv:1310.4546")
        self.say("Komputer AI hari ini banyak bekerja dengan senarai nombor. Dalam Word2Vec, setiap perkataan diwakili oleh satu vector, iaitu satu senarai nombor.")
        rng = np.random.default_rng(3)

        def vec(name, y, c):
            vals = rng.normal(0, .3, 10)
            cells = VGroup(*[VGroup(Square(.62, color=c, stroke_width=1.4).set_fill(c, min(.8, abs(v) * 1.5)), T(f"{v:+.1f}".replace("-", "−"), 15)) for v in vals]).arrange(RIGHT, buff=.05)
            return VGroup(T(name, 24, INK, True), cells, T("… 300", 20, DIM)).arrange(RIGHT, buff=.35).move_to([0, y, 0])
        a, b = vec("king", 1.8, CLS), vec("queen", .6, OK)
        b.shift(RIGHT * (a[1].get_left()[0] - b[1].get_left()[0]))
        self.show(a, b, lag=.4, rt=1.2)
        self.say("Model kami guna 300 dimensi. Maksudnya 300 nombor dalam satu vector. Bukan 300 vector untuk satu perkataan.")
        br = Brace(a[1], UP, color=GOLD); self.play(GrowFromCenter(br), FadeIn(T("satu vector = banyak nombor (nilai contoh)", 20, GOLD).next_to(br, UP, buff=.1)), run_time=.7)
        self.say("Untuk membandingkan dua perkataan, kita darab nombor yang sepadan, kemudian jumlahkan. Itu dipanggil dot product.")
        dots = VGroup(*[Line(x.get_bottom(), y.get_top(), color=GOLD, stroke_width=3) for x, y in zip(a[1], b[1])])
        f = M(r"u\cdot v=\sum_i u_i v_i", 46).move_to([0, -.75, 0])
        self.play(LaggedStart(*[Create(d) for d in dots], lag_ratio=.08), run_time=1); self.play(Write(f))
        self.say("Bila dibuat serentak untuk ribuan perkataan, ia menjadi matrix multiplication. CPU dan GPU memang bagus buat kerja ini.")
        gp = VGroup(*[Square(.3, color=CLS, stroke_width=1).set_fill(CLS, .25) for _ in range(40)]).arrange_in_grid(4, 10, buff=.06).move_to([0, -2.4, 0])
        self.play(FadeIn(gp)); self.play(LaggedStart(*[q.animate.set_fill(GOLD, .8) for q in gp], lag_ratio=.02), run_time=1.2)
        self.say("Tetapi ada jenis komputer lain yang sedang dibina: komputer probabilistic, atau thermodynamic. Unit asasnya ialah p-bit, satu bit yang berubah-ubah secara rawak.")
        self.head("Hardware probabilistic berfikir dengan cara lain", "Z1_CLAIMS_CHECK.md", "chip")
        g = VGroup(*[spin(1 if rng.random() > .5 else -1, .22) for _ in range(24)]).arrange_in_grid(4, 6, buff=.5).move_to([-3.3, .9, 0])
        es = VGroup(*[edge(g[i], g[i + 1], CHIP) for i in range(24) if i % 6 < 5], *[edge(g[i], g[i + 6], CHIP) for i in range(18)])
        self.play(FadeIn(es), FadeIn(g), run_time=.7)
        for _ in range(4):
            i = rng.choice(24, 7, replace=False)
            self.play(*[Transform(g[j], spin(rng.choice([-1, 1]), .22).move_to(g[j])) for j in i], run_time=.4)
        self.say("Setiap p-bit hanya bersambung dengan beberapa jiran. Graf yang sambungannya sedikit dipanggil sparse. Matrix yang semuanya bersambung dipanggil dense.")
        n1 = VGroup(*[Dot([4.2 + 1.6 * math.cos(t), .9 + 1.6 * math.sin(t), 0], color=CLS, radius=.1) for t in np.linspace(0, TAU, 13)[:-1]])
        d1 = VGroup(*[Line(n1[i].get_center(), n1[j].get_center(), color=CLS, stroke_width=1.4, stroke_opacity=.6) for i in range(12) for j in range(i)])
        self.play(FadeIn(n1), Create(d1), run_time=1)
        self.show(T("sparse", 26, CHIP, True).move_to([-3.3, -1.5, 0]), T("dense", 26, CLS, True).move_to([4.2, -1.5, 0]))
        self.say("Kalau kita paksa model dense masuk ke graf sparse, mungkin perlu sambungan tambahan, ruang tambahan dan komunikasi tambahan. Berapa kosnya pada chip sebenar, kami belum ukur.")
        self.play(*[FadeOut(x) for x in d1[::2]], run_time=.8)
        self.note("Buang sambungan sesuka hati = tingkah laku model boleh berubah", BAD, y=-2.6)
        self.say("Jadi timbul soalan penyelidikan. Daripada memaksa vector masuk ke chip, bolehkah perkataan itu sendiri diwakili sebagai tenaga?")
        self.note("Soalan projek: bolehkah representasi perkataan dibina terus daripada energy, spin dan coupling?", GOLD, y=-2.6)


class S0103(Doc):
    chap = "Bab 1 · Energy landscape"

    def construct(self):
        self.head("Tenaga sebagai bentuk lembah", "report/GLOSSARY.md · idea reka bentuk pemilik projek", "illus")
        self.say("Mula dengan spring. Tenaga spring paling rendah pada kedudukan rehat. Makin jauh ditarik, makin tinggi tenaganya.")
        f = M(r"E(x)=\tfrac12 k(x-x_0)^2+C", 44).move_to([0, 2.5, 0])
        ax = Line([-5, -2.2, 0], [5, -2.2, 0], color=LINE)
        c1 = curve(lambda z: .25 * z * z, (-3.6, 3.6), 0, -2, 1.1, 1, CLS)
        ball = Dot([2.6 * 1.1, -2 + .25 * 2.6 ** 2 + .12, 0], radius=.14, color=GOLD)
        self.play(Write(f), Create(ax), Create(c1), run_time=1); self.play(FadeIn(ball))
        tr = ValueTracker(2.6); ball.add_updater(lambda m: m.move_to([1.1 * tr.get_value(), -2 + .25 * tr.get_value() ** 2 + .13, 0]))
        for v in (-1.8, 1.1, -.5, 0): self.play(tr.animate.set_value(v), run_time=.5)
        ball.clear_updaters()
        self.say("k ialah kekakuan. Bila k naik, lembah jadi lebih curam. Tapi ia tetap satu mangkuk dengan satu dasar.")
        self.play(Transform(c1, curve(lambda z: .8 * z * z, (-2.05, 2.05), 0, -2, 1.1, 1, BAD)), run_time=1)
        self.say("Perkataan bank perlukan sekurang-kurangnya dua dasar. Untuk itu, bentuk fungsi dan interaksi antara bahagian mesti lebih kaya.")
        self.play(FadeOut(ball), FadeOut(f), Transform(c1, curve(lambda z: .12 * (z * z - 4) ** 2, (-2.95, 2.95), 0, -2, 1.5, 1, GOLD)), run_time=1.2)
        self.say("Ini contoh mainan yang kami lukis sendiri. Bank ada dua lembah. River ada satu lembah di kiri, money satu lembah di kanan.")
        self.head("Keserasian = kawasan rendah yang bertindih", "fungsi hand-chosen, bukan checkpoint", "illus")
        ax = Line([-6, -2.4, 0], [6, -2.4, 0], color=LINE); self.add(ax)
        bk = curve(lambda z: .16 * (z * z - 4) ** 2, (-2.8, 2.8), 0, -2.3, 1.7, 1, GOLD)
        rv = curve(lambda z: .65 * (z + 2) ** 2, (-3.9, -.1), 0, -2.3, 1.7, 1, CLS); mn = curve(lambda z: .65 * (z - 2) ** 2, (.1, 3.9), 0, -2.3, 1.7, 1, OK)
        L = VGroup(T("bank", 22, GOLD, True).move_to([0, .6, 0]), T("river", 22, CLS, True).move_to([-6.1, .5, 0]), T("money", 22, OK, True).move_to([6.1, .5, 0]))
        self.play(Create(bk), FadeIn(L[0])); self.play(Create(rv), Create(mn), FadeIn(L[1:]), run_time=.9)
        self.say("Bila kita tambah tenaga dua perkataan dan cari titik paling rendah, bank dengan river memberi sifar. Bank dengan money juga sifar. Tetapi river dengan money memberi 8.")
        t = VGroup(*[VGroup(T(a, 22, INK, True), T(b, 26, c, True)).arrange(RIGHT, buff=.3) for a, b, c in [("bank + river", "0", OK), ("bank + money", "0", OK), ("river + money", "8", BAD)]]).arrange(RIGHT, buff=1).move_to([0, 2.5, 0])
        self.show(*t, lag=.4, rt=1.2); self.show(M(r"\min_z\,[U_a(z)+U_b(z)]", 32, DIM).move_to([0, 1.75, 0]))
        self.say("Tenaga rendah bermaksud serasi. Satu perkataan boleh serasi dengan dua jiran yang sebenarnya tidak serasi antara satu sama lain.")
        a = VGroup(Arrow([-3.4, -1, 0], [-3.4, -2.2, 0], color=CLS, buff=0), Arrow([3.4, -1, 0], [3.4, -2.2, 0], color=OK, buff=0)); self.play(*[GrowArrow(x) for x in a])
        self.say("Lembah dalam contoh ini dipilih dengan tangan. Hipotesis kami ialah model boleh belajar lembah sendiri daripada teks. Itulah Energy-Based Model, atau EBM.")
        self.note("EBM: latih supaya pasangan yang sesuai bertenaga rendah, yang tidak sesuai bertenaga tinggi", GOLD, y=-3.05)
        self.say("Sepanjang video, warna memberi petunjuk. Biru ialah pengiraan klasik. Ungu ialah simulator THRML. Jingga berkaitan chip Z1. Kelabu bermaksud belum diuji.")
        self.head("Cara membaca video ini")
        rows = VGroup(*[VGroup(pill(*TIERS[k], size=20), P(s, 8.4, 21)) for k, s in
              [("classical", "Formula dikira tepat pada CPU atau GPU biasa. Ini rujukan."), ("thrml", "Sampling spin disimulasikan oleh THRML, masih pada komputer biasa."),
               ("chip", "Susunan graf untuk chip Z1. Tiada run fizikal pernah dibuat."), ("none", "Soalan yang masih terbuka.")]])
        for i, r in enumerate(rows):
            r[0].move_to([-6.6, 2.3 - i * .95, 0], aligned_edge=LEFT); r[1].move_to([-2.2, 2.3 - i * .95, 0], aligned_edge=LEFT)
        self.show(*rows, lag=.35, rt=1.8)
        self.say("Kami juga pisahkan tiga jenis kenyataan. Ukur ialah angka daripada rekod. Lean ialah bukti matematik. Inferens ialah tafsiran kami.")
        p = VGroup(VGroup(pill("UKUR", CLS, 20, CLS), T("angka dalam rekod", 20)).arrange(RIGHT), VGroup(pill("LEAN", OK, 20, OK), T("pernyataan matematik dibukti", 20)).arrange(RIGHT), VGroup(pill("INFERENS", GOLD, 20, GOLD), T("tafsiran", 20)).arrange(RIGHT)).arrange(RIGHT, buff=.6).move_to([0, -2.2, 0])
        self.show(*p, lag=.3, rt=1.2)
