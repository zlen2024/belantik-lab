from kit import *

W2E = ROOT.parent / "experiments/w2e"; rd = lambda p: json.loads((W2E / p).read_text(encoding="utf-8"))
G5, T5, ME, RD = rd("sgns_vocab5k_v1/graph.json"), rd("sgns_vocab5k_v1/test_result.json"), rd("meaning_v2/result.json"), rd("spin_read_v1/result.json")
CHAIN, GREY = "#0F7F5A", "#98A2B3"


def box(s, c, w=4.2, h=1.0, size=26):
    return VGroup(RoundedRectangle(width=w, height=h, corner_radius=.15, color=c, stroke_width=4).set_fill(BG, 1), T(s, size, INK, True))


class S11(Doc):
    def construct(self):
        self.say("Setakat ini modelnya kecil: 1,000 perkataan sahaja. Sekarang kami besarkan kepada 5,000 perkataan. Ia dilatih pada 12,000 artikel, dengan 48 dimensi. Grafnya ada 271 spin, dan setiap spin masih ada paling banyak 8 jiran.")
        self.title("Dari 1,000 ke 5,000 perkataan")
        q = VGroup(*[Square(.42, stroke_width=0).set_fill(BLUE_ if i == 0 else CHAIN, 1).move_to([-1.2 + i * .6, 1.2, 0]) for i in range(5)]); self.show(q[0], wd("1,000", BLUE_, 34).move_to([-3.4, 1.2, 0]), rt=.5); self.wait(self.left(.15)); self.play(LaggedStart(*[FadeIn(x, shift=RIGHT * .2) for x in q[1:]], lag_ratio=.3), run_time=1); self.show(wd("5,000", CHAIN, 34).move_to([3.0, 1.2, 0]), rt=.4); self.wait(self.left(.3)); self.wipe()
        P = {n["name"]: np.array(n["xy"], float) for n in G5["nodes"]}; assert (len(P), len(G5["edges"])) == (271, 414); A = np.array(list(P.values())); m = (A.max(0) + A.min(0)) / 2; p = {k: np.array([*((v - m) * .122), 0]) + [0, .1, 0] for k, v in P.items()}; hub = lambda e: {e["u"][0], e["v"][0]} <= {"y", "r"}
        E = VGroup(*[ln(p[e["u"]], p[e["v"]], CHAIN if hub(e) else LINE, 4 if hub(e) else 1.2) for e in G5["edges"]]); cl = dict(s=BLUE_, t=ORG, y=PUR, r=CHAIN); N = VGroup(*[Circle(radius=.075 if k[0] == "y" else .05, stroke_width=0).set_fill(cl.get(k[0], "#8A94A6"), 1).move_to(v) for k, v in p.items()])
        self.play(FadeIn(E), FadeIn(N), run_time=1.2); self.show(wd("271 spin, 414 sambungan", INK, 26).move_to([-4.2, 2.5, 0]), T("ideal Z1 grid, bukan run pada chip", 18, DIM).move_to([4.6, -3.5, 0]), rt=.5)
        self.say("Pada masa yang sama, kerja CPU semasa latihan dikurangkan. Dahulu CPU mendarab ralat dengan saiz langkah belajar. Sekarang ia cuma melihat setiap spin y lapan kali. Setiap kali y memberi jawapan yang salah, CPU tambah atau tolak kiraan spin.")
        self.wipe(); o = box("CPU: ralat × langkah", RED_, 5.2).move_to([0, 2.0, 0]); self.show(o, rt=.5); self.wait(self.left(.38)); c = Cross(o, stroke_color=RED_, stroke_width=7); self.play(Create(c), run_time=.5); r = [1, 1, 0, 1, 1, 1, 0, 1]
        ys = VGroup(*[node("y", PUR, .4, 26).move_to([-4.55 + 1.3 * i, .2, 0]) for i in range(8)]); self.play(LaggedStart(*[FadeIn(y) for y in ys], lag_ratio=.3), run_time=1.6); self.wait(self.left(.3)); self.play(LaggedStart(*[FadeIn(wd("betul" if k else "salah", GRN if k else RED_, 22).next_to(y, DOWN, buff=.15)) for y, k in zip(ys, r)], lag_ratio=.2), run_time=1)
        self.show(wd("salah: tambah atau tolak kiraan spin", RED_, 28).move_to([0, -1.6, 0]), wd("betul: tiada perubahan", GRN, 28).move_to([0, -2.3, 0]), T("contoh ilustrasi", 18, DIM).move_to([0, -3.1, 0]), rt=.6)
        self.say("Sekali lagi, syarat dikunci dahulu. Kemudian 300 artikel baharu dibuka sekali sahaja. Semua syarat lulus. Latihan daripada sampel spin mencapai 93% daripada versi formula.")
        g = T5["gains"]; assert round(100 * T5["results"]["V1"]["ratio"]) == 93 and all(T5["passed"].values())
        self.wipe(); self.wait(self.left(.4)); self.grow(*self.bars([("formula tepat", 100, GRN), ("sampel spin", 93, CHAIN)], 100, x=-2.6, y=1.4, w=6.2, h=.8, gap=.5, fmt="{:.0f}%", size=28), rt=1.5); self.show(wd("lulus", GRN, 38).move_to([0, -1.5, 0]), T("gain, D = 48, 3 seed, 300 artikel baharu", 20, DIM).move_to([0, -2.4, 0]), rt=.4)
        self.say("Rantai antara wheel juga jelas gunanya. Bila rantai diputuskan, gain jatuh kira-kira satu pertiga.")
        assert abs(1 - g["spin_K0"] / g["spin_K125"] - 1 / 3) < .03
        self.wipe(); b = self.bars([("dengan rantai", g["spin_K125"], CHAIN), ("tanpa rantai", g["spin_K0"], GREY)], .09, x=-2.4, y=1.3, w=5.8, h=.8, gap=.5, fmt="{:.3f}", size=28); self.grow(b[0], rt=.8); self.wait(self.left(.3)); self.grow(b[1], rt=.8); self.show(T("gain, sampel spin, 3 seed", 20, DIM).move_to([0, -1.7, 0]), rt=.4)
        self.say("Makna pun muncul. Kami banding dengan penilaian manusia ke atas 899 pasangan perkataan. Word2Vec mendapat 0.54, model spin 0.51, dan tanpa rantai cuma 0.37. Jadi model spin hampir menyamai Word2Vec, tetapi kalah sedikit.")
        u = ME["results"]["men_A"]["arms"]; v = [(k, u[a]["rho"], c) for k, a, c in (("Word2Vec", "w2v", BLUE_), ("spin, dengan rantai", "spin_K125", CHAIN), ("spin, tanpa rantai", "spin_K0", GREY))]; assert [round(x[1], 2) for x in v] == [.54, .51, .37]
        self.wipe(); self.wait(self.left(.32)); b = self.bars(v, .6, x=-1.8, y=1.7, w=5.6, h=.7, gap=.45, fmt="{:.2f}", size=27); self.grow(b[0], rt=.8); self.wait(self.left(.12)); self.grow(b[1], rt=.7); self.wait(self.left(.15)); self.grow(b[2], rt=.7); self.show(T("sepadan dengan penilaian manusia (MEN): 0 = tiada kaitan, 1 = sepadan penuh. 3 seed", 20, DIM).move_to([0, -2.0, 0]), rt=.4)
        self.say("Contohnya, jiran terdekat untuk red ialah white, green dan yellow. Itu bagus. Tetapi untuk money, ia memberi opportunity, unless dan should. Itu lemah. Word2Vec pun lemah untuk money.")
        nb = ME["neighbours"]; a, d = nb["red"]["spin_K125"][:3], nb["money"]["spin_K125"][:3]; assert (a, d) == (["white", "green", "yellow"], ["opportunity", "unless", "should"]), (a, d)
        self.wipe()
        for w, l, y, c, f in (("red", a, 1.2, GRN, .42), ("money", d, -1.0, RED_, .3)):
            self.show(wd(w, BLUE_, 42).move_to([-4.6, y, 0]), Arrow([-3.4, y, 0], [-2.2, y, 0], color=DIM, buff=0), *[wd(k, c, 32).move_to([-.6 + 2.8 * i, y, 0]) for i, k in enumerate(l)], rt=1.4, lag=.3); self.wait(self.left(f))
        self.show(T("3 jiran terdekat, model spin", 20, DIM).move_to([0, -2.6, 0]), rt=.3)


class S12(Doc):
    def construct(self):
        self.say("Masih ada satu masalah. Selepas latihan, CPU masih menggunakan formula untuk memberi skor kepada dua perkataan. Bolehkah spin memberi skor itu sendiri?")
        self.title("Spin memberi skor sendiri")
        w = VGroup(wd("river", BLUE_, 36).move_to([-4.6, .9, 0]), wd("bridge", ORG, 36).move_to([-4.6, -.9, 0])); self.show(*w, rt=.6); b = box("CPU: formula", INK, 3.6).move_to([0, 0, 0]); self.show(b, Arrow([-3.4, .8, 0], [-1.9, .2, 0], color=DIM, buff=0), Arrow([-3.4, -.8, 0], [-1.9, -.2, 0], color=DIM, buff=0), Arrow([1.9, 0, 0], [3.4, 0, 0], color=DIM, buff=0), wd("skor", INK, 34).move_to([4.4, 0, 0]), rt=1); self.wait(self.left(.6)); self.play(Transform(b, box("spin?", PUR, 3.6).move_to([0, 0, 0])), run_time=.6)
        self.say("Boleh, dan tempat setiap spin tidak berubah. Spin y dan rantai dimatikan. Perkataan pertama diletak pada s, perkataan kedua pada t. Kemudian s dan t disambung kepada dua spin pembantu, a dan b.")
        self.wipe(); s, t, a, d = [node(k, c, .5, 32).move_to(p) for k, c, p in (("s", BLUE_, [-2.6, 1.2, 0]), ("t", ORG, [2.6, 1.2, 0]), ("a", RED_, [-1.3, -1.2, 0]), ("b", GRN, [1.3, -1.2, 0]))]; y = node("y", PUR, .5, 32).move_to([0, 2.3, 0]); self.show(y, rt=.4); self.wait(self.left(.22)); self.play(y.animate.set_opacity(.18), run_time=.6); self.show(T("dimatikan", 20, DIM).next_to(y, RIGHT, buff=.2), rt=.3); self.wait(self.left(.12))
        self.show(s, wd("perkataan pertama", BLUE_, 24).next_to(s, LEFT, buff=.25), rt=.5); self.wait(self.left(.25)); self.show(t, wd("perkataan kedua", ORG, 24).next_to(t, RIGHT, buff=.25), rt=.5); self.wait(self.left(.35)); self.play(*[FadeIn(ln(u, v, INK, 5)) for u in (s, t) for v in (a, d)], FadeIn(a), FadeIn(d), run_time=.8); self.show(T("satu dimensi daripada 48. Spin pembetul c tidak dilukis.", 18, DIM).move_to([0, -2.8, 0]), rt=.3)
        self.say("Bila s dan t searah, kiraan a dan b tidak jauh beza. Bila arahnya berlawanan, a jauh mendahului b. Jadi skornya mudah: kiraan b, tolak kiraan a. CPU cuma membilang, tiada formula.")
        pr = lambda x: (1 + math.tanh(x)) / 2; sm = [(pr(k * 1.8 + .9), pr(k * 1.8 - .9)) for k in (1, -1)]; sa, sb = [100 * (sm[0][i] + sm[1][i]) / 2 for i in (0, 1)]; da, db = 100 * pr(.9), 100 * pr(-.9)
        self.wipe(); f = .3
        for x, h, u, v in ((-6.1, "s dan t searah", sa, sb), (.9, "s dan t berlawanan", da, db)):
            self.show(wd(h, INK, 28).move_to([x + 2.6, 2.1, 0]), rt=.3); self.grow(*self.bars([("a", u, RED_), ("b", v, GRN)], 100, x=x + .5, y=1.1, w=4.0, h=.6, gap=.3, fmt="{:.0f}", size=26), rt=.9); self.wait(self.left(f)); f = .3
        self.show(wd("skor = kiraan b − kiraan a", PUR, 38).move_to([0, -1.6, 0]), T("berapa kali spin menjadi +1 dalam 100, dikira tepat; searah = purata kes ++ dan −−", 18, DIM).move_to([0, -2.7, 0]), rt=.6)
        self.say("Kami uji pada 300 artikel lain yang baharu, dengan tiga seed. Skor daripada kiraan spin mencapai 97% daripada formula CPU. Dan bila semua coupling dimatikan, gainnya jatuh ke kosong.")
        assert round(100 * RD["R1"]["ratio"]) == 97 and abs(RD["control"]) < .001 and all(RD["passed"].values())
        self.wipe(); b = self.bars([("formula CPU", 100, INK), ("kiraan spin", 97, CHAIN), ("coupling dimatikan", 0, RED_)], 100, x=-2.0, y=1.7, w=6.0, h=.7, gap=.45, fmt="{:.0f}%", size=27); self.wait(self.left(.3)); self.grow(b[0], b[1], rt=1.3); self.wait(self.left(.45)); self.grow(b[2], rt=.5); self.show(T("gain, 1,024 sampel setiap pasangan, 5,000 perkataan, D = 48", 20, DIM).move_to([0, -2.0, 0]), rt=.4)
        self.say("Spin juga boleh mencari perkataan yang serupa. Mula-mula ia menapis 5,000 calon secara kasar. Kemudian 100 yang terbaik dibaca semula dengan lebih teliti. Daripada 10 jiran terdekat menurut formula, ia jumpa 6 hingga 7.")
        assert .6 < RD["R3"]["recall10"] < .7
        self.wipe(); st = [box(k, c, w, 1.0).move_to([0, y, 0]) for k, c, w, y in (("5,000 calon: bacaan kasar", BLUE_, 8.4, 2.1), ("100 terbaik: bacaan teliti", PUR, 6.2, .6))]; self.wait(self.left(.22)); self.show(st[0], rt=.5); self.wait(self.left(.28)); self.play(GrowArrow(Arrow(st[0].get_bottom(), st[1].get_top(), color=DIM, buff=.08)), FadeIn(st[1]), run_time=.6); self.wait(self.left(.4))
        ds = VGroup(*[Circle(.24, stroke_width=0).set_fill("#DDE2EA", 1).move_to([-3.15 + .7 * i, -1.1, 0]) for i in range(10)]); self.show(ds, rt=.5); self.play(*[ds[i].animate.set_fill(CHAIN, 1) for i in range(6)], ds[6].animate.set_fill(CHAIN, .4), run_time=.8); self.show(wd("6 hingga 7 daripada 10", CHAIN, 30).move_to([0, -1.9, 0]), T("50 perkataan carian, purata 3 seed: 6.5", 20, DIM).move_to([0, -2.6, 0]), rt=.4)
        self.say("Tetapi berhati-hati. Kalau CPU sendiri yang membilang spin itu, kerjanya lebih banyak daripada formula asal. Cara ini hanya menjimatkan kerja kalau chip mempunyai pembilang sendiri. Sama ada Z1 mempunyainya, kami belum tahu.")
        self.wipe(); p = [box("CPU yang membilang", RED_, 5.4).move_to([-3.3, 1.0, 0]), box("chip yang membilang", GRN, 5.4).move_to([3.3, 1.0, 0])]; self.wait(self.left(.15)); self.show(p[0], wd("kerja bertambah", RED_, 28).move_to([-3.3, -.1, 0]), rt=.6); self.wait(self.left(.4)); self.show(p[1], wd("kerja boleh berkurang", GRN, 28).move_to([3.3, -.1, 0]), rt=.6); self.wait(self.left(.5)); self.show(wd("Z1 ada pembilang? belum diketahui", PUR, 32).move_to([0, -1.8, 0]), rt=.5)


class S13(Doc):
    def construct(self):
        self.say("Jadi, adakah ia mengalahkan Word2Vec? Belum. Pada 5,000 perkataan, model spin mencapai 87% daripada gain Word2Vec. Kalau skornya pun dibaca daripada kiraan spin, ia mencapai 83%.")
        self.title("Apa yang terbukti, dan apa yang belum")
        x = [100 * T5["results"]["spin_over_w2v"]["ratio"], 100 * RD["spin_over_w2v"]["ratio"]]; assert [round(i) for i in x] == [87, 83]
        b = self.bars([("Word2Vec", 100, BLUE_), ("spin, skor formula", x[0], CHAIN), ("spin, skor kiraan", x[1], PUR)], 100, x=-1.8, y=1.8, w=5.9, h=.7, gap=.45, fmt="{:.0f}%", size=27); self.wait(self.left(.15)); self.grow(b[0], b[1], rt=1.3); self.wait(self.left(.5)); self.grow(b[2], rt=.7); self.show(T("gain berbanding Word2Vec, 3 seed. Dua ujian ini memakai artikel yang berlainan.", 20, DIM).move_to([0, -1.9, 0]), rt=.4)
        self.say("Tugasan ini juga sukar. Kalau diberi satu jiran sebenar dan satu perkataan rawak, Word2Vec sendiri memilih dengan betul lebih kurang 60 kali daripada 100. Teka rambang dapat 50.")
        assert round(100 * (T5["gains"]["w2v"] + .5)) == 60
        self.wipe(); ds = VGroup(*[Square(.3, stroke_width=0).set_fill("#DDE2EA", 1).move_to([-3.4 + (i % 20) * .36, 1.5 - (i // 20) * .36, 0]) for i in range(100)]); self.show(ds, rt=.6); self.wait(self.left(.35)); self.play(*[ds[i].animate.set_fill(BLUE_, 1) for i in range(60)], run_time=1.2); self.show(wd("Word2Vec: 60 betul daripada 100", BLUE_, 32).move_to([0, -.9, 0]), rt=.4); self.wait(self.left(.5)); self.show(wd("teka rambang: 50", DIM, 28).move_to([0, -1.7, 0]), rt=.4)
        self.say("CPU pun masih diperlukan. Ia memilih pasangan perkataan, menulis field, menukar program spin, dan mengemas kini embedding. Dan semua ini masih simulasi, belum dijalankan pada chip sebenar.")
        self.wipe(); it = VGroup(*[VGroup(wd("•", ORG, 34), T(k, 30)).arrange(RIGHT, buff=.4) for k in ("CPU memilih pasangan dan menulis field", "CPU menukar program spin", "CPU mengemas kini embedding", "simulasi, bukan chip")]).arrange(DOWN, buff=.55, aligned_edge=LEFT).move_to([0, 0, 0]); self.wait(self.left(.12))
        for q, f in zip(it, (.25, .2, .25, .1)): self.show(q, rt=.5); self.wait(self.left(f, 7))
        self.say("Jadi apa yang kami dapat? Embedding boleh dilatih dari nombor rawak, dengan gradient daripada sampel spin sahaja. Cara itu sudah membesar sampai 5,000 perkataan. Dan spin boleh memberi skor serta mencari perkataan serupa, melalui kiraan sahaja.")
        self.wipe(); k = VGroup(wd("gradient daripada sampel spin sahaja", BLUE_, 34), wd("membesar sampai 5,000 perkataan", CHAIN, 34), wd("skor dan carian melalui kiraan spin", PUR, 34)).arrange(DOWN, buff=.7).move_to([0, .1, 0]); self.wait(self.left(.2))
        for q in k: self.show(q, rt=.6); self.wait(self.left(.33, 5))
