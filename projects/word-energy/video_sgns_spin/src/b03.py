from kit import *

CH = json.loads((ROOT.parent / "experiments/w2e/sgns_chain_v1/graph.json").read_text(encoding="utf-8"))
R1 = json.loads((ROOT.parent / "experiments/w2e/sgns_scale_v1/test_result.json").read_text(encoding="utf-8"))
R2 = json.loads((ROOT.parent / "experiments/w2e/sgns_chain_v1/test_result.json").read_text(encoding="utf-8"))
G = {k: v["gain"] for k, v in R2["arms"].items()}
CHAIN = "#0F7F5A"
MEANF = json.loads((ROOT.parent / "experiments/w2e/meaning_v1/result.json").read_text(encoding="utf-8")); MEAN = MEANF["results"]
READ = json.loads((ROOT.parent / "experiments/w2e/meaning_v1/diag_readout.json").read_text(encoding="utf-8"))


def hubs(n, x0, dx, y, r=.36):
    return VGroup(*[node("y", PUR, r, 25).move_to([x0 + dx * i, y, 0]) for i in range(n)])


class S08(Doc):
    def construct(self):
        self.say("Latihan penuh pertama daripada sampel spin mencapai 89% daripada versi formula. Tetapi syarat kami ialah 90%, dan syarat itu ditetapkan sebelum melihat keputusan. Jadi ia gagal, dan kami tidak ubah syaratnya.")
        self.title("Dari 89% ke lulus")
        b = self.bars([("formula tepat", 100, GRN), ("sampel, cubaan 1", 89, ORG)], 100, x=-2.6, y=1.4, w=6.2, h=.8, gap=.5, fmt="{:.0f}%", size=28); self.grow(*b, rt=1.6); self.wait(self.left(.3))
        x = -2.6 + 6.2 * .9; self.play(Create(DashedLine([x, 2.1, 0], [x, -.6, 0], color=RED_, stroke_width=4)), FadeIn(wd("syarat: 90%", RED_, 24).move_to([x, 2.45, 0])), run_time=.6); self.wait(self.left(.45)); self.show(wd("gagal", RED_, 36).move_to([0, -1.7, 0]), T("D = 8, 1 seed, data pembangunan", 20, DIM).move_to([0, -2.5, 0]), rt=.4)
        self.say("Kami beri masalah ini kepada lima pembantu AI serentak. Dua daripadanya jumpa jalan yang sama. Bila y sudah dikunci, s dan t boleh terus guna sambungan yang memang ada. Tiada perantara langsung, jadi spin lebih cepat bertukar keadaan.")
        self.wipe(); s, t, a, c = node("s", BLUE_, .45, 30).move_to([-3, 1, 0]), node("t", ORG, .45, 30).move_to([3, 1, 0]), node("a", DIM, .4, 26).move_to([0, 1, 0]), T("dahulu: s – a – t, melalui perantara", 24, DIM).move_to([0, 2.2, 0]); L = VGroup(ln(s, a, LINE, 6), ln(a, t, LINE, 6)); self.show(L, s, t, a, c, rt=.8); self.wait(self.left(.45))
        s2, t2 = [node(k, q, .45, 30).move_to(p) for k, q, p in (("s", BLUE_, [-4.6, -1.4, 0]), ("t", ORG, [-1.8, -1.4, 0]))]; s3, t3 = [node(k, q, .45, 30).move_to(p) for k, q, p in (("s", BLUE_, [1.8, -1.4, 0]), ("t", ORG, [4.6, -1.4, 0]))]
        self.play(FadeIn(VGroup(ln(s2, t2, GRN, 8), ln(s3, t3, GRN, 8))), *[FadeIn(q) for q in (s2, t2, s3, t3)], run_time=.8); self.show(wd("sekarang: terus, dan dapat dua salinan serentak", GRN, 28).move_to([0, -2.6, 0]), rt=.5)
        self.say("Dengan itu, dan dengan lebih banyak sampel, noise turun kepada satu pertiga saiz isyarat. Asalnya 2.3 kali.")
        self.wipe(); b = self.bars([("asal", 2.3, RED_), ("cubaan 1", .62, ORG), ("sekarang", .33, GRN)], 2.3, x=-3, y=1.7, w=6.5, h=.7, gap=.45, fmt="{:.2f}×", size=28); self.grow(*b, rt=1.6); self.show(T("noise ÷ isyarat bagi gradient, D = 8", 20, DIM).move_to([0, -1.8, 0]), rt=.4)
        self.say("Kemudian semua syarat dikunci, dan ujian dibuka sekali sahaja, pada 200 artikel yang tidak pernah dipakai untuk melatih atau memilih model. Setiap model dilatih tiga kali dengan nombor permulaan berbeza. Permulaan rawak itu dipanggil seed.")
        self.wipe(); st = VGroup(*[VGroup(RoundedRectangle(width=3.6, height=1.5, corner_radius=.15, color=q, stroke_width=4), T(k, 26, INK, True)) for k, q in (("kunci syarat", PUR), ("200 artikel baharu", BLUE_), ("uji sekali", GRN))]).arrange(RIGHT, buff=.9).move_to([0, .6, 0])
        for i, q in enumerate(st): self.play(FadeIn(q, shift=RIGHT * .2), *([GrowArrow(Arrow(st[i - 1].get_right(), q.get_left(), color=DIM, buff=.1))] if i else []), run_time=.6); self.wait(self.left(.15, 2))
        self.wait(self.left(.35)); self.show(wd("3 seed = 3 permulaan rawak", INK, 30).move_to([0, -1.6, 0]), rt=.5)
        self.say("Kali ini ia lulus. Latihan daripada sampel spin mencapai 98 hingga 99% daripada versi formula, sampai 64 dimensi.")
        self.wipe(); v = [("D = 8", R1["G7"]["ratio"]), ("D = 32", R1["G8"]["D32"]["ratio"]), ("D = 64", R1["G8"]["D64"]["ratio"])]; b = self.bars([(k, 100 * q, GRN) for k, q in v], 100, x=-3.2, y=1.6, w=6.8, h=.7, gap=.45, fmt="{:.0f}%", size=28); self.grow(*b, rt=1.6); self.show(wd("lulus", GRN, 38).move_to([5.6, 2.5, 0]), T("gain sampel ÷ gain formula, 3 seed, artikel baharu", 20, DIM).move_to([0, -1.9, 0]), rt=.4)


class S09(Doc):
    def construct(self):
        self.say("Tetapi satu syarat gagal. Bila rantai antara wheel diputuskan, keputusannya hampir tidak berubah. Rupa-rupanya CPU yang buat kerja berkongsi itu, sebab ia mempurata jawapan semua y.")
        self.title("Rantai yang betul-betul bekerja")
        ys = hubs(6, -4.5, 1.8, 1.5); ch = VGroup(*[ln(ys[i], ys[i + 1], CHAIN, 6) for i in range(5)]); self.play(FadeIn(ch), FadeIn(ys), run_time=.7); self.wait(self.left(.18)); self.play(*[q.animate.set_opacity(.15) for q in ch], run_time=.5); self.wait(self.left(.35))
        cp = VGroup(RoundedRectangle(width=5.6, height=1.1, corner_radius=.15, color=INK), wd("CPU: purata semua y", INK, 28)).move_to([0, -1.5, 0]); ar = VGroup(*[Arrow(q.get_bottom(), [q.get_x() * .5, -.95, 0], color=DIM, buff=.08, stroke_width=3) for q in ys]); self.play(FadeIn(cp), *[GrowArrow(q) for q in ar], run_time=1)
        self.say("Jadi kami buat versi kedua. Semasa latihan, CPU tidak lagi mempurata. Setiap wheel belajar daripada ralat y miliknya sendiri, dan rantai dikuatkan dua kali ganda. Kalau wheel mahu berkongsi maklumat, ia mesti melalui spin.")
        x = Cross(cp, stroke_color=RED_, stroke_width=7); self.play(Create(x), run_time=.6); self.wait(self.left(.25)); self.play(FadeOut(x), FadeOut(cp), FadeOut(ar), run_time=.4); self.show(*[T("ralat sendiri", 18, PUR, True).move_to([q.get_x(), .8, 0]) for q in ys], rt=.8); self.wait(self.left(.35))
        self.play(*[q.animate.set_opacity(1).set_stroke(width=12) for q in ch], run_time=.7); d = Dot(color=GOLD_, radius=.13).move_to(ys[0]); self.play(FadeIn(d), run_time=.2); self.play(d.animate.move_to(ys[5]), run_time=1.6); self.play(FadeOut(d), run_time=.2); self.show(wd("berkongsi melalui spin sahaja", CHAIN, 32).move_to([0, -1.2, 0]), rt=.5)
        self.say("Ini grafnya untuk 24 dimensi: 8 wheel, 135 spin, dan setiap spin ada paling banyak 8 jiran.")
        self.wipe(); P = {n["name"]: np.array(n["xy"], float) for n in CH["nodes"]}; A = np.array(list(P.values())); mid = (A.max(0) + A.min(0)) / 2; q = {k: np.array([*((v - mid) * .235), 0]) + [0, .15, 0] for k, v in P.items()}; assert (len(P), len(CH["edges"])) == (135, 206)
        rl = {n["name"]: n["role"] for n in CH["nodes"]}; cl = lambda k: BLUE_ if k[0] == "s" else ORG if k[0] == "t" else PUR if k[0] == "y" else CHAIN if k[0] == "r" else "#8A94A6"
        E = VGroup(*[ln(q[e["u"]], q[e["v"]], CHAIN if {e["u"][0], e["v"][0]} <= {"y", "r"} else LINE, 4 if {e["u"][0], e["v"][0]} <= {"y", "r"} else 1.5) for e in CH["edges"]]); N = VGroup(*[Circle(radius=.11 if k[0] == "y" else .08, stroke_width=0).set_fill(cl(k), 1).move_to(v) for k, v in q.items()])
        self.play(LaggedStart(*[FadeIn(m, scale=.3) for m in N], lag_ratio=.01), FadeIn(E), run_time=1.8); lg = VGroup(*[VGroup(Circle(radius=.1, stroke_width=0).set_fill(c, 1), T(k, 18)).arrange(RIGHT, buff=.12) for c, k in ((BLUE_, "s"), (ORG, "t"), (PUR, "y"), ("#8A94A6", "pembantu"), (CHAIN, "rantai"))]).arrange(DOWN, buff=.16, aligned_edge=LEFT).move_to([5.8, -2.4, 0]); self.show(lg, T("ideal Z1 grid, bukan run pada chip", 18, DIM).move_to([-4.6, -3.5, 0]), rt=.5)
        self.say("Kami uji pada 200 artikel lain yang baharu. Kali ini rantai memang membantu. Gain naik 17% pada 24 dimensi, dan 22% pada 48 dimensi.")
        self.wipe(); b = self.bars([(f"D = {D}, {n}", G[f"sampled_K{k}_D{D}"], c) for D in (24, 48) for n, k, c in (("tanpa rantai", "0.0", "#98A2B3"), ("dengan rantai", "1.0", CHAIN))], .06, x=-1.8, y=2, w=5.6, h=.6, gap=.35, fmt="{:.4f}", size=25)
        self.grow(b[0], b[2], rt=1); self.wait(self.left(.45)); up = [f"+{100 * (G[f'sampled_K1.0_D{D}'] / G[f'sampled_K0.0_D{D}'] - 1):.0f}%" for D in (24, 48)]; assert up == ["+17%", "+22%"], up
        self.grow(b[1], b[3], rt=1); self.show(wd(up[0], CHAIN, 32).move_to([6.0, b[1][1].get_y(), 0]), wd(up[1], CHAIN, 32).move_to([6.0, b[3][1].get_y(), 0]), T("gain, dilatih daripada sampel spin, 3 seed", 20, DIM).move_to([0, -2.2, 0]), rt=.5)
        self.say("Critic buat satu ujian lagi. Maklumat daripada wheel jiran dikocok semasa latihan. Gainnya terus jatuh, sama rendah seperti tiada rantai. Jadi maklumat yang lalu dalam rantai itu memang digunakan.")
        self.wipe(); b = self.bars([("rantai biasa", .0589, CHAIN), ("maklumat jiran dikocok", .0465, RED_), ("tanpa rantai", .0486, "#98A2B3")], .06, x=-1.4, y=1.7, w=5.4, h=.7, gap=.45, fmt="{:.4f}", size=26); self.grow(b[0], rt=.7); self.wait(self.left(.3)); self.grow(b[1], rt=.9); self.wait(self.left(.25)); self.grow(b[2], rt=.7); self.show(T("gain, gradient formula, D = 24, 3 seed, data pembangunan", 20, DIM).move_to([0, -2.0, 0]), rt=.4)


class S10(Doc):
    def construct(self):
        self.say("Sekarang soalan yang lebih menarik. Adakah embedding ini faham makna? Idea ujiannya mudah: dua perkataan yang digunakan dengan cara yang serupa, patut mempunyai embedding yang serupa.")
        self.title("Adakah makna muncul?")
        rows = VGroup(*[VGroup(wd(w, c, 34).move_to([-4.6, y, 0]), T(q, 28, DIM).move_to([1.4, y, 0])) for w, q, c, y in (("song", "the band played a ___", BLUE_, 1.4), ("music", "the band played ___", BLUE_, .4), ("river", "a bridge across the ___", ORG, -1.0))])
        for r in rows: self.show(r, rt=.6); self.wait(self.left(.14, 2))
        self.wait(self.left(.4)); br = SurroundingRectangle(VGroup(rows[0], rows[1]), color=GRN, buff=.2); self.play(Create(br), run_time=.6); self.show(wd("jiran serupa, jadi embedding patut serupa", GRN, 28).move_to([0, -2.3, 0]), T("ayat contoh sahaja", 18, DIM).move_to([0, -3.0, 0]), rt=.5)
        self.say("Kami banding hampir 500,000 pasangan perkataan dengan cara ia digunakan dalam 1,550 artikel lain. Skor kosong bermaksud tiada kaitan langsung. Skor satu bermaksud susunannya sepadan penuh.")
        self.wipe(); ax = Line([-5, 0, 0], [5, 0, 0], color=INK, stroke_width=4); self.wait(self.left(.4)); self.play(Create(ax), run_time=.5); self.show(*[VGroup(Line([x, -.15, 0], [x, .15, 0], color=INK, stroke_width=4), wd(a, INK, 36).move_to([x, .65, 0]), T(q, 24, DIM).move_to([x, -.65, 0])) for x, a, q in ((-5, "0", "tiada kaitan"), (5, "1", "sepadan penuh"))], rt=.8)
        self.say("Model daripada sampel spin mendapat 0.47. Kalau rantai diputuskan, ia turun ke 0.40. Dan kalau coupling dimatikan, skornya jatuh ke kosong. Jadi makna itu memang datang daripada latihan melalui spin.")
        u = MEAN["usage"]["arms"]; v = [("sampel, dengan rantai", u["sampled_K1.0_D48"]["rho"], CHAIN), ("sampel, tanpa rantai", u["sampled_K0.0_D48"]["rho"], "#98A2B3"), ("coupling dimatikan", u["J0_D24"]["rho"], RED_)]; assert [round(q[1], 2) for q in v] == [.47, .40, 0]
        self.wipe(); b = self.bars(v, .5, x=-1.4, y=1.7, w=5.4, h=.7, gap=.45, fmt="{:.2f}", size=26); self.grow(b[0], rt=.8); self.wait(self.left(.2)); self.grow(b[1], rt=.8); self.wait(self.left(.25)); self.grow(b[2], rt=.6); self.show(T("persamaan penggunaan, 3 seed. D = 48, kecuali coupling dimatikan: D = 24", 20, DIM).move_to([0, -2.0, 0]), rt=.4)
        self.say("Word2Vec mendapat 0.37 pada ujian yang sama. Nampak macam kami menang. Tetapi kami curiga, lalu kami cuba cara lain untuk membaca vektornya. Dengan cara itu, kedua-duanya seri. Jadi yang jujur ialah: setanding, bukan menang.")
        self.wipe(); W = u["w2v_K1.0_D48"]["rho"]; r = READ["sampled|48|1.0|0.28"]["sum-c0"][0], READ["w2v|48|1.0|0.14"]["sum-c0"][0]; assert round(W, 2) == .37 and abs(r[0] - r[1]) < .005
        b1 = self.bars([("spin", v[0][1], CHAIN), ("Word2Vec", W, BLUE_)], .5, x=-3.6, y=2.0, w=5.4, h=.55, gap=.25, fmt="{:.2f}", size=26); b2 = self.bars([("spin", r[0], CHAIN), ("Word2Vec", r[1], BLUE_)], .5, x=-3.6, y=-.4, w=5.4, h=.55, gap=.25, fmt="{:.2f}", size=26)
        self.grow(*b1, rt=1.2); self.show(T("cara 1: ditetapkan sebelum ujian", 22, DIM).move_to([4.6, 1.6, 0]), rt=.3); self.wait(self.left(.5)); self.grow(*b2, rt=1.0); self.show(T("cara 2: dicuba selepas ujian", 22, DIM).move_to([4.6, -.8, 0]), rt=.3); self.wait(self.left(.45)); self.show(wd("setanding, bukan menang", PUR, 34).move_to([0, -2.6, 0]), rt=.5)
        self.say("Ini pun persamaan penggunaan, bukan sinonim yang tepat. Contohnya, untuk perkataan team, jiran terdekatnya ialah coach, win dan match, tetapi juga their.")
        nb = [w for w in MEANF["neighbours"]["team"]["sampled_K1.0_D48"]]; assert nb == ["coach", "somerset", "win", "their", "match"], nb
        self.wipe(); c = wd("team", BLUE_, 44).move_to([0, 0, 0]); self.show(c, rt=.5); self.wait(self.left(.35)); P = [(-4.2, 1.5), (-4.2, -1.5), (4.2, 1.6), (4.6, 0), (4.2, -1.6)]; N = [wd(w, RED_ if w in ("their", "somerset") else GRN, 34).move_to([x, y, 0]) for w, (x, y) in zip([nb[0], nb[1], nb[2], nb[3], nb[4]], P)]
        self.play(LaggedStart(*[AnimationGroup(FadeIn(n), Create(Line(c.get_center() + (n.get_center() - c.get_center()) * .3, c.get_center() + (n.get_center() - c.get_center()) * .68, color=LINE, stroke_width=4))) for n in N], lag_ratio=.35), run_time=2.2); self.show(T("5 jiran terdekat, sampel spin, D = 48, seed 0", 20, DIM).move_to([0, -3.0, 0]), rt=.3)


class S11(Doc):
    def construct(self):
        self.say("Adakah ia mengalahkan Word2Vec? Belum. Versi rantai kuat mencapai 90 hingga 93% daripada gain Word2Vec. Versi pertama, yang dibantu CPU, mencapai 94 hingga 99%.")
        self.title("Apa yang terbukti, dan apa yang belum")
        self.grow(*self.bars([("Word2Vec", 100, BLUE_), ("rantai kuat, D = 24", 90, CHAIN), ("rantai kuat, D = 48", 93, CHAIN), ("dibantu CPU, D = 8", 94, PUR), ("dibantu CPU, D = 64", 99, PUR)], 100, x=-1.6, y=2.2, w=5.8, h=.55, gap=.32, fmt="{:.0f}%", size=25), rt=2.6); self.show(T("gain berbanding Word2Vec. Dua versi diuji pada artikel yang berlainan.", 20, DIM).move_to([0, -2.6, 0]), rt=.4)
        self.say("Tugasan ini juga sukar pada data sekecil ini. Kalau diberi satu jiran sebenar dan satu perkataan rawak, Word2Vec sendiri memilih dengan betul lebih kurang 56 kali daripada 100. Teka rambang dapat 50.")
        self.wipe(); ds = VGroup(*[Square(.3, stroke_width=0).set_fill("#DDE2EA", 1).move_to([-3.4 + (i % 20) * .36, 1.5 - (i // 20) * .36, 0]) for i in range(100)]); self.show(ds, rt=.6); self.wait(self.left(.35)); self.play(*[ds[i].animate.set_fill(BLUE_, 1) for i in range(56)], run_time=1.2); self.show(wd("Word2Vec: 56 betul daripada 100", BLUE_, 32).move_to([0, -.9, 0]), rt=.4); self.wait(self.left(.5)); self.show(wd("teka rambang: 50", DIM, 28).move_to([0, -1.7, 0]), rt=.4)
        self.say("Ada kerja yang masih dibuat oleh CPU. Ia menulis field, mengira ralat, mengemas kini embedding, dan mempurata y semasa memberi skor. Semuanya pula masih simulasi, dengan 1,000 perkataan sahaja. Jadi langkah seterusnya ialah membesarkan data, dan mengurangkan kerja CPU itu.")
        self.wipe(); it = VGroup(*[VGroup(wd("•", ORG, 34), T(k, 30)).arrange(RIGHT, buff=.4) for k in ("CPU masih mengemas kini embedding", "simulasi, bukan chip", "1,000 perkataan sahaja", "seterusnya: besarkan data, kurangkan kerja CPU")]).arrange(DOWN, buff=.55, aligned_edge=LEFT).move_to([0, 0, 0])
        for q, f in zip(it, (.45, .3, .3, .1)): self.show(q, rt=.5); self.wait(self.left(f, 7))
        self.say("Jadi apa yang kami dapat? Embedding boleh dilatih dari nombor rawak, dengan gradient daripada sampel spin sahaja. Wheel boleh berkongsi maklumat melalui rantai spin. Dan graf itu boleh membesar tanpa melanggar peraturan grid.")
        self.wipe(); k = VGroup(wd("gradient daripada sampel spin sahaja", BLUE_, 34), wd("wheel berkongsi melalui rantai spin", CHAIN, 34), wd("graf boleh membesar pada grid", PUR, 34)).arrange(DOWN, buff=.7).move_to([0, .1, 0]); self.wait(self.left(.15))
        for q in k: self.show(q, rt=.6); self.wait(self.left(.32, 4.5))
