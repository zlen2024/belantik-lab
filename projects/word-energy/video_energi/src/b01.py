from kit import *


def flick(sc, d, p, sec, seed=0, frac=1.0, step=.3):
    """Spins flip at random; p = probability of blue (one number or one per spin)."""
    g = np.random.default_rng(seed); p = np.broadcast_to(p, len(d))
    for _ in range(max(1, int(sec / step))):
        k = g.choice(len(d), max(1, int(len(d) * frac)), False); sc.play(*[d[i].animate.set_color(c).set_fill(c, 1) for i in k for c in [UPC if g.random() < p[i] else DNC]], run_time=.12); sc.wait(step - .12)


class S01(Doc):
    def construct(self):
        self.say("Di dalam setiap chip, elektron tidak pernah diam. Haba membuat ia bergegar secara rawak. Gegaran ini dipanggil thermal noise. Komputer biasa menghabiskan tenaga untuk menenggelamkan gegaran itu, supaya setiap bit kekal tepat: kosong, atau satu.")
        self.title("Daripada gegaran kepada pengiraan")
        g = np.random.default_rng(3); y = np.cumsum(g.normal(0, 1, 260)); y = y - np.convolve(y, np.ones(25) / 25, "same"); y = y / abs(y).max()
        w = VMobject(color=ORG, stroke_width=3).set_points_as_corners([np.array([-6 + 12 * i / 259, 1.4 + .9 * v, 0]) for i, v in enumerate(y)])
        self.on("Haba membuat"); self.play(Create(w), run_time=3, rate_func=linear); self.on("thermal noise"); self.show(wd("thermal noise", ORG, 34).move_to([0, 2.85, 0]), rt=.4)
        self.on("Komputer biasa"); sq = VMobject(color=INK, stroke_width=6).set_points_as_corners([np.array([x, yy, 0]) for x, yy in ((-6, -2.4), (-3.6, -2.4), (-3.6, -1), (-.6, -1), (-.6, -2.4), (1.4, -2.4), (1.4, -1), (4.4, -1), (4.4, -2.4), (6, -2.4))]); self.play(Create(sq), run_time=2.2)
        self.on("kosong, atau satu"); self.show(*[wd(b, INK, 32).move_to([x, -1.7, 0]) for b, x in (("0", -4.8), ("1", -2.1), ("0", .4), ("1", 2.9), ("0", 5.2))], rt=.7); self.show(T("isyarat contoh", 18, DIM).move_to([5.6, -3.1, 0]), rt=.2)
        self.say("Thermodynamic computing buat sebaliknya. Ia tidak melawan gegaran itu. Ia menggunakannya. Litar asasnya dipanggil p-bit, iaitu bit yang rawak. Nilainya sentiasa bertukar, antara positif satu dan negatif satu.")
        self.wipe(); self.show(wd("Thermodynamic computing", PUR, 42).move_to([0, 2.4, 0]), rt=.6); self.on("Litar asasnya"); d = dot(1, .9).move_to([0, .2, 0]); self.show(d, rt=.4); self.on("p-bit"); self.show(wd("p-bit", BLUE_, 34).move_to([2.2, .2, 0]), rt=.4)
        self.on("Nilainya"); self.show(VGroup(dot(1, .2), T("+1", 28), dot(-1, .2), T("−1", 28)).arrange(RIGHT, buff=.3).move_to([0, -1.7, 0]), rt=.4); flick(self, [d], .5, self.left(.95, 9), 1)
        self.say("Kita tidak boleh menentukan setiap pertukaran. Tetapi kita boleh mengawal peluangnya. Tolak ke satu arah, dan ia lebih kerap biru. Tolak ke arah lain, ia lebih kerap oren. Jadi jawapannya bukan satu nilai, tetapi corak yang paling kerap muncul.")
        self.wipe(); a, b = dot(1, .75).move_to([-3, 1, 0]), dot(-1, .75).move_to([3, 1, 0]); self.show(a, b, rt=.5); self.on("Tolak ke satu"); self.show(wd("90% biru", BLUE_, 30).move_to([-3, -.4, 0]), rt=.4); flick(self, [a], .9, 2.2, 2)
        self.on("Tolak ke arah lain"); self.show(wd("90% oren", ORG, 30).move_to([3, -.4, 0]), rt=.4); flick(self, [a, b], [.9, .1], 2.4, 5); self.on("Jadi jawapannya"); self.show(wd("jawapan = apa yang paling kerap muncul", PUR, 32).move_to([0, -2.1, 0]), rt=.6); flick(self, [a, b], [.9, .1], self.left(.9, 5), 7)
        self.say("Dalam video ini, kita ikut satu perjalanan: daripada gegaran elektron, sampai kepada perkataan.")
        self.wipe(); S = [("p-bit", ORG), ("Ising model", BLUE_), ("skip-gram", GRN), ("energy embedding", PUR)]; n = [wd(s, c, 28).move_to([x, .2, 0]) for (s, c), x in zip(S, (-5.6, -2.6, .7, 4.7))]
        self.show(n[0], rt=.4)
        for p, q in zip(n, n[1:]): self.play(GrowArrow(Arrow(p.get_right(), q.get_left(), color=DIM, buff=.15, max_tip_length_to_length_ratio=.3)), FadeIn(q), run_time=.7)


OFF = [(sx * a, sy * b) for a, b in ((1, 0), (2, 1), (2, 3), (4, 1)) for sx, sy in ((1, 1),)]
NB16 = sorted({q for a, b in OFF for q in ((a, b), (-b, a), (-a, -b), (b, -a))})


class S02(Doc):
    def construct(self):
        assert len(NB16) == 16 and all((a + b) % 2 for a, b in NB16)
        self.say("Z1 ialah chip daripada syarikat Extropic. Menurut mereka, satu chip ada 269,568 p-bit. Ia mengambil sampel lebih 50 juta kali sesaat, dengan kuasa kurang daripada satu watt. Akses awal dijangka pada tahun 2027.")
        self.title("Z1: chip yang mengira dengan p-bit"); g = np.random.default_rng(1); ch = VGroup(*[dot(g.choice([-1, 1]), .11).move_to([-5.9 + i * .34, -1.9 + j * .34, 0]) for i in range(13) for j in range(12)]); fr = SurroundingRectangle(ch, color=INK, buff=.25, stroke_width=4); self.play(Create(fr), FadeIn(ch), run_time=.8); self.show(T("gambaran, bukan jumlah sebenar", 18, DIM).next_to(fr, DOWN, .15), rt=.2)
        for ph, big, sm, y in (("satu chip ada", "269,568", "p-bit", 2.2), ("Ia mengambil", "> 50 juta", "sampel sesaat", .75), ("dengan kuasa", "< 1 W", "kuasa", -.7), ("Akses awal", "2027", "akses awal (jangkaan)", -2.15)):
            self.on(ph); self.show(wd(big, BLUE_, 44).move_to([.4, y, 0], aligned_edge=LEFT), T(sm, 24, DIM).move_to([3.7, y, 0], aligned_edge=LEFT), rt=.5)
        self.src("Sumber: Extropic, From One to One Billion (2026). Angka daripada syarikat, bukan ukuran kami.")
        self.say("p-bit itu disusun seperti papan catur, dengan petak gelap dan petak cerah. p-bit gelap hanya bersambung kepada p-bit cerah. Jadi semua yang gelap boleh bertukar serentak. Kemudian giliran semua yang cerah. Cara bergilir ini dipanggil Gibbs sampling.")
        self.src(None); self.wipe(); c = .62; sq, D = VGroup(), {}
        for i in range(-5, 6):
            for j in range(-4, 5):
                sq.add(Square(c, stroke_width=0).set_fill("#CBD3E0" if (i + j) % 2 == 0 else "#F3F5F9", 1).move_to([i * c, j * c - .2, 0])); D[i, j] = dot(g.choice([-1, 1]), .17).move_to([i * c, j * c - .2, 0])
        self.play(FadeIn(sq), run_time=.6); self.play(FadeIn(VGroup(*D.values())), run_time=.5); A = [D[k] for k in D if sum(k) % 2 == 0]; B = [D[k] for k in D if sum(k) % 2]
        self.on("p-bit gelap hanya"); L = VGroup(*[ln(D[0, 0], D[q], PUR, 4).set_z_index(1) for q in ((1, 0), (0, 1), (-1, 0), (0, -1))]); self.play(Create(L), run_time=.8)
        self.on("Jadi semua yang gelap"); self.play(FadeOut(L), run_time=.2); lab = wd("gelap", INK, 32).move_to([5.3, .4, 0]); self.show(lab, rt=.2); flick(self, A, .5, 2.4, 1, step=.6); self.on("Kemudian giliran"); l2 = wd("cerah", DIM, 32).move_to([5.3, .4, 0]); self.play(FadeOut(lab), FadeIn(l2), run_time=.2); flick(self, B, .5, 1.8, 2, step=.6)
        self.on("Cara bergilir"); self.play(FadeOut(l2), FadeIn(wd("Gibbs", PUR, 32).move_to([5.3, .6, 0])), FadeIn(wd("sampling", PUR, 32).move_to([5.3, 0, 0])), run_time=.4)
        for k in range(max(1, int(self.left(.8, 5) / .8))): flick(self, (A, B)[k % 2], .5, .5, k, step=.5)
        self.say("Tetapi ada satu had. Setiap p-bit hanya ada wayar kepada 16 jiran. Ingat nombor 16 ini, sebab ia menentukan bentuk model kita.")
        self.play(*[x.animate.set_fill(SOFT, 1).set_color(LINE) for x in D.values()], *[FadeOut(x) for x in self.mobjects if isinstance(x, VGroup) and x is not self.tt and x is not sq and x.get_center()[0] > 4.5 and x not in D.values()], run_time=.4)
        self.on("Setiap p-bit"); self.play(D[0, 0].animate.set_color(PUR).set_fill(PUR, 1), run_time=.3); self.play(LaggedStart(*[AnimationGroup(Create(ln(D[0, 0], D[q], PUR, 2.5).set_z_index(1)), D[q].animate.set_color(BLUE_).set_fill(BLUE_, 1)) for q in NB16], lag_ratio=.12), run_time=2.2); self.show(wd("16", PUR, 72).move_to([5.4, .5, 0]), wd("jiran sahaja", PUR, 26).move_to([5.4, -.5, 0]), rt=.4)
        self.src("Pola sambungan: kertas Thermalizers, arXiv 2608.01615, bahagian II.2")
        self.say("Kami belum ada chip itu. Semua keputusan dalam video ini datang daripada simulator bernama THRML, yang berjalan di laptop dan GPU.")
        self.src(None); self.wipe(); self.show(wd("Simulator THRML", BLUE_, 46).move_to([0, .7, 0]), rt=.5); self.on("yang berjalan"); self.show(wd("laptop dan GPU, bukan chip Z1", ORG, 32).move_to([0, -.5, 0]), rt=.5)


class S03(Doc):
    def construct(self):
        self.say("Jadi, apa bahasa yang chip ini faham? Namanya Ising model. Ia hanya ada dua bahan. Bahan pertama ialah field, iaitu tolakan pada satu spin. Spin ialah nama bagi p-bit di dalam model.")
        self.title("Ising model: bahasa chip ini"); self.on("Ising model"); t = wd("Ising model", BLUE_, 44).move_to([2.6, 2.1, 0]); self.show(t, rt=.5); a, b = dot(1, .6).move_to([-3.6, .2, 0]), dot(-1, .6).move_to([-1.4, .2, 0])
        self.on("Bahan pertama"); self.show(a, b, rt=.4); ar = [Arrow([-3.6, -1.6, 0], [-3.6, -.55, 0], color=BLUE_, buff=0, stroke_width=8), Arrow([-1.4, 2.0, 0], [-1.4, .95, 0], color=ORG, buff=0, stroke_width=8)]; self.play(*[GrowArrow(x) for x in ar], run_time=.6); self.show(wd("field  h", INK, 32).move_to([2.4, .6, 0]), T("tolakan pada satu spin", 24, DIM).move_to([2.4, -.1, 0]), rt=.5)
        self.on("Spin ialah"); self.show(T("spin = p-bit di dalam model", 24, PUR, True).move_to([2.4, -1.1, 0]), rt=.4); flick(self, [a, b], [.9, .1], self.left(.9, 5), 3)
        self.say("Bahan kedua ialah coupling, iaitu sambungan antara dua spin. Coupling positif membuat mereka suka jadi sama. Coupling negatif membuat mereka suka jadi berlawanan.")
        self.wipe(); P = [(dot(1, .5).move_to([-5, y, 0]), dot(s, .5).move_to([-1.8, y, 0]), s) for y, s in ((1.2, 1), (-1.3, -1))]; g = np.random.default_rng(2)
        for (x, y, s), ph, lb, c in zip(P, ("Coupling positif", "Coupling negatif"), ("J positif: suka sama", "J negatif: suka berlawanan"), (GRN, RED_)):
            self.on(ph); l = Line(x.get_right(), y.get_left(), color=c, stroke_width=8) if s > 0 else DashedLine(x.get_right(), y.get_left(), color=c, stroke_width=8, dash_length=.16); self.play(FadeIn(x), FadeIn(y), Create(l), FadeIn(wd(lb, c, 30).move_to([.2, x.get_y(), 0], aligned_edge=LEFT)), run_time=.6)
            for _ in range(4): k = g.choice([1, -1]); e = k * s if g.random() < .9 else -k * s; self.play(*[z.animate.set_color(q).set_fill(q, 1) for z, v in ((x, k), (y, e)) for q in [UPC if v > 0 else DNC]], run_time=.15); self.wait(.3)
        self.say("Dua bahan ini memberi satu nombor kepada setiap corak spin. Nombor itu dipanggil energy. Corak yang mengikut kehendak field dan coupling mendapat energy yang rendah.")
        self.wipe(); f = M(r"E(s) = -\sum_i h_i\, s_i \;-\; \sum_{i<j} J_{ij}\, s_i s_j", 50).move_to([0, 2, 0]); self.on("Nombor itu"); self.show(f, rt=.6)
        def pat(v, x): return VGroup(ln([x - .9, 0, 0], [x + .9, 0, 0], GRN, 7), dot(v[0], .4).move_to([x - .9, 0, 0]), dot(v[1], .4).move_to([x + .9, 0, 0]))
        self.on("Corak yang"); self.show(pat((1, 1), -3), rt=.4); self.show(wd("energy rendah", GRN, 30).move_to([-3, -1.1, 0]), rt=.3); self.show(pat((1, -1), 3), wd("energy tinggi", RED_, 30).move_to([3, -1.1, 0]), rt=.6); self.show(T("contoh: J positif, tanpa field", 20, DIM).move_to([0, -2.1, 0]), rt=.3)
        self.say("Energy rendah bermaksud lebih kerap muncul. Kalau kita lukis energy bagi semua corak, kita dapat bukit dan lembah. Inilah energy landscape. Gegaran tadi membuat chip merayau, dan ia paling lama berada di lembah.")
        self.wipe(); F = lambda t: .9 - 2.6 * math.exp(-(t + 2.4) ** 2 / .8) - 1.5 * math.exp(-(t - 1.8) ** 2 / .7) + .15 * math.sin(2 * t); c = curve(F, -5, 5, 0, .2, 1.15, 1, BLUE_, 6); self.on("Kalau kita lukis"); self.play(Create(c), run_time=1.6); self.on("Inilah energy"); self.show(wd("energy landscape", BLUE_, 34).move_to([0, 2.5, 0]), rt=.4)
        self.show(wd("lembah = kerap muncul", GRN, 24).move_to([-2.76, -2.6, 0]), rt=.3); self.on("Gegaran tadi"); at = lambda t: np.array([1.15 * t, .2 + F(t) + .2, 0]); b = dot(0, .17).set_fill(ORG, 1).set_color(ORG).move_to(at(3.6)); self.play(FadeIn(b), run_time=.2); g = np.random.default_rng(8); t = 3.6; path = [t]
        for goal, n in ((1.8, 9), (0, 6), (-2.4, 26)):
            for _ in range(n): t = t + .33 * (goal - t) + g.normal(0, .16); path.append(t)
        tr = ValueTracker(0); b.add_updater(lambda m: m.move_to(at(np.interp(tr.get_value(), range(len(path)), path)))); self.play(tr.animate.set_value(len(path) - 1), run_time=self.left(.92, 9), rate_func=linear); b.clear_updaters()
        self.say("Jadi, melatih chip bermaksud membentuk landscape. Kita ubah field dan coupling, sehingga jawapan yang betul duduk di dalam lembah.")
        self.wipe(); x = wd("jawapan betul", GRN, 28).move_to([2.6, 2.2, 0]); q = ValueTracker(0); G = lambda k: curve(lambda t: .9 - (2.4 - 2.0 * k) * math.exp(-(t + 2.2) ** 2 / .8) - (.2 + 2.3 * k) * math.exp(-(t - 2.2) ** 2 / .8), -5, 5, 0, -.3, 1.18, 1, BLUE_, 6); c = always_redraw(lambda: G(q.get_value())); self.add(c); self.show(x, Arrow([2.6, 1.85, 0], [2.6, .95, 0], color=GRN, buff=0), rt=.5); self.on("Kita ubah"); self.play(q.animate.set_value(1), run_time=max(2, self.left(.8, 6)))
