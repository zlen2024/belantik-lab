from kit import *
C = [[1, 1, -1, 1, -1, 1], [-1, 1, 1, -1, -1, -1]]


def hexa(c, r=1.05, rs=.24, s=None):
    return VGroup(*[dot(0 if s is None else s[i], rs).move_to([c[0] + r * math.cos(PI / 6 + i * PI / 3), c[1] + r * math.sin(PI / 6 + i * PI / 3), 0]) for i in range(6)])


class S03(Doc):
    def construct(self):
        self.say("Model pertama kami bernama IB2. Soalannya: bolehkah satu spin menjadi suis makna?")
        self.title("IB2: satu spin sebagai suis makna"); s = dot(1, .6); self.play(FadeIn(s, scale=.4)); [self.play(s.animate.set_color(c).set_fill(c, 1), run_time=.4) for c in (DNC, UPC, DNC)]
        self.say("Ambil perkataan bank. Dekat dengan river, ia tebing sungai. Dekat dengan money, ia tempat simpan duit. Tulisannya sama, maknanya dua.")
        self.play(FadeOut(s), run_time=.2); b = wd("bank", INK, 60); r, m = wd("river", UPC, 40).move_to([-4.3, 0, 0]), wd("money", DNC, 40).move_to([4.3, 0, 0]); self.play(Write(b), run_time=.6); self.wait(.8)
        self.show(r, T("tebing sungai", 24, DIM).move_to([-4.3, -.8, 0]), Arrow([-3.3, 0, 0], [-1.2, 0, 0], color=UPC)); self.wait(self.left(.3, 3)); self.show(m, T("tempat simpan duit", 24, DIM).move_to([4.3, -.8, 0]), Arrow([3.2, 0, 0], [1.2, 0, 0], color=DNC))
        self.say("Dalam IB2, kita letak satu spin di tengah, bernama selector. Tambah satu untuk satu makna, tolak satu untuk makna yang lain.")
        self.wipe(); h = Circle(radius=.5, color=PUR, stroke_width=5).set_fill(BG, 1); hl = M("h", 50, PUR).move_to(h); self.play(FadeIn(h, hl, scale=.5), FadeIn(T("selector", 26, PUR, True).move_to([0, -.85, 0])))
        self.show(T("h = +1 : makna A", 26, UPC, True).move_to([-2.2, 2.3, 0]), T("h = −1 : makna B", 26, DNC, True).move_to([2.2, 2.3, 0]), lag=.7, rt=2)
        self.say("Setiap perkataan di sekelilingnya kita panggil cue, dan setiap cue diwakili oleh enam spin. Enam spin memberi dua kuasa enam, iaitu 64 corak yang mungkin.")
        A, B = hexa([-4.4, 0]), hexa([4.4, 0]); K = VGroup(*[ln(g[i], g[j], LINE, 1.6) for g in (A, B) for i in range(6) for j in range(i)]); self.play(FadeIn(A, B), Create(K), run_time=1.2); self.show(T("cue 1", 24, DIM).move_to([-4.4, -1.7, 0]), T("cue 2", 24, DIM).move_to([4.4, -1.7, 0]), M("2^6=64", 44).move_to([0, -2.6, 0]))
        rng = np.random.default_rng(1)
        for _ in range(int(self.left(.8, 6) / .55)): self.play(*[x.animate.set_color(c).set_fill(c, 1) for x in [*A, *B] for c in [rng.choice([UPC, DNC])]], run_time=.35); self.wait(.15)
        self.say("Selector disambung kepada semua spin cue. Bila cue ialah river, corak enam spin itu menarik selector ke satu arah. Bila cue ialah money, ia menarik ke arah sebaliknya.")
        L = VGroup(*[ln(h, x, PUR, 2) for x in [*A, *B]]); self.play(Create(L), run_time=1.2); k = self.left(.42, 4)
        for w, s, c in (("river", C[0], UPC), ("money", C[1], DNC)):
            t = wd(w, c, 34).move_to([-4.4, 1.75, 0]); self.play(FadeIn(t), *[x.animate.set_color(q).set_fill(q, 1) for x, v in zip(A, s) for q in [UPC if v > 0 else DNC]], run_time=.7); self.play(h.animate.set_fill(c, 1), hl.animate.set_color(BG), *[Indicate(e, color=c, scale_factor=1) for e in L[:6]], run_time=1); self.wait(max(.1, k - 2)); self.play(FadeOut(t), run_time=.3)
        self.say("Dalam persamaan, tarikan pada cue ialah a tambah h darab kappa. a ialah sifat biasa perkataan itu. Kappa ialah bahagian yang bertukar bila makna bertukar.")
        self.wipe(); f = MathTex(r"t(h)=\;", "a", r"\;+\;h\,", r"\kappa", font_size=72, color=INK).move_to([0, 1, 0]); f[1].set_color(BLUE_); f[3].set_color(RED_); self.play(Write(f), run_time=1.2)
        self.show(T("a : sifat biasa perkataan", 30, BLUE_, True).move_to([0, -.7, 0]), T("κ : bahagian yang bertukar dengan makna", 30, RED_, True).move_to([0, -1.6, 0]), rt=self.left(.6, 5), lag=.7)
        self.say("Dan tiada siapa beritahu model mana satu makna sungai, mana satu makna duit. Ia perlu menemui pemisahan itu sendiri.")
        self.wipe(); rng = np.random.default_rng(4); pt = VGroup(*[Dot([rng.normal(q, .75), rng.normal(0, .8), 0], .08, color=DIM) for q in (-2.2, 2.2) for _ in range(40)]); self.play(FadeIn(pt), run_time=.6); self.wait(self.left(.3, 2)); self.play(*[p.animate.set_color(UPC if i < 40 else DNC) for i, p in enumerate(pt)], run_time=1.5); self.src("ilustrasi, bukan output model")


class S04(Doc):
    def construct(self):
        self.say("Cara latihnya macam permainan teka perkataan. Sorok satu cue, tunjuk cue yang lain, dan minta model teka yang disorok. Kalau salah, tombol h dan J dibetulkan sedikit.")
        self.title("Melatih IB2"); ws = VGroup(*[wd(s, c, 40) for s, c in (("bank", INK), ("river", BLUE_), ("water", BLUE_), ("?", RED_))]).arrange(RIGHT, buff=.9).move_to([0, 1.4, 0]); self.show(*ws, rt=1.4, lag=.4); self.play(Circumscribe(ws[3], color=RED_), run_time=.8)
        kn = VGroup(*[VGroup(Circle(radius=.4, color=PUR, stroke_width=4), Line(ORIGIN, UP * .36, color=PUR, stroke_width=5)).move_to([x, -1, 0]) for x in (-3, -1, 1, 3)]); self.show(*kn, M("h", 38, PUR).move_to([-3, -1.8, 0]), M("h", 38, PUR).move_to([-1, -1.8, 0]), M("J", 38, PUR).move_to([1, -1.8, 0]), M("J", 38, PUR).move_to([3, -1.8, 0])); self.play(*[Rotate(k[1], a, about_point=k[0].get_center()) for k, a in zip(kn, (.9, -.6, 1.2, -1))], run_time=self.left(.6, 4))
        self.say("Untuk memeriksa, kami guna data buatan yang jawapannya kami sudah tahu. Skornya bernama AUC. 0.5 bermaksud meneka rambang, dan 1 bermaksud pemisahan sempurna.")
        self.wipe(); X = lambda v: -5 + 20 * (v - .5); ax = NumberLine([.5, 1, .1], length=10, color=DIM).move_to([0, -.5, 0]); tk = VGroup(*[T(f"{v:.1f}", 22, DIM).move_to([X(v), -.95, 0]) for v in (.5, .6, .7, .8, .9, 1)]); self.play(Create(ax), FadeIn(tk)); self.show(T("rambang", 26, RED_, True).move_to([-5, -1.6, 0]), T("sempurna", 26, GRN, True).move_to([5, -1.6, 0]), T("AUC", 30, INK, True).move_to([0, -1.7, 0]), lag=.8, rt=2)
        self.say("Cubaan pertama gagal. Tiga ulangan mendapat sekitar 0.62 hingga 0.66, sedangkan had lulus yang kami tetapkan lebih awal ialah 0.747.")
        g = DashedLine([X(.747), -.5, 0], [X(.747), 2.2, 0], color=GOLD_, stroke_width=4); D = VGroup(*[Dot([X(v), -.5 + .35 * (i + 1), 0], .14, color=RED_) for i, v in enumerate((.624, .617, .664))]); self.play(LaggedStart(*[FadeIn(d, shift=DOWN * .6) for d in D], lag_ratio=.4), run_time=1.5); self.show(T("cubaan 1", 24, RED_, True).move_to([X(.635), 1.2, 0])); self.play(Create(g), FadeIn(T("had lulus .747", 22, GOLD_, True).move_to([X(.747), 2.5, 0]))); self.src("Data sintetik, 3 seed · ISING_B_RESULTS.md, Pindaan 10")
        self.say("Formulanya betul. Masalahnya latihan. Siasatan kami menunjukkan kod enam spin setiap cue tersangkut pada penyelesaian yang buruk, dan satu makna mengambil terlalu banyak ruang.")
        keep = [x for x in self.mobjects]; self.play(*[x.animate.set_opacity(.12) for x in keep if x is not self.tt], run_time=.4)
        f = lambda t: .16 * t ** 4 - .9 * t ** 2 - .35 * t + 1.6; c = curve(f, -2.55, 2.75, 0, -1.2, 1.5, .95, INK); ba = Dot([-3.6, f(-2.4) * .95 - 1.05, 0], .17, color=RED_); self.play(Create(c), FadeIn(ba), run_time=1); u = ValueTracker(-2.4); ba.add_updater(lambda z: z.move_to([1.5 * u.get_value(), -1.02 + .95 * f(u.get_value()), 0])); self.play(u.animate.set_value(-1.55), run_time=1.4, rate_func=rate_functions.ease_out_bounce); lo = VGroup(T("tersangkut di sini", 22, RED_, True).move_to([-2.4, -2.2, 0]), T("lebih baik", 22, GRN, True).move_to([2.7, -2.75, 0])); self.show(*lo)
        self.say("Jadi kami pinjam seorang guru, iaitu model klasik yang lebih mudah dilatih. Guru memberi titik mula untuk kod cue, kemudian IB2 dilatih semula. Skornya naik ke sekitar 0.84, dan ketiga-tiga ulangan lulus.")
        ba.clear_updaters(); self.play(FadeOut(c, ba, lo), *[x.animate.set_opacity(1) for x in keep if x is not self.tt], run_time=.5); E = VGroup(*[Dot([X(v), -.5 + .35 * (i + 1), 0], .14, color=GRN) for i, v in enumerate((.840, .830, .842))]); self.wait(self.left(.35, 4)); self.play(LaggedStart(*[TransformFromCopy(a, b) for a, b in zip(D, E)], lag_ratio=.3), run_time=1.6); self.show(T("dengan guru", 24, GRN, True).move_to([X(.838), 1.2, 0])); self.src("Data sintetik, 3 seed · ISING_B_RESULTS.md, Pindaan 10 dan 12")
        self.say("Kemudian kami jumpa cara tanpa guru: kunci kecenderungan awal selector pada separuh pertama latihan. Pada data buatan yang sukar, skor naik daripada 0.57 kepada 0.84.")
        self.wipe(); b = self.bars([("selector bebas dari mula", .567, RED_), ("kunci dahulu, lepas kemudian", .841, GRN)], 1, x=-1, y=1, w=5.5, fmt="{:.2f}"); self.grow(b[0]); self.wait(self.left(.4, 4)); self.grow(b[1]); self.src("Data sintetik, purata 5 set · SYNTHESIS_P17_P22.md, P21")
