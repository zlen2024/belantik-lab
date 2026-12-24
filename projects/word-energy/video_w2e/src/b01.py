from kit import *


class S01(Doc):
    def construct(self):
        W = DATA["words"]
        self.say("Cuba fikir perkataan music. Dalam kepala kita, ia dekat dengan jazz, songs dan musicians, tetapi jauh daripada banana.")
        m = wd("music", BLUE_, 54); self.play(Write(m), run_time=.8)
        near = VGroup(*[wd(s, INK, 34).move_to(p) for s, p in (("jazz", [-1.9, 1.5, 0]), ("songs", [2.1, 1.3, 0]), ("musicians", [.4, -1.4, 0]))]); far = wd("banana", ORG, 34).move_to([5.4, -2.7, 0])
        self.play(LaggedStart(*[FadeIn(x, scale=.6) for x in near], lag_ratio=.5), run_time=2.2); self.play(FadeIn(far, shift=RIGHT), run_time=.7)
        self.play(*[Create(ln(m.get_center() + .55 * (x.get_center() - m.get_center()), m.get_center() + .78 * (x.get_center() - m.get_center()), BLUE_, 3)) for x in near], run_time=.6)
        self.say("Model bahasa biasa menyimpan setiap perkataan sebagai vector, iaitu satu senarai nombor. Kami cuba sesuatu yang lain. Setiap perkataan kami simpan sebagai sembilan ratus syiling yang berat sebelah.")
        self.play(*[FadeOut(x) for x in self.mobjects if x is not m], m.animate.scale(.8).move_to([-4.6, 2.6, 0]), run_time=.6)
        v = M(r"\begin{bmatrix}0.21\\-0.08\\0.13\\\vdots\end{bmatrix}", 44).move_to([-4.6, 0, 0]); self.show(v, T("vector (contoh)", 18, DIM).move_to([-4.6, -1.6, 0]))
        g = fmap(W["music"], 4.6).move_to([2.4, -.1, 0]); ar = Arrow([-3.2, 0, 0], [-.4, 0, 0], color=DIM); self.wait(self.left(.35)); self.play(GrowArrow(ar), FadeIn(g), run_time=1.2)
        self.show(T("30 × 30 = 900 spin (nilai sebenar, v4)", 20, DIM).move_to([2.4, -2.75, 0]))
        self.say("Syiling ini dipanggil spin. Biru lebih suka satu arah, oren lebih suka arah yang lain. Corak keseluruhannya itulah yang mewakili perkataan.")
        self.play(*[FadeOut(x) for x in self.mobjects if x is not g], run_time=.4); self.play(g.animate.set_height(3.5).move_to([-4.5, .3, 0]), run_time=.8)
        a, b = fmap(W["jazz"], 3.5).move_to([0, .3, 0]), fmap(W["banana"], 3.5).move_to([4.5, .3, 0])
        self.show(wd("music", BLUE_, 28).move_to([-4.5, 2.4, 0]), a, wd("jazz", INK, 28).move_to([0, 2.4, 0]), b, wd("banana", ORG, 28).move_to([4.5, 2.4, 0]), rt=1.5)
        self.show(T(f"overlap music–jazz  {DATA['pairs']['music-jazz']:.2f}", 24, BLUE_, True).move_to([-2.25, -2.1, 0]), T(f"overlap music–banana  {DATA['pairs']['music-banana']:.2f}", 24, ORG, True).move_to([3.4, -2.1, 0]))
        self.say("Kenapa syiling? Sebab syarikat Extropic sedang membangunkan chip bernama Z1, yang bahan asasnya memang bit rawak seperti ini.")
        self.play(*[FadeOut(x) for x in self.mobjects], run_time=.4); rng = np.random.default_rng(3)
        chip = VGroup(*[dot(rng.choice([-1, 1]), .13).move_to([(i - 7) * .38, (j - 4) * .38, 0]) for i in range(15) for j in range(9)]); fr = RoundedRectangle(width=6.3, height=4.1, corner_radius=.2, color=INK, stroke_width=4)
        self.play(Create(fr), FadeIn(chip), run_time=1); self.show(T("Z1 (gambaran)", 24, DIM).move_to([0, -2.6, 0]), rt=.3)
        for _ in range(int(self.left(.9, 9) / .5)):
            k = rng.choice(135, 45, False); self.play(*[chip[i].animate.set_color(c).set_fill(c, 1) for i in k for c in [rng.choice([UPC, DNC])]], run_time=.25); self.wait(.2)
        self.say("Ini cerita bagaimana kami sampai ke situ. Ia bermula dengan model bernama IB2, kemudian Word2Energy v1, v2, v3 dan v4. Ada yang gagal, dan kegagalan itulah yang mengajar kami.")
        self.play(*[FadeOut(x) for x in self.mobjects], run_time=.4)
        ns = VGroup(*[node(s, c, .62, 30) for s, c in (("IB2", PUR), ("v1", BLUE_), ("v2", BLUE_), ("v3", BLUE_), ("v4", GRN))]).arrange(RIGHT, buff=1.15).move_to([0, .4, 0])
        self.play(LaggedStart(*[AnimationGroup(FadeIn(n, scale=.6), *([GrowArrow(Arrow(ns[i - 1].get_right(), n.get_left(), color=DIM, buff=.1))] if i else [])) for i, n in enumerate(ns)], lag_ratio=.6), run_time=self.left(.6, 6))
        self.say("Satu perkara awal-awal. Semua hasil dalam video ini dikira pada komputer biasa dan simulator. Belum ada satu pun yang dijalankan pada chip Z1 sebenar.")
        self.show(T("Komputer biasa + simulator THRML", 28, BLUE_, True).move_to([0, -1.5, 0]), T("Chip Z1 sebenar: belum diuji", 28, RED_, True).move_to([0, -2.3, 0]), rt=1.6, lag=.6)


class S02(Doc):
    def construct(self):
        self.say("Mula dengan satu spin. Ia hanya ada dua keadaan: tambah satu, atau tolak satu.")
        self.title("Spin, field dan energy"); s = dot(1, .7).move_to([-3.6, .6, 0]); l = M("+1", 60, BG).move_to(s); self.play(FadeIn(s, scale=.5), FadeIn(l))
        l2 = M("-1", 60, BG).move_to(s)
        for a, b, c in ((l, l2, DNC), (l2, l, UPC), (l, l2, DNC), (l2, l, UPC)): self.play(s.animate.set_color(c).set_fill(c, 1), FadeOut(a), FadeIn(b), run_time=.35); self.wait(.25)
        self.say("Setiap spin ada satu tombol bernama field, kita tulis h. Kalau h positif, spin lebih kerap jadi tambah satu. Kalau h negatif, sebaliknya. Kalau h sifar, ia syiling yang adil.")
        h = ValueTracker(0); p = lambda: 1 / (1 + math.exp(-2 * h.get_value())); y0 = -1.6
        up = always_redraw(lambda: Rectangle(width=1, height=3.4 * p() + .01, stroke_width=0, fill_color=UPC, fill_opacity=.9).move_to([1.4, y0, 0], aligned_edge=DOWN))
        dn = always_redraw(lambda: Rectangle(width=1, height=3.4 * (1 - p()) + .01, stroke_width=0, fill_color=DNC, fill_opacity=.9).move_to([3.2, y0, 0], aligned_edge=DOWN))
        tr = NumberLine([-1.5, 1.5, .5], length=3.6, color=DIM).move_to([-3.6, -1.6, 0]); kn = always_redraw(lambda: Dot(tr.n2p(h.get_value()), .15, color=PUR)); hl = always_redraw(lambda: VGroup(M("h=", 38, PUR), DecimalNumber(h.get_value(), 1, include_sign=True, font_size=38, color=PUR)).arrange(RIGHT, buff=.1).move_to([-3.6, -2.3, 0]))
        self.play(FadeIn(up, dn, tr, kn, hl), FadeIn(M("P(+1)", 36, UPC).move_to([1.4, -2, 0])), FadeIn(M("P(-1)", 36, DNC).move_to([3.2, -2, 0])), run_time=.6); k = self.left(.75, 9) / 3
        self.play(h.animate.set_value(1), run_time=k); self.play(h.animate.set_value(-1), run_time=k); self.play(h.animate.set_value(0), run_time=k)
        self.say("Dua spin boleh disambung dengan coupling, kita tulis J. J positif membuat dua spin suka sepakat. J negatif membuat mereka suka berlawanan.")
        self.wipe()
        for x, sg, t in ((-3.3, 1, "J > 0"), (3.3, -1, "J < 0")):
            a, b = dot(1, .5).move_to([x - 1.2, .6, 0]), dot(sg, .5).move_to([x + 1.2, .6, 0]); e = ln(a, b, INK if sg > 0 else RED_, 7); self.play(FadeIn(a, b), Create(e), FadeIn(M(t, 44).move_to([x, 1.6, 0])), FadeIn(T("suka sepakat" if sg > 0 else "suka berlawanan", 26, DIM).move_to([x, -.6, 0])), run_time=.8); self.wait(self.left(.25, 2.5))
        self.say("Semua kehendak ini dikumpul dalam satu nombor, iaitu energy. Keadaan yang memenuhi kehendak field dan coupling mendapat energy yang rendah.")
        self.wipe(); f = M(r"E(s)=-\sum_i {{h_i}} s_i-\sum_{i<j} {{J_{ij}}} s_i s_j", 56).move_to([0, 2.2, 0]); f.set_color_by_tex("h_i", PUR); f.set_color_by_tex("J_{ij}", RED_); self.play(Write(f), run_time=1.6)
        S = np.array([[1 if not (i >> k) & 1 else -1 for k in (2, 1, 0)] for i in range(8)]); hh = np.array([.5, -.1, .3]); E = -S @ hh - .7 * S[:, 0] * S[:, 1] + .4 * S[:, 1] * S[:, 2]; o = np.argsort(E); E, S = E[o], S[o]; P = np.exp(-E); P /= P.sum()
        cols = VGroup(*[VGroup(*[dot(q, .17) for q in s]).arrange(DOWN, buff=.08).move_to([-5.25 + 1.5 * i, -2.65, 0]) for i, s in enumerate(S)]); self.show(*cols, rt=1.2, lag=.1)
        eb = VGroup(*[Rectangle(width=.8, height=.25 + 1.15 * (e - E[0]), stroke_width=0, fill_color=GOLD_, fill_opacity=.85).move_to([-5.25 + 1.5 * i, -1.95, 0], aligned_edge=DOWN) for i, e in enumerate(E)]); el = T("energy", 26, GOLD_, True).move_to([-5.9, 1.2, 0]); self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in eb], lag_ratio=.1), FadeIn(el), run_time=1.4)
        self.say("Peraturannya mudah: energy rendah bermaksud lebih kerap muncul. Ini taburan Boltzmann, dan model seperti ini dipanggil Ising model.")
        pb = VGroup(*[Rectangle(width=.8, height=2.9 * q / P[0], stroke_width=0, fill_color=BLUE_, fill_opacity=.9).move_to([-5.25 + 1.5 * i, -1.95, 0], aligned_edge=DOWN) for i, q in enumerate(P)]); g = M(r"P(s)=\frac{e^{-E(s)}}{Z}", 56).move_to([2.6, 1.9, 0])
        self.play(FadeOut(f), Write(g), run_time=.8); self.play(ReplacementTransform(eb, pb), FadeOut(el), FadeIn(T("kebarangkalian", 26, BLUE_, True).move_to([-2.6, 1, 0])), run_time=1.8)
        self.say("Jadi, melatih model bermaksud memusing tombol h dan J, sampai corak yang kita mahu menjadi corak yang paling kerap muncul. Energy di sini ialah nombor dalam model, bukan bil elektrik.")
        w = [3, 1, 5, 0, 2, 4, 6, 7]; q = P[np.argsort(w)]; self.play(*[pb[i].animate.stretch_to_fit_height(2.9 * q[i] / P[0]).move_to([-5.25 + 1.5 * i, -1.95, 0], aligned_edge=DOWN) for i in range(8)], run_time=self.left(.4, 4)); self.play(Indicate(cols[int(np.argmax(q))], color=GRN))
