from kit import *


def pair(a, b, col, y):
    A, B = wd(a, INK, 32).move_to([-4.6, y, 0]), wd(b, INK, 32).move_to([-1.0, y, 0])
    return VGroup(A, ln([-3.6, y, 0], [-2.0, y, 0], col, 5), B)


class S01(Doc):
    def construct(self):
        self.say("Komputer tidak faham perkataan. Ia hanya faham nombor. Jadi soalan kita mudah: macam mana nak tukar perkataan jadi nombor, supaya perkataan yang maknanya dekat dapat nombor yang dekat juga?")
        self.title("Perkataan jadi nombor")
        rows = VGroup(*[VGroup(wd(w, c, 34).move_to([-4.6, y, 0]), T(v, 30, INK).move_to([1.6, y, 0])) for w, v, c, y in
                        (("music", "[  0.8   −0.3    0.5   … ]", BLUE_, 1.6), ("band", "[  0.7   −0.2    0.6   … ]", BLUE_, .3), ("river", "[ −0.6    0.9   −0.1  … ]", ORG, -1.0))])
        for r in rows: self.show(r[0], rt=.5); 
        self.wait(self.left(.25))
        for r in rows: self.play(GrowArrow(Arrow([-3.3, r[0].get_y(), 0], [-1.4, r[0].get_y(), 0], color=DIM, buff=0)), FadeIn(r[1]), run_time=.7)
        self.show(T("nombor contoh sahaja", 18, DIM).move_to([1.6, -1.8, 0]), rt=.3)
        self.say("Senarai nombor untuk satu perkataan dipanggil embedding. Word2Vec, satu kaedah yang terkenal, belajar embedding dengan membaca teks dan melihat perkataan mana yang selalu berjiran.")
        bx = SurroundingRectangle(rows[0][1], color=BLUE_, buff=.15); self.play(Create(bx), run_time=.6); self.show(wd("embedding", BLUE_, 28).next_to(bx, RIGHT, .3).shift(LEFT * .1), rt=.4); self.wait(self.left(.25)); self.wipe()
        S = ["the", "band", "played", "loud", "music", "all", "night"]; g = VGroup(*[wd(x, INK, 32) for x in S]).arrange(RIGHT, buff=.45, aligned_edge=DOWN).move_to([0, .3, 0]); self.show(*g, rt=.8)
        self.play(g[4].animate.set_color(BLUE_), run_time=.3); self.play(*[Create(ArcBetweenPoints(g[4].get_top() + UP * .1, g[i].get_top() + UP * .1, angle=PI / 2.4, color=GRN, stroke_width=4)) for i in (1, 2, 3)], *[Create(ArcBetweenPoints(g[4].get_top() + UP * .1, g[i].get_top() + UP * .1, angle=-PI / 2.4, color=GRN, stroke_width=4)) for i in (5, 6)], run_time=.9)
        self.show(T("jiran kepada “music”", 24, GRN, True).move_to([0, -1.0, 0]), rt=.4)
        self.say("Biasanya semua ini dikira oleh CPU atau GPU. Kami mahu tahu: boleh tak latihan yang sama dibuat oleh spin, iaitu bit rawak di dalam chip seperti Z1 daripada Extropic?")
        self.wipe(); cpu = VGroup(Square(2.4, color=INK, stroke_width=4), wd("CPU / GPU", INK, 26)).move_to([-3.8, 0, 0]); self.show(cpu)
        rng = np.random.default_rng(1); ch = VGroup(*[dot(rng.choice([-1, 1]), .13).move_to([2.2 + i * .4, -1.2 + j * .4, 0]) for i in range(9) for j in range(7)]); fr = SurroundingRectangle(ch, color=INK, buff=.25, stroke_width=4); q = wd("?", PUR, 70).move_to([-.6, 0, 0])
        self.play(FadeIn(q), Create(fr), FadeIn(ch), run_time=.9); self.show(T("spin dalam chip (gambaran)", 20, DIM).next_to(fr, DOWN, .2), rt=.3)
        for _ in range(int(self.left(.85, 8) / .5)):
            k = rng.choice(63, 22, False); self.play(*[ch[i].animate.set_color(c).set_fill(c, 1) for i in k for c in [rng.choice([UPC, DNC])]], run_time=.25); self.wait(.2)
        self.say("Satu perkara penting. Semua dalam video ini ialah simulasi di laptop. Belum ada apa-apa yang dijalankan atas chip sebenar.")
        self.wipe(); self.show(wd("Simulasi di laptop", BLUE_, 46).move_to([0, .6, 0]), wd("bukan run pada chip", ORG, 34).move_to([0, -.5, 0]), rt=1)


class S02(Doc):
    def construct(self):
        self.say("Word2Vec belajar melalui satu permainan. Kita beri sepasang perkataan, dan ia mesti teka: pasangan ini sebenar, atau rawak?")
        self.title("Permainan teka: sebenar atau rawak?")
        a = VGroup(wd("music", BLUE_, 44), wd("+", DIM, 40), wd("?", ORG, 54)).arrange(RIGHT, buff=.6).move_to([0, 1, 0]); self.show(*a, rt=1); self.wait(self.left(.3))
        self.show(wd("sebenar", GRN, 36).move_to([-2, -1, 0]), wd("rawak", RED_, 36).move_to([2, -1, 0]), rt=.8)
        self.say("Pasangan sebenar diambil daripada teks. Contohnya, music dan band memang duduk dalam ayat yang sama. Pasangan rawak dibuat dengan mencabut perkataan lain secara rambang, contohnya music dan river.")
        self.wipe(); p = pair("music", "band", GRN, 1.6); self.show(p, wd("sebenar", GRN, 28).move_to([3, 1.6, 0]), rt=.8); self.wait(self.left(.4))
        n = pair("music", "river", RED_, .6); self.show(n, wd("rawak", RED_, 28).move_to([3, .6, 0]), rt=.8)
        self.say("Bagi setiap satu pasangan sebenar, kita beri lima pasangan rawak. Cara latihan ini dipanggil skip-gram with negative sampling, atau SGNS.")
        self.show(*[VGroup(pair("music", w, RED_, y), wd("rawak", RED_, 28).move_to([3, y, 0])) for w, y in (("stone", -.2), ("seven", -1.0), ("engine", -1.8), ("north", -2.6))], rt=1.4)
        self.wait(self.left(.35)); self.show(wd("SGNS", PUR, 40).move_to([5.6, .2, 0]), T("1 sebenar : 5 rawak", 20, DIM).move_to([5.5, -.5, 0]), rt=.5)
        self.say("Kalau model tersalah teka, nombor kedua-dua perkataan digerakkan sedikit. Pasangan sebenar ditarik rapat. Pasangan rawak ditolak jauh. Ulang beratus ribu kali, dan makna mula muncul.")
        self.wipe(); m = wd("music", BLUE_, 34).move_to([0, .2, 0]); b = wd("band", GRN, 32).move_to([-4.6, 1.6, 0]); r = wd("river", RED_, 32).move_to([1.9, -.6, 0]); self.show(m, b, r, rt=.7); self.wait(self.left(.25))
        self.play(b.animate.move_to([-1.7, .9, 0]), run_time=1.6); self.wait(.3); self.play(r.animate.move_to([5.2, -2.3, 0]), run_time=1.6)
        self.show(T("ruang embedding (gambaran 2D)", 18, DIM).move_to([0, -3.1, 0]), rt=.3)


class S03(Doc):
    def flips(self, d, p, sec):
        rng = np.random.default_rng(4)
        for _ in range(max(1, int(sec / .3))):
            self.play(*[x.animate.set_color(c).set_fill(c, 1) for x, q in zip(d, p) for c in [UPC if rng.random() < q else DNC]], run_time=.12); self.wait(.18)

    def construct(self):
        self.say("Sekarang, spin. Spin ialah syiling yang tidak pernah berhenti dilambung. Nilainya hanya dua: positif satu, atau negatif satu.")
        self.title("Spin: syiling yang sentiasa dilambung")
        d = dot(1, .9).move_to([0, .3, 0]); self.show(d); lg = VGroup(dot(1, .2), T("+1", 28), dot(-1, .2), T("−1", 28)).arrange(RIGHT, buff=.3).move_to([0, -1.8, 0]); self.show(lg, rt=.4); self.flips([d], [.5], self.left(.95, 9))
        self.say("Syiling ini boleh dibuat berat sebelah. Berat sebelah itu dipanggil field. Field positif, ia lebih kerap biru. Field negatif, ia lebih kerap oren.")
        a, b = dot(1, .7).move_to([-3, .5, 0]), dot(-1, .7).move_to([3, .5, 0]); self.play(FadeOut(lg), ReplacementTransform(d, a), FadeIn(b), run_time=.6)
        self.show(wd("field +", BLUE_, 32).move_to([-3, -.9, 0]), wd("field −", ORG, 32).move_to([3, -.9, 0]), rt=.5); self.flips([a, b], [.88, .12], self.left(.95, 10))
        self.say("Dua spin juga boleh disambung. Sambungan itu dipanggil coupling. Dengan coupling positif, kedua-duanya suka jadi sama.")
        self.wipe(a, b); L = ln([-2.3, .5, 0], [2.3, .5, 0], GRN, 8); self.play(Create(L), run_time=.6); self.show(wd("coupling", GRN, 32).move_to([0, 1.1, 0]), rt=.4); rng = np.random.default_rng(2)
        for _ in range(int(self.left(.9, 8) / .5)):
            c = rng.choice([UPC, DNC]); e = c if rng.random() < .88 else (DNC if c == UPC else UPC); self.play(a.animate.set_color(c).set_fill(c, 1), b.animate.set_color(e).set_fill(e, 1), run_time=.2); self.wait(.3)
        self.say("Untuk tahu apa yang spin itu percaya, kita tengok ia berkali-kali, kemudian ambil purata. Ini dipanggil sampling. Lebih banyak sampel, lebih tepat puratanya.")
        self.wipe(); rng = np.random.default_rng(5); x = np.where(rng.random(60) < .7, 1, -1); ds = VGroup(*[dot(v, .15).move_to([-5.6 + (i % 20) * .58, 1.6 - (i // 20) * .55, 0]) for i, v in enumerate(x)])
        tx = lambda n: T(f"{n} sampel: {np.mean(x[:n] > 0) * 100:.0f}% biru", 34, INK, True).move_to([0, -1.2, 0]); cur = None
        for a_, b_ in ((0, 5), (5, 20), (20, 60)):
            n = tx(b_); self.play(LaggedStart(*[FadeIn(q) for q in ds[a_:b_]], lag_ratio=.05), *([FadeOut(cur)] if cur else []), FadeIn(n), run_time=1.6); cur = n
        self.show(T("peluang sebenar: 70% biru (contoh)", 22, DIM).move_to([0, -2.1, 0]), rt=.4)


class S04(Doc):
    def construct(self):
        self.say("Idea kami: setiap nombor dalam embedding menjadi field pada satu spin. Perkataan tengah guna spin s. Perkataan jiran guna spin t. Kalau embedding ada lapan nombor, ada lapan s dan lapan t.")
        self.title("Embedding menjadi field")
        VAL = dict(s=[.8, -.3, .5, .6, -.7, .2, -.4, .9], t=[.7, -.2, .6, .4, -.5, .3, -.6, .8]); ys = {"music": 1.4, "band": -1.4}; al = {}
        for w, k, c in (("music", "s", BLUE_), ("band", "t", ORG)):
            y = ys[w]; al[k] = VGroup(*[node(k, c, .36, 24).move_to([-3 + i * 1.15, y, 0]) for i in range(8)]); v = VAL[k]; vt = VGroup(*[T(f"{q:+.1f}".replace("-", "−"), 20, DIM).next_to(n, UP if k == "s" else DOWN, .12) for q, n in zip(v, al[k])])
            self.show(wd(w, c, 32).move_to([-5.3, y, 0]), rt=.4); self.show(*vt, rt=.8); self.show(*al[k], rt=1.0); self.wait(self.left(.15))
        self.say("Kemudian kami tambah satu spin istimewa, bernama y. Ia memegang jawapan: sebenar, atau rawak. Idea ini datang daripada model lama kami, IB2, yang guna satu spin untuk memilih makna.")
        self.wipe(); s, t, y = node("s", BLUE_, .6, 36).move_to([-3, -.8, 0]), node("t", ORG, .6, 36).move_to([3, -.8, 0]), node("y", PUR, .65, 40).move_to([0, 1.7, 0]); self.show(s, t, y, rt=1); self.wait(self.left(.15))
        lab = wd("sebenar?  rawak?", PUR, 26).next_to(y, RIGHT, .4); self.show(lab, rt=.5)
        self.say("y berfungsi seperti suis. Bila y biru, coupling antara s dan t hidup. Bila y oren, coupling itu mati.")
        L = Line(s.get_right(), t.get_left(), color=GRN, stroke_width=9); O = DashedLine(s.get_right(), t.get_left(), color=LINE, stroke_width=4); self.play(FadeOut(lab), FadeIn(O), run_time=.4); self.wait(self.left(.15))
        on, off = wd("coupling hidup", GRN, 28).move_to([0, -1.6, 0]), wd("coupling mati", DIM, 28).move_to([0, -1.6, 0])
        self.play(y[0].animate.set_fill(UPC, 1).set_color(UPC), y[1].animate.set_color(BG), Create(L), FadeIn(on), run_time=.7); self.wait(self.left(.4)); self.play(y[0].animate.set_fill(DNC, 1).set_color(DNC), Uncreate(L), FadeOut(on), FadeIn(off), run_time=.7)
        self.say("Jadi kalau field dua perkataan itu serasi, y lebih suka jadi biru. Spin itu sendiri yang menjawab soalan tadi.")
        self.play(FadeOut(off), run_time=.2); self.play(*[x[0].animate.set_fill(UPC, .85) for x in (s, t)], run_time=.6); self.play(y[0].animate.set_fill(UPC, 1).set_color(UPC), Create(Line(s.get_right(), t.get_left(), color=GRN, stroke_width=9)), run_time=.7); self.show(wd("y biru = “pasangan sebenar”", BLUE_, 30).move_to([0, -2.4, 0]), rt=.5)
        self.say("Latihannya juga mudah. Sampel s dan t ketika suis hidup, sampel lagi ketika suis mati, dan ambil bezanya. Darab dengan ralat tekaan y. Itulah arah untuk menggerakkan embedding.")
        self.wipe(); f = VGroup(wd("(", INK, 50), wd("purata: suis hidup", GRN, 32), wd("−", INK, 44), wd("purata: suis mati", DIM, 32), wd(")", INK, 50)).arrange(RIGHT, buff=.25).move_to([0, 1.1, 0])
        self.show(f[1], rt=.5); self.wait(self.left(.18)); self.show(f[0], f[2], f[3], f[4], rt=.7); self.wait(self.left(.25)); e = wd("× ralat tekaan y", PUR, 34).move_to([0, -.1, 0]); self.show(e, rt=.5); self.wait(self.left(.25)); self.show(wd("= langkah untuk embedding", BLUE_, 36).move_to([0, -1.4, 0]), rt=.5)
