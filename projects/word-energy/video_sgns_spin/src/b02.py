from kit import *

COL = dict(s=BLUE_, t=ORG, a="#8A94A6", b="#8A94A6", c="#8A94A6", y=PUR, r="#0F7F5A")


def wheel(c=4, r=1.0, rs=.13):
    lv = VGroup(*[dot(0, rs).set_fill("#DDE2EA", 1).move_to([r * math.cos(PI / 4 + 2 * PI * i / c), r * math.sin(PI / 4 + 2 * PI * i / c), 0]) for i in range(c)]); h = node("y", PUR, .27, 20)
    return VGroup(VGroup(*[ln(h, x, LINE, 2.5) for x in lv]), lv, h)


def z1(sc, at, r, shift=(12, 3), M=2):
    """Real placement: the D=8 graph, or its cell repeated M times."""
    P = GRAPH["periodic_cell"]; pos = P["pos"]; ED = [("a", "s"), ("a", "t"), ("a", "y"), ("b", "s"), ("b", "t"), ("b", "y"), ("c", "s"), ("c", "t")]
    p = {(b, n): np.array([x + b * shift[0], y + b * shift[1]], float) for b in range(M) for n, (x, y) in pos.items() if not (b == M - 1 and n[0] == "r")}
    E = [((b, f"{u}{d}"), (b, v if v == "y" else f"{v}{d}")) for b in range(M) for d in range(4) for u, v in ED] + [e for b in range(M - 1) for e in (((b, "y"), (b, "r0")), ((b, "r0"), (b, "r1")), ((b, "r1"), (b + 1, "y")))]
    A = np.array(list(p.values())); mid = (A.max(0) + A.min(0)) / 2; q = {k: np.array([*((v - mid) * sc), 0]) + np.array(at) for k, v in p.items()}
    return VGroup(*[ln(q[u], q[v], "#0F7F5A" if u[1][0] in "yr" and v[1][0] in "yr" else LINE, 1.6 if M < 4 else .9) for u, v in E]), VGroup(*[Circle(radius=r * (1.35 if k[1] == "y" else 1), stroke_width=0).set_fill(COL[k[1][0]], 1).move_to(v) for k, v in q.items()]), len(p), len(E)


class S05(Doc):
    def construct(self):
        self.say("Versi pertama kami guna satu y untuk semua dimensi. Ia belajar, tetapi kalah: gainnya hanya 76% daripada Word2Vec. Gain bermaksud sejauh mana tekaannya lebih baik daripada teka rambang.")
        self.title("Kenapa satu y tidak cukup")
        b = self.bars([("Word2Vec", 100, BLUE_), ("satu y", 76, ORG)], 100, x=-3, y=1.2, w=6.5, h=.8, gap=.6, fmt="{:.0f}%", size=28); self.grow(*b, rt=1.6); self.show(T("gain berbanding Word2Vec, D = 8, 3 seed, gradient tepat, syarat lulus 90%", 20, DIM).move_to([0, -1.6, 0]), rt=.4)
        self.say("Ada masalah lebih besar. y mesti bersambung dengan setiap dimensi. Pada 8 dimensi, y ada 16 jiran. Pada 64 dimensi, ia perlukan 128. Dalam peraturan grid Z1 yang kami guna, satu spin hanya boleh ada 16 jiran.")
        self.wipe()
        def star(n, r, x): 
            h = node("y", PUR, .35, 26).move_to([x, .2, 0]); lv = VGroup(*[dot(0, .12 if n < 20 else .055).set_fill("#DDE2EA", 1).move_to([x + r * math.cos(TAU * i / n), .2 + r * math.sin(TAU * i / n), 0]) for i in range(n)]); return VGroup(VGroup(*[ln(h, q, LINE, 2 if n < 20 else 1) for q in lv]), lv, h)
        a, c = star(16, 1.7, -3.4), star(128, 2.3, 3.2); self.play(FadeIn(a), run_time=.8); self.show(wd("16 jiran", GRN, 30).move_to([-3.4, -2.8, 0]), rt=.4); self.wait(self.left(.3)); self.play(FadeIn(c), run_time=.8); self.show(wd("128 jiran", RED_, 30).move_to([3.2, -2.8, 0]), rt=.4)
        self.say("Jadi bentuk satu ke banyak ini tidak boleh dibesarkan. Kami perlukan bentuk lain, dan idea wheel graph, iaitu graf berbentuk roda, membuka jalan keluar.")
        x = Cross(c, stroke_color=RED_, stroke_width=7); self.play(Create(x), run_time=.7); self.wait(self.left(.35)); self.wipe(); w = wheel(4, 1.9, .28).move_to(ORIGIN); self.play(FadeIn(w, scale=.7), run_time=.8); self.play(Rotate(w[0], PI / 2), Rotate(w[1], PI / 2), run_time=1.4)
        self.say("Kami pecahkan y yang besar kepada banyak y kecil. Setiap y menjaga 4 dimensi sahaja. Satu kumpulan ini kami panggil wheel. Kemudian y setiap wheel disambung dalam satu rantai.")
        ws = VGroup(*[wheel().move_to([-4.8 + 3.2 * i, .3, 0]) for i in range(4)]); self.play(FadeOut(w), LaggedStart(*[FadeIn(q, scale=.6) for q in ws], lag_ratio=.3), run_time=1.8); self.show(T("1 wheel = 1 y + 4 dimensi", 24, DIM).move_to([0, -1.6, 0]), rt=.4); self.wait(self.left(.4))
        ch = VGroup(*[ln(ws[i][2], ws[i + 1][2], "#0F7F5A", 6) for i in range(3)]); self.play(LaggedStart(*[Create(q) for q in ch], lag_ratio=.4), run_time=1.2)
        self.say("Mahu embedding lebih besar? Tambah wheel di hujung rantai. Bilangan jiran setiap spin kekal paling banyak 10.")
        g = VGroup(ws, ch); self.play(g.animate.scale(.5).to_edge(LEFT, buff=.5).set_y(.3), run_time=.8); nw = VGroup(*[wheel().scale(.5).move_to(ws[3].get_center() + RIGHT * 1.6 * (i + 1)) for i in range(4)]); pr = ws[3][2]
        for q in nw: self.play(FadeIn(q, shift=LEFT * .3), Create(ln(pr, q[2], "#0F7F5A", 4)), run_time=.45); pr = q[2]
        self.show(wd("jiran maksimum: 10  (had 16)", GRN, 32).move_to([0, -2.5, 0]), rt=.5)


class S06(Doc):
    def construct(self):
        self.say("Ada satu lagi halangan. Kalau s, t dan y bersambung terus, terbentuk segi tiga. Grid Z1 dikemas kini dua warna bergilir-gilir, macam papan catur, dan segi tiga tidak boleh diwarnakan dengan dua warna.")
        self.title("Buang segi tiga, letak pada grid")
        s, t, y = node("s", BLUE_, .5, 32).move_to([-2, -1.4, 0]), node("t", ORG, .5, 32).move_to([2, -1.4, 0]), node("y", PUR, .5, 32).move_to([0, 1.8, 0]); L = VGroup(ln(s, t, INK, 5), ln(s, y, INK, 5), ln(t, y, INK, 5)); self.show(s, t, y, rt=.6); self.play(Create(L), run_time=.8); self.wait(self.left(.45))
        self.play(s[0].animate.set_fill("#222222", 1), s[1].animate.set_color(BG), run_time=.4); self.play(t[0].animate.set_fill("#DDDDDD", 1), run_time=.4); q = wd("warna apa?", RED_, 30).next_to(y, RIGHT, .4); self.play(FadeIn(q), Indicate(y, color=RED_), run_time=.8)
        self.say("Penyelesaiannya: letak spin pembantu di tengah. s dan t tidak lagi bersentuh terus. Mereka berhubung melalui 3 pembantu, dan kesannya pada s, t dan y kekal sama tepat.")
        self.play(FadeOut(q), FadeOut(L), s[0].animate.set_fill(BG, 1), s[1].animate.set_color(INK), t[0].animate.set_fill(BG, 1), run_time=.5)
        a, b, c = [node(k, DIM, .38, 24).move_to(p) for k, p in (("a", [-.9, .1, 0]), ("b", [.9, .1, 0]), ("c", [0, -2.4, 0]))]; self.show(a, b, c, rt=.7); self.play(Create(VGroup(*[ln(u, v, GRN, 4) for u, v in ((a, s), (a, t), (a, y), (b, s), (b, t), (b, y), (c, s), (c, t))])), run_time=1.4)
        k = [(s, "#222222"), (t, "#222222"), (y, "#222222")]; self.wait(self.left(.3)); self.play(*[x[0].animate.set_fill(cc, 1) for x, cc in k], *[x[1].animate.set_color(BG) for x, _ in k], *[x[0].animate.set_fill("#DDDDDD", 1) for x in (a, b, c)], run_time=.7); self.show(wd("dua warna cukup ✓", GRN, 30).move_to([4.6, .6, 0]), rt=.4)
        self.say("Ini susunan sebenar untuk 8 dimensi: 44 spin, 67 sambungan. Setiap titik ialah kedudukan sebenar pada grid Z1 yang ideal.")
        self.wipe(); E, N, n, m = z1(.34, [0, .35, 0], .13); assert (n, m) == (GRAPH["D8"]["spins"], GRAPH["D8"]["edges"]), (n, m); self.play(LaggedStart(*[FadeIn(x, scale=.3) for x in N], lag_ratio=.03), run_time=1.6); self.play(FadeIn(E), run_time=.8)
        lg = VGroup(*[VGroup(Circle(radius=.11, stroke_width=0).set_fill(c, 1), T(x, 20)).arrange(RIGHT, buff=.12) for c, x in ((BLUE_, "s"), (ORG, "t"), (PUR, "y"), ("#8A94A6", "pembantu"), ("#0F7F5A", "rantai"))]).arrange(RIGHT, buff=.5).move_to([0, -2.9, 0]); self.show(lg, T("ideal Z1 grid, bukan run pada chip", 18, DIM).move_to([0, -3.45, 0]), rt=.5)
        self.say("Untuk 64 dimensi, sel yang sama diulang 16 kali: 366 spin. Kami juga sudah semak sampai 256 dimensi, dan semua sambungan masih mematuhi peraturan grid.")
        self.play(FadeOut(E), FadeOut(N), run_time=.4); E, N, n, m = z1(.069, [0, .5, 0], .035, M=16); assert n == GRAPH["by_D"]["64"]["spins"]; self.play(FadeIn(E), LaggedStart(*[FadeIn(x) for x in N], lag_ratio=.004), run_time=2.4); self.show(wd("D = 64: 366 spin", INK, 30).move_to([-3, -1.9, 0]), wd("D = 256: 1,470 spin", INK, 30).move_to([3, -1.9, 0]), rt=.6)
        self.say("Semua wheel kemudian berkongsi satu ralat, iaitu purata jawapan semua y tolak jawapan yang betul. Purata ini masih dikira oleh CPU, bukan oleh spin. Itu had yang perlu kami nyatakan.")
        self.wipe(); ys = VGroup(*[node("y", PUR, .38, 26).move_to([-4.5 + 1.8 * i, 1.5, 0]) for i in range(6)]); ch = VGroup(*[ln(ys[i], ys[i + 1], "#0F7F5A", 5) for i in range(5)]); self.play(FadeIn(ch), FadeIn(ys), run_time=.7); cp = VGroup(RoundedRectangle(width=5.6, height=1.1, corner_radius=.15, color=INK), wd("CPU: purata y − jawapan", INK, 28)).move_to([0, -1.5, 0]); self.play(*[GrowArrow(Arrow(q.get_bottom(), [q.get_x() * .5, -.95, 0], color=DIM, buff=.08, stroke_width=3)) for q in ys], FadeIn(cp), run_time=1.1); self.wait(self.left(.4)); self.show(wd("satu ralat untuk semua wheel", PUR, 28).move_to([0, -2.7, 0]), rt=.4)


class S07(Doc):
    def construct(self):
        self.say("Bila gradient dikira tepat dengan formula, rantai wheel hampir menyamai Word2Vec: antara 95 hingga 99% daripada gainnya. Tetapi ini satu ulangan sahaja, pada data pembangunan yang sudah kami lihat. Jadi ia petunjuk, belum bukti.")
        self.title("Masalah noise")
        d = [(8, 98), (16, 95), (32, 98), (64, 99)]; b = self.bars([(f"D = {k}", v, GRN) for k, v in d], 100, x=-3.4, y=1.9, w=6.8, h=.55, gap=.35, fmt="{:.0f}%", size=26); self.grow(*b, rt=2); self.show(T("gain berbanding Word2Vec, formula tepat, DEV lama, 1 seed", 20, DIM).move_to([0, -2.1, 0]), rt=.4); self.wait(self.left(.5)); self.show(wd("petunjuk, belum bukti", ORG, 30).move_to([0, -2.9, 0]), rt=.4)
        self.say("Ujian sebenar ialah belajar daripada sampel spin sahaja. Kami minta satu AI lain menjadi critic, tugasnya mencari kesilapan. Ia jumpa satu yang besar.")
        self.wipe(); self.show(wd("formula tepat", GRN, 36).move_to([-3.4, .8, 0]), rt=.4); self.play(GrowArrow(Arrow([-1.3, .8, 0], [1.3, .8, 0], color=INK)), run_time=.5); self.show(wd("sampel spin sahaja", PUR, 36).move_to([3.7, .8, 0]), rt=.4); self.wait(self.left(.5)); self.show(wd("critic: “tunggu dulu”", RED_, 34).move_to([0, -1, 0]), rt=.5)
        self.say("Latihan daripada sampel hanya mencapai 42% daripada versi formula. Puncanya noise. Bila suis dikunci hidup, spin lambat bertukar keadaan. 32 sampel berturut-turut cuma bernilai 2 atau 3 sampel bebas.")
        self.wipe(); b = self.bars([("formula", 100, GRN), ("sampel", 42, RED_)], 100, x=-3, y=2.3, w=6.5, h=.6, gap=.35, fmt="{:.0f}%", size=26); self.grow(*b, rt=1.2); self.show(T("ujian critic: D = 8, 1 seed", 18, DIM).move_to([0, .6, 0]), rt=.3); self.wait(self.left(.3))
        run = [1] * 13 + [-1] * 11 + [1] * 8; ds = VGroup(*[dot(v, .14).move_to([-5.7 + i * .368, -.6, 0]) for i, v in enumerate(run)]); self.play(LaggedStart(*[FadeIn(q) for q in ds], lag_ratio=.05), run_time=1.6); self.show(T("32 sampel, tetapi hanya 3 kelompok (gambaran)", 24, INK, True).move_to([0, -1.5, 0]), rt=.4)
        self.say("Pembaikannya begini. Bila suis sudah dikunci, jawapannya sudah diketahui, jadi litar suis tidak diperlukan lagi. Kami guna satu pembantu sahaja untuk membawa coupling itu. Purata sebenarnya kekal sama, tetapi noisenya lebih kurang separuh.")
        self.wipe(); s, t, y = node("s", BLUE_, .42, 28).move_to([-1.8, -.6, 0]), node("t", ORG, .42, 28).move_to([1.8, -.6, 0]), node("y", PUR, .42, 28).move_to([0, 2.1, 0]); a, bb, c = [node(k, DIM, .34, 22).move_to(p) for k, p in (("a", [-.8, .8, 0]), ("b", [.8, .8, 0]), ("c", [0, -1.7, 0]))]
        es = {(u, v): ln(m, n, GRN, 4) for u, v, m, n in (("a", "s", a, s), ("a", "t", a, t), ("a", "y", a, y), ("b", "s", bb, s), ("b", "t", bb, t), ("b", "y", bb, y), ("c", "s", c, s), ("c", "t", c, t))}; self.play(*[FadeIn(q) for q in (s, t, y, a, bb, c, *es.values())], run_time=.8); self.wait(self.left(.35))
        self.play(*[q.animate.set_opacity(0 if k[0] == "a" else .12) for k, q in es.items() if not (k[0] == "a" and k[1] in "st")], *[q.animate.set_opacity(.15) for q in (y, bb, c)], run_time=.9); self.play(a.animate.move_to([0, -.6, 0]), es["a", "s"].animate.put_start_and_end_on([0, -.6, 0], [-1.8, -.6, 0]), es["a", "t"].animate.put_start_and_end_on([0, -.6, 0], [1.8, -.6, 0]), run_time=1); self.show(wd("s – a – t", GRN, 34).move_to([0, -2.6, 0]), T("varians noise fasa hidup: 15.7 → 8.2", 20, DIM).move_to([0, -3.2, 0]), rt=.4)
        self.say("Dengan program baharu ini dan lebih banyak sampel, noise turun daripada 2.3 kali saiz isyarat kepada 0.62 kali.")
        self.wipe(); b = self.bars([("dahulu", 2.3, RED_), ("sekarang", .62, GRN)], 2.3, x=-3, y=1.2, w=6.5, h=.8, gap=.6, fmt="{:.2f}×", size=28); self.grow(*b, rt=1.5); self.show(T("noise ÷ isyarat bagi gradient, D = 8", 20, DIM).move_to([0, -1.6, 0]), rt=.4)
