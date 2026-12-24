from kit import *
U = .5
OFF = [tuple(o) for o in DATA["offsets"]]
G = DATA["gadget"]


def site(x, y, u=U, o=(0, 0)): return np.array([o[0] + u * x, o[1] + u * y, 0])


def board(nx, ny, u=U, o=(0, 0), r=.13):
    d = {}
    for x in range(-nx, nx + 1):
        for y in range(-ny, ny + 1):
            k = (x + y) % 2; d[x, y] = Circle(radius=r, stroke_width=1.5, color="#475467" if not k else LINE).set_fill("#475467" if not k else "#E4E8EF", 1).move_to(site(x, y, u, o))
    return d


class S05(Doc):
    def construct(self):
        self.say("Sekarang, chip. Bayangkan Z1 sebagai papan dam yang besar. Setiap petak ialah satu spin fizikal, dipanggil p-bit.")
        self.title("Peraturan grid Z1"); d = board(9, 5); A = VGroup(*d.values()).shift(DOWN * .3); self.play(LaggedStart(*[FadeIn(x, scale=.3) for x in A], lag_ratio=.006), run_time=2.2); self.src("Graf ideal: Extropic, arXiv:2608.01615, §II.2 · bukan ukuran pada chip")
        self.say("Peraturan pertama: spin hanya boleh bercakap dengan jiran tertentu. Satu langkah ke sisi, atau lompatan dua-satu, dua-tiga dan empat-satu, dipusing ke empat arah. Jumlahnya enam belas jiran.")
        c = d[0, 0]; self.play(c.animate.set_fill(PUR, 1).set_color(PUR).scale(1.5), run_time=.5); L = VGroup(); k = self.left(.62, 8) / 4
        for a, b in ((1, 0), (2, 1), (2, 3), (4, 1)):
            r = [(a, b), (-b, a), (-a, -b), (b, -a)]; n = VGroup(*[ln(c, d[p], PUR, 3) for p in r]); L.add(*n); self.play(Create(n), *[d[p].animate.set_fill("#D9C8F7", 1).set_stroke(PUR, 3) for p in r], run_time=k)
        t = T("16 jiran", 34, PUR, True).move_to([5.8, 2.9, 0]); self.show(t, rt=.4)
        self.say("Peraturan kedua: setiap sambungan pergi dari petak gelap ke petak cerah. Dua petak yang sama warna tidak pernah bersambung.")
        self.play(*[Indicate(d[p], color=GOLD_, scale_factor=1.5) for p in OFF], run_time=1.5); self.play(L.animate.set_color(GOLD_), run_time=.8)
        self.say("Ini berguna. Semua petak gelap boleh dikemas kini serentak, kemudian semua petak cerah, dan ulang. Cara bergilir ini dipanggil block Gibbs sampling.")
        self.play(FadeOut(L, t), *[x.animate.set_fill("#98A2B3", .35).set_stroke("#98A2B3", 1.5) for x in A], c.animate.scale(1 / 1.5).set_fill("#98A2B3", .35).set_color("#98A2B3"), run_time=.6); rng = np.random.default_rng(0)
        P0, P1 = [x for p, x in d.items() if not sum(p) % 2], [x for p, x in d.items() if sum(p) % 2]
        for i in range(max(2, int(self.left(.9, 9) / .95))): self.play(*[x.animate.set_color(q).set_fill(q, 1) for x in (P1 if i % 2 else P0) for q in [rng.choice([UPC, DNC])]], run_time=.6); self.wait(.3)
        self.say("Tetapi peraturan kedua ada akibat besar: segi tiga mustahil. Kalau A gelap, maka B cerah, dan C gelap semula. A dan C sama warna, jadi mereka tidak boleh bersambung.")
        self.play(FadeOut(A), run_time=.4); q = [[-1.8, -1.2, 0], [0, 1.7, 0], [1.8, -1.2, 0]]; N = [node(s, "#475467", .45, 30, f) for s, f in (("A", "#475467"), ("B", None), ("C", "#475467"))]; [n.move_to(p) for n, p in zip(N, q)]; self.wait(self.left(.2, 2))
        self.play(FadeIn(N[0])); self.play(Create(ln(q[0], q[1], INK, 5)), FadeIn(N[1])); self.play(Create(ln(q[1], q[2], INK, 5)), FadeIn(N[2])); self.play(Create(DashedLine(q[0], q[2], color=RED_, stroke_width=6, z_index=-1)), FadeIn(Cross(Square(.5), stroke_color=RED_, stroke_width=8).move_to([0, -1.2, 0])))
        self.say("Kami belum ada chip sebenar. Jadi kami guna THRML, simulator daripada Extropic yang menjalankan block Gibbs sampling pada CPU atau GPU. Peraturan grid pula kami semak dengan kod dan bukti matematik.")
        self.wipe(); X = [T("Kiraan tepat", 28, BLUE_, True), T("THRML (simulator)", 28, PUR, True), T("Chip Z1", 28, DIM, True)]; Y = [T("komputer biasa", 22, DIM), T("sampling pada CPU/GPU", 22, DIM), T("belum diuji", 22, RED_, True)]
        for i, (a, b) in enumerate(zip(X, Y)): x = -4.6 + 4.6 * i; self.show(a.move_to([x, .5, 0]), b.move_to([x, -.2, 0]), *([Arrow([(-3.35, 2)[i - 1], .5, 0], [(-2, 3.6)[i - 1], .5, 0], color=DIM, buff=0)] if i else []), rt=self.left(.22, 2.2))


class S06(Doc):
    def construct(self):
        self.say("Cuba letak IB2 pada papan ini. Selector dan enam spin satu cue saling bersambung, semua dengan semua. Tujuh spin, 21 sambungan.")
        self.title("Memuatkan IB2 pada grid"); P = [np.array([2 * math.cos(PI / 2 + i * TAU / 7), 2 * math.sin(PI / 2 + i * TAU / 7) - .2, 0]) for i in range(7)]; N = [node("h", PUR, .34, 28, PUR)] + [node(f"{i}", BLUE_, .3, 22) for i in range(1, 7)]; [n.move_to(p) for n, p in zip(N, P)]; self.show(*N, rt=1, lag=.1); E = VGroup(*[ln(P[i], P[j], PUR if j == 0 else LINE, 3) for i in range(7) for j in range(i)]); self.play(LaggedStart(*[Create(e) for e in E], lag_ratio=.1), run_time=self.left(.5, 4))
        self.say("Rajah ini penuh dengan segi tiga. Ia melanggar peraturan warna, jadi ia tidak boleh dipasang terus.")
        for a, b, c in ((0, 2, 5), (1, 3, 6), (2, 4, 6)): t = Polygon(P[a], P[b], P[c], color=RED_, stroke_width=6).set_fill(RED_, .18); self.play(Create(t), run_time=.6); self.wait(.35); self.play(FadeOut(t), run_time=.25)
        self.say("Penyelesaiannya satu helah. Ambil satu sambungan antara dua spin, x dan y. Buang wayar itu, dan letak satu spin pembantu, t, di tengah.")
        self.wipe(); x, y = node("x", BLUE_, .45, 34).move_to([-2.6, 1.5, 0]), node("y", BLUE_, .45, 34).move_to([2.6, 1.5, 0]); w = ln(x, y, INK, 7); J = M("J", 44).move_to([0, 1.95, 0]); self.play(FadeIn(x, y), Create(w), FadeIn(J)); self.wait(self.left(.4, 4)); t = node("t", GOLD_, .42, 32, GOLD_).move_to([0, 1.5, 0]); w1, w2 = ln(x, t, GOLD_, 7), ln(t, y, GOLD_, 7); self.play(FadeOut(w, J), FadeIn(t, scale=.4), Create(w1), Create(w2), FadeIn(M("a", 40, GOLD_).move_to([-1.3, 1.9, 0])), FadeIn(M(r"\pm a", 40, GOLD_).move_to([1.3, 1.9, 0])), run_time=1)
        self.say("Biarkan t bergerak bebas. Bila kita jumlahkan kedua-dua keadaannya, kesan pada x dan y sama tepat dengan wayar asal, asalkan kekuatan a dipilih dengan betul.")
        f = M(r"\sum_{t=\pm1} e^{\,a\,t\,x\;\pm\;a\,t\,y}\;=\;C\,e^{\,J\,x\,y}", 54).move_to([0, -.5, 0]); self.play(Write(f), run_time=1.6); self.play(FadeIn(M(r"a=\tfrac12\,\mathrm{arcosh}\!\left(e^{2|J|}\right)", 46, GOLD_).move_to([0, -2, 0])), run_time=.7); self.src("Semakan berangka: ralat ~1e-15 · Z1_CLAIMS_CHECK.md, §2")
        for _ in range(int(self.left(.8, 5) / .8)): self.play(Rotate(t[1], PI), run_time=.45); self.wait(.3)
        self.say("Ulang untuk semua 15 sambungan antara daun. Tujuh spin menjadi 22, tetapi tiada lagi segi tiga. Sekarang dua warna sudah cukup.")
        self.wipe(); u = .62; o = (.93, .1); lv = [tuple(p) for p in G["leaves"]]; S = lambda p: site(*p, u, o)
        R = [np.array([-3.6 + 2.1 * math.cos(PI / 6 + i * PI / 3), -.2 + 2.1 * math.sin(PI / 6 + i * PI / 3), 0]) for i in range(6)]; H = node("h", PUR, .28, 24, PUR).move_to([-3.6, -.2, 0]); LV = [node(str(i + 1), BLUE_, .25, 20).move_to(p) for i, p in enumerate(R)]; self.play(FadeIn(H, *LV), run_time=.4)
        ix = {p: i for i, p in enumerate(lv)}; AX, ed = [], VGroup(); he = VGroup(*[ln(H, l, PUR, 2.5) for l in LV])
        for k, (c, (a, b)) in enumerate(G["aux"]): i, j = ix[tuple(a)], ix[tuple(b)]; m = (R[i] + R[j]) / 2; m = m + (.55 if abs(i - j) == 3 else .2) * np.array([math.cos(k * 2.4), math.sin(k * 2.4), 0]); q = Dot(m, .1, color=GOLD_); AX.append((q, tuple(c), i, j)); ed.add(ln(R[i], m, GOLD_, 1.8), ln(m, R[j], GOLD_, 1.8))
        self.play(Create(he), LaggedStart(*[Create(e) for e in ed], lag_ratio=.05), FadeIn(*[q[0] for q in AX]), run_time=1.8); C1 = VGroup(T("7 → 22 spin", 34, INK, True), T("0 segi tiga", 34, GRN, True), T("2 warna", 34, GRN, True)).arrange(DOWN, buff=.45, aligned_edge=LEFT).move_to([3.2, 0, 0]); self.show(*C1, rt=self.left(.6, 4), lag=.6)
        self.say("Dan inilah susunan yang kami jumpa pada grid Z1 yang ideal: selector di tengah, enam daun, dan 15 pembantu. Setiap garisan ialah sambungan yang dibenarkan.")
        bd = board(6, 4, u, o, .09); bg = VGroup(*bd.values()).set_opacity(.45).set_z_index(-3); self.play(FadeOut(C1, he, ed), FadeIn(bg), run_time=.5); self.play(H.animate.move_to(S((0, 0))), *[l.animate.move_to(S(p)) for l, p in zip(LV, lv)], *[q.animate.scale(1.5).move_to(S(c)) for q, c, _, _ in AX], run_time=1.6)
        z = VGroup(*[ln(S((0, 0)), S(p), PUR, 3) for p in lv], *[ln(S(c), S(lv[k]), GOLD_, 2.5) for _, c, i, j in AX for k in (i, j)]); self.play(LaggedStart(*[Create(e) for e in z], lag_ratio=.05), run_time=self.left(.55, 4)); self.src("Koordinat sebenar daripada carian offset Z1 · grid ideal; tapak lain mesti dimatikan")
        self.say("Cara ini cukup untuk dua cue. Dengan tiga cue, selector memerlukan 18 jiran, sedangkan grid hanya memberi 16.")
        self.wipe(); b = self.bars([("1 cue", 6, GRN), ("2 cue", 12, GRN), ("3 cue", 18, RED_)], 20, x=-3, y=1.3, w=8, fmt="{:.0f}", size=30); self.grow(*b, rt=2); X = -3 + 8 * 16 / 20; self.play(Create(DashedLine([X, 2, 0], [X, -1.1, 0], color=GOLD_, stroke_width=5)), FadeIn(T("had 16 jiran", 26, GOLD_, True).move_to([X, 2.35, 0])))


class S07(Doc):
    def construct(self):
        V = lambda t, s: s * (.13 * t ** 4 - .95 * t ** 2 + 1.74)
        self.say("Susunan sudah ada, tetapi sampling ada masalah lain. Bayangkan bola di dalam dua lembah, satu lembah untuk setiap makna.")
        self.title("Bila sampling tersangkut"); c = curve(lambda t: V(t, 1.6), -2.9, 2.9, 0, -1.6, 1.5, 1, INK); self.play(Create(c), run_time=1); u = ValueTracker(-1.9); b = always_redraw(lambda: Dot([1.5 * u.get_value(), -1.42 + V(u.get_value(), 1.6), 0], .18, color=RED_)); self.add(b); self.show(T("makna A", 26, UPC, True).move_to([-2.9, -2.4, 0]), T("makna B", 26, DNC, True).move_to([2.9, -2.4, 0])); self.src("ilustrasi")
        self.say("Bila coupling kuat, dinding antara lembah menjadi tinggi. Bola tersangkut dalam satu makna, dan sampling memberi jawapan yang salah.")
        for v in (-1.2, -2.4, -1.1, -2.3, -1.3, -1.9)[:max(2, int(self.left(.8, 6) / .75))]: self.play(u.animate.set_value(v), run_time=.7)
        self.say("Penawarnya dipanggil parallel tempering. Kami jalankan lima salinan serentak. Dalam salinan yang lembut, dindingnya rendah, jadi bola mudah menyeberang. Kemudian salinan bertukar tempat.")
        self.wipe(); ks = (1, .7, .5, .35, .25); cs = VGroup(*[curve(lambda t, k=k: V(t, 1.05 * k), -2.75, 2.75, -5.2 + 2.6 * i, -.9, .42, 1, interpolate_color(ManimColor(RED_), ManimColor(BLUE_), i / 4)) for i, k in enumerate(ks)]); us = [ValueTracker(-1.9) for _ in ks]
        B = [always_redraw(lambda i=i, k=k: Dot([-5.2 + 2.6 * i + .42 * us[i].get_value(), -.75 + V(us[i].get_value(), 1.05 * k), 0], .12, color=INK)) for i, k in enumerate(ks)]; self.play(Create(cs), run_time=1); self.add(*B); self.show(*[M(rf"\times{k}", 34, DIM).move_to([-5.2 + 2.6 * i, -1.6, 0]) for i, k in enumerate(ks)], T("kekuatan coupling selector", 22, DIM).move_to([0, -2.2, 0]))
        self.play(us[4].animate.set_value(1.9), us[3].animate.set_value(1.9), run_time=1.6); n = self.left(.75, 5) / 4
        for i in (3, 2, 1, 0): ar = CurvedDoubleArrow([-5.2 + 2.6 * (i + 1), 1.5, 0], [-5.2 + 2.6 * i, 1.5, 0], color=PUR, angle=PI / 3); self.play(Create(ar), us[i].animate.set_value(1.9), us[i + 1].animate.set_value(-1.9 if i % 2 else 1.9), run_time=n)
        self.say("Pada enam contoh ujian yang sukar, semua 21 perbandingan sepadan dengan kiraan tepat. Rantai tunggal dengan bajet yang sama gagal.")
        self.wipe(); q = VGroup(*[Square(.62, color=GRN, stroke_width=2).set_fill(GRN, .8) for _ in range(21)]).arrange_in_grid(3, 7, buff=.18).move_to([0, .5, 0]); self.play(LaggedStart(*[FadeIn(x, scale=.3) for x in q], lag_ratio=.08), run_time=2); self.show(T("21 / 21 sepadan dengan kiraan tepat", 32, GRN, True).move_to([0, -1.5, 0]), T("rantai tunggal: gagal", 26, RED_, True).move_to([0, -2.3, 0]), lag=.8, rt=1.5); self.src("Simulator THRML · SYNTHESIS_HARDWARE_R5.md, R5b")
        self.say("Akhirnya kami latih IB2 dengan THRML di dalam gelung latihan: 300 langkah, tiga ulangan. Tiga ukuran latihannya kekal dalam had yang dibina daripada rujukan klasik. Itulah pencapaian IB2.")
        self.wipe(); steps = [T(s, 27, c, True) for s, c in (("THRML ambil sampel", PUR), ("kira pembetulan", BLUE_), ("pusing tombol h, J", GRN))]; pos = [[-3.9, 1.4, 0], [3.9, 1.4, 0], [0, -1.2, 0]]; [s.move_to(p) for s, p in zip(steps, pos)]; self.show(*steps, rt=1, lag=.3); self.play(LaggedStart(*[Create(CurvedArrow(a, b, color=DIM, angle=-PI / 5)) for a, b in (([-1.8, 1.7, 0], [2, 1.7, 0]), ([4, 1, 0], [2, -1.1, 0]), ([-2, -1.1, 0], [-4, 1, 0]))], lag_ratio=.4), run_time=1.6); self.show(T("300 langkah × 3 ulangan: dalam had rujukan", 28, GRN, True).move_to([0, -2.5, 0])); self.src("Simulator THRML + hos klasik · G4_0_RUN2_RESULT.md")
        self.say("Tetapi pada teks sebenar, IB2 belum mengalahkan model klasik yang setara. Ia menunjukkan laluan latihan ini boleh dibuat, bukan bahawa ia lebih pandai. Dan kami mahukan sesuatu yang lebih besar: seluruh kamus.")
        self.wipe(); b = self.bars([("IB2", .559, PUR), ("model klasik", .574, BLUE_)], .8, x=-2.2, y=1.4, w=6); self.grow(*b); self.show(T("AUC, 35 pasangan pseudoword: tiada kelebihan", 24, DIM).move_to([0, -.5, 0])); self.wait(self.left(.4, 5)); self.show(T("Seterusnya: 150,000 perkataan", 34, INK, True).move_to([0, -1.9, 0])); self.src("ASTRA_WORD2ENERGY_ARCH_PLAN.md, S1")
