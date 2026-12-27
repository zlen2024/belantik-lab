from b04 import *
import terra as TR
GB = json.loads((ROOT / "build/gibbs.json").read_text()); NM = [n["name"] for n in GRAPH["nodes"]]
from w2e import Word2Energy
MD = Word2Energy()


class Terrain:
    """An image of the surface that follows value trackers: surface index, yaw. Labels and ball use the same projection."""
    def __init__(s, sc, Zs, view, k=0.0):
        s.Zs, s.v, s.k, s.yaw = Zs, view, ValueTracker(k), ValueTracker(view.yaw); s.key = None; s.im = ImageMobject(np.dstack([TR.draw(s.Z(), view), np.full((720, 1280), 255, np.uint8)])); s.im.height = 8; s.im.set_z_index(-5); s.im.add_updater(s.up); sc.add(s.im)
    def Z(s): k = s.k.get_value(); i = min(int(k), len(s.Zs) - 2) if len(s.Zs) > 1 else 0; return s.Zs[i] + (k - i) * (s.Zs[min(i + 1, len(s.Zs) - 1)] - s.Zs[i])
    def up(s, m):
        s.v.yaw = s.yaw.get_value(); key = (round(s.v.yaw, 4), round(s.k.get_value(), 4))
        if key != s.key: s.key = key; m.pixel_array = np.dstack([TR.draw(s.Z(), s.v), np.full((720, 1280), 255, np.uint8)])
    def at(s, x, y, z=None, dz=0.): s.v.yaw = s.yaw.get_value(); q = s.v.proj(x, y, (TR.height(s.Z(), x, y) if z is None else z) + dz); return np.array([q[0], q[1], 0])
    def word(s, w, dx=0., dy=.75, color=INK, e=None):
        """Dot on the surface with a stem and label. e = exact energy, printed."""
        x, y = TR.MAP[TR.ID[w]]; t = VGroup(wd(w, color, 25), *([T(f"{e:+.2f}".replace("-", "−"), 17, DIM)] if e is not None else [])).arrange(DOWN, buff=.04); bg = BackgroundRectangle(t, color=BG, fill_opacity=.82, buff=.05); g = VGroup(Dot(radius=.07, color=color), Line(ORIGIN, UP, color=color, stroke_width=2), VGroup(bg, t))
        def f(m): p = s.at(x, y); q = p + np.array([dx, dy, 0]); m[0].move_to(p); m[1].put_start_and_end_on(p, q); m[2].move_to(q + UP * .2)
        f(g); g.add_updater(f); return g


class S06b(Doc):
    def construct(self):
        self.say("Mari lihat apa yang berlaku di atas chip. Ini 271 spin kami, pada tapaknya dalam grid Z1. Warna setiap spin menunjukkan nilainya sekarang: biru, atau oren.")
        self.title("Di atas chip: energy turun ke lembah"); at = {n["name"]: n["xy"] for n in GRAPH["nodes"]}; X = np.array([at[n] for n in NM], float); 
        if np.ptp(X[:, 1]) > np.ptp(X[:, 0]): X = X[:, ::-1]
        lo, hi = X.min(0), X.max(0); k = min(8.6 / (hi[0] - lo[0]), 3.5 / (hi[1] - lo[1])); O = np.array([-2.7, 1.3, 0]); P = np.c_[(X - (lo + hi) / 2) * k, np.zeros(len(X))] + O; ix = {n: i for i, n in enumerate(NM)}; S = GB["states"]; E = GB["energy"]
        br = VGroup(*[Line(P[ix[e["u"]]], P[ix[e["v"]]], color=LINE, stroke_width=1.2) for e in GRAPH["edges"]]); r = min(.075, .42 * k); D = VGroup(*[Circle(radius=r, stroke_width=0).set_fill(LINE, 1).move_to(p) for p in P]); fr = Rectangle(width=(hi[0] - lo[0]) * k + .4, height=(hi[1] - lo[1]) * k + .35, color=INK, stroke_width=3).move_to(O)
        W = [i for i, n in enumerate(NM) if n in W0]; Xw = X[W]; a0, a1 = Xw.min(0) - 1, Xw.max(0) + 1; kz = min(3.6 / (a1[0] - a0[0] + 1), 3.9 / (a1[1] - a0[1] + 1)); Oz = np.array([4.6, 1.3, 0]); pz = lambda q: np.array([*((np.array(q, float) - (a0 + a1) / 2) * kz), 0]) + Oz
        bd = VGroup(*[Square(kz, stroke_width=0).set_fill("#D5DCE7" if (int(i) + int(j)) % 2 == 0 else "#F5F7FA", 1).move_to(pz((i, j))) for i in np.arange(a0[0], a1[0] + 1) for j in np.arange(a0[1], a1[1] + 1)]); PZ = {i: pz(X[i]) for i in W}; be = VGroup(*[Line(PZ[ix[u]], PZ[ix[v]], color=INK, stroke_width=1.6) for u, v, _ in E0]); DZ = VGroup(*[Circle(radius=kz * .42, stroke_width=1.2, color=INK).set_fill(LINE, 1).move_to(PZ[i]) for i in W])
        zf = Rectangle(width=(a1[0] - a0[0] + 1) * kz, height=(a1[1] - a0[1] + 1) * kz, color=PUR, stroke_width=3).move_to(Oz); w0 = SurroundingRectangle(VGroup(*[D[i] for i in W]), color=PUR, buff=.04, stroke_width=2.5); cn = DashedLine(w0.get_right(), zf.get_left(), color=PUR, stroke_width=1.5)
        self.on("Ini 271"); self.play(Create(fr), FadeIn(br), FadeIn(D), run_time=1); self.play(Create(w0), Create(cn), FadeIn(bd), FadeIn(be), FadeIn(DZ), Create(zf), run_time=.8); self.on("Warna setiap")
        def paint(s):
            for d, v in zip(D, s): d.set_fill(UPC if v > 0 else DNC, 1)
            for d, i in zip(DZ, W): d.set_fill(UPC if s[i] > 0 else DNC, 1)
        self.play(*[d.animate.set_fill(UPC if v > 0 else DNC, 1) for d, v in zip(D, S[0])], *[d.animate.set_fill(UPC if S[0][i] > 0 else DNC, 1) for d, i in zip(DZ, W)], run_time=.6)
        self.say("Mula-mula, kita muatkan field bagi music dan song. Semua spin bermula rawak, jadi energy masih tinggi.")
        self.on("music"); a = VGroup(wd("s  ←  music", BLUE_, 26), wd("t  ←  song", ORG, 26)).arrange(DOWN, aligned_edge=LEFT, buff=.2).move_to([-5.4, -1.5, 0]); self.show(a, rt=.5)
        n = 60; x0, x1, y0, y1 = -2.8, 6.3, -3.3, -.85; mp = lambda i, e: np.array([x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * (e + 330) / 360, 0]); axs = VGroup(Line([x0, y0, 0], [x1, y0, 0], color=DIM, stroke_width=2), Line([x0, y0, 0], [x0, y1, 0], color=DIM, stroke_width=2), T("energy", 20, DIM).move_to([x0 - .65, y1 - .1, 0]), T("masa", 20, DIM).move_to([x1 + .1, y0 - .22, 0])); self.play(FadeIn(axs), run_time=.3); d = Dot(mp(0, E[0]), .1, color=RED_); self.on("energy masih"); lb = wd("tinggi", RED_, 24).next_to(d, RIGHT, .15); self.show(d, lb, rt=.4)
        self.say("Sekarang ia mula bertukar. Semua petak gelap dahulu, kemudian semua petak cerah. Lihat garis di bawah. Selepas beberapa pusingan sahaja, energy jatuh dengan cepat.")
        self.play(FadeOut(lb), run_time=.2); q = ValueTracker(0); tr = VMobject(color=BLUE_, stroke_width=4); last = [-1]
        def up(m):
            v = q.get_value(); i = int(v); pts = [mp(j, E[j]) for j in range(i + 1)] + [mp(v, E[i] + (v - i) * (E[min(i + 1, len(E) - 1)] - E[i]))]; m.set_points_as_corners(pts); d.move_to(pts[-1]).set_color(BLUE_ if v > 2 else RED_)
            if i != last[0]: last[0] = i; paint(S[i])
        [m.add_updater(lambda m: None) for m in (D, DZ, d)]; tr.add_updater(up); self.add(tr);   # dummy updaters: Manim would otherwise treat the spins as a static background
        self.on("Semua petak gelap"); self.play(q.animate.set_value(1.01), run_time=1.2, rate_func=linear); self.on("kemudian semua"); self.play(q.animate.set_value(2.01), run_time=1.2, rate_func=linear); self.on("Lihat garis"); self.play(q.animate.set_value(20), run_time=max(3, self.left(.95, 9)), rate_func=linear)
        self.say("Energy tidak berhenti pada satu nombor. Ia terus bergoyang di dasar lembah, sebab gegaran tidak pernah hilang. Goyangan itulah sampel yang kita bilang. Ini rakaman daripada simulator, bukan chip sebenar.")
        self.play(q.animate.set_value(44), run_time=max(2, self.left(.6, 8)), rate_func=linear); self.on("Goyangan itulah"); self.show(wd("goyangan di dasar = sampel", GRN, 24).move_to([1.8, -1.5, 0]), rt=.4); self.play(q.animate.set_value(59.9), run_time=max(2, self.left(.92, 9)), rate_func=linear); [m.clear_updaters() for m in (tr, D, DZ, d)]


SN = [(int(p.stem[1:]), np.load(p)) for p in sorted((ROOT / "build/snap").glob("q*.npz"))]


class S07b(Doc):
    def construct(self):
        iM = TR.ID["music"]; Hs = np.array([z["e"][0, iM] for _, z in SN]); Es = [TR.energies(z["e"][0, iM], z["e"][1]) for _, z in SN]; gain = np.array([float(z["gain"]) for _, z in SN]); Q = np.array([q for q, _ in SN]) * 40960
        assert len(SN) == 16 and Q[-1] == 4792320
        self.say("Sekarang, kita tonton model ini belajar. Ini landscape bagi music sebelum latihan. Ia rata, sebab semua field masih kecil dan rawak.")
        self.title("Menonton model belajar"); t = Terrain(self, [TR.surface(e) for e in Es], TR.View(.55, .66, 3.5, -2.3, .25, .42)); self.play(FadeIn(t.im), run_time=.8)
        def line(): k = t.k.get_value(); i = min(int(k), 14); return Q[i] + (k - i) * (Q[i + 1] - Q[i])
        n = DecimalNumber(0, num_decimal_places=0, group_with_commas=True, font_size=34, color=INK).move_to([4.9, 2.95, 0]); n.add_updater(lambda m: m.set_value(line()).move_to([4.9, 2.95, 0])); self.add(n); self.show(T("pasangan sebenar dilatih", 20, DIM).move_to([4.9, 2.5, 0]), rt=.3); self.on("Ia rata"); self.show(wd("rata", DIM, 30).move_to([-2.3, 2.5, 0]), rt=.3); fl = self.mobjects[-1]
        self.say("Pasangan demi pasangan masuk, dan permukaannya mula berubah. Perkataan yang selalu berjiran dengan music menarik lantai ke bawah. Di situlah lembah terbentuk.")
        self.play(FadeOut(fl), run_time=.2); self.play(t.k.animate.set_value(7), t.yaw.animate.set_value(.75), run_time=max(2, self.left(.42, 8)), rate_func=linear); self.on("Perkataan yang"); W = [t.word(w, dx, dy, GRN) for w, dx, dy in (("album", -.9, 1.5), ("song", 1.0, 1.35))]; self.play(*[FadeIn(w) for w in W], run_time=.4); self.play(t.k.animate.set_value(11), t.yaw.animate.set_value(.9), run_time=max(2, self.left(.9, 9)), rate_func=linear)
        self.say("Di sebelahnya ialah 48 field milik music. Semuanya bermula hampir kosong, kemudian masing-masing bergerak ke biru, atau ke oren. Field berubah, maka landscape pun berubah.")
        B = VGroup(*[Rectangle(width=.075, height=.02, stroke_width=0) for _ in range(48)]); y0 = .75
        def bars(m):
            k = kk.get_value(); i = min(int(k), 14); h = Hs[i] + (k - i) * (Hs[i + 1] - Hs[i])
            for j, (b, v) in enumerate(zip(m, h)): a = max(.02, abs(v) * .5); b.become(Rectangle(width=.075, height=a, stroke_width=0).set_fill(UPC if v > 0 else DNC, 1).move_to([2.75 + j * .083, y0 + (a if v > 0 else -a) / 2, 0]))
        kk = ValueTracker(0); bars(B); B.add_updater(bars); self.add(B); self.show(Line([2.65, y0, 0], [6.75, y0, 0], color=DIM, stroke_width=1.5), T("48 field music", 20, DIM).move_to([4.9, 1.95, 0]), rt=.3); self.on("kemudian masing"); self.play(kk.animate.set_value(11), run_time=2.6, rate_func=linear); self.on("Field berubah"); self.play(kk.animate.set_value(13), t.k.animate.set_value(13), t.yaw.animate.set_value(1.0), run_time=max(1.5, self.left(.9, 6)), rate_func=linear)
        self.say("Kemampuannya membezakan pasangan sebenar daripada rawak turut naik. Ini ulangan latihan yang sebenar. Untuk babak ini sahaja, kami guna gradient tepat supaya perubahannya mudah dilihat.")
        ax0 = np.array([2.9, -3.0, 0]); f = lambda q, g: ax0 + np.array([4.0 * q / Q[-1], 1.9 * g / .11, 0]); self.show(Line(ax0, ax0 + RIGHT * 4.1, color=DIM, stroke_width=2), Line(ax0, ax0 + UP * 2.1, color=DIM, stroke_width=2), T("kelebihan berbanding meneka", 20, DIM).move_to([4.9, -.65, 0]), rt=.3); c = VMobject(color=GRN, stroke_width=5); pts = [f(q, g) for q, g in zip(Q, gain)]
        def cu(m):
            k = kk.get_value(); i = min(int(k), 14); m.set_points_as_corners(pts[:i + 1] + [pts[i] + (k - i) * (pts[i + 1] - pts[i])])
        c.set_points_as_corners(pts[:14]); self.play(Create(c), run_time=1.6); c.add_updater(cu); self.play(kk.animate.set_value(14.999), t.k.animate.set_value(14.999), t.yaw.animate.set_value(1.15), run_time=max(2, self.left(.6, 6)), rate_func=linear); self.on("Untuk babak"); self.show(T("gradient tepat, data dan seed sama. Permukaan dilicinkan daripada energy sebenar 5,000 perkataan", 17, DIM).move_to([-6.7, -3.78, 0], aligned_edge=LEFT), rt=.3)
        for m in (t.im, n, B, c, *W): m.clear_updaters()


class S08b(Doc):
    def construct(self):
        em, ew = MD.landscape("music"), MD.landscape("war"); Z = [TR.surface(em), TR.surface(ew)]
        self.say("Kalau semua 5,000 perkataan disusun di atas satu peta, landscape itu nampak begini. Setiap perkataan ada tempatnya sendiri. Ketinggiannya ialah energy.")
        self.title("Landscape 3D daripada model sebenar"); t = Terrain(self, Z, TR.View(.2, .62, 4.3, 0, .35, .38)); self.play(FadeIn(t.im), run_time=.8); lab = wd("music", BLUE_, 38).move_to([5.6, 3.1, 0]); self.show(lab, rt=.3); self.src("Permukaan dilicinkan daripada energy sebenar. Peta: t-SNE. Bola ialah gambaran"); self.play(t.yaw.animate.set_value(.75), run_time=max(2, self.left(.9, 9)), rate_func=linear)
        self.say("Letakkan satu bola di atas bukit. Gegaran menolaknya ke sana sini, dan sedikit demi sedikit ia turun ke lembah. Di sekitar lembah itu ada album, song dan pop.")
        def best(Z, start): 
            c = [TR.roll(Z, start, 700, s) for s in range(60)]; return min(c, key=lambda p: TR.height(Z, *p[-1]))
        hi = TR.MAP[np.argsort(-em)[:200]]; p0 = hi[np.argmax(np.abs(hi - TR.MAP[TR.ID["album"]]).sum(1) * (np.abs(hi).max(1) < .8))]; A = best(Z[0], p0); u = ValueTracker(0); path = [A]
        ball = VGroup(Circle(radius=.17, stroke_width=0).set_fill("#C62F45", 1), Circle(radius=.05, stroke_width=0).set_fill(BG, .8).shift([-.05, .06, 0]))
        def bu(m): q = path[0]; i = u.get_value(); xy = q[min(int(i), len(q) - 1)]; m.move_to(t.at(*xy) + UP * .16)
        bu(ball); self.play(FadeIn(ball), run_time=.3); ball.add_updater(bu); self.on("Gegaran menolaknya"); self.play(u.animate.set_value(700), t.yaw.animate.set_value(1.15), run_time=max(3, self.left(.62, 9)), rate_func=linear); self.on("Di sekitar"); W = [t.word(w, dx, dy, GRN, em[TR.ID[w]]) for w, dx, dy in (("album", -1.7, 1.0), ("song", 1.6, 1.2), ("pop", 0, 1.9))]; self.play(LaggedStart(*[FadeIn(w) for w in W], lag_ratio=.4), run_time=1.2)
        self.say("Sekarang, tukar kepada war. Lembah tadi tertutup, dan lembah lain terbuka. Bola itu pun berpindah, ke kawasan troops, army dan forces.")
        for w in W: w.clear_updaters()
        self.on("tukar kepada"); l2 = wd("war", BLUE_, 38).move_to([5.6, 3.1, 0]); self.play(*[FadeOut(w) for w in W], FadeOut(lab), FadeIn(l2), run_time=.3); self.on("Lembah tadi"); self.play(t.k.animate.set_value(.9999), t.yaw.animate.set_value(1.3), run_time=2.2); B = best(Z[1], A[-1]); path[0] = B; u.set_value(0); self.play(u.animate.set_value(700), t.yaw.animate.set_value(1.5), run_time=max(2.5, self.left(.5, 7)), rate_func=linear)
        W = [t.word(w, dx, dy, GRN, ew[TR.ID[w]]) for w, dx, dy in (("troops", -1.7, 1.0), ("army", 1.6, 1.2), ("forces", 0, 1.9))]; self.on("troops"); self.play(LaggedStart(*[FadeIn(w) for w in W], lag_ratio=.4), run_time=1.1)
        for m in (t.im, ball, *W): m.clear_updaters()


class S08c(Doc):
    def construct(self):
        I = GB["infer"]; a, b = I["song"], I["river"]; assert round(100 * a["sampled"]) == 52 and round(100 * b["sampled"]) == 5, (a["sampled"], b["sampled"])
        self.say("Bagaimana pula dengan inference, iaitu menggunakan model yang sudah siap belajar? Kita tanya satu soalan: adakah music dan song selalu berjiran?")
        self.title("Inference: spin y mengundi"); self.on("adakah music"); qn = VGroup(wd("music", BLUE_, 42), wd("+", DIM, 36), wd("song", ORG, 42), wd("?", PUR, 46)).arrange(RIGHT, buff=.4).move_to([0, .4, 0]); self.show(*qn, rt=.7)
        self.say("Field kedua-dua perkataan dimuatkan ke dalam graf. Kemudian spin dibiarkan bertukar. Kita hanya perhatikan 16 spin y. Setiap kali y menjadi biru, itu satu undi untuk pasangan sebenar.")
        self.play(qn.animate.scale(.7).move_to([-4.6, 2.5, 0]), run_time=.5); ys = VGroup(*[Circle(radius=.24, color=PUR, stroke_width=3).set_fill(LINE, 1).move_to([-5.7 + .76 * i, 1.4, 0]) for i in range(16)]); ch = Line(ys[0].get_center(), ys[-1].get_center(), color=LINE, stroke_width=4, z_index=-1); self.on("dimuatkan"); self.show(ch, *ys, rt=.8, lag=.05); self.show(T("16 spin y", 22, PUR, True).move_to([5.0, 1.93, 0]), rt=.2)
        def vote(z, sec, k0=0):
            for k in range(max(1, int(sec / .32))): self.play(*[c.animate.set_fill(UPC if v > 0 else DNC, 1) for c, v in zip(ys, z["hubs"][(k0 + k) % 40])], run_time=.14); self.wait(.18)
        self.on("Kemudian spin"); vote(a, self.left(.55, 6)); self.on("Setiap kali"); self.show(wd("biru = undi “sebenar”", UPC, 26).move_to([3.4, 2.65, 0]), rt=.3); vote(a, self.left(.92, 6), 15)
        self.say("Semakin banyak sampel, semakin stabil puratanya. Untuk music dan song, y menjadi biru kira-kira 52 peratus daripada masa.")
        x0, y0 = -4.6, -3.1; f = lambda i, p: np.array([x0 + 8.2 * i / 11, y0 + 3.3 * p / .8, 0]); self.show(Line([x0, y0, 0], [x0 + 8.4, y0, 0], color=DIM, stroke_width=2), Line([x0, y0, 0], [x0, y0 + 3.4, 0], color=DIM, stroke_width=2), T("% biru", 20, DIM).move_to([x0 - .7, y0 + 3.2, 0]), T("semakin banyak sampel →", 20, DIM).move_to([x0 + 6.8, y0 - .28, 0]), rt=.3); base = DashedLine(f(0, 1 / 6), f(11, 1 / 6), color=DIM, stroke_width=2)
        L = lambda z, c: VMobject(color=c, stroke_width=5).set_points_as_corners([f(i, p) for i, p in enumerate(z["running"])]); la = L(a, UPC); self.play(Create(la), run_time=2, rate_func=linear); self.on("52 peratus"); self.show(wd("song: 52%", UPC, 28).next_to(la.get_end(), RIGHT, .2), rt=.4)
        self.say("Cuba pula music dan river. Kali ini y hampir sentiasa oren. Hanya 5 peratus biru. Kalau tiada bukti langsung, angkanya kira-kira 17 peratus. Jadi song jauh di atas, dan river jauh di bawah.")
        rv = wd("river", ORG, 29).move_to(qn[2]); self.play(FadeOut(qn[2]), FadeIn(rv), run_time=.3); vote(b, 2.4); lb = L(b, DNC); self.on("Hanya 5"); self.play(Create(lb), run_time=1); self.show(wd("river: 5%", DNC, 28).next_to(lb.get_end(), RIGHT, .2), rt=.3); self.on("Kalau tiada"); self.play(Create(base), FadeIn(T("tiada bukti: 17%", 22, DIM).next_to(base, RIGHT, .2)), run_time=.6); vote(b, self.left(.9, 6), 12)
