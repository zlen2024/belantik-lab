from b02 import *
PET = dict(a=(1, -.75), b=(1, .75), s=(2.1, -.75), t=(2.1, .75), c=(3, 0)); COL = dict(y=PUR, s=BLUE_, t=ORG, a="#667085", b="#667085", c="#667085", r="#98A2B3")
assert len(GRAPH["nodes"]) == 271 and len(GRAPH["edges"]) == 414


def pos(n, u=1.0, o=(0, 0)):
    if n[0] == "y": return np.array([*o, 0.0])
    r, l = PET[n[0]]; q = math.radians(90 + 120 * (int(n[1:]) % 3)); return np.array([o[0] + u * (r * math.cos(q) + l * math.sin(q)), o[1] + u * (r * math.sin(q) - l * math.cos(q)), 0])


W0 = ["y0"] + [c + str(i) for i in range(3) for c in "stabc"]; E0 = [(e["u"], e["v"], e["J"]) for e in GRAPH["edges"] if e["u"] in W0 and e["v"] in W0]; assert len(E0) == 24


def edge(a, b, J, w=1.0, col=None):
    k = dict(color=col or (INK if J > 0 else RED_), stroke_width=w * (1.5 + 3 * abs(J)), z_index=-1); return Line(a, b, **k) if J > 0 else DashedLine(a, b, dash_length=.09, **k)


class S06(Doc):
    def construct(self):
        self.say("Kami tiru permainan yang sama, tetapi kali ini spin yang menjawab. Setiap perkataan dapat 48 nombor. Bezanya, setiap nombor menjadi field pada satu spin. Perkataan tengah guna spin s. Perkataan jiran guna spin t.")
        self.title("Permainan sama, spin yang menjawab")
        self.on("Setiap perkataan"); self.show(wd("48 field setiap perkataan", PUR, 30).move_to([0, 2.7, 0]), rt=.4)
        for w, k, c, y, ph in (("music", "s", BLUE_, 1.0, "Perkataan tengah"), ("band", "t", ORG, -1.3, "Perkataan jiran")): self.on(ph); self.show(wd(w, c, 34).move_to([-5.4, y, 0]), *[node(k, c, .36, 24).move_to([-3.2 + i * 1.1, y, 0]) for i in range(7)], T("…  48", 28, DIM).move_to([5.3, y, 0]), rt=.9, lag=.08)
        self.say("Kemudian ada spin y, si penjawab. y biru bermaksud pasangan sebenar. y oren bermaksud rawak. y juga ialah suis. Bila ia biru, coupling antara s dan t hidup. Bila ia oren, coupling itu mati.")
        self.wipe(); s, t, y = node("s", BLUE_, .6, 36).move_to([-3, -.8, 0]), node("t", ORG, .6, 36).move_to([3, -.8, 0]), node("y", PUR, .65, 40).move_to([0, 1.6, 0]); self.show(s, t, y, rt=.6); O = DashedLine(s.get_right(), t.get_left(), color=LINE, stroke_width=4); L = Line(s.get_right(), t.get_left(), color=GRN, stroke_width=10)
        def sety(c): return [y[0].animate.set_fill(c, 1).set_color(c), y[1].animate.set_color(BG)]
        a, b = wd("biru = sebenar", UPC, 28).move_to([3.6, 1.95, 0]), wd("oren = rawak", DNC, 28).move_to([3.6, 1.3, 0]); self.on("y biru"); self.play(*sety(UPC), FadeIn(a), run_time=.4); self.on("y oren"); self.play(*sety(DNC), FadeIn(b), run_time=.4); self.on("y juga"); self.play(FadeIn(O), run_time=.3); h, d = wd("coupling hidup", GRN, 28).move_to([0, -1.7, 0]), wd("coupling mati", DIM, 28).move_to([0, -1.7, 0])
        self.on("Bila ia biru"); self.play(*sety(UPC), Create(L), FadeIn(h), run_time=.5); self.on("Bila ia oren"); self.play(*sety(DNC), Uncreate(L), FadeOut(h), FadeIn(d), run_time=.5)
        self.say("Tetapi satu coupling hanya boleh menyambung dua spin, sedangkan suis ini melibatkan tiga. Jadi kami tambah tiga spin pembantu: a, b dan c. Hasilnya satu heksagon, tanpa sebarang segi tiga. Jadi ia sesuai dengan papan catur.")
        self.wipe(); Q = {n: pos(n, 1.75, (0, -2.6)) for n in ("y0", "s0", "t0", "a0", "b0", "c0")}; N = {n: node(n[0], COL[n[0]], .36, 26).move_to(p) for n, p in Q.items()}; self.show(N["y0"], N["s0"], N["t0"], rt=.5); self.on("Jadi kami tambah"); self.show(N["a0"], N["b0"], N["c0"], rt=.6); ee = [(u, v, J) for u, v, J in E0 if u in Q and v in Q]; assert len(ee) == 8; self.play(LaggedStart(*[Create(edge(Q[u], Q[v], J, 1.3)) for u, v, J in ee], lag_ratio=.12), run_time=1.3)
        self.show(VGroup(VGroup(Line(ORIGIN, RIGHT * .8, color=INK, stroke_width=5), T("suka sama", 22)).arrange(RIGHT, buff=.2), VGroup(DashedLine(ORIGIN, RIGHT * .8, color=RED_, stroke_width=5), T("suka berlawanan", 22)).arrange(RIGHT, buff=.2)).arrange(DOWN, aligned_edge=LEFT, buff=.25).move_to([5, .3, 0]), rt=.3); self.on("Hasilnya"); hx = Polygon(*[Q[n] for n in ("y0", "a0", "s0", "c0", "t0", "b0")], color=PUR, stroke_width=0).set_fill(PUR, .12).set_z_index(-2); self.play(FadeIn(hx), run_time=.5); self.on("Jadi ia sesuai"); self.play(*[N[n][0].animate.set_fill("#3B465A" if n[0] in "yst" else "#E4E9F1", 1) for n in N], *[N[n][1].animate.set_color(BG if n[0] in "yst" else INK) for n in N], run_time=.6)
        self.say("Tiga heksagon berkongsi satu y. Kemudian 16 kumpulan seperti ini disambung menjadi satu rantai. Jumlahnya 271 spin, dengan hanya 414 coupling. Kalau setiap spin bersambung dengan semua yang lain, ia perlukan lebih 36,000.")
        assert 271 * 270 // 2 == 36585
        self.wipe(); F = VGroup(*[edge(pos(u, .88, (0, .1)), pos(v, .88, (0, .1)), J, .8) for u, v, J in E0], *[node(n[0], COL[n[0]], .22, 18).move_to(pos(n, .88, (0, .1))) for n in W0]); self.play(FadeIn(F), run_time=.7); self.on("Kemudian 16"); ctr = [(-5.6 + 1.6 * (i % 8), 1.75 if i < 8 else -.15) for i in range(16)]; ctr = ctr[:8] + ctr[8:][::-1]
        mini = [VGroup(*[Line(pos(u, .23, o), pos(v, .23, o), color=LINE, stroke_width=1.2) for u, v, J in E0], *[Dot(pos(n, .23, o), .045 if n != "y0" else .08, color=COL[n[0]]) for n in W0]) for o in ctr]
        self.play(ReplacementTransform(F, mini[0]), run_time=.7); self.play(LaggedStart(*[AnimationGroup(FadeIn(mini[i]), Create(Line([*ctr[i - 1], 0], [*ctr[i], 0], color=PUR, stroke_width=4, z_index=-1))) for i in range(1, 16)], lag_ratio=.15), run_time=2); self.on("Jumlahnya"); self.show(wd("271 spin", BLUE_, 32).move_to([-4.6, -2.2, 0]), rt=.3); self.on("414"); self.show(wd("414 coupling", GRN, 32).move_to([0, -2.2, 0]), rt=.3); self.on("Kalau setiap"); self.show(wd("penuh: 36,585", RED_, 32).move_to([4.6, -2.2, 0]), rt=.4)
        self.say("Spin yang paling sibuk hanya ada 8 jiran, jauh di bawah had 16. Kami semak susunannya pada grid Z1 yang ideal, dan ia muat. Jadual 5,000 perkataan pula tidak masuk ke dalam chip. Ia kekal di dalam memory. Hanya field bagi satu pasangan dimuatkan pada satu masa.")
        deg = {}; [deg.__setitem__(k, deg.get(k, 0) + 1) for e in GRAPH["edges"] for k in (e["u"], e["v"])]; assert max(deg.values()) == 8
        self.wipe(); X = np.array([n["xy"] for n in GRAPH["nodes"]], float); at = {n["name"]: n["xy"] for n in GRAPH["nodes"]}; lo, hi = X.min(0), X.max(0); 
        if hi[1] - lo[1] > hi[0] - lo[0]: sw = lambda p: np.array([p[1], p[0]], float)
        else: sw = lambda p: np.array(p, float)
        lo, hi = sw(lo), sw(hi); k = min(12.6 / (hi[0] - lo[0]), 3.4 / (hi[1] - lo[1])); P = {n: np.array([*((sw(p) - (lo + hi) / 2) * k), 0]) + UP * 1.2 for n, p in at.items()}
        fr = Rectangle(width=(hi[0] - lo[0]) * k + .4, height=(hi[1] - lo[1]) * k + .4, color=INK, stroke_width=3).move_to(UP * 1.2); br = VGroup(*[Line(P[e["u"]], P[e["v"]], color=LINE, stroke_width=1.3) for e in GRAPH["edges"]], *[Dot(p, .042, color=COL[n[0]]) for n, p in P.items()])
        self.show(wd("paling sibuk: 8 jiran  (had 16)", GRN, 28).move_to([0, -1.5, 0]), rt=.4); self.on("Kami semak"); self.play(Create(fr), FadeIn(br), run_time=1.2); self.show(T("271 tapak sebenar dalam model, grid Z1 ideal. Belum dijalankan pada chip", 18, DIM).move_to([0, -1.02, 0]), rt=.2)
        self.on("Jadual 5,000"); mem = VGroup(RoundedRectangle(width=4.2, height=1.1, corner_radius=.12, color=PUR, stroke_width=4), wd("memory: 5,000 perkataan", PUR, 22)).move_to([-4.2, -2.6, 0]); self.show(mem, rt=.4); self.on("Hanya field"); self.play(GrowArrow(Arrow(mem.get_right(), [1.2, -2.6, 0], color=PUR, buff=.15)), FadeIn(wd("field satu pasangan ke chip", PUR, 24).move_to([4, -2.6, 0])), run_time=.7)


class S07(Doc):
    def construct(self):
        self.say("Latihannya begini. Pilih satu pasangan perkataan. Mula-mula, tetapkan y biru, dan kira berapa kerap setiap spin menjadi biru. Kemudian tetapkan y oren, dan kira sekali lagi.")
        self.title("Belajar dengan membilang sampel"); g = np.random.default_rng(6); R = {}
        for ph, x, c, p, lab in (("Mula-mula", -3.6, UPC, .72, "y ditetapkan biru"), ("Kemudian tetapkan", 3.6, DNC, .5, "y ditetapkan oren")):
            self.on(ph); y = node("y", PUR, .42, 28, c).move_to([x, 2.0, 0]); d = VGroup(*[dot(g.choice([-1, 1]), .2).move_to([x - 1.5 + i * .6, .8 - j * .6, 0]) for i in range(6) for j in range(3)]); self.show(y, d, wd(lab, c, 26).move_to([x, -1.35, 0]), rt=.5); flick(self, d, p, 2.4, int(x) + 9, step=.4); R[x] = d
        self.show(T("kekerapan contoh", 18, DIM).move_to([0, -3.1, 0]), rt=.2)
        self.say("Beza antara dua kiraan itu memberi arah. Ralat tekaan y pula menentukan sebesar mana langkahnya. Field digerakkan sedikit, kemudian kita ambil pasangan seterusnya.")
        self.wipe(); f = VGroup(wd("kiraan: y biru", UPC, 32), wd("−", INK, 42), wd("kiraan: y oren", DNC, 32)).arrange(RIGHT, buff=.4).move_to([0, 1.8, 0]); self.show(*f, rt=.8); self.on("Ralat tekaan"); self.show(wd("× ralat tekaan y", PUR, 34).move_to([0, .5, 0]), rt=.5); self.on("Field digerakkan"); self.show(wd("= langkah untuk field", GRN, 36).move_to([0, -1, 0]), rt=.5)
        self.say("Semuanya bermula daripada nombor rawak. Tiada embedding siap yang dipinjam. Data latihannya 12,000 artikel Wikipedia, dan isyarat belajarnya datang daripada sampel spin.")
        self.wipe(); self.on("nombor rawak"); 
        for ph, s, c, y in (("nombor rawak", "mula: nombor rawak", BLUE_, 1.6), ("Tiada embedding", "tiada embedding siap", ORG, .5), ("Data latihannya", "12,000 artikel Wikipedia", PUR, -.6), ("isyarat belajarnya", "isyarat: sampel spin THRML", GRN, -1.7)): self.on(ph); self.show(wd(s, c, 34).move_to([0, y, 0]), rt=.4)
        self.say("Komputer biasa masih membantu. Ia memilih pasangan, menyimpan jadual, dan menjumlahkan kiraan. Jadi ini kerja bersama, bukan chip bersendirian.")
        self.wipe(); A = VGroup(wd("spin", BLUE_, 36), T("ambil sampel", 26), T("beri kiraan", 26)).arrange(DOWN, buff=.35).move_to([-3.6, .4, 0]); B = VGroup(wd("komputer biasa", INK, 36), T("pilih pasangan", 26), T("simpan jadual", 26), T("jumlahkan kiraan", 26)).arrange(DOWN, buff=.35).move_to([3.4, .2, 0]); self.show(B[0], rt=.4)
        for ph, k in (("memilih", 1), ("menyimpan", 2), ("menjumlahkan", 3)): self.on(ph); self.show(B[k], rt=.3)
        self.on("Jadi ini"); self.show(A, DoubleArrow([-1.7, .4, 0], [1.0, .4, 0], color=DIM, buff=0), rt=.5)
