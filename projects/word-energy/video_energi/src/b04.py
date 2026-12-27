from b03 import *
import sys
sys.path.insert(0, str(ROOT.parent / "hf_release/word2energy"))
_f = ROOT / "build/landscape.json"
if not _f.exists():
    from w2e import Word2Energy
    _m = Word2Energy(); _f.write_text(json.dumps({w: dict(zip(_m.words, map(float, _m.landscape(w)))) for w in ("music", "war", "river")}))
LS = json.loads(_f.read_text()); WD = ["album", "song", "band", "county", "troops", "army", "river", "guitar"]
RES = json.loads((ROOT.parent / "experiments/w2e/sgns_vocab5k_v1/test_result.json").read_text())["gains"]


class S08(Doc):
    def land(self, w, ws):
        """Marked points are real model energies; the line between them is only smoothed."""
        from scipy.interpolate import PchipInterpolator
        x = np.linspace(-5.4, 5.4, len(ws)); e = np.array([LS[w][k] for k in ws]); f = PchipInterpolator(np.r_[-6.6, x, 6.6], np.r_[e[0], e, e[-1]]); sy = 1.55; c = curve(f, -6.5, 6.5, 0, .45, 1, sy, BLUE_, 6)
        D = VGroup(*[Dot([a, .45 + sy * b, 0], .1, color=GRN if b < 0 else ORG) for a, b in zip(x, e)]); T_ = VGroup(*[VGroup(wd(k, GRN if b < 0 else ORG, 25), T(f"{b:+.2f}".replace("-", "−"), 18, DIM)).arrange(DOWN, buff=.06).move_to([a, .45 + sy * b + (-.55 if b < 0 else .55), 0]) for k, a, b in zip(ws, x, e)]); return c, D, T_

    def construct(self):
        self.say("Selepas latihan, kami buat seperti Word2Vec: permainannya dibuang. Yang tinggal bagi setiap perkataan ialah 48 field. Tetapi ini bukan sekadar senarai nombor. Bersama graf yang tetap, field itu membentuk satu energy landscape. Inilah energy embedding.")
        self.title("Energy embedding"); self.on("Yang tinggal"); a = VGroup(wd("music", BLUE_, 32), T("48 field", 26)).arrange(DOWN, buff=.2).move_to([-5.2, .6, 0]); self.show(a, rt=.4); self.on("Bersama graf"); b = VGroup(VGroup(*[Line(pos(u, .42), pos(v, .42), color=LINE, stroke_width=2) for u, v, J in E0], *[Dot(pos(n, .42), .07, color=COL[n[0]]) for n in W0]), T("graf tetap", 26)).arrange(DOWN, buff=.2).move_to([-1.4, .4, 0]); self.show(wd("+", DIM, 40).move_to([-3.5, .5, 0]), b, rt=.5); self.on("membentuk satu"); c = curve(lambda t: .8 - 1.9 * math.exp(-(t + 1) ** 2 / .5) - 1.1 * math.exp(-(t - 1.1) ** 2 / .4), -2.3, 2.3, 4, .4, .95, .9, BLUE_, 6); self.play(GrowArrow(Arrow([.2, .5, 0], [1.4, .5, 0], color=DIM, buff=0)), Create(c), run_time=1); self.on("Inilah energy"); self.show(wd("energy embedding", PUR, 38).move_to([0, -2.4, 0]), rt=.5)
        self.say("Ini nilai sebenar daripada model kami, bagi landscape music. Album, song dan band duduk di dalam lembah. River dan army pula berada di atas bukit.")
        self.wipe(); self.show(wd("landscape: music", BLUE_, 32).move_to([0, 2.75, 0]), rt=.3); o = ["county", "army", "album", "song", "band", "river", "troops"]; c, D, X = self.land("music", o); self.play(Create(c), run_time=1.3); n = T("titik = energy sebenar daripada model. Garis antara titik dilicinkan", 18, DIM).move_to([0, -3.2, 0]); self.show(n, rt=.2)
        for ph, ks in (("Album", ("album", "song", "band")), ("River dan", ("river", "army"))): self.on(ph); self.show(*[VGroup(D[o.index(k)], X[o.index(k)]) for k in ks], rt=.9, lag=.35)
        self.show(*[VGroup(D[o.index(k)], X[o.index(k)]) for k in ("county", "troops")], rt=.4)
        self.say("Sekarang tukar kepada war, dan landscape berubah. Troops dan army turun ke lembah. Song dan guitar naik ke bukit. Graf dan coupling masih sama. Yang bertukar hanyalah 48 field.")
        self.wipe(n); self.show(wd("landscape: war", BLUE_, 32).move_to([0, 2.75, 0]), rt=.3); o = ["song", "guitar", "troops", "army", "battle", "album", "band"]; c, D, X = self.land("war", o); self.play(Create(c), run_time=1.2)
        for ph, ks in (("Troops dan", ("troops", "army")), ("Song dan", ("song", "guitar"))): self.on(ph); self.show(*[VGroup(D[o.index(k)], X[o.index(k)]) for k in ks], rt=.8, lag=.35)
        self.show(*[VGroup(D[o.index(k)], X[o.index(k)]) for k in ("battle", "album", "band")], rt=.4)
        self.say("Satu perkara perlu jelas. Lembah bermaksud selalu muncul berdekatan, bukan sama makna. Lembah terdalam bagi river ialah highway dan road. Itu bukan sinonim. Mungkin ia berlaku kerana perkataan itu berkongsi artikel tentang tempat.")
        assert [k for k, _ in sorted(LS["river"].items(), key=lambda q: q[1])[:2]] == ["highway", "road"]
        self.wipe(); self.on("Lembah bermaksud"); self.show(wd("lembah = selalu berdekatan", GRN, 34).move_to([0, 2.2, 0]), rt=.4); self.on("bukan sama"); self.show(wd("bukan sinonim", RED_, 34).move_to([0, 1.2, 0]), rt=.4); self.on("Lembah terdalam"); self.show(wd("river", BLUE_, 36).move_to([-4.2, -.9, 0]), rt=.3); self.on("highway"); self.show(*[VGroup(wd(k, ORG, 32), T(f"{LS['river'][k]:.2f}".replace("-", "−"), 22, DIM)).arrange(DOWN, buff=.12).move_to([x, -.9, 0]) for k, x in (("highway", 0), ("road", 3.6))], Arrow([-3.2, -.9, 0], [-1.5, -.9, 0], color=DIM, buff=0), rt=.7)


class S09(Doc):
    def construct(self):
        r = RES["spin_K125"] / RES["w2v"]; assert round(100 * r) == 87 and RES["J0"] < .001
        self.say("Adakah ia betul-betul belajar? Kami uji pada 300 artikel yang tidak pernah dilihat. Word2Vec dilatih pada pasangan dan saiz yang sama. Model spin mencapai 87 peratus daripada pencapaian Word2Vec. Jadi kami masih kalah.")
        self.title("Adakah ia belajar?"); self.on("Kami uji"); self.show(wd("300 artikel baharu", PUR, 30).move_to([0, 2.6, 0]), rt=.4); b = self.bars([("Word2Vec", 100, "#98A2B3"), ("spin, sampel THRML", 100 * r, BLUE_), ("spin, coupling mati", 100 * RES["J0"] / RES["w2v"], ORG)], 100, x=-2.2, y=1.3, w=6.4, h=.75, gap=.55, fmt="{:.0f}%", size=26); self.on("Word2Vec dilatih"); self.grow(b[0], rt=.7); self.on("87 peratus"); self.grow(b[1], rt=.7); self.show(T("100% = kelebihan Word2Vec berbanding meneka (AUC − 0.5). Purata 3 seed; coupling mati 1 seed", 18, DIM).move_to([0, -3.1, 0]), rt=.2)
        self.say("Tetapi lihat kawalannya. Bila coupling antara s dan t dimatikan, pencapaian jatuh hampir kosong. Maksudnya, model ini memang belajar melalui sambungan antara spin.")
        self.on("Bila coupling"); self.grow(b[2], rt=.7); self.on("Maksudnya"); self.show(wd("belajar melalui coupling", GRN, 30).move_to([0, -2.35, 0]), rt=.4)
        self.say("Kami juga uji sama ada perkataan yang digunakan dengan cara serupa mendapat nombor yang serupa. Word2Vec mendapat 0.69. Model spin mendapat 0.67. Hampir sama, tetapi masih di belakang sedikit.")
        self.wipe(); b = self.bars([("Word2Vec", .692, "#98A2B3"), ("spin, sampel THRML", .674, BLUE_)], 1, x=-2.2, y=1.0, w=6.4, h=.85, gap=.6, fmt="{:.2f}", size=26); self.show(wd("persamaan cara perkataan digunakan", PUR, 30).move_to([0, 2.5, 0]), rt=.4); self.on("Word2Vec mendapat"); self.grow(b[0], rt=.6); self.on("Model spin mendapat"); self.grow(b[1], rt=.6); self.show(T("korelasi: 1 = sepadan sepenuhnya, 0 = tiada kaitan. Kesan kekerapan perkataan dibuang. Purata 3 seed", 18, DIM).move_to([0, -2.6, 0]), rt=.2)


class S10(Doc):
    def construct(self):
        self.say("Jadi, apa yang sudah terbukti? Satu Ising model yang sparse boleh belajar embedding daripada teks. Ia bermula daripada nombor rawak, dan belajar daripada sampel spin. Dense matrix tidak perlu dimasukkan ke dalam chip.")
        self.title("Apa yang kita tahu sekarang")
        for ph, s, y in (("Satu Ising", "Ising model yang sparse boleh belajar embedding", 1.6), ("Ia bermula", "bermula rawak, belajar daripada sampel spin", .4), ("Dense matrix tidak", "dense matrix tidak perlu masuk ke chip", -.8)): self.on(ph); self.show(wd(s, GRN, 32).move_to([0, y, 0]), rt=.4)
        self.say("Apa yang belum? Ia belum dijalankan pada Z1 sebenar. Kami belum mengukur kelajuan atau penjimatan tenaga. Dan ketepatannya masih di bawah Word2Vec.")
        self.wipe()
        for ph, s, y in (("Ia belum", "belum dijalankan pada chip Z1", 1.6), ("Kami belum", "kelajuan dan tenaga belum diukur", .4), ("Dan ketepatannya", "ketepatan masih di bawah Word2Vec", -.8)): self.on(ph); self.show(wd(s, RED_, 32).move_to([0, y, 0]), rt=.4)
        self.say("Word2Vec memberi setiap perkataan satu titik. Kami memberi setiap perkataan satu landscape, dalam bahasa yang chip seperti Z1 direka untuk faham. Daripada gegaran elektron, kepada bukit dan lembah bagi setiap perkataan.")
        self.wipe(); self.show(wd("Word2Vec", DIM, 30).move_to([-4, 2.2, 0]), Dot([-4, .2, 0], .14, color=INK), T("satu titik", 26).move_to([-4, -1.6, 0]), rt=.6); self.on("Kami memberi"); from b05 import Terrain, TR, MD; t = Terrain(self, [TR.surface(MD.landscape(w)) for w in ("music", "war", "river")], TR.View(.5, .66, 2.9, 2.7, .25, .42)); self.show(wd("Word2Energy", BLUE_, 30).move_to([2.6, 2.95, 0]), rt=.3); self.play(FadeIn(t.im), run_time=.8); self.show(T("satu landscape", 26).move_to([2.6, -2.45, 0]), rt=.3); self.play(t.yaw.animate.set_value(.8), run_time=max(1.5, self.left(.25, 5)), rate_func=linear); self.on("Daripada gegaran"); self.show(wd("setiap perkataan, satu landscape", PUR, 34).move_to([0, -3.3, 0]), rt=.5); self.play(t.k.animate.set_value(1.999), t.yaw.animate.set_value(1.2), run_time=max(2, self.left(.9, 9)), rate_func=linear); t.im.clear_updaters()
