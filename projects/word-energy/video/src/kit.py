"""Kit Manim dokumentari Word Energy. Narasi ditulis dalam say(); masa setiap beat datang daripada build/timing.json."""
import json, math
from pathlib import Path
import numpy as np
from manim import *
from PIL import ImageFont

ROOT = Path(__file__).resolve().parents[1]
_t = ROOT / "build" / "timing.json"
TIMING = json.loads(_t.read_text(encoding="utf-8")) if _t.exists() else {}

BG, PANEL, LINE = "#0B1220", "#14203A", "#33476B"
INK, DIM = "#EEF3FB", "#9DB0CC"
CLS, SIM, CHIP, NON = "#5BA8FF", "#B18CFF", "#FF9F4A", "#7C8AA3"   # classical, THRML, chip, belum diuji
OK, BAD, GOLD = "#4ED6A0", "#FF7A88", "#FFD166"
UP_C, DN_C = "#50E3C2", "#A993FF"
TIERS = {"classical": ("CLASSICAL · exact", CLS), "thrml": ("THRML · simulator", SIM),
         "chip": ("Z1 · topology / target", CHIP), "none": ("BELUM DIUJI", NON), "illus": ("ILUSTRASI", GOLD),
         "lean": ("LEAN · bukti matematik", OK)}
_F = {False: ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 200), True: ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 200)}
K = 0.01389 * 0.985  # unit Manim bagi setiap (px @ size) ; ditentukur dalam check_font()


def tw(s, size, bold=False):
    return _F[bold].getlength(s) / 200 * size * K


def T(s, size=24, color=INK, bold=False):
    fs = min(96, 96 * 36 / max(1, tw(s, 96, bold)))  # Pango membalut baris panjang; kecilkan font sumber
    return Text(s, font="Segoe UI", weight=BOLD if bold else NORMAL, font_size=fs, color=color,
                disable_ligatures=True).scale(size / fs)


def P(s, width, size=24, color=INK, bold=False, gap=.12, align=LEFT):
    """Perenggan dibalut ikut lebar sebenar font."""
    lines = []
    for para in s.split("\n"):
        cur = ""
        for w in para.split():
            if cur and tw(cur + " " + w, size, bold) > width:
                lines.append(cur); cur = w
            else:
                cur = (cur + " " + w).strip()
        lines.append(cur)
    h = size * K * .95
    g = VGroup()
    for i, l in enumerate(lines):
        # garis dasar seragam: rujuk tinggi 'H' melalui penjajaran probe
        pr = T("Hg" + l, size, color, bold)
        base = -i * (h + gap)
        ref = pr[0].get_bottom()[1]
        m2 = pr[2:]
        m2.shift(UP * (base - ref))
        if align is LEFT: m2.shift(RIGHT * (-m2.get_left()[0]))
        else: m2.shift(RIGHT * (-m2.get_center()[0]))
        g.add(m2)
    return g


def M(s, size=40, color=INK):
    return MathTex(s, font_size=size, color=color)


def box(w, h, color=LINE, fill=PANEL, op=1, r=.12, sw=1.6):
    return RoundedRectangle(width=w, height=h, corner_radius=min(r, h / 2.2), stroke_color=color, stroke_width=sw,
                            fill_color=fill, fill_opacity=op)


def pill(s, color, size=16, fill=None):
    t = T(s, size, color if fill is None else BG, True)
    b = box(t.width + .32, size * K + .2, color, fill or BG, 1 if fill else .6, r=.2)
    return VGroup(b, t.move_to(b))


def spin(s=1, r=.2, arrow=True):
    c = UP_C if s > 0 else DN_C
    g = VGroup(Circle(radius=r, color=c, stroke_width=2).set_fill(c, .35))
    if arrow:
        d = UP * r * .62 * (1 if s > 0 else -1)
        g.add(Line(-d, d, color=INK, stroke_width=3), Triangle(color=INK, fill_opacity=1, stroke_width=0)
              .scale(r * .28).rotate(0 if s > 0 else PI).move_to(d))
    return g


def node(label, color=CLS, r=.32, size=18):
    c = Circle(radius=r, color=color, stroke_width=2.2).set_fill(PANEL, 1)
    t = T(label, size, INK, True)
    if t.width > r * 1.7: t.scale_to_fit_width(r * 1.7)
    return VGroup(c, t.move_to(c))


def word(s, color=CLS, size=26):
    pr = T("Hg" + s, size, INK, True); h = pr[0].get_center()[1]; t = pr[2:]   # H = rujukan garis dasar
    b = box(t.width + .5, size * K + .34, color)
    return VGroup(b, t.shift([-t.get_center()[0], -h, 0]))


def edge(a, b, color=LINE, w=2.2, **k):
    return Line(a.get_center(), b.get_center(), color=color, stroke_width=w, z_index=-1, **k)


class Doc(Scene):
    chap = ""

    def setup(self):
        self.camera.background_color = BG
        self.bi = 0
        self.tm = TIMING.get(type(self).__name__)
        self.hdr = VGroup(); self.lag = []
        self.foot = VGroup()
        self._acc = Line([-7.2, 3.98, 0], [7.2, 3.98, 0], color=CLS, stroke_width=5)
        self.add(self._acc)

    @property
    def now(self):
        return self.renderer.time

    # ---- masa
    def say(self, text):
        if self.tm:
            t = self.tm["beats"][self.bi]
            if t - self.now > .05: self.wait(t - self.now)
            elif self.now - t > .6: self.lag.append((self.bi, round(self.now - t, 2)))
        elif self.bi: self.wait(.4)
        self.bi += 1

    def tear_down(self):
        if self.tm:
            assert self.bi == len(self.tm["beats"]), (type(self).__name__, self.bi, len(self.tm["beats"]))
            r = self.tm["dur"] - self.now
            if r > .05: self.wait(r)
            else: self.lag.append(("end", round(-r, 2)))
        (ROOT / "build" / f"lag_{type(self).__name__}.json").write_text(json.dumps(self.lag))
        super().tear_down()

    def to(self, frac_next):
        """Masa yang tinggal sebelum beat seterusnya, x frac."""
        if not self.tm: return 2
        n = self.tm["beats"][self.bi] if self.bi < len(self.tm["beats"]) else self.tm["dur"]
        return max(.6, (n - self.now) * frac_next)

    # ---- tajuk
    def head(self, title, src="", tier=None, color=CLS, keep=()):
        old = [m for m in self.mobjects if m is not self._acc and m not in keep]
        tt = T(title, 30, INK, True)
        lim = 9.6
        if tt.width > lim: tt.scale_to_fit_width(lim)
        tt.move_to([-6.75, 3.5, 0], aligned_edge=LEFT)
        g = VGroup(tt)
        if tier:
            tiers = [tier] if isinstance(tier, str) else tier
            ps = VGroup(*[pill(*TIERS[x], size=14) for x in tiers]).arrange(LEFT, buff=.12)
            ps.move_to([6.8, 3.5, 0], aligned_edge=RIGHT); g.add(ps)
            if tt.get_right()[0] > ps.get_left()[0] - .2:
                tt.scale_to_fit_width(ps.get_left()[0] - .2 + 6.75).move_to([-6.75, 3.5, 0], aligned_edge=LEFT)
        ch = T(self.chap, 14, DIM).move_to([6.8, -3.78, 0], aligned_edge=RIGHT); g.add(ch)
        if src:
            s = T("Sumber: " + src, 14, DIM)
            if s.width > 9.6: s.scale_to_fit_width(9.6)
            g.add(s.move_to([-6.75, -3.78, 0], aligned_edge=LEFT))
        acc = self._acc.copy().set_color(TIERS[tier if isinstance(tier, str) else tier[0]][1] if tier else color)
        an = [FadeOut(m) for m in old]
        if an: self.play(*an, run_time=.35)
        self.play(FadeIn(g, shift=RIGHT * .15), Transform(self._acc, acc), run_time=.45)

    def wipe(self, *m, keep=()):
        m = m or [x for x in self.mobjects if x is not self._acc and x not in keep and x is not self.hdr]
        self.play(*[FadeOut(x) for x in m], run_time=.35)

    def show(self, *m, rt=.6, shift=UP * .12, lag=0):
        self.play(LaggedStart(*[FadeIn(x, shift=shift) for x in m], lag_ratio=lag) if lag else
                  AnimationGroup(*[FadeIn(x, shift=shift) for x in m]), run_time=rt)

    # ---- komponen
    def note(self, s, color=GOLD, y=-3.1, size=22, width=12.4):
        n = len(P(s, width, size, INK, align=ORIGIN)); lo = width * .5     # baris seimbang, tiada perkataan tunggal di baris akhir
        while n > 1 and lo < width and len(P(s, lo, size, INK, align=ORIGIN)) > n: lo += .3
        p = P(s, lo if n > 1 else width, size, INK, align=ORIGIN)
        b = box(p.width + .6, p.height + .34, color, PANEL)
        g = VGroup(b, p.move_to(b)).move_to([0, y, 0])
        old = getattr(self, "_note", None)
        if old is not None and old in self.mobjects: self.play(FadeOut(old), FadeIn(g), run_time=.45)
        else: self.play(FadeIn(g, shift=UP * .1), run_time=.45)
        self._note = g
        return g

    def card(self, name, verdict, status, rows, x=0, y=2.55, w=13.2, size=22, lab=2.0):
        """Kad run. Pulangkan senarai kumpulan untuk didedah satu demi satu."""
        col = {"ok": OK, "bad": BAD, "mid": GOLD, "na": NON}[status]
        hd = T(name, 25, INK, True); vd = pill(verdict, col, 16, fill=col)
        blocks, h = [], .72
        for a, b in rows:
            la = T(a, size - 2, col, True); bd = P(b, w - lab - .7, size)
            blocks.append((la, bd, h)); h += bd.height + .27
        h += .08
        fr = box(w, h, col)
        fr.move_to([x, y, 0], aligned_edge=UP)
        L, U = fr.get_left()[0] + .3, fr.get_top()[1]
        hd.move_to([L, U - .38, 0], aligned_edge=LEFT); vd.move_to([fr.get_right()[0] - .25, U - .38, 0], aligned_edge=RIGHT)
        out = []
        for la, bd, dy in blocks:
            bd.move_to([L + lab, U - dy, 0], aligned_edge=UL)
            la.move_to([L, bd[0].get_center()[1], 0], aligned_edge=LEFT)
            out.append(VGroup(la, bd))
        c = VGroup(fr, hd); c.vd = vd; c.rows = out; c.k = 0; c.fr = fr
        self.play(FadeIn(c, shift=UP * .12), run_time=.5)
        return c

    def nxt(self, c, n=1, verdict=False):
        a = []
        for _ in range(n):
            a.append(FadeIn(c.rows[c.k], shift=RIGHT * .12)); c.k += 1
        if verdict: a.append(FadeIn(c.vd, scale=1.2))
        self.play(*a, run_time=.5)

    def table(self, cols, rows, widths, y=2.6, size=19, rowh=None, colors=None, pad=.16):
        """Jadual; pulangkan senarai baris (VGroup). Baris pertama = pengepala, terus dipapar."""
        W = sum(widths); x0 = -W / 2
        out = []; yy = y
        for i, r in enumerate([cols] + rows):
            cells = []
            for j, (c, w) in enumerate(zip(r, widths)):
                col = DIM if i == 0 else INK
                if colors and i and colors.get((i - 1, j)): col = colors[(i - 1, j)]
                cells.append(P(str(c), w - .25, size - (3 if i == 0 else 0), col, bold=(i == 0 or j == 0 or bool(colors and colors.get((i - 1, j))))))
            h = max(c.height for c in cells) + pad * 2 if rowh is None or i == 0 else rowh
            bg = Rectangle(width=W, height=h, stroke_width=0, fill_color=PANEL, fill_opacity=0 if i == 0 else (1 if i % 2 else .55))
            bg.move_to([0, yy - h / 2, 0])
            x = x0
            for c, w in zip(cells, widths):
                c.move_to([x + .14, yy - h / 2, 0], aligned_edge=LEFT); x += w
            out.append(VGroup(bg, *cells)); yy -= h + .05
        self.play(FadeIn(out[0]), run_time=.4)
        out_rows = out[1:]
        self._ty = yy
        if yy < -3.45: print("AMARAN jadual terlalu tinggi", type(self).__name__, cols, round(yy, 2))
        return out_rows

    def row(self, *r, rt=.45):
        self.play(*[FadeIn(x, shift=RIGHT * .15) for x in r], run_time=rt)

    def bars(self, items, vmax, x=-2.6, y=2.3, w=7.6, h=.42, gap=.2, fmt="{:.3f}", ref=None, size=20, labw=4.0):
        """items: (label, nilai, warna, catatan). Pulangkan senarai (label, bar, nilai)."""
        out = []
        for i, it in enumerate(items):
            lab, v, c = it[:3]; ex = it[3] if len(it) > 3 else ""
            yy = y - i * (h + gap)
            l = T(lab, size, INK)
            if l.width > labw: l.scale_to_fit_width(labw)
            l.move_to([x - .2, yy, 0], aligned_edge=RIGHT)
            b = Rectangle(width=max(.02, w * v / vmax), height=h, stroke_width=0, fill_color=c, fill_opacity=.9).move_to([x, yy, 0], aligned_edge=LEFT)
            t = T(fmt.format(v) + (("   " + ex) if ex else ""), size, INK, True).next_to(b, RIGHT, buff=.15)
            bg = Rectangle(width=t.width + .12, height=min(h, t.height + .1), stroke_width=0, fill_color=BG, fill_opacity=1 if ref else 0).move_to(t)
            g = VGroup(l, b, VGroup(bg, t)); out.append(g)
        ax = Line([x, y + h, 0], [x, y - (len(items) - 1) * (h + gap) - h, 0], color=LINE)
        g = VGroup(ax)
        if ref:
            rx = x + w * ref[1] / vmax
            g.add(DashedLine([rx, ax.get_top()[1] + .1, 0], [rx, ax.get_bottom()[1], 0], color=GOLD, stroke_width=2.5),
                  T(ref[0], 16, GOLD, True).move_to([rx, ax.get_top()[1] + .28, 0]))
        self.play(FadeIn(g), run_time=.35)
        return out

    def grow(self, *bs, rt=.7):
        self.play(*[AnimationGroup(FadeIn(b[0]), GrowFromEdge(b[1], LEFT), FadeIn(b[2], shift=RIGHT * .2)) for b in bs], run_time=rt)

    def forest(self, items, lo, hi, x=.6, y=2.2, w=7.0, gap=.72, size=19, title="Beza MRR@10 dan 95% CI", labw=5.0):
        """items: (label, mean, L, U, warna)."""
        X = lambda v: x - w / 2 + w * (v - lo) / (hi - lo) + 1.4
        bot = y - (len(items) - 1) * gap - .5
        z = DashedLine([X(0), y + .4, 0], [X(0), bot, 0], color=DIM, stroke_width=2)
        g = VGroup(z, T("0 = tiada beza", 15, DIM).move_to([X(0), bot - .18, 0]), T(title, 17, DIM, True).move_to([X((lo + hi) / 2), y + .68, 0]))
        out = []
        for i, (lab, m, l, u, c) in enumerate(items):
            yy = y - i * gap
            ln = Line([X(l), yy, 0], [X(u), yy, 0], color=c, stroke_width=5)
            caps = VGroup(*[Line([X(v), yy - .1, 0], [X(v), yy + .1, 0], color=c, stroke_width=4) for v in (l, u)])
            la = T(lab, size, INK)
            if la.width > labw: la.scale_to_fit_width(labw)
            la.move_to([-6.7, yy, 0], aligned_edge=LEFT)
            tx = T(f"{m:+.4f}  [{l:+.3f}, {u:+.3f}]".replace("-", "−"), 16, INK).move_to([X((l + u) / 2), yy + .27, 0])
            bgr = Rectangle(width=tx.width + .12, height=tx.height + .06, stroke_width=0, fill_color=BG, fill_opacity=1).move_to(tx)
            out.append(VGroup(la, ln, caps, Dot([X(m), yy, 0], radius=.09, color=INK),
                              bgr, tx))
        self.play(FadeIn(g), run_time=.35)
        return out


def curve(f, xr, x=0, y=0, sx=1, sy=1, color=CLS, w=5):
    xs = np.linspace(*xr, 160)
    m = VMobject(color=color, stroke_width=w)
    m.set_points_smoothly([np.array([x + sx * a, y + sy * f(a), 0]) for a in xs])
    return m
