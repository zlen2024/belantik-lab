"""White 3b1b-inspired Manim kit. Beat times come from build/timing.json (audio is the master)."""
import json, math
from pathlib import Path
import numpy as np
from manim import *
from PIL import ImageFont

ROOT = Path(__file__).resolve().parents[1]
_t = ROOT / "build/timing.json"
TIMING = json.loads(_t.read_text(encoding="utf-8")) if _t.exists() else {}
_c = ROOT / "build/cues.json"
CUES = json.loads(_c.read_text(encoding="utf-8")) if _c.exists() else {}
GRAPH = json.loads((ROOT.parent / "hf_release/word2energy/graph.json").read_text(encoding="utf-8"))
BG = "#FFFFFF"; INK = "#1B2333"; DIM = "#667085"; LINE = "#B4BDCB"; SOFT = "#EEF1F6"
BLUE_, ORG, PUR, GRN, RED_, GOLD_ = "#1769C2", "#D9600B", "#7440C9", "#0F7F5A", "#C62F45", "#A66F00"
UPC, DNC = BLUE_, ORG
_F = {b: ImageFont.truetype(f"C:/Windows/Fonts/segoeui{'b' if b else ''}.ttf", 200) for b in (False, True)}


def tw(s, size, bold=False):
    return _F[bold].getlength(s) / 200 * size * .01368


def T(s, size=26, color=INK, bold=False):
    fs = min(96, 96 * 36 / max(1, tw(s, 96, bold)))
    p = Text("Hg" + s, font="Segoe UI", weight=BOLD if bold else NORMAL, font_size=fs, color=color, disable_ligatures=True).scale(size / fs)
    hg, t = p[:2], VGroup(*p[2:])                     # equal-height invisible box, so centred labels share a baseline
    b = Rectangle(width=t.width, height=hg.height, stroke_width=0, color=BG, fill_opacity=0).move_to([t.get_center()[0], hg.get_center()[1], 0])
    return VGroup(b, t).move_to(ORIGIN)


def M(s, size=44, color=INK, **k):
    return MathTex(s, font_size=size, color=color, **k)


def dot(s=0, r=.2):
    """Spin: blue = +1, orange = -1, grey = undecided."""
    c = UPC if s > 0 else DNC if s < 0 else "#98A2B3"
    return Circle(radius=r, color=c, stroke_width=2).set_fill(c, 1 if s else .35)


def node(label, color=BLUE_, r=.32, size=22, fill=None):
    c = Circle(radius=r, color=color, stroke_width=3).set_fill(fill or BG, 1); t = T(label, size, INK if not fill else BG, True)
    if t.width > r * 1.6: t.scale_to_fit_width(r * 1.6)
    return VGroup(c, t.move_to(c))


def wd(s, color=INK, size=34):
    return T(s, size, color, True)


def ln(a, b, color=LINE, w=2.5):
    a, b = [x if isinstance(x, (np.ndarray, list, tuple)) else x.get_center() for x in (a, b)]
    return Line(a, b, color=color, stroke_width=w, z_index=-1)


def fmap(h, size=3.6, lim=None):
    """30 x 30 picture of 900 real fields (blue positive, orange negative)."""
    h = np.asarray(h, float).reshape(30, 30); x = np.clip(h / (lim or np.percentile(abs(h), 97)), -1, 1)[..., None]
    col = lambda c: np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float)
    a = np.where(x > 0, 255 + (col(UPC) - 255) * abs(x), 255 + (col(DNC) - 255) * abs(x)).astype(np.uint8)
    a = np.kron(a, np.ones((12, 12, 1), np.uint8)); a[::12] = 225; a[:, ::12] = 225
    m = ImageMobject(np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])); m.height = size; return m


def group6(r=.62, rs=.13, sel=True, seed=0):
    """One selector with six leaves (star, no triangles)."""
    g = np.random.default_rng(seed); lv = VGroup(*[dot(g.choice([-1, 1]), rs).move_to([r * math.cos(PI / 6 + i * PI / 3), r * math.sin(PI / 6 + i * PI / 3), 0]) for i in range(6)])
    h = Circle(radius=rs * 1.35, color=PUR, stroke_width=2).set_fill(PUR, 1)
    return VGroup(VGroup(*[ln(h, x, LINE, 2) for x in lv]) if sel else VGroup(), lv, h if sel else VGroup())


def curve(f, a, b, x=0, y=0, sx=1, sy=1, color=BLUE_, w=5):
    m = VMobject(color=color, stroke_width=w); m.set_points_smoothly([np.array([x + sx * t, y + sy * f(t), 0]) for t in np.linspace(a, b, 120)]); return m


class Doc(Scene):
    def setup(self):
        self.camera.background_color = BG; self.bi = 0; self.lag = []; self.tm = TIMING.get(type(self).__name__); self.tt = None

    @property
    def now(self): return self.renderer.time

    def say(self, text):
        if self.tm:
            d = self.tm["beats"][self.bi] - self.now
            if d > .07: self.wait(d)
            elif d < -.6: self.lag.append((self.bi, round(-d, 2)))
        elif self.bi: self.wait(.3)
        self.bi += 1

    def on(self, phrase, early=.15):
        """Wait until the narrator reaches this phrase inside the current beat."""
        if not self.tm: return
        q = [c for c in CUES[type(self).__name__] if c["beat"] == self.bi - 1]; full = " ".join(c["text"] for c in q); k = full.lower().find(phrase.lower()); assert k >= 0, (phrase, full)
        n = 0
        for c in q:
            if k < n + len(c["text"]) + 1: t = c["t0"] + (c["t1"] - c["t0"]) * (k - n) / len(c["text"]); break
            n += len(c["text"]) + 1
        d = t - early - self.now
        if d > .05: self.wait(d)
        elif d < -.8: self.lag.append((phrase, round(-d, 2)))

    def left(self, frac=.6, cap=6):
        """Seconds usable in this beat."""
        if not self.tm: return 1.5
        n = self.tm["beats"][self.bi] if self.bi < len(self.tm["beats"]) else self.tm["dur"]
        return float(np.clip((n - self.now) * frac, .6, cap))

    def tear_down(self):
        if self.tm:
            assert self.bi == len(self.tm["beats"]), (type(self).__name__, self.bi)
            r = self.tm["dur"] - self.now
            if r > .07: self.wait(r)
            else: self.lag.append(("end", round(-r, 2)))
        (ROOT / "build" / f"lag_{type(self).__name__}.json").write_text(json.dumps(self.lag)); super().tear_down()

    def title(self, s):
        t = T(s, 30, INK, True).move_to([-6.7, 3.55, 0], aligned_edge=LEFT)
        self.play(FadeOut(self.tt) if self.tt else Wait(.01), FadeIn(t, shift=RIGHT * .2), run_time=.5); self.tt = t

    def src(self, s):
        o = getattr(self, "_s", None)
        if not s:
            if o: self.play(FadeOut(o), run_time=.2)
            self._s = None; return
        n = T(s, 15, DIM).move_to([-6.7, -3.78, 0], aligned_edge=LEFT)
        self.play(*([FadeOut(o)] if o else []), FadeIn(n), run_time=.3); self._s = n

    def wipe(self, *keep):
        k = [self.tt, getattr(self, "_s", None), *keep]; m = [x for x in self.mobjects if x not in k]
        if m: self.play(*[FadeOut(x) for x in m], run_time=.4)

    def show(self, *m, rt=.6, lag=.15, shift=UP * .12):
        self.play(LaggedStart(*[FadeIn(x, shift=shift) for x in m], lag_ratio=lag), run_time=rt)

    def bars(self, items, vmax, x=-1.6, y=2.2, w=6.2, h=.5, gap=.35, fmt="{:.3f}", size=24):
        out = []
        for i, (lab, v, c) in enumerate(items):
            yy = y - i * (h + gap); b = Rectangle(width=w * v / vmax, height=h, stroke_width=0, fill_color=c, fill_opacity=.92).move_to([x, yy, 0], aligned_edge=LEFT)
            out.append(VGroup(T(lab, size).move_to([x - .25, yy, 0], aligned_edge=RIGHT), b, T(fmt.format(v), size, INK, True).next_to(b, RIGHT, buff=.18)))
        return out

    def grow(self, *bs, rt=.9):
        self.play(LaggedStart(*[AnimationGroup(FadeIn(b[0]), GrowFromEdge(b[1], LEFT), FadeIn(b[2])) for b in bs], lag_ratio=.35), run_time=rt)
