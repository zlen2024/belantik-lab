"""Word2Energy selector layout. Render with Manim CE at 480p."""
from manim import *

BG = "#111827"
TEAL = "#50E3C2"
VIOLET = "#A993FF"
GOLD = "#FBBF59"
MUTED = "#B9C7D9"
WIRE = "#67809E"


def text_line(value, size=28, color=WHITE):
    return Text(value, font="Segoe UI", font_size=size, color=color)


def spin(sign, r=.18):
    color = TEAL if sign > 0 else VIOLET
    return Circle(radius=r, color=color, stroke_width=2).set_fill(color, .58)


def panel(width, height):
    return RoundedRectangle(width=width, height=height, corner_radius=.22,
                            stroke_color=WIRE, stroke_width=1.4, fill_color="#192539", fill_opacity=1)


class SelectorExplainer(Scene):
    def construct(self):
        self.camera.background_color = BG
        self.cap = None
        title = text_line("Word2Energy 128 spin + selector ala IB2", 38)
        sub = text_line("Bagaimana dua landskap tenaga dibandingkan", 22, MUTED).next_to(title, DOWN)
        self.play(Write(title), FadeIn(sub), run_time=1.6)
        self.wait(2)
        self.play(FadeOut(sub), title.animate.scale(.65).to_edge(UP, buff=.35))
        self.keep = [title]
        self.one_word()
        self.one_block()
        self.two_words()
        self.retrieval()
        self.wait(3)

    def say(self, value):
        new = text_line(value, 22, MUTED)
        if new.width > 12.6:
            new.scale_to_fit_width(12.6)
        new.to_edge(DOWN, buff=.4)
        self.play(FadeIn(new) if self.cap is None else ReplacementTransform(self.cap, new), run_time=.42)
        self.cap = new

    def clear(self):
        keep = [*self.keep, self.cap]
        self.play(*[FadeOut(m) for m in self.mobjects if m not in keep], run_time=.55)

    def one_word(self):
        label = text_line("Satu perkataan", 36).move_to(UP * 2.05)
        bank = panel(9.2, 2.7).move_to(UP * .05)
        tile = VGroup(panel(.65, .48), Dot(radius=.058, color=GOLD))
        grid = VGroup(*(tile.copy() for _ in range(21))).arrange_in_grid(rows=3, cols=7, buff=(.18, .22))
        grid.move_to(LEFT * .6 + UP * .05)
        extra = VGroup(spin(1, .13), spin(-1, .13)).arrange(RIGHT, buff=.22).next_to(grid, RIGHT, buff=.55)
        eq = text_line("21 × 6 daun + 2 spin bebas = 128 ciri", 32, TEAL).move_to(DOWN * 1.92)
        self.say("Setiap kotak mewakili satu blok dengan selector sendiri.")
        self.play(FadeIn(label), FadeIn(bank), run_time=.7)
        self.play(LaggedStart(*[FadeIn(x) for x in grid], lag_ratio=.05), FadeIn(extra), run_time=1.7)
        self.play(Write(eq), run_time=1)
        self.wait(4)
        self.say("Ada juga 21 spin selector tersembunyi bagi setiap perkataan.")
        self.wait(2)
        self.clear()

    def one_block(self):
        label = text_line("Dekatkan satu blok", 34).move_to(UP * 2.5)
        center = np.array([0., .13, 0.])
        spokes = [np.array([1.98*np.cos(i*TAU/6), 1.48*np.sin(i*TAU/6)+.13, 0]) for i in range(6)]
        wires = VGroup(*[Line(center, p, color=WIRE, stroke_width=3, buff=.20) for p in spokes])
        leaves = VGroup(*(spin(1 if i % 3 else -1, .22).move_to(p) for i, p in enumerate(spokes)))
        hub = Circle(.36, color=GOLD, stroke_width=3, fill_color="#5A421E", fill_opacity=1).move_to(center)
        plus = text_line("+1", 24, GOLD).move_to(center)
        minus = text_line("−1", 24, GOLD).move_to(center)
        hub_group = VGroup(hub, plus)
        left = text_line("6 spin daun", 26, TEAL).move_to([-4.2, .45, 0])
        right = text_line("1 selector", 26, GOLD).move_to([4.2, .45, 0])
        self.say("Keadaan selector mengubah kecenderungan enam daun.")
        self.play(FadeIn(label), FadeIn(left), FadeIn(right))
        self.play(Create(wires), FadeIn(leaves), FadeIn(hub_group), run_time=1.65)
        self.wait(2)
        self.play(ReplacementTransform(plus, minus), *[w.animate.set_color(GOLD) for w in wires], run_time=1.2)
        self.say("Warna dan pertukaran keadaan ini ialah ilustrasi.")
        self.wait(4)
        self.clear()

    def two_words(self):
        title = text_line("Dua blok pada grid Z1", 34).move_to(UP * 2.53)
        centers = (0, 0), (1, 4)
        pairs = [((2, 1), (-1, 3)), ((-2, -1), (-3, 3)), ((4, 1), (3, 5)),
                 ((-1, 0), (-1, 1)), ((2, 3), (2, 4)), ((1, 0), (0, 4))]

        def pos(p):
            return np.array([.63 * (p[0]-.5), .59 * (p[1]-2)-.15, 0.])

        grid = VGroup(*[Dot(pos((x, y)), radius=.035, color=WIRE).set_opacity(.48)
                        for x in range(-3, 5) for y in range(-1, 6)])
        inner = VGroup(*[Line(pos(centers[i]), pos(pair[i]), buff=.13,
                              color=(TEAL, VIOLET)[i], stroke_width=2.2) for pair in pairs for i in range(2)])
        cross = VGroup(*[Line(pos(a), pos(b), buff=.13, color=GOLD, stroke_width=3) for a, b in pairs])
        leaves = VGroup(*[Dot(pos(pair[i]), radius=.115, color=(TEAL, VIOLET)[i]) for pair in pairs for i in range(2)])
        hubs = VGroup(*[Dot(pos(p), radius=.185, color=(TEAL, VIOLET)[i]) for i, p in enumerate(centers)])
        key = VGroup(text_line("Perkataan A", 23, TEAL), text_line("Perkataan B", 23, VIOLET),
                     text_line("6 pautan sepadan", 23, GOLD)).arrange(DOWN, aligned_edge=LEFT, buff=.24)
        key.move_to([4.65, .72, 0])
        counts = text_line("14 p-bit\n18 sambungan\nMaksimum 6 jiran", 22, MUTED,).move_to([-4.8, -.40, 0])
        self.say("Titik kecil ialah lokasi grid. Titik besar ialah selector.")
        self.play(FadeIn(title), FadeIn(grid), FadeIn(key), FadeIn(counts))
        self.play(Create(inner), FadeIn(leaves), FadeIn(hubs), run_time=1.5)
        self.play(Create(cross), run_time=1.4)
        self.wait(2)
        self.say("Lean 4 sahkan sambungan blok pada graf ideal Z1.")
        self.wait(4)
        self.clear()

    def retrieval(self):
        title = text_line("Daripada landskap ke hasil carian", 34).move_to(UP * 2.30)
        cards = VGroup()
        for header, body in [("Masukkan kata", "shut"), ("Banding landskap", "150k calon"), ("Ambil top 10", "closed di #1")]:
            box = panel(3.45, 1.95)
            group = VGroup(text_line(header, 25), text_line(body, 28, TEAL)).arrange(DOWN, buff=.24)
            cards.add(VGroup(box, group))
        cards.arrange(RIGHT, buff=.60).move_to(UP * .15)
        self.say("Carian membandingkan taburan daun selepas selector dimarginalkan.")
        self.play(FadeIn(title), run_time=.7)
        self.play(LaggedStart(*[FadeIn(c, shift=UP*.15) for c in cards], lag_ratio=.28), run_time=1.8)
        self.wait(3)
        self.say("Contoh hasil checkpoint sebenar. Carian ini diukur pada CPU.")
        self.wait(4)
