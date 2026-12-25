from kit import *


class S08(Doc):
    def construct(self):
        self.say("Jadi, boleh tak embedding belajar daripada sampel spin sahaja? Dengan pembaikan tadi, latihan penuh pertama mencapai 89% daripada versi formula. Sebelum pembaikan, hanya 42%.")
        self.title("Keputusan setakat ini")
        b = self.bars([("formula tepat", 100, GRN), ("sampel, dahulu", 42, RED_), ("sampel, sekarang", 89, BLUE_)], 100, x=-2.6, y=1.8, w=6.2, h=.7, gap=.45, fmt="{:.0f}%", size=28); self.grow(b[0], rt=.8); self.wait(self.left(.35)); self.grow(b[2], rt=1); self.wait(self.left(.4)); self.grow(b[1], rt=.8)
        self.show(T("gain berbanding formula, D = 8, 1 seed, DEV lama", 20, DIM).move_to([0, -2.2, 0]), rt=.3)
        self.say("Ini kemajuan besar, tetapi kami tetapkan syarat 90% sebelum melihat keputusan. 89 bukan 90. Jadi ia belum lulus, dan kami tidak mengubah syarat itu.")
        x = -2.6 + 6.2 * .9; L = DashedLine([x, 2.4, 0], [x, -1.5, 0], color=RED_, stroke_width=4); self.wait(self.left(.25)); self.play(Create(L), run_time=.6); self.show(wd("syarat: 90%", RED_, 24).move_to([x, 2.7, 0]), rt=.4); self.wait(self.left(.4)); self.show(wd("belum lulus", RED_, 34).move_to([0, -3.0, 0]), rt=.4)
        self.say("Ada beberapa perkara yang belum terbukti. Ini baru satu ulangan, pada embedding kecil dengan 8 dimensi. Semuanya simulasi. Dan kami belum membuktikan yang rantai antara wheel itu sendiri benar-benar membantu.")
        self.wipe(); it = VGroup(*[VGroup(wd("?", ORG, 34), T(s, 30)).arrange(RIGHT, buff=.4) for s in ("lebih banyak seed", "lebih daripada 8 dimensi", "chip sebenar", "rantai antara wheel membantu?")]).arrange(DOWN, buff=.55, aligned_edge=LEFT).move_to([0, 0, 0])
        for q in it: self.show(q, rt=.5); self.wait(self.left(.2, 2.2))
        self.say("Langkah seterusnya: kurangkan noise lagi, kunci semua syarat, kemudian uji sekali sahaja pada artikel yang belum pernah dilihat. Kalau kalah, kami akan kata kalah.")
        self.wipe(); st = VGroup(*[VGroup(RoundedRectangle(width=3.6, height=1.5, corner_radius=.15, color=c, stroke_width=4), T(s, 26, INK, True)) for s, c in (("kurangkan noise", BLUE_), ("kunci syarat", PUR), ("uji sekali", GRN))]).arrange(RIGHT, buff=.9).move_to([0, .5, 0])
        for i, q in enumerate(st):
            self.play(FadeIn(q, shift=RIGHT * .2), *([GrowArrow(Arrow(st[i - 1].get_right(), q.get_left(), color=DIM, buff=.1))] if i else []), run_time=.6); self.wait(self.left(.25, 2.5))
        self.show(wd("kalau kalah, kata kalah", INK, 30).move_to([0, -1.6, 0]), rt=.5)
        self.say("Jadi ringkasnya: embedding menjadi field, spin y menjawab sebenar atau rawak, dan rantai wheel membolehkan graf itu membesar tanpa melanggar peraturan grid.")
        self.wipe(); s = VGroup(wd("embedding = field", BLUE_, 36), wd("spin y = sebenar atau rawak", PUR, 36), wd("rantai wheel = graf yang boleh membesar", GRN, 36)).arrange(DOWN, buff=.7).move_to([0, .1, 0])
        for q in s: self.show(q, rt=.6); self.wait(self.left(.25, 3))
