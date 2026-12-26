from b04 import *

RP, RH = rd("context_rows_v1/result_p.json"), rd("context_rows_v1/result_h.json")
# five lowest-energy words per valley, from context_rows_v1/package (word_energy_v1.npz). backing and numbers: 2nd and 4th test words in hash order
NB = dict(bank=(["investment", "tax", "wealth", "finance"], ["doors", "woods", "cemetery", "lanes"]), backing=(["vocals", "composed", "sung", "solo"], ["reform", "vote", "revolt", "proposal"]), numbers=(["volume", "rate", "percentage", "record"], ["extreme", "dangerous", "difficult", "violent"]))


def well(cs, x=0, y=0, sx=1.0, sy=1.0, color=BLUE_, a=-4, b=4, w=6):
    """Illustrative landscape: sum of valleys (centre, depth)."""
    return curve(lambda t: 1.4 - sum(d * math.exp(-(t - c) ** 2 / .9) for c, d in cs), a, b, x, y, sx, sy, color, w)


class S14(Doc):
    def construct(self):
        self.say("Sampai sini, setiap perkataan ada satu energy landscape sahaja. Ini satu masalah. Perkataan bank boleh bermaksud tempat simpan duit, atau tebing sungai. Satu landscape terpaksa mencampurkan kedua-duanya.")
        self.title("Ayat memilih lembah")
        self.show(wd("bank", BLUE_, 46).move_to([0, 2.5, 0]), rt=.5); self.wait(self.left(.38)); a = wd("simpan duit", GRN, 30).move_to([-3.6, 1.3, 0]); b = wd("tebing sungai", ORG, 30).move_to([3.6, 1.3, 0]); self.show(a, rt=.4); self.wait(self.left(.25)); self.show(b, rt=.4); self.wait(self.left(.3))
        self.play(Create(well([(0, 1.5)], 0, -1.9, 1.2, 1.5)), run_time=1); self.show(wd("satu lembah untuk dua maksud", RED_, 28).move_to([0, -3.0, 0]), rt=.4)
        self.say("Jadi kami beri perkataan itu dua set field. Setiap set membentuk satu lembah tenaga. Kedua-duanya bermula dari nombor rawak, dan dilatih daripada sampel spin.")
        self.wipe(); c = well([(-2, 1.5), (2, 1.5)], 0, -.6, 1.4, 1.6); self.play(Create(c), run_time=1.2); self.show(wd("lembah 1", GRN, 28).move_to([-2.8, -1.3, 0]), wd("lembah 2", ORG, 28).move_to([2.8, -1.3, 0]), rt=.5); self.wait(self.left(.45)); self.show(T("field bermula rawak, dikemas kini daripada sampel THRML", 26).move_to([0, -2.4, 0]), T("bentuk lembah: ilustrasi", 18, DIM).move_to([0, -3.1, 0]), rt=.5)
        self.say("Tetapi kali ini ada guru. Sasaran latihannya datang daripada vector yang sudah siap dilatih, termasuk Google News. Jadi maknanya dipindahkan daripada guru, bukan ditemui sendiri oleh spin.")
        self.wipe(); g = box("guru: vector siap", GOLD_, 4.4).move_to([-3.8, .8, 0]); s = box("field pada spin", BLUE_, 4.4).move_to([3.8, .8, 0]); self.show(g, rt=.5); self.wait(self.left(.5)); self.play(GrowArrow(Arrow(g.get_right(), s.get_left(), color=DIM, buff=.15)), FadeIn(s), run_time=.8); self.show(wd("makna dipindahkan, bukan ditemui sendiri", RED_, 30).move_to([0, -1.4, 0]), rt=.5)
        self.say("Sekarang ayat memilih. Ayat pertama: bank menaikkan faedah pinjaman. Lembah yang dipilih berjiran dengan investment, tax dan finance. Ayat kedua: mereka duduk di tebing sungai. Kali ini jirannya doors, woods dan lanes. Ia condong kepada tempat, tetapi belum betul-betul sungai.")
        self.wipe(); f = (.12, .1)
        for k, (t, y, col) in enumerate((("the bank raised interest on the loan", 2.2, GRN), ("they sat on the bank of the river", -.6, ORG))):
            self.wait(self.left(f[k])); self.show(T(t, 28).move_to([-6.2, y, 0], aligned_edge=LEFT), rt=.5); self.wait(self.left(.25 if k == 0 else .3)); self.show(*[wd(w, col, 27).move_to([-4.6 + 3.1 * i, y - 1.1, 0]) for i, w in enumerate(NB["bank"][k])], rt=.9, lag=.25); self.wait(self.left(.3 if k == 0 else .1))
        self.show(T("4 perkataan bertenaga paling rendah dalam lembah yang dipilih", 18, DIM).move_to([0, -3.1, 0]), rt=.3)
        self.say("Untuk memilih, konteks ayat dibaca bersama kedua-dua lembah. Spin memberi satu skor bagi setiap lembah. Kemudian CPU membandingkan dua skor itu, dan mengambil yang lebih tinggi. Jadi keputusan akhir masih dibuat oleh CPU.")
        self.wipe(); self.show(box("ayat", INK, 2.4).move_to([-5, .5, 0]), rt=.4); self.wait(self.left(.2)); p = [box("lembah 1: skor spin", GRN, 4.4).move_to([-.8, 1.4, 0]), box("lembah 2: skor spin", ORG, 4.4).move_to([-.8, -.4, 0])]; self.show(*p, *[Arrow([-3.8, .5, 0], q.get_left(), color=DIM, buff=.1) for q in p], rt=.8); self.wait(self.left(.4)); z = box("CPU: pilih", RED_, 2.9).move_to([4.8, .5, 0]); self.show(z, *[Arrow(q.get_right(), z.get_left(), color=DIM, buff=.1) for q in p], rt=.7); self.show(T("pemilihan oleh spin sendiri sudah dicuba, dan gagal", 24, RED_).move_to([0, -2.4, 0]), rt=.4)


class S15(Doc):
    def construct(self):
        P, H_ = RP["methods"], RH; g = RP["gates"]; assert RP["PASS P1-P4"] and RP["words_test"] == 591 and RP["two_valleys"] == 3892 and g["P1"]["words"] == 501
        self.say("Kami besarkan cara ini. Daripada 5,000 perkataan, 3,892 mendapat dua lembah. Perkataan lain kekal dengan satu. Untuk layak, dua lembah itu mesti membantu pada artikel yang tidak dipakai semasa latihan.")
        self.title("Berjaya, tetapi vector biasa lebih tepat"); b = self.bars([("semua perkataan", 5000, GREY), ("dua lembah", 3892, CHAIN)], 5000, x=-2.4, y=1.3, w=5.8, h=.8, gap=.5, fmt="{:,.0f}", size=28); self.wait(self.left(.12)); self.grow(b[0], rt=.6); self.wait(self.left(.12)); self.grow(b[1], rt=.7); self.wait(self.left(.4)); self.show(wd("layak = membantu pada artikel yang ditahan", GRN, 28).move_to([0, -1.6, 0]), rt=.5)
        self.say("Kemudian kami uji pada 591 perkataan baharu. Separuh kiri ayat memilih lembah. Separuh kanan pula menyemak sama ada pilihan itu sesuai. Teka rambang mendapat 50 daripada 100.")
        self.wipe(); self.wait(self.left(.2)); l = Rectangle(width=4.6, height=1, stroke_width=0, fill_color=BLUE_, fill_opacity=.16).move_to([-3.2, .9, 0]); r = l.copy().set_fill(ORG, .16).move_to([3.2, .9, 0]); self.show(l, wd("kiri: memilih", BLUE_, 28).move_to(l), wd("bank", INK, 32).move_to([0, .9, 0]), rt=.6); self.wait(self.left(.3)); self.show(r, wd("kanan: menyemak", ORG, 28).move_to(r), rt=.5); self.wait(self.left(.5)); self.show(wd("teka rambang: 50 daripada 100", DIM, 30).move_to([0, -1.2, 0]), rt=.4)
        v = {k: 50 + 100 * P[k]["eligible"]["mean"] for k in P}; assert [round(v[k]) for k in ("context only", "two vectors pca48", "rows", "plain cosine, no spins", "random")] == [64, 58, 55, 55, 51], v
        self.say("Dua lembah kami mendapat 55. Kecil, tetapi lebih baik daripada lembah rawak, yang mendapat 51. Semua syarat yang dikunci lulus. Namun dua vector biasa mendapat 58, dan konteks ayat sahaja mendapat 64. Jadi kami kalah kepada cara yang lebih mudah.")
        self.wipe(); b = self.bars([(n_, v[k], c) for n_, k, c in (("dua lembah, spin", "rows", CHAIN), ("lembah rawak", "random", GREY), ("dua vector biasa", "two vectors pca48", BLUE_), ("konteks sahaja", "context only", GOLD_))], 70, x=-2.0, y=2.1, w=6.0, h=.65, gap=.4, fmt="{:.0f}", size=27); self.grow(b[0], rt=.6); self.wait(self.left(.2)); self.grow(b[1], rt=.6); self.wait(self.left(.38)); self.grow(b[2], rt=.6); self.wait(self.left(.2)); self.grow(b[3], rt=.6); self.show(T("betul daripada 100, 501 perkataan yang layak, 1 seed. Bar bermula dari 0; meneka = 50", 20, DIM).move_to([0, -2.6, 0]), rt=.3)
        self.say("Ada satu lagi perkara yang perlu jujur. Kalau spin diganti dengan pengiraan vector biasa, skornya juga 55. Jadi semasa membaca, coupling tidak menambah ketepatan. Ia cuma memindahkan kerja kepada spin.")
        self.wipe(); self.wait(self.left(.22)); self.grow(*self.bars([("dibaca oleh spin", v["rows"], CHAIN), ("vector biasa", v["plain cosine, no spins"], INK)], 70, x=-2.4, y=1.3, w=5.8, h=.8, gap=.5, fmt="{:.0f}", size=28), rt=1.1); self.wait(self.left(.4)); self.show(wd("sama tepat; kerja sahaja berpindah", PUR, 32).move_to([0, -1.6, 0]), rt=.5)
        self.say("Mutu lembahnya pun bercampur. Perkataan backing terpisah dengan jelas: satu lembah tentang nyanyian, satu lagi tentang sokongan politik. Tetapi untuk numbers, lembah keduanya ialah extreme, dangerous dan difficult. Itu bukan makna yang jelas.")
        self.wipe(); f = (.12, .18)
        for k, (w, y) in enumerate((("backing", 1.5), ("numbers", -1.3))):
            self.wait(self.left(f[k])); self.show(wd(w, BLUE_, 34).move_to([-5.4, y, 0]), *[wd(x, c, 24).move_to([-2.6 + 2.5 * i, y + d, 0]) for d, L, c in ((.4, NB[w][0], GRN), (-.4, NB[w][1], ORG if k == 0 else RED_)) for i, x in enumerate(L)], rt=1, lag=.1); self.wait(self.left(.35, 9) if k == 0 else .1)
        self.show(T("hijau: satu lembah. jingga/merah: lembah satu lagi. Dua contoh daripada perkataan ujian", 18, DIM).move_to([0, -3.1, 0]), rt=.3)
        self.say("Jadi inilah hasilnya: satu pakej kecil. Taip perkataan dan ayat, dan ia memberi energy landscape serta perkataan yang paling dekat. Ia berguna untuk mengkaji tenaga, bukan untuk menggantikan Word2Vec. Dan semuanya masih simulasi, belum pada chip sebenar.")
        self.wipe(); q = box("perkataan + ayat", INK, 4.0).move_to([-4.2, 1.2, 0]); o = box("landscape + jiran", CHAIN, 4.0).move_to([4.2, 1.2, 0]); m = box("pakej", PUR, 2.4).move_to([0, 1.2, 0]); self.wait(self.left(.15)); self.show(m, q, o, Arrow(q.get_right(), m.get_left(), color=DIM, buff=.1), Arrow(m.get_right(), o.get_left(), color=DIM, buff=.1), rt=1); self.wait(self.left(.45)); self.show(wd("untuk mengkaji tenaga, bukan pengganti Word2Vec", BLUE_, 30).move_to([0, -.9, 0]), rt=.5); self.wait(self.left(.5)); self.show(wd("simulasi, bukan chip", RED_, 30).move_to([0, -1.9, 0]), rt=.4)
