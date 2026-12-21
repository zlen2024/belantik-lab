from kit import *


class S0801(Doc):
    chap = "Bab 8 · Simpang ke Word2Energy"

    def construct(self):
        self.head("Satu simpang: kembali kepada soalan asas", "W2E_IMPLEMENTATION_REPORT.md · G4_0_RUN2_RESULT.md")
        self.say("Di sini kami berhenti seketika. Sampler IB2 sudah betul dalam simulator. Tetapi model itu belum menunjukkan kelebihan makna yang jelas.")
        a = word("IB2: suis makna", SIM).move_to([-4.6, 1.4, 0]); self.show(a); g = Arrow(a.get_right(), [.2, 1.4, 0], color=SIM, buff=.1); p = word("G4-1 ditahan", NON).move_to([2, 1.4, 0]); self.play(GrowArrow(g), FadeIn(p))
        self.say("Jadi pemilik projek memilih soalan yang lebih asas. Bolehkah kita bina model seperti Word2Vec, tetapi representasi setiap perkataan ialah energy landscape? Itulah Word2Energy.")
        w = word("Word2Energy: embedding tenaga", GOLD).move_to([1.6, -.6, 0]); self.play(GrowArrow(Arrow([-2.6, 1.1, 0], w.get_left(), color=GOLD, buff=.1)), FadeIn(w))
        self.note("Matlamat hardware sama. Soalan semantiknya dipermudah dahulu.", GOLD, y=-2.2)
        self.say("Cara mengajarnya dipinjam daripada Word2Vec. Ambil satu ayat: ular itu ada bisa yang kuat. Perkataan di tengah ialah bisa. Jirannya, seperti ular dan kuat, ialah contoh positif.")
        self.head("Belajar daripada jiran", "arXiv:1310.4546 · contoh ayat ilustrasi", "illus")
        ws = VGroup(*[T(x, 34, INK, True) for x in "ular itu ada bisa yang kuat".split()]).arrange(RIGHT, buff=.45, aligned_edge=DOWN).move_to([0, 1.6, 0]); ws[4].shift(DOWN * (ws[4].height - ws[4][1].height)); self.show(ws); c = ws[3]
        self.play(c.animate.set_color(GOLD), run_time=.4)
        arcs = VGroup(*[CurvedArrow(c.get_top() + UP * .1, ws[i].get_top() + UP * .1, color=OK, angle=(.9 if i < 3 else -.9), tip_length=.18) for i in (0, 5)]); self.play(Create(arcs), ws[0].animate.set_color(OK), ws[5].animate.set_color(OK), run_time=.8)
        self.say("Perkataan rawak seperti kereta dan nasi ialah contoh negatif. Latihan menaikkan skor positif dan menurunkan skor negatif. Ulang berjuta kali, dan perkataan yang digunakan secara serupa akan berdekatan.")
        ng = VGroup(word("kereta", BAD), word("nasi", BAD)).arrange(RIGHT, buff=1).move_to([0, -.9, 0]); self.show(ng); self.play(*[Create(DashedLine(c.get_bottom(), n.get_top(), color=BAD)) for n in ng], run_time=.6)
        self.note("Positif: skor naik.   Negatif: skor turun.   Tiada kamus sinonim digunakan.", OK, y=-2.4)


class S0802(Doc):
    chap = "Bab 8 · Cara membaca markah"

    def construct(self):
        self.head("MRR@10 dan Hit@10, dengan contoh", "word_energy/w2e/wn.py · contoh kiraan ilustrasi", "illus")
        self.say("Sekarang kita perlukan ujian. Beri model satu perkataan, dan minta sepuluh perkataan paling serasi. Kemudian semak: adakah sinonim daripada kamus WordNet ada dalam senarai itu?")
        cols = VGroup()
        for k, (hit, tt) in enumerate([(1, "perkataan A"), (4, "perkataan B"), (None, "perkataan C")]):
            cells = VGroup(*[VGroup(RoundedRectangle(width=2.6, height=.27, corner_radius=.05, stroke_width=1, color=OK if i + 1 == hit else LINE).set_fill(OK if i + 1 == hit else PANEL, .9), T(str(i + 1), 13, BG if i + 1 == hit else DIM)) for i in range(10)])
            for x in cells: x[1].move_to(x[0])
            cols.add(VGroup(T(tt, 21, INK, True), cells.arrange(DOWN, buff=.05)).arrange(DOWN, buff=.15))
        cols.arrange(RIGHT, buff=1.2).move_to([0, 1.1, 0]); self.show(*cols, lag=.3, rt=1.4)
        self.say("Setiap perkataan mendapat satu dibahagi kedudukan sinonim pertama. Di tempat pertama, markahnya 1. Di tempat keempat, markahnya satu per empat, iaitu 0.25. Tiada dalam sepuluh, markahnya sifar.")
        vs = VGroup(*[T(s, 25, c, True).next_to(q, DOWN, buff=.15) for s, c, q in zip(("1/1 = 1", "1/4 = 0.25", "0"), (OK, GOLD, BAD), cols)]); self.show(*vs, lag=.3, rt=1.2)
        self.say("MRR@10 ialah purata markah itu. Contoh tiga perkataan ini memberi 0.417. Hit@10 pula hanya mengira berapa perkataan yang mempunyai sekurang-kurangnya satu sinonim. Di sini, dua daripada tiga.")
        self.show(M(r"\mathrm{MRR@10}=\frac{1+0.25+0}{3}=0.417,\qquad \mathrm{Hit@10}=\frac{2}{3}", 34, GOLD).move_to([0, -2.55, 0]))
        self.say("Panel kami mengandungi 60 perkataan, yang kami panggil anchor. Jangan keliru dengan anchor konteks dalam Bab 4. Sasaran pemilik projek ialah MRR 0.5.")
        self.head("Panel pembangunan: 60 anchor", "W2E_WORD2VEC300_SCALE.md · W2E_CORPUS_SCALE_RESULT.md", "classical")
        g = VGroup(*[Dot(radius=.16, color=LINE) for _ in range(60)]).arrange_in_grid(4, 15, buff=.28).move_to([0, 1.2, 0]); self.show(g)
        self.show(T("60 anchor, sinonim rujukan daripada WordNet", 20, DIM).move_to([0, -.6, 0]))
        self.say("Enam puluh itu sedikit. Dan panel ini sudah dilihat berkali-kali semasa pembangunan, jadi ia bukan ujian bebas. Kita perlukan selang keyakinan.")
        self.play(LaggedStart(*[d.animate.set_color(CLS) for d in g[:20]], lag_ratio=.03), run_time=1); self.note("exploratory, reused dev: sesuai untuk membina, tidak cukup untuk membuktikan kelebihan", GOLD, y=-1.6)
        self.say("Caranya, bootstrap. Kita pilih semula perkataan dalam panel secara rawak, beribu kali, dan lihat berapa banyak bezanya berubah. Julat tengah 95 peratus itulah CI. Kalau ia merentas sifar, kemenangan itu belum pasti.")
        rng = np.random.default_rng(4)
        for _ in range(5): self.play(*[d.animate.set_color(GOLD if k else LINE) for d, k in zip(g, rng.random(60) < .35)], run_time=.45)


class S0803(Doc):
    chap = "Bab 8 · Corpus terlalu kecil"

    def construct(self):
        self.head("Percubaan pertama berada di lantai", "W2E_IMPLEMENTATION_REPORT.md · W2E_R0_RESULT.md", "classical")
        self.say("Versi pertama Word2Energy menggunakan enam spin setiap perkataan, dan corpus kecil WikiText-2. Corpus bermaksud kumpulan teks untuk latihan.")
        b = self.bars([("Word2Energy B, Hellinger", .002, GOLD), ("SGNS 6 dimensi", .012, CLS), ("J0 K11", .020, GOLD)], .05, y=2.1, h=.5, gap=.3, w=6); self.say("Markah sinonimnya hampir sifar untuk semua model, termasuk SGNS, iaitu kaedah Word2Vec dalam saiz yang dipadankan.")
        self.grow(*b)
        self.note("R0: MRR@10, 60 anchor. Jiran tempatan ada signal (MRR jiran ~.16–.18), sinonim belum.", GOLD, y=-.7)
        self.say("Ujian kami juga tidak menemui alasan untuk menambah coupling dalaman pada skala itu. Keputusan H2 ialah berhenti.")
        self.show(P("Phase A/B: H1 inconclusive · H2 STOP. Coupling dalaman belum memberi manfaat yang cukup besar.", 11.5, 21).move_to([0, -1.9, 0]))
        self.head("Adakah jawapan itu ada dalam teks?", "W2E_VOCAB_COVERAGE_RESULT.md · W2E_CORPUS_SCALE_RESULT.md", "classical")
        self.say("Kemudian kami periksa perkara paling asas: adakah sinonim itu wujud dalam vocabulary model? Dengan 2,000 perkataan, hanya 17.6 peratus ada. Model mustahil menjawab perkataan yang ia tidak pernah tahu.")
        b = self.bars([("Vocab 2k · WikiText-2", 17.6, BAD), ("Vocab 5k", 28.4, BAD), ("Vocab 10k", 43.9, GOLD), ("Vocab 150k · WikiText-103", 91.2, OK)], 100, y=2.1, h=.5, gap=.3, fmt="{:.1f}%", w=6); self.grow(*b[:3])
        self.say("Jadi kami berpindah ke WikiText-103, dengan lebih 80 juta token. Token ialah satu unit teks, biasanya satu perkataan. Liputannya naik ke 91.2 peratus.")
        self.grow(b[3])
        self.say("Kami juga menguji panel itu dengan model Google News yang sedia ada. Markahnya 0.236, 29 hit. Jadi panel ini memang boleh membezakan model yang baik daripada tekaan kekerapan, yang hanya 0.0017.")
        self.note("Kawalan: GoogleNews pretrained .2356 (29/60) · frequency .0017. Panel sensitif.", OK, y=-1.4)
        self.say("Percubaan seterusnya masih lemah. Markah SGNS 50 dimensi berubah dari 0 hingga 0.051, hanya kerana learning rate, iaitu saiz setiap langkah belajar. Versi yang dipilih mengikut peraturan mendapat 0.018. Versi 100 dimensi hanya 0.009. Baseline kami sendiri belum cukup baik untuk dibandingkan.")
        self.show(P("SGNS50 (LR .003 dipilih melalui dev CE): .018 · SGNS100: .00889 · frequency: .00167. Resipi latihan sama penting dengan saiz model.", 11.8, 20).move_to([0, -2.6, 0]))
