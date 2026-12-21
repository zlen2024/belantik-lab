from kit import *


class S0601(Doc):
    chap = "Bab 6 · Semantik dan topology Z1"

    def construct(self):
        self.head("P30 dan P31: adakah Ising memberi kelebihan makna?", "ISING_B_RESULTS.md P30–P31 · 35 pseudoword", "classical")
        self.say("Sebelum pergi lebih jauh ke hardware, kami tanya soalan semantik yang jujur. Pada 35 pseudoword daripada teks, adakah IB2 lebih baik daripada B2?")
        b = self.bars([("IB2", .559, GOLD), ("B2 klasik", .574, CLS)], .75, y=2.0, h=.6, gap=.35, w=6.5, ref=("rawak .5", .5)); self.grow(*b)
        self.say("IB2 mendapat 0.559. B2 mendapat 0.574. Bezanya kecil, dan verdict rasminya inconclusive, iaitu belum dapat diputuskan.")
        self.note("Δ = −.0146, 95% CI [−.0292, −.0003] · margin .02 · ib_b2_inconclusive. CI ini rapuh: ulang kiraan critic merentas 0.", GOLD, y=-.6)
        self.say("Kami juga tidak menemui kelebihan IB2 pada perkataan yang sukar. P31 menguji versi B2 yang lebih besar, dan ia hampir sama. Jadi saiz model bukan penjelasan mudah.")
        self.show(P("P31 · S1b: B2-d6 hampir setara dengan B2. Penjelasan kapasiti yang mudah tidak cukup.", 11, 22).move_to([0, -1.8, 0]))
        self.say("Kejujuran ini penting. Kejuruteraan sampler kami semakin baik. Tetapi kelebihan makna belum ditunjukkan.")
        self.note("Sampler yang betul ≠ model yang lebih memahami makna", BAD, y=-2.9)


class S0602(Doc):
    chap = "Bab 6 · Gadget untuk Z1"

    def construct(self):
        self.head("Kekangan chip: jiran terhad dan dua warna", "Z1_CLAIMS_CHECK.md · arXiv:2608.01615", "chip")
        self.say("Sekarang bentuk chip. Menurut kertas Z1, setiap p-bit bersambung dengan paling banyak 16 jiran. Grafnya seperti papan dam: dua warna, dan jiran sentiasa berlainan warna.")
        n = 7; D = {}
        for i in range(n):
            for j in range(n): D[i, j] = Circle(.2, color=CHIP if (i + j) % 2 else CLS, stroke_width=2).set_fill(CHIP if (i + j) % 2 else CLS, .45).move_to([-3.6 + (j - 3) * .72, .2 + (3 - i) * .72, 0])
        g = VGroup(*D.values()); self.show(g); c = D[3, 3].get_center()
        of = [(1, 0), (2, 1), (2, 3), (4, 1)]; nb = set()
        for a, b in of: nb |= {(a, b), (-b, a), (-a, -b), (b, -a)}
        e = VGroup(*[Line(c, c + np.array([x * .72, y * .72, 0]), color=GOLD, stroke_width=2.5) for x, y in nb if abs(x) <= 3 and abs(y) <= 3])
        self.play(Create(e), D[3, 3].animate.set_fill(GOLD, 1), run_time=1); self.show(T("contoh sambungan satu p-bit (sebahagian)", 17, DIM).move_to([-3.6, -2.5, 0]))
        self.say("Dua warna penting kerana semua p-bit sewarna boleh dikemas kini serentak. Satu pusingan hanya perlu dua fasa.")
        self.play(*[D[i, j].animate.set_fill(opacity=1) for i in range(n) for j in range(n) if (i + j) % 2], run_time=.5); self.play(*[D[i, j].animate.set_fill(opacity=.25 if (i + j) % 2 else 1) for i in range(n) for j in range(n) if (i, j) != (3, 3)], run_time=.6)
        self.say("IB2 tidak muat terus. Enam daun dan satu suis saling bersambung membentuk segi tiga. Segi tiga tidak boleh diwarnakan dengan dua warna.")
        tri = VGroup(*[spin(1, .28).move_to([3.8 + 1.1 * math.cos(a), 1.3 + 1.0 * math.sin(a), 0]) for a in (PI / 2, PI * 7 / 6, -PI / 6)]); te = VGroup(*[edge(tri[i], tri[j], BAD, 4) for i, j in ((0, 1), (1, 2), (0, 2))])
        self.show(te, tri); self.show(T("segi tiga → perlu 3 warna", 20, BAD, True).move_to([3.8, -.1, 0]))
        self.say("P32 menggunakan helah bernama gadget. Setiap sambungan antara dua daun digantikan oleh satu spin pembantu di tengah.")
        self.head("P32: gadget, spin pembantu di tengah", "ISING_B_RESULTS.md P32 · [Lean] mapping gadget", ["classical", "lean"])
        a, b2 = spin(1, .42).move_to([-5.2, 1.3, 0]), spin(1, .42).move_to([-2.4, 1.3, 0]); l = edge(a, b2, GOLD, 5); self.show(l, a, b2, T("J", 24, GOLD, True).move_to([-3.8, 1.65, 0]))
        ar = Arrow([-1.6, 1.3, 0], [-.2, 1.3, 0], color=DIM); p, q, w = spin(1, .42).move_to([.7, 1.3, 0]), spin(1, .42).move_to([5.1, 1.3, 0]), spin(-1, .34).move_to([2.9, 1.3, 0])
        self.play(GrowArrow(ar), FadeIn(VGroup(edge(p, w, GOLD, 4), edge(w, q, GOLD, 4), p, q, w)), run_time=.7)
        self.show(T("pembantu", 18, DIM).move_to([2.9, .7, 0]), T("a", 22, GOLD, True).move_to([1.8, 1.6, 0]), T("a", 22, GOLD, True).move_to([4, 1.6, 0]))
        self.say("Bila pembantu itu dijumlah atas kedua-dua arahnya, kesannya sama tepat dengan sambungan asal. Formula kekuatannya boleh dikira terus.")
        self.play(Write(M(r"\sum_{z=\pm1}e^{a z(s_i+s_j)}\;\propto\;e^{J s_i s_j},\qquad a=\tfrac12\,\mathrm{arccosh}\!\left(e^{2|J|}\right)", 38).move_to([0, -.5, 0])), run_time=1)
        self.say("Harganya ialah lebih banyak spin. Untuk satu cue, 7 spin menjadi 22. Untuk dua cue, 13 menjadi 43. Kesamaan ini tepat pada ujian yang dikira penuh.")
        b = self.bars([("1 cue, asal", 7, CLS), ("1 cue, gadget", 22, CHIP), ("2 cue, asal", 13, CLS), ("2 cue, gadget", 43, CHIP)], 50, y=-1.6, h=.3, gap=.14, fmt="{:.0f} spin", w=6, size=18); self.grow(*b)


class S0603(Doc):
    chap = "Bab 6 · Syarat sebelum chip"

    def construct(self):
        self.head("P33 dan P34: gadget + PT pada simulator", "ISING_B_RESULTS.md P33–P34 · theory/Z1GptSwap.lean", "thrml")
        self.say("P33 menjalankan graf gadget dengan Parallel Tempering. Lima daripada enam ujian converge. Graf asal mendapat enam daripada enam.")
        c = self.card("P33–P34 · graf dua warna", "lulus selepas run lebih panjang", "mid", [
            ("P33", "Gadget 5/6 converge. Window sukar W* sedikit melebihi had: R-hat 1.057 lawan 1.05."),
            ("P34", "W* dijalankan lebih lama: 3/3 converge, |z| maksimum .89."),
            ("Kos", "Korelasi antara bacaan 3.2 hingga 6.4 kali lebih panjang, median 5.4 kali.")])
        self.nxt(c)
        self.say("P34 memanjangkan run untuk window sukar, dan tiga daripada tiga lulus. Tetapi bacaan menjadi lebih berkait. Kita perlu lebih banyak langkah untuk maklumat yang sama.")
        self.nxt(c, 2, True)
        self.say("Graf gadget hanya perlu dua fasa setiap pusingan, berbanding tujuh fasa untuk graf asal. Sama ada ini lebih laju pada chip bergantung pada masa sebenar setiap fasa, yang belum diukur.")
        self.note("2 fasa lawan 7 fasa, tetapi τ lebih panjang. Kesan bersih pada chip: belum diketahui.", NON, y=-1.7)
        self.say("Banyak syarat masih terbuka. Kami perlu tahu julat dan ketepatan coupling, cara memadam sambungan lebihan, cara membaca dan menulis spin, dan masa untuk memprogram chip.")
        self.head("Apa yang mesti disahkan untuk Z1", "Z1_CLAIMS_CHECK.md · TERRA_Z1_SPEED_CLAIM_REVIEW.md", "none")
        q = ["Julat dan ketepatan coupling J", "Cara memadam sambungan lebihan", "Clamp, baca dan tulis spin", "Masa memprogram semula coupling", "Noise dan quantization sebenar", "Pertukaran suhu PT pada chip"]
        g = VGroup(*[VGroup(box(6.2, .95, NON), P(s, 5.6, 22, align=ORIGIN)) for s in q])
        for x in g: x[1].move_to(x[0])
        g.arrange_in_grid(3, 2, buff=(.4, .3)).move_to([0, .6, 0]); self.show(*g, lag=.25, rt=2)
        self.say("Tiada satu pun jawapan ini datang daripada chip. Jadi kami menulis dakwaan dengan ayat terhad: graf ini kelihatan serasi atas kertas, dan ia perlu diuji pada backend.")
        self.note("Serasi atas kertas ≠ berjalan pada chip", CHIP, y=-2.6)
