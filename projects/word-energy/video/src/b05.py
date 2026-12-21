from kit import *


class S0501(Doc):
    chap = "Bab 5 · THRML dan sampling"

    def construct(self):
        self.head("Daripada mengira kepada mengambil sampel", "SYNTHESIS_HARDWARE_R5.md · skill thrml/torx", ["classical", "thrml"])
        self.say("Sampai sini, semua dikira tepat dengan menjumlah setiap keadaan. Chip probabilistic bekerja dengan cara lain. Ia mengambil sampel: spin berubah, kita perhatikan, dan kita kira purata.")
        a = word("Classical: jumlah semua keadaan", CLS, 24).move_to([-3.5, 2.1, 0]); b = word("Sampling: perhati, kemudian purata", SIM, 24).move_to([3.5, 2.1, 0]); self.show(a); self.show(b)
        gr = VGroup(*[Square(.28, stroke_width=1, color=CLS).set_fill(CLS, .15) for _ in range(64)]).arrange_in_grid(4, 16, buff=.06).scale_to_fit_width(5.6).move_to([-3.5, .6, 0]); self.show(gr)
        self.play(LaggedStart(*[q.animate.set_fill(CLS, .8) for q in gr], lag_ratio=.01), run_time=1.2)
        sp = VGroup(*[spin(1, .28) for _ in range(6)]).arrange(RIGHT, buff=.3).move_to([3.5, .6, 0]); self.show(sp)
        rng = np.random.default_rng(1)
        self.say("Cara biasa ialah Gibbs sampling. Satu kumpulan spin yang tidak bersentuhan dikemas kini serentak, kemudian kumpulan seterusnya. THRML mensimulasikan proses ini pada komputer biasa.")
        for k in range(6):
            idx = range(k % 2, 6, 2); self.play(*[Transform(sp[i], spin(rng.choice([-1, 1]), .28).move_to(sp[i])) for i in idx], run_time=.45)
        self.say("Kita perlu bezakan empat nama. TORX ialah perisian Extropic untuk litar stochastic. Modal ialah komputer sewa. Z1 ialah chip sebenar. Kami belum pernah menjalankan apa-apa pada Z1.")
        n = VGroup(*[VGroup(pill(x, c, 22), P(d, 2.8, 18, align=ORIGIN)).arrange(DOWN, buff=.2) for x, d, c in
                     [("THRML", "simulator Gibbs pada CPU/GPU", SIM), ("TORX", "simulator litar stochastic", SIM), ("Modal", "komputer cloud yang disewa", CLS), ("Z1", "chip sasaran, belum disentuh", CHIP)]]).arrange(RIGHT, buff=.5, aligned_edge=UP).move_to([0, -1.5, 0])
        self.show(*n, lag=.35, rt=1.6)
        self.say("Kini masalah baru. Bayangkan bola dalam dua lembah yang dipisahkan bukit tinggi. Kalau bukit itu terlalu tinggi, bola tidak pernah menyeberang.")
        self.head("Masalah mixing: tersangkut dalam satu lembah", "ISING_B_RESULTS.md P23", "illus")
        f = lambda z: .11 * (z * z - 4) ** 2; c = curve(f, (-2.95, 2.95), 0, -2, 1.9, 1.5, SIM); self.play(Create(c), run_time=.7)
        t = ValueTracker(-2); d = always_redraw(lambda: Dot([1.9 * t.get_value(), -2 + 1.5 * f(t.get_value()) + .14, 0], color=GOLD, radius=.14)); self.add(d)
        for v in (-1.3, -2.5, -1.5, -2.2, -1.2, -2): self.play(t.animate.set_value(v), run_time=.35)
        self.say("Itulah masalah mixing. P23 mengesahkan pemetaan ke THRML tepat hingga 16 tempat perpuluhan. Tetapi pada coupling kuat, suis langsung tidak bertukar.")
        self.note("P23: pemetaan ≤ 8×10⁻¹⁶. Suis tersangkut: anggaran bacaan bebas .05–36, sasaran 400", BAD, y=-2.9)
        self.say("Nilai yang dilihat kelihatan stabil, tetapi salah. Ia cuma stabil sebab kita terperangkap.")


class S0502(Doc):
    chap = "Bab 5 · Parallel tempering"

    def construct(self):
        self.head("P24: Parallel Tempering", "ISING_B_RESULTS.md P24 · theory/R5bSwap.lean", "thrml")
        self.say("Penyelesaiannya bernama Parallel Tempering, atau PT. Kita jalankan beberapa salinan serentak. Salinan sejuk ialah sasaran. Salinan panas mempunyai bukit yang lebih rendah.")
        lad = [1, .7, .5, .35, .25]; cs = VGroup()
        for i, k in enumerate(lad):
            y = 2.2 - i * 1.0; f = (lambda kk: lambda z: .055 * kk * (z * z - 4) ** 2)(k)
            cv = curve(f, (-2.8, 2.8), -1, y - .45, 1.2, 1, [DN_C, SIM, GOLD, CHIP, BAD][i], 4)
            cs.add(VGroup(T(f"κ × {k}", 19, INK, True).move_to([-5.6, y - .2, 0]), cv))
        self.show(*cs, lag=.25, rt=1.6); self.show(T("sejuk: sasaran", 18, DIM).move_to([4.8, 2, 0]), T("panas: mudah menyeberang", 18, DIM).move_to([4.8, -2, 0]))
        self.say("Salinan panas mudah melintas. Kemudian kita tukar kedudukan antara salinan, dengan peraturan yang mengekalkan kebarangkalian betul. Dengan itu, salinan sejuk melawat kedua-dua lembah.")
        px = lambda side, i: np.array([-1 + 2.4 * side, 2.2 - i - .33, 0])
        d = [Dot(px(1, i), color=INK, radius=.1) for i in range(4)]; g = Dot(px(1, 4), color=GOLD, radius=.14); self.show(*d, g)
        self.play(g.animate.move_to(px(-1, 4)), run_time=.9, path_arc=-.5)
        for i in (3, 2, 1, 0): self.play(g.animate.move_to(px(-1, i)), d[i].animate.move_to(px(1, i + 1)), run_time=.6)
        self.say("Hasilnya, 21 daripada 21 posterior sepadan dengan jawapan tepat. Kaedah biasa dengan bajet yang sama gagal.")
        self.note("PT: 21/21 sepadan · |z| maks 1.96 · R-hat ≤ 1.007 · ESS 4,624–24,202", OK, y=-3.0)
        self.say("Tiga ukuran muncul di sini. R-hat bertanya adakah salinan bebas bersetuju. Nilai hampir satu bermaksud ya. ESS menganggar berapa banyak bacaan yang benar-benar bebas. z mengukur jarak dari jawapan tepat, dalam unit ketidakpastian.")
        self.head("P25 hingga P29: guna model yang sudah dilatih", "ISING_B_RESULTS.md P25–P29 · R5C_CRITIC.md", "thrml")
        r = self.table(["Run", "Perubahan", "Hasil"], [
            ["P25", "60 window daripada model terlatih", "Converge: PT 51 · baseline W 49 · T 50. Sembilan gagal pada kes ekstrem"],
            ["P26", "Permulaan dan selang keyakinan dibaiki", "42 boleh diukur: PT 35 lulus. 18 tak dapat dirungkai pada bajet ini"],
            ["P27", "Kalibrasi semula", "Kadar .072 melebihi had .07, jadi run dibatalkan"],
            ["P28", "Kaedah selang baharu", "Window sukar W*: PT .025263, tepat .025664. Tiada bias dikesan"],
            ["P29", "Audit ulangan", "90/90 selang meliputi jawapan, untuk subset itu sahaja"]], [1.4, 4.6, 7.4], size=19)
        self.row(r[0])
        self.say("P25 hingga P29 membawa PT ke model terlatih. Pada kebanyakan window mudah, kaedah biasa pun cukup. PT berbaloi pada window yang sukar.")
        self.row(r[1])
        self.say("P27 gagal kalibrasi dengan beza yang sangat kecil. Kami tetap membatalkannya, kerana had sudah dibekukan terlebih dahulu.")
        self.row(r[2])
        self.say("Window paling sukar kami namakan W bintang. P28 menunjukkan PT mendapat 0.0253, hampir sama dengan jawapan tepat 0.0257.")
        self.row(r[3]); self.row(r[4])
        self.say("Semua ini masih simulator. Ia menunjukkan cara sampling yang betul. Ia tidak memberitahu kelajuan chip.")
        self.note("THRML = simulasi. Tiada masa, tenaga atau ketepatan chip diukur di sini.", SIM, y=-3.0)
