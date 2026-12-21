from kit import *


class S0401(Doc):
    chap = "Bab 4 · Anchor"

    def construct(self):
        self.head("Petunjuk pertama: perkataan anchor", "ISING_B_RESULTS.md P16–P17", "illus")
        self.say("Untuk menjawab teka-teki tadi, kami lihat perkataan di sekeliling. Sesetengah perkataan sangat memberi petunjuk. Contohnya river hampir selalu menunjuk kepada satu makna. Kami panggil ia anchor.")
        rng = np.random.default_rng(2)
        L = VGroup(*[Dot([-3.8 + rng.normal(0, .7), .8 + rng.normal(0, .6), 0], color=CLS, radius=.09) for _ in range(22)]); R = VGroup(*[Dot([3.8 + rng.normal(0, .7), .8 + rng.normal(0, .6), 0], color=OK, radius=.09) for _ in range(22)])
        self.show(L, R); a1 = word("river", CLS).move_to([-3.8, 2.4, 0]); a2 = word("money", OK).move_to([3.8, 2.4, 0]); self.show(a1, a2)
        self.say("Tetapi bila teks bercampur, anchor muncul bersama kedua-dua makna. Petunjuknya kabur, dan suis susah memilih.")
        mix = [*L[:9], *R[:9]]
        self.play(*[d.animate.move_to([rng.normal(0, 1.1), -1.2 + rng.normal(0, .5), 0]) for d in mix], run_time=1.4)
        self.note("Konteks bercampur → petunjuk lemah", BAD, y=-2.7)
        self.head("P16 dan P17: ketulenan anchor mengubah segalanya", "ISING_B_RESULTS.md P16–P17 · min AUC, data synthetic, 5 generator", "classical")
        self.say("P16 mengubah cara data buatan dijana, supaya anchor dikongsi antara perkataan. AUC IB2 melonjak dari kira-kira 0.56 ke 0.96, pada kelima-lima generator data.")
        b = self.bars([("P16 independent", .56, BAD), ("P16 shared", .96, OK), ("P17 anchor pure", .99, OK), ("P17 anchor p75", .888, GOLD), ("P17 anchor mixed", .575, BAD), ("B2 klasik, semua keadaan", .991, CLS)], 1.0, y=2.2, h=.46, gap=.27, w=6.4, labw=4.6, x=-2.0)
        self.grow(b[0], b[1])
        self.say("Critic menemui satu kelemahan: P16 turut mengubah nisbah dua makna, jadi puncanya belum terasing. P17 membaikinya dengan mengubah ketulenan anchor sahaja.")
        self.note("P16: nisbah 90:10 turut dikongsi, jadi dakwaan sebab-akibat dilembutkan", GOLD, y=-2.9)
        self.say("Anchor tulen memberi 0.99. Tulen 75 peratus memberi 0.89. Bercampur memberi 0.575. Model klasik B2 pula kekal 0.991 dalam semua keadaan.")
        self.grow(b[2], b[3], b[4], b[5])
        self.say("Jadi maklumat itu memang ada dalam data. B2 nampak, tetapi IB2 tersangkut. Ada sesuatu dalam latihan IB2 yang menghalangnya.")
        self.note("Data mengandungi petunjuk (B2 = .991). Masalahnya dalam laluan latihan IB2.", OK, y=-2.9)


class S0402(Doc):
    chap = "Bab 4 · Prior yang mengunci"

    def construct(self):
        self.head("P20: suis yang terkunci terlalu awal", "ISING_B_RESULTS.md P20 · sigmoid(π)", "illus")
        self.say("Perhatian beralih kepada pi, iaitu prior. Prior ialah kecenderungan suis sebelum melihat sebarang konteks. Kalau pi terlalu besar, suis sudah memilih sebelum membaca.")
        ax = Axes(x_range=[-6, 6, 2], y_range=[0, 1, .5], x_length=8, y_length=3.2, axis_config={"color": LINE, "include_tip": False}).move_to([0, .7, 0])
        g = ax.plot(lambda x: 1 / (1 + math.exp(-x)), color=DN_C, stroke_width=5); f = M(r"p(+)=\sigma(\pi)", 38, DN_C).move_to([-3.6, 2.2, 0])
        self.play(Create(ax), Create(g), Write(f), run_time=1)
        t = ValueTracker(0); d = always_redraw(lambda: Dot(ax.c2p(t.get_value(), 1 / (1 + math.exp(-t.get_value()))), color=GOLD, radius=.13)); self.add(d)
        self.play(t.animate.set_value(4.5), run_time=1.6); lk = T("terkunci", 24, BAD, True).move_to([4.2, 1.7, 0]); self.show(lk)
        self.say("P20 menguji perkara ini secara langsung. Semua pi dibekukan pada sifar, jadi suis mesti membaca konteks.")
        self.play(FadeOut(lk), t.animate.set_value(0), run_time=1); self.show(T("π = 0 → 50:50", 24, OK, True).move_to([2.2, .7, 0]))
        self.head("P20 dan P21: buka kunci dahulu", "ISING_B_RESULTS.md P20–P22 · AUC mixed, data synthetic", "classical")
        self.say("AUC untuk keadaan bercampur naik dari 0.575 ke 0.856. Lulus pada kelima-lima generator. Jurang dengan keadaan tulen mengecil dari 0.41 ke 0.13.")
        b = self.bars([("P17 mixed, π bebas", .575, BAD), ("P20 mixed, π = 0", .856, OK, "5/5"), ("P21 tanpa warm-up", .567, BAD), ("P21 dengan warm-up", .841, OK, "generator baharu")], 1.0, y=2.1, h=.55, gap=.32, w=6.4, labw=4.6, x=-2.0)
        self.grow(b[0], b[1])
        self.say("Tapi pi sifar ada kos. Bila satu makna memang lebih kerap, prior itu berguna. Jadi P21 membekukan pi hanya untuk 3000 update pertama, kemudian melepaskannya.")
        self.note("Kos: pada nisbah 90:10, skor seimbang turun dan perkataan satu makna lebih kerap dipecah dua", GOLD, y=-2.4)
        self.say("Dengan generator data baharu, AUC naik dari 0.567 ke 0.841. Pengajarannya: beri model masa membaca konteks sebelum ia membina tabiat.")
        self.grow(b[2], b[3])
        self.say("Kemudian ujian penting. Adakah pembaikan ini membantu teks sebenar? P22 menjawab: hampir tiada beza.")
        self.note("P22 pada R4 (teks): Δ = −.0035, 95% CI [−.010, +.003] → warm_equivalent_r4", BAD, y=-2.05)
        self.say("Confidence interval, atau CI, ialah julat nilai yang munasabah untuk kesan sebenar. Kalau julat itu merentas sifar, kita belum boleh kata ada kesan.")
        ln = Line([-4, -2.9, 0], [4, -2.9, 0], color=LINE); z = DashedLine([1.5, -3.1, 0], [1.5, -2.65, 0], color=INK)
        bar = Line([-2.5, -2.9, 0], [2.7, -2.9, 0], color=GOLD, stroke_width=7); self.show(ln, z, bar, T("0", 18).move_to([1.5, -3.3, 0]))


class S0403(Doc):
    chap = "Bab 4 · Alat ukur pun perlu diuji"

    def construct(self):
        self.head("Run lain dalam jalur penjelasan ini", "ISING_B_RESULTS.md P18, P19, D17a, D19, D19b, D23 · SYNTHESIS_P17_P22.md", "classical")
        self.say("Di antara run besar itu, ada ujian kecil untuk menyingkirkan penjelasan lain. D bermaksud diagnostik. Ia memeriksa data atau alat ukur, dan tidak melatih model baharu.")
        r = self.table(["Run", "Soalan", "Hasil", "Pengajaran"], [
            ["P18", "Adakah selector center tambahan puncanya?", "Pure .99, mixed sekitar .52", "Bukan. Jurang kekal"],
            ["P19", "Beku prior secara lembut atau keras?", "hard_breaks_pure", "Nilai prior liar ditemui critic"],
            ["D17a", "Bolehkah ketulenan diukur pada teks?", "Hanya 16/45 layak", "Alat tidak bermaklumat di sini"],
            ["D19", "Adakah arah sense dikongsi?", "27/45 ada R > 1, korelasi −.11", "Perkataan generik turut terpilih"],
            ["D19b", "Adakah alat tiga hala sah?", "alat_sah, tetapi kuasa rendah", "Ditangguhkan"],
            ["D23", "Adakah panel R4 membezakan model?", "Spearman median .80, 15 target", "Panel hampir tidak membezakan model"]], [1.5, 4.5, 3.9, 3.6], size=18, pad=.12)
        self.row(r[0]); self.row(r[1])
        self.say("P18 membekukan komponen lain, dan jurang itu kekal. P19 membantu menemui prior yang terlalu liar.")
        self.say("D17a dan D19 cuba mengukur ketulenan anchor pada teks sebenar. Alatnya tidak cukup jelas, jadi kami tidak membuat dakwaan daripadanya.")
        self.row(r[2]); self.row(r[3]); self.row(r[4])
        self.say("D23 paling penting. Model yang sangat berbeza memberi susunan skor yang hampir sama. Maksudnya panel ujian itu sendiri kurang mampu membezakan model.")
        self.row(r[5]); self.play(Indicate(r[5], color=GOLD, scale_factor=1.02), run_time=1)
        self.say("Jadi dua perkara boleh benar serentak. Pembaikan kami sah pada data buatan. Dan ujian teks kami belum cukup tajam untuk melihatnya.")
        self.note("Kesimpulan terhad: prior yang terkunci menjelaskan kebanyakan jurang synthetic. Belum terbukti untuk teks.", GOLD, y=-3.0)
