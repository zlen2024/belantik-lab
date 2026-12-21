from kit import *

PAIR = json.loads((ROOT / "build" / "e1_pairs.json").read_text())["bank_money"]   # medan checkpoint E1 (dibaca sahaja)
HA, HB = np.array(PAIR["a"]), np.array(PAIR["b"])
LZ = lambda a: np.log(2 * np.cosh(a))
SC = LZ((HA + HB) / 2) - .5 * (LZ(HA) + LZ(HB))


def mn(v, d=4): return f"{v:+.{d}f}".replace("-", "−")


class S1101(Doc):
    chap = "Bab 11 · Teknikal 3: membina E1"

    def construct(self):
        self.head("Teknikal 3: E1, vector menjadi medan tenaga", "W2E_ISING_ENSEMBLE_RESULT.md", "classical")
        self.say("Idea baharu bernama E1. Daripada melatih tenaga dari kosong, bolehkah kita menukar Word2Vec kepada model Ising secara terus, tanpa menghilangkan maklumat rankingnya?")
        ch = VGroup(*[word(s, c, 21) for s, c in [("3 × Word2Vec 300", CLS), ("900 nombor", CLS), ("900 medan h", GOLD), ("900 spin", GOLD), ("ranking", OK)]]).arrange(RIGHT, buff=.5).move_to([0, 2.55, 0]); self.show(*ch, lag=.2, rt=1.2)
        self.play(*[GrowArrow(Arrow(ch[i].get_right(), ch[i + 1].get_left(), buff=.05, color=DIM)) for i in range(4)], run_time=.4)
        self.say("Langkah satu. Kami latih tiga Word2Vec 300 dengan tiga seed. Markahnya 0.1816, 0.1641 dan 0.1672. Setiap satu dinormalkan, kemudian disambung menjadi 900 nombor.")
        bl = VGroup(*[VGroup(Rectangle(width=3.2, height=.5, color=CLS).set_fill(CLS, .25 + .2 * i), T(f"seed {s} · {m}", 18)) for i, (s, m) in enumerate([(17, ".181567"), (29, ".164074"), (43, ".167216")])]).arrange(RIGHT, buff=.5).move_to([0, 1.5, 0]); self.show(*bl, lag=.3, rt=1.1)
        self.play(bl.animate.arrange(RIGHT, buff=0).move_to([0, 1.5, 0]), run_time=.8); self.show(T("300 + 300 + 300 = 900 coordinate, panjang keseluruhan dijadikan 1", 18, DIM).move_to([0, 1.0, 0]))
        self.say("Langkah dua. Setiap nombor x ditukar kepada satu medan h. Medan ialah nama lain bagi bias spin. Formulanya dipilih supaya kebarangkalian spin berubah dengan licin mengikut x.")
        f = M(r"h=\operatorname{arctanh}\!\big(\sin\tfrac{x}{2}\big)\qquad\Rightarrow\qquad P(s=+1)=\cos^2\!\Big(\frac{\pi}{4}-\frac{x}{4}\Big)", 36).move_to([0, .15, 0]); self.play(Write(f), run_time=1.2)
        self.say("Contoh kecil. Kalau x ialah 0.4, h menjadi kira-kira 0.201, dan spin itu menghala ke atas dengan peluang 0.599. Kalau x sifar, peluangnya tepat separuh.")
        r = VGroup(*[VGroup(T(a, 22, INK, True), T("→", 22, DIM), T(b, 22, GOLD), T("→", 22, DIM), T(c, 22, UP_C)).arrange(RIGHT, buff=.35) for a, b, c in
                     [(f"x = {x:+.1f}".replace("-", "−"), "h = " + mn(math.atanh(math.sin(x / 2)), 3), f"P(+1) = {math.cos(PI / 4 - x / 4) ** 2:.3f}") for x in (.4, 0, -.4)]]).arrange(DOWN, buff=.22).move_to([0, -1.55, 0]); self.show(*r, lag=.4, rt=1.4)
        self.show(T("contoh kiraan ilustrasi", 16, DIM).move_to([4.9, -1.55, 0]))
        self.say("Tiada coupling antara spin dalam E1. Setiap spin bebas. Jadi ini model Ising yang paling ringkas, dan 900 spin itu boleh dikira tepat satu demi satu.")
        self.note("E1 = encoding tenaga yang diterbitkan daripada guru Word2Vec. Pada tahap ini ia belum dilatih sendiri.", GOLD, y=-2.95)


class S1102(Doc):
    chap = "Bab 11 · Teknikal 3: skor E1"

    def construct(self):
        self.head("Daripada medan kepada skor serasi", "W2E_ISING_ENSEMBLE_RESULT.md · [Lean] W2EIsingEnsemble.lean", ["classical", "lean"])
        self.say("Langkah tiga, membandingkan dua perkataan. Untuk setiap spin, kita ukur pertindihan dua taburan, kemudian ambil log. Skor akhir ialah jumlah log itu bagi 900 spin.")
        f = M(r"S(h,g)=\sum_{i=1}^{900}\Big[\log Z\!\big(\tfrac{h_i+g_i}{2}\big)-\tfrac12\log Z(h_i)-\tfrac12\log Z(g_i)\Big],\quad Z(h)=2\cosh h", 32).move_to([0, 2.5, 0]); self.play(Write(f), run_time=1.2)
        self.say("Jika dua medan sama, skornya sifar, iaitu nilai terbaik. Semakin berbeza, skornya semakin negatif. Dengan formula h tadi, setiap sumbangan menjadi log kosinus bagi beza x.")
        g = M(r"S=\sum_i\log\cos\!\Big(\frac{x_i-y_i}{4}\Big)\;\approx\;-\frac{1}{32}\sum_i (x_i-y_i)^2", 36, GOLD).move_to([0, 1.45, 0]); self.play(Write(g), run_time=1)
        self.say("Mari lihat data sebenar daripada checkpoint E1, untuk bank dan money. Tiga spin pertama memberi sumbangan yang sangat kecil, semuanya negatif.")
        rows = [[f"spin {i + 1}", mn(HA[i]), mn(HB[i]), mn(SC[i], 7)] for i in range(3)]
        t = self.table(["", "h bank", "h money", "log pertindihan"], rows, [2.2, 2.8, 2.8, 3.4], y=.7, size=20, pad=.09); self.row(*t, rt=.9)
        self.say("Satu spin hampir tidak bermakna sendirian. Tetapi bila semua 900 dijumlah, skor menjadi negatif 0.119. Carta ini menunjukkan jumlah terkumpul dari spin pertama hingga spin ke-900.")
        cu = np.cumsum(SC); ax = Axes(x_range=[0, 900, 300], y_range=[-.13, 0, .05], x_length=9, y_length=1.5, axis_config={"color": LINE, "include_tip": False}).move_to([0, -2.4, 0])
        ln = VMobject(color=GOLD, stroke_width=4).set_points_as_corners([ax.c2p(i, c) for i, c in enumerate(cu)]); self.play(Create(ax), run_time=.4); self.play(Create(ln), run_time=3, rate_func=linear)
        self.show(T(f"S(bank, money) = {mn(cu[-1], 5)}", 20, GOLD, True).move_to([2.6, -2.0, 0]), T("bilangan spin dijumlah → 900", 15, DIM).move_to([0, -3.4, 0]))
        self.say("Sekarang kiraan konfigurasi. 900 spin mempunyai dua kuasa 900 keadaan. Nombor itu bukan bilangan perkataan, dan bukan bilangan makna. Model ini menyimpan 149,459 perkataan. Setiap satu diwakili oleh 900 nombor h.")
        self.head("Konfigurasi bukan makna", "W2E_ISING_ENSEMBLE_RESULT.md", "classical")
        c = VGroup(*[VGroup(box(4.1, 2.3, k), T(a, 34, k, True), P(b, 3.6, 19, align=ORIGIN)) for a, b, k in [("149,459", "perkataan dalam vocabulary", CLS), ("900", "medan h disimpan bagi setiap perkataan", GOLD), ("2⁹⁰⁰", "keadaan spin yang mungkin, untuk satu perkataan", NON)]])
        for x in c: x[1].move_to(x[0].get_center() + UP * .45); x[2].move_to(x[0].get_center() + DOWN * .5)
        c.arrange(RIGHT, buff=.4).move_to([0, 1.2, 0]); self.show(*c, lag=.35, rt=1.4)
        self.say("Kerana spinnya bebas, taburan E1 ringkas. Idea dua lembah untuk bank, dengan coupling yang kaya, belum ada dalam E1. Itu masih kekuatan yang ingin kita capai melalui IB2.")
        self.note("E1: spin bebas, degree 0. Bukan landscape berbilang makna.", GOLD, y=-1.2)
        self.say("Untuk mencari jawapan, guru Word2Vec tidak diperlukan lagi. Kita simpan medan h sahaja, kemudian kira skor terus daripadanya. Guru digunakan semasa membina, dan tidak digunakan semasa inferens.")
        d = VGroup(word("bina: 3 × Word2Vec → h", CLS, 22), word("inferens: h sahaja", OK, 22)).arrange(RIGHT, buff=1.6).move_to([0, -2.4, 0]); self.show(d[0]); self.play(GrowArrow(Arrow(d[0].get_right(), d[1].get_left(), buff=.1, color=DIM)), FadeIn(d[1]))


class S1103(Doc):
    chap = "Bab 11 · E1 dan E1-D Wide"

    def construct(self):
        self.head("Hasil E1: maklumat guru terpelihara", "W2E_ISING_ENSEMBLE_RESULT.md · 60 anchor", ["classical", "thrml"])
        self.say("E1 mendapat 0.18106 dengan 21 hit. Sepuluh jawapan teratas sama tepat dengan gabungan guru untuk semua 60 anchor. Penukaran ini mengekalkan ranking.")
        b = self.bars([("Word2Vec 300, seed 17", .18157, CLS, "20/60"), ("E1, 900 medan", .18106, GOLD, "21/60")], .24, y=2.2, h=.45, gap=.25, fmt="{:.5f}", w=6); self.grow(*b)
        self.say("Kami juga menyemak satu pasangan melalui THRML. Nilai tepat untuk bank dan money ialah negatif 0.119. Anggaran daripada sampel ialah negatif 0.117, dalam lingkungan ralatnya.")
        self.note("bank–money: tepat −.11927 · THRML −.11709 (SE .0038). Satu pasangan, satu semakan.", SIM, y=.2)
        self.say("Jadi pada tahap ini, E1 ialah Word2Vec dalam bahasa tenaga. Ia belum belajar apa-apa yang baharu. Langkah seterusnya mengubah medan itu secara langsung.")
        self.head("Teknikal 4: E1-D, latih medan h secara terus", "W2E_E1_DIRECT_RESULT.md · [Lean] W2EE1Direct.lean", ["classical", "lean"])
        self.say("E1-D menggunakan satu petunjuk daripada teks. Perkataan yang boleh saling menggantikan biasanya muncul dalam konteks yang serupa. Wide bermaksud kami melihat dua perkataan di kiri dan dua di kanan.")
        s = VGroup(*[T(x, 26, c, True) for x, c in [("the", DIM), ("door", CLS), ("is", CLS), ("[ shut / closed ]", GOLD), ("for", CLS), ("the", CLS), ("night", DIM)]]).arrange(RIGHT, buff=.4).move_to([0, 2.35, 0]); self.show(s); br = Brace(VGroup(s[1], s[2]), DOWN, color=CLS); b2 = Brace(VGroup(s[4], s[5]), DOWN, color=CLS); self.play(FadeIn(br), FadeIn(b2), FadeIn(T("ayat contoh · Wide = ±1 dan ±2", 17, DIM).move_to([0, 1.5, 0])))
        self.say("Persamaan konteks itu membentuk taburan sasaran q. Model pula menghasilkan taburan p daripada skor S. Objektifnya mengecilkan KL, iaitu jarak antara q dan p.")
        self.play(Write(M(r"\min_h\;\mathrm{KL}\big(q\,\Vert\,p\big),\qquad p=\operatorname{softmax}(S/\tau),\quad \tau=0.005", 34).move_to([0, .75, 0])), run_time=1)
        self.say("Gradientnya ringkas. Tanh h ialah purata spin. Gradient membandingkan purata spin bagi titik tengah dua perkataan, dengan purata spin perkataan itu sendiri.")
        self.play(Write(M(r"\frac{\partial S}{\partial h_i}=\tfrac12\Big[\tanh\!\Big(\frac{h_i+g_i}{2}\Big)-\tanh(h_i)\Big]", 36, GOLD).move_to([0, -.45, 0])), run_time=1)
        self.say("Contoh: h ialah 0.2, g ialah 0.6. Gradientnya kira-kira tambah 0.091. Positif, jadi menaikkan h akan merapatkan dua perkataan itu. Lean mengesahkan formula terbitan ini.")
        gr = .5 * (math.tanh(.4) - math.tanh(.2)); ln = NumberLine([0, .8, .2], length=8, color=DIM).move_to([0, -1.75, 0]); dh = Dot(ln.n2p(.2), color=CLS, radius=.13); dg = Dot(ln.n2p(.6), color=OK, radius=.13)
        self.show(ln, dh, dg, T("h = 0.2", 18, CLS, True).next_to(ln.n2p(.2), UP), T("g = 0.6", 18, OK, True).next_to(ln.n2p(.6), UP), T(f"gradient = {mn(gr, 3)} (contoh)", 18, GOLD, True).move_to([0, -2.3, 0])); self.play(dh.animate.shift(RIGHT * .8), run_time=1)
        self.note("Data latihan: 64,276,184 token FIT + 16,038,870 token proxy. Label panel 60 anchor tidak digunakan.", CLS, y=-3.05, size=19)


class S1104(Doc):
    chap = "Bab 11 · E1-D: hasil"

    def construct(self):
        self.head("E1-D Wide: melepasi titik 0.181567", "W2E_E1_DIRECT_RESULT.md · W2E_E1_SCALE_RESULT.md", "classical")
        self.say("Hasilnya. Versi utama yang dibekukan mendapat 0.1746, dan gagal. Versi Wide, yang didaftarkan sebagai exploratory, mendapat 0.182725 dengan 22 hit. Secara nominal, itu sedikit di atas Word2Vec.")
        b = self.bars([("Word2Vec 300", .181567, CLS, "20/60"), ("E1-D adjacent (utama)", .174577, BAD, "22/60"), ("E1-D Wide (exploratory)", .182725, OK, "22/60"), ("Wide, kawalan quadratic", .182725, NON, "22/60")], .25, y=2.2, h=.42, gap=.25, fmt="{:.6f}", w=5.4, x=-2.2); self.grow(*b[:3])
        self.say("Bezanya hanya 0.0012. Selang keyakinannya dari negatif 0.009 hingga positif 0.010. Sifar berada hampir di tengah. Jadi ini tidak membuktikan Wide lebih baik.")
        f = self.forest([("Wide − Word2Vec 300", .001157, -.009342, .009719, GOLD)], -.02, .02, y=-1.25); self.show(f[0])
        self.say("Ada satu lagi kawalan. Versi yang menggunakan jarak kuasa dua biasa, tanpa formula Ising, mendapat markah yang sama. Jadi tiada bukti bahawa formula Ising sendiri memberi kelebihan ranking.")
        self.grow(b[3]); self.note("Kawalan quadratic: agregat sama. Tiada bukti kelebihan khusus Ising.", BAD, y=-2.7)
        self.say("Kami juga cuba melatih lebih lama dan menambah calon.")
        self.head("Lebih lama dan lebih luas", "W2E_E1_SCALE_RESULT.md", "classical")
        r = self.table(["Run", "Hasil", "Makna"], [["Wide W2, 12 update", ".175734 · 22/60", "Markah turun"], ["Wide diverse128", ".171409 · 22/60", "Turun. Proxy memilih kembali langkah 0"], ["Liputan calon top-64", "31/60", "Sinonim ada dalam 64 calon untuk 31 anchor"], ["Liputan diverse128", "42/60", "Siling calon naik, tetapi susunannya belum betul"]], [4.0, 3.4, 6.0], size=21); self.row(r[0], r[1])
        self.say("Kedua-duanya menurunkan markah. Tetapi satu diagnostik berguna muncul. Dalam senarai 128 calon yang pelbagai, 42 daripada 60 anchor sebenarnya mempunyai sinonim.")
        self.row(r[2], r[3])
        self.say("Maksudnya jawapan sudah ada dalam tangan model. Masalahnya ialah susunan. Itu membawa kepada E1-R, dengan R untuk rank.")
        self.note("Kalau 42 anchor itu semuanya di tempat #1, MRR maksimum ialah 42/60 = .70", GOLD, y=-1.6)


class S1105(Doc):
    chap = "Bab 11 · Teknikal 5: E1-R"

    def construct(self):
        self.head("Teknikal 5: E1-R, belajar menyusun", "W2E_E1_RANK_RESULT.md · [Lean] W2EE1Rank.lean", ["classical", "lean"])
        self.say("E1-R perlukan contoh sinonim, tetapi tanpa melihat kamus ujian. Jadi ia membina contoh sendiri daripada teks. Kami panggil ia pseudo-positive.")
        rows = VGroup(*[VGroup(T(a, 26, DIM), T("[ ___ ]", 26, GOLD, True), T(c, 26, DIM)).arrange(RIGHT, buff=.3) for a, c in (("was", "because"), ("remained", "until"))]).arrange(DOWN, buff=.35).move_to([0, 1.9, 0]); self.show(*rows, lag=.4, rt=1)
        self.say("Caranya, cari bingkai: perkataan di kiri dan di kanan, dengan tempat kosong di tengah. Dua perkataan yang mengisi sekurang-kurangnya dua bingkai yang sama mungkin boleh saling menggantikan.")
        w = VGroup(word("perkataan A", CLS), word("perkataan B", OK)).arrange(RIGHT, buff=2).move_to([0, .4, 0]); self.show(*w, lag=.3); self.play(*[Create(Line(x.get_top(), r[1].get_bottom(), color=GOLD, stroke_width=2)) for x in w for r in rows[1:]], run_time=.6); self.show(T("bingkai contoh; 2 bingkai dikongsi = calon pseudo-positive", 17, DIM).move_to([0, -.3, 0]))
        self.say("Kaedah ini memberi 35,356 contoh latihan. Tetapi ia tidak sempurna. Bila diulang pada bahagian teks lain, hanya 34.9 peratus contoh positif yang sama. Antonym dan nama khas pun boleh masuk.")
        self.note("35,356 pseudo-positive FIT · 18,906 validation · persetujuan antara dua belahan: 34.9%", GOLD, y=-1.2)
        self.say("Objektifnya listwise. Untuk setiap perkataan, ambil satu senarai calon. Skor jawapan positif mesti mengatasi semua calon lain, dengan sedikit jarak keselamatan yang dipanggil margin.")
        self.play(Write(M(r"\mathcal{L}=-\log\frac{e^{S_p/\tau}}{e^{S_p/\tau}+\sum_{j\neq p}e^{(S_j+m)/\tau}},\qquad m=\tau=0.005", 34).move_to([0, -2.4, 0])), run_time=1.2)
        self.say("Hasilnya 0.191243, naik daripada 0.182725. Itu point estimate yang lebih tinggi. Tetapi bilangan hit turun dari 22 kepada 20. Jawapan betul secara purata naik ke atas, tetapi dua anchor kurang mendapat jawapan.")
        self.head("E1-R: naik, tetapi belum pasti", "W2E_E1_RANK_RESULT.md · 60 anchor, 47 cluster, 20,000 bootstrap", "classical")
        b = self.bars([("Word2Vec 300", .181567, CLS, "20/60"), ("E1-D Wide", .182725, GOLD, "22/60"), ("E1-R", .191243, OK, "20/60"), ("E1-R, kawalan quadratic", .191243, NON, "20/60")], .25, y=2.3, h=.4, gap=.2, fmt="{:.6f}", w=5.4, x=-2.2); self.grow(*b)
        self.say("Selang keyakinan untuk kenaikan itu sangat lebar, dari negatif 0.041 hingga positif 0.070. Dengan hanya 60 anchor, beberapa perkataan sahaja boleh mengubah cerita.")
        f = self.forest([("E1-R − Wide", .008519, -.040741, .069977, GOLD)], -.08, .08, y=-.95); self.show(f[0])
        self.say("Jadi ayat yang betul ialah begini. Pada panel pembangunan yang digunakan semula, E1-R mendapat 0.191 berbanding 0.182 untuk Word2Vec. Kelebihan itu belum disahkan pada ujian bebas.")
        self.note("Ayat yang dibenarkan: point estimate lebih tinggi pada reused dev. Bukan: terbukti lebih baik.", GOLD, y=-2.8)


class S1106(Doc):
    chap = "Bab 11 · Teknikal 5: label lexical"

    def construct(self):
        self.head("E1-L: label manusia, dan kawalan yang jujur", "W2E_E1_LEXICAL_RESULT.md · W2E_E1_LEXICAL_CAP_PROTOCOL.md", "classical")
        self.say("E1-L mencuba label sebenar, daripada data penggantian perkataan oleh manusia: 1,896 anchor dan 5,219 pasangan positif. Semua perkataan panel ujian dikecualikan terlebih dahulu.")
        self.say("Kami tambah satu kawalan penting: shuffled labels. Labelnya dikocok supaya pasangan menjadi salah. Kalau model dengan label rosak pun naik, kenaikan itu bukan datang daripada makna.")
        l = VGroup(*[word(x, CLS, 20) for x in ("A", "B", "C")]).arrange(DOWN, buff=.3).move_to([-4.6, 1.4, 0]); r = VGroup(*[word(x, OK, 20) for x in ("sinonim A", "sinonim B", "sinonim C")]).arrange(DOWN, buff=.3).move_to([-1.5, 1.4, 0])
        e = VGroup(*[Line(l[i].get_right(), r[i].get_left(), color=OK, stroke_width=3) for i in range(3)]); self.show(l, r, e); self.wait(.6); self.play(*[Transform(e[i], Line(l[i].get_right(), r[(i + 1) % 3].get_left(), color=BAD, stroke_width=3)) for i in range(3)], run_time=.8); self.show(T("label dikocok", 18, BAD, True).move_to([-3, -.1, 0]))
        self.say("Pada panel lama, label betul mendapat 0.1907. Label rosak mendapat 0.1938. Label rosak lebih tinggi! Ini tanda jelas yang perbezaan sekecil itu pada panel 60 anchor boleh berlaku secara kebetulan.")
        b = self.bars([("E1-R mula", .191243, CLS), ("label betul", .190694, OK), ("label dikocok", .19375, BAD)], .3, x=3.1, y=2.0, h=.4, gap=.3, fmt="{:.4f}", w=2.4, labw=1.8, size=18); self.grow(*b); self.show(T("MRR@10, panel historical", 16, DIM).move_to([4, -.1, 0]))
        self.note("Kawalan ini menyelamatkan kami daripada mempromosikan 0.19375 yang kosong makna", BAD, y=-1.1)
        self.say("Ujian susulan melonggarkan had perubahan. Label betul sedikit lebih baik pada validation baharu, tetapi selang keyakinannya masih merentas sifar. Run itu tidak dimajukan.")
        self.show(P("Cap .70 lawan .35: interaksi +.00507, 95% CI [−.00091, +.01248] → gate gagal. NaN pada gradient awal dibaiki sebelum sebarang penilaian.", 11.8, 20).move_to([0, -2.2, 0]))
        self.head("Wikilex V1: rekod terbaharu, 20 Disember 2026", "W2E_WIKILEX_RESULT.md · Wiktionary CC BY-SA 4.0", "classical")
        self.say("Run paling baharu menggunakan jauh lebih banyak label: 104,066 pasangan daripada Wiktionary, kira-kira 20 kali ganda. WordNet kekal untuk ujian sahaja.")
        r = self.table(["Seed", "MRR@10", "Hit@10", "Nota"], [["17", ".200787", "22/60", "dipilih melalui validation"], ["29", ".199947", "22/60", "pengulangan"], ["43", ".195668", "21/60", "pengulangan"], ["label dikocok", ".191243", "20/60", "kembali ke E1-R: tiada manfaat"]], [3.2, 2.6, 2.4, 5.2], size=20, pad=.1); self.row(*r[:3])
        self.say("Seed terpilih mendapat 0.2008 dengan 22 hit, dan ketiga-tiga seed berada di atas E1-R. Kali ini label rosak tidak membantu langsung. Validation baharu pula naik dari 0.054 ke 0.062.")
        self.row(r[3])
        self.say("Tetapi selang keyakinan terhadap E1-R masih merentas sifar, dan kawalan quadratic memberi markah yang sama. Arahnya menggalakkan. Buktinya belum muktamad.")
        f = self.forest([("Wikilex − E1-R", .009544, -.019527, .032028, GOLD)], -.06, .06, y=-1.35); self.show(f[0]); self.note("Wikilex V1: bukti arah positif pada 3 seed. Sasaran .50 belum tercapai.", GOLD, y=-3.0, size=20)


class S1107(Doc):
    chap = "Bab 11 · Contoh sebenar"

    def construct(self):
        self.head("Apa yang model sebenarnya jawab", "rankings.json: ising_ensemble_v1, e1_rank_v1, wikilex_v1", "classical")
        self.say("Mari lihat jawapan sebenar daripada fail ranking yang direkodkan, dan bukan contoh rekaan.")
        r = self.table(["Anchor", "Word2Vec seed 17 #1", "E1-R #1", "Wikilex V1 #1"], [["shut", "closed", "closed", "shuts (closed #2)"], ["nevertheless", "nonetheless", "nonetheless", "nonetheless"], ["survive", "surviving", "exist", "exist"], ["equally", "extraordinarily", "evenly", "evenly"], ["mean", "counterintuitively", "average", "average"], ["teaching", "xaverius", "studying", "lecturing"]],
                       [2.8, 3.7, 3.2, 3.7], size=20, pad=.11); self.row(r[0], r[1])
        self.say("Shut dan nevertheless dijawab dengan baik oleh ketiga-tiga model. Untuk survive, Word2Vec memberi surviving, bentuk lain bagi perkataan yang sama. E1-R dan Wikilex memberi exist.")
        self.row(r[2], r[3])
        self.say("Mean pula berubah daripada counterintuitively kepada average. Teaching menunjukkan hadnya. Word2Vec memberi xaverius, satu nama khas. E1-R memberi studying. Itu berkaitan dengan sekolah, tetapi maksudnya berbeza.")
        self.row(r[4], r[5])
        self.say("Kita juga boleh melihat tenaga berubah untuk satu pasangan. Skor shut dan closed semakin dekat dengan sifar, iaitu semakin serasi, daripada E1 hingga Wikilex.")
        self.note("S(shut, closed): E1 −.0683 → E1-R −.0550 → Wikilex −.0365  (dikira terus daripada checkpoint)", GOLD, y=-2.2)
