from kit import *


class S1001(Doc):
    chap = "Bab 10 · Latihan lebih lama"

    def construct(self):
        self.head("Word2Energy dengan sampling THRML", "W2E_THRML_BRIDGE_RESULT.md · W2E_THRML_SCALE_S1.md · W2E_THRML_SCALE_S4_RECIPE.md", ["thrml", "classical"])
        self.say("Soalan seterusnya: bolehkah Word2Energy dilatih dengan sampel daripada THRML? Fixture kecil menunjukkan gradient daripada sampel sepadan dengan gradient tepat. Jadi kami teruskan.")
        c = VGroup(word("teks + negatif", CLS, 22), word("THRML: sampel spin", SIM, 22), word("gradient anggaran", SIM, 22), word("optimizer klasik", CLS, 22)).arrange(RIGHT, buff=.6).move_to([0, 2.4, 0]); self.show(*c, lag=.25, rt=1.3)
        self.play(*[GrowArrow(Arrow(c[i].get_right(), c[i + 1].get_left(), buff=.05, color=DIM)) for i in range(3)], run_time=.5)
        self.say("Run pendek, 131,072 pasangan, mendapat 0.12558. Sedikit lebih tinggi daripada v1. Kemudian kami latih jauh lebih lama, 4.19 juta pasangan. Markahnya jatuh ke 0.10093.")
        b = self.bars([("v1, exact", .12115, CLS, "13/60"), ("W2E-S1, THRML pendek", .12558, SIM, "14/60"), ("W2E-S2, THRML panjang", .10093, SIM, "14/60"), ("W2E-S2, exact dipadankan", .10079, CLS, "14/60")], .18, y=1.35, h=.42, gap=.25, fmt="{:.5f}", w=5.4, x=-2.2); self.grow(*b)
        self.say("Adakah sampling yang rosak? Tidak. Versi exact dengan data yang sama turut jatuh, ke 0.10079. Jadi sampler mengikut jawapan tepat dengan baik. Arah latihannya yang tidak membantu ranking.")
        self.note("Hybrid .10093 ≈ exact .10079 → puncanya resipi atau objektif, bukan sampler", GOLD, y=-1.9)
        self.say("W2E-S4 mengubah cara data disusun. Bila latihan mengambil sampel dari seluruh corpus, dan bukan bahagian awalnya sahaja, markah kekal 0.12046. Susunan data turut memberi kesan.")
        self.head("Kenapa latih lebih lama tidak semestinya membantu?", "W2E_THRML_SCALE_S4_RECIPE.md", "illus")
        ax = Axes(x_range=[0, 10, 2], y_range=[0, 1, .5], x_length=9, y_length=3.6, axis_config={"color": LINE, "include_tip": False}).move_to([0, .4, 0])
        l = ax.plot(lambda x: .85 * math.exp(-x / 3) + .08, color=BAD, stroke_width=5); m = ax.plot(lambda x: .15 + .6 * (x / 4) * math.exp(1 - x / 4), color=OK, stroke_width=5); self.play(Create(ax), run_time=.4)
        self.say("Ini intuisi pentingnya, dilukis sebagai ilustrasi. Loss latihan bertanya: adakah dua perkataan berjiran? Ujian kami bertanya: adakah dua perkataan sinonim? Model boleh semakin mahir pada soalan pertama, tetapi merosot pada soalan kedua.")
        self.play(Create(l), Create(m), run_time=2.2); self.show(T("loss jiran, terus turun", 20, BAD, True).move_to([3.2, -.35, 0]), T("markah sinonim, naik kemudian turun", 20, OK, True).move_to([1.6, 2.5, 0]))
        self.say("Contohnya kopi dan cawan. Mereka sering berjiran, tetapi bukan sinonim. Lebih banyak latihan jiran boleh merapatkan pasangan seperti itu juga.")
        self.note("Berjiran ≠ bersinonim. kopi–cawan rapat dalam teks, tetapi maknanya berbeza.", GOLD, y=-2.7)


class S1002(Doc):
    chap = "Bab 10 · Plan A dan readout"

    def construct(self):
        self.head("Mengubah bentuk model, dan cara membacanya", "W2E_PLAN_A_RESULT.md · W2E_JOINT_READOUT_REPLICATION.md", "classical")
        self.say("Plan A mencuba tiga reka bentuk, setiap satu dengan 65.5 juta pasangan. Model berkongsi parameter mendapat 0.1269. Model tidak berkongsi mendapat 0.060. Model 256 spin mendapat 0.1164. Tiada yang lulus gate.")
        b = self.bars([("A0: tied, 128 spin", .12694, GOLD), ("A1: untied, 128 spin", .06016, BAD), ("A2: tied, 256 spin", .11643, GOLD), ("Word2Vec 300", .18157, CLS)], .2, y=2.2, h=.42, gap=.22, fmt="{:.4f}", w=6); self.grow(*b)
        self.say("Kemudian satu penemuan mudah. Weight dikekalkan sama. Kami hanya mengubah cara membaca model, daripada taburan spin yang kelihatan kepada taburan bersama, termasuk selector.")
        a, j = VGroup(*[spin(1, .22) for _ in range(6)]).arrange(RIGHT, buff=.15).move_to([-3.6, -1.25, 0]), VGroup(*[spin(1, .22) for _ in range(6)]).arrange(RIGHT, buff=.15).move_to([3.2, -1.25, 0]); h = spin(-1, .26).move_to([3.2, -.5, 0])
        self.show(a, j, h, VGroup(*[edge(h, x, GOLD) for x in j])); self.show(T("visible: selector dijumlah dahulu", 19, DIM).move_to([-3.6, -1.75, 0]), T("joint: selector turut dibandingkan", 19, GOLD, True).move_to([3.2, -1.75, 0]))
        self.say("Dengan joint readout, A0 naik dari 0.127 ke 0.160, dengan 16 hit. Model lama v1 turut naik ke 0.1525. Maklumat itu sudah ada dalam weight. Kami cuma membacanya dengan cara yang kurang sesuai sebelum ini.")
        self.note("Joint readout: A0 .16028 (16/60) · v1 .15250 · S1 .14556. CI kenaikan merentas 0.", OK, y=-2.6)
        self.say("Selepas itu kami cuba lima kaedah lagi untuk menaikkan A0.")
        self.head("Cubaan selepas A0", "W2E_OBJECTIVE_ALIGNMENT_RESULT.md · GAUGE · JOINT_FRESH_PASS · JOINT_DISTILL", "classical")
        r = self.table(["Run", "Perubahan", "MRR@10", "Keputusan"], [
            ["W2E-S3", "Readout melalui 64 konteks tetap", ".042–.054", "Lebih lemah"], ["O0 / O1 / O2", "Selaraskan objektif latihan dengan readout", ".082 / .089 / .120", "Tidak maju"],
            ["Gauge", "Pilih orientasi selector yang setara", ".158 · 16 hit", "Hampir sama dengan A0"], ["F0 / F1", "Satu pass data baharu", ".130 / .100", "Tidak melebihi A0"],
            ["D1 guru", "Campuran Word2Vec dan tenaga", ".174 · 23 hit", "Guru, bukan murid"], ["D1 murid", "Word2Energy meniru campuran itu", ".155 · 16 hit", "KL turun, MRR tidak naik"]], [2.2, 5.2, 3.0, 3.1], size=19, pad=.12); self.row(*r[:2])
        self.say("Menyelaraskan objektif latihan dengan cara bacaan kedengaran logik, tetapi markahnya turun. Data tambahan pun tidak membantu.")
        self.row(r[2], r[3])
        self.say("D1 menyuruh model kami meniru guru yang dicampur daripada Word2Vec dan model tenaga. Guru mendapat 0.174. Murid hanya 0.155. Murid semakin menyerupai guru mengikut ukuran KL, tetapi ranking teratasnya tidak bertambah baik.")
        self.row(r[4], r[5])
        self.say("Jadi Word2Energy 128 spin berhenti pada 0.160. Untuk mendekati Word2Vec, kami perlukan idea yang berbeza.")
        self.note("Terbaik jalur 128 spin: A0 joint = .16028. Masih di bawah .18157.", GOLD, y=-3.0)
