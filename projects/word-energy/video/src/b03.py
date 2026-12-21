from kit import *


class S0301(Doc):
    chap = "Bab 3 · Bolehkah Ising belajar makna sendiri?"

    def construct(self):
        self.head("P10: formula sah, pembelajaran gagal", "ISING_B_RESULTS.md P10 (R1–R3)", "classical")
        self.say("P10 ialah ujian sebenar pertama IB2. Hipotesisnya, suis Ising boleh belajar dua makna sendiri, tanpa diberitahu jawapan.")
        c = self.card("P10 · IB2 dari kosong", "ib_cannot_recover_known_senses", "bad", [
            ("Hipotesis", "Selector Ising belajar dua sense daripada data synthetic."), ("Semakan", "Lean: 5 teorem lulus. Fixture enumeration: 7/7 lulus."),
            ("Hasil", "AUC .624 / .617 / .664. Gate .747. Gagal 0/3."), ("Makna", "Matematik dan kod betul, tetapi latihan tidak menemui sense.")])
        self.nxt(c, 2)
        self.say("Semakan matematik lulus. Semakan kod lulus. Tetapi AUC hanya sekitar 0.62 hingga 0.66. Ambang kami 0.747. Gagal pada ketiga-tiga seed.")
        self.nxt(c, 1, True); self.nxt(c)
        self.say("P11 menguji sama ada masalahnya pada optimizer, iaitu algoritma yang mengubah weight. Kami mula daripada model yang sudah separuh terlatih.")
        self.head("P11 dan P12: cari punca", "ISING_B_RESULTS.md P10–P12 · purata 3 seed", "classical")
        bs = self.bars([("P10 dari kosong", .635, BAD, "gagal"), ("P11 warm start", .537, BAD, "gagal"), ("P12 IB2d0, code daripada guru", .806, OK, "lulus 3/3"), ("B2 klasik (guru)", .825, CLS, "rujukan")], 1.0, y=1.9, h=.55, gap=.35, ref=("gate .747", .747), w=6.2, x=-2.0, labw=4.6)
        self.grow(bs[0]); self.grow(bs[1])
        self.say("Loss latihan turun, tetapi AUC jatuh ke sekitar 0.54. Jadi model menjadi lebih baik pada tugas latihannya, sambil menjadi lebih teruk pada tugas yang kami mahu.")
        self.note("Loss turun ≠ makna dipelajari. Corak ini akan berulang beberapa kali.", BAD, y=-2.8)
        self.say("P12 menukar strategi. Kami ambil code cue daripada guru, iaitu model klasik B2, kemudian latih semula. Kali ini lulus tiga daripada tiga.")
        self.grow(bs[2], bs[3])
        self.say("Dalam versi kawalan, suisnya bermula hampir kosong, dan ia menemui makna semasa latihan. Jadi suis Ising mampu. Yang lemah ialah cara code perkataan terbentuk dari awal.")
        self.note("AUC IB2d0: permulaan .60–.61 → selepas latihan .78–.84", OK, y=-2.8)
        self.say("Tetapi sekarang timbul soalan baru. Adakah IB2 benar-benar menambah sesuatu, atau hanya menyalin guru?")


class S0302(Doc):
    chap = "Bab 3 · Menyalin guru?"

    def construct(self):
        self.head("P13–P15: adakah murid hanya meniru guru?", "ISING_B_RESULTS.md P13–P15 · ISING_B_P13_CRITIC.md … P15", "classical")
        self.say("Tiga run menguji soalan itu. P13 melemahkan guru secara berperingkat. P14 memutar pembahagian makna guru supaya sengaja salah.")
        c = VGroup(word("guru B2", CLS, 30), word("murid IB2", GOLD, 30)).arrange(RIGHT, buff=3).move_to([0, 1.7, 0]); ar = Arrow(c[0].get_right(), c[1].get_left(), buff=.15, color=DIM)
        self.show(c[0]); self.play(GrowArrow(ar), FadeIn(c[1]), FadeIn(T("salin code (distill)", 18, DIM).next_to(ar, UP, buff=.05)))
        dial = VGroup(Circle(.9, color=CLS), Line([0, 0, 0], [.9, 0, 0], color=GOLD, stroke_width=6)).move_to([0, -.7, 0])
        hand = Line(dial[0].get_center(), dial[0].get_right(), color=GOLD, stroke_width=6)
        self.show(dial[0], hand, T("P14: putar pecahan guru 45° … 75°", 20, DIM).move_to([0, -2, 0])); self.play(Rotate(hand, 75 * DEGREES, about_point=dial[0].get_center()), run_time=1.2)
        self.say("Verdict P13 pada mulanya kelihatan positif. Tetapi critic menunjukkan kebanyakan guru lemah itu setara tekaan rawak, jadi mengatasi mereka tidak bermakna banyak.")
        self.head("P13–P15: adakah murid hanya meniru guru?", "ISING_B_RESULTS.md P13–P15 · critic P13–P15", "classical")
        r = self.table(["Run", "Ujian", "Verdict beku", "Tafsiran selepas critic"], [
            ["P13", "Guru dilatih 100 hingga 6000 update", "ib_adds_beyond_teacher", "Samar: 12/15 guru hampir rawak"],
            ["P14", "Guru diputar 45° hingga 75°", "ib_tracks_teacher", "Murid mengikut guru; seed berselisih"],
            ["P15 · R4", "Pseudoword daripada teks", "transfer_not_specific", "Kawalan tanpa guru pun lulus"]], [2.0, 4.2, 3.6, 3.7])
        self.row(r[0])
        self.say("P14 menunjukkan murid memang cenderung mengikut guru. Dan tiga seed tidak sepakat.")
        self.row(r[1])
        self.say("P15 berpindah ke teks. Kami guna pseudoword, iaitu perkataan buatan. Dua perkataan sebenar, contohnya church dan wrote, digabung jadi satu token. Kita tahu asal setiap satu, jadi boleh uji sama ada model memisahkannya.")
        self.row(r[2]); g = VGroup(word("church", CLS), word("wrote", OK), word("church/wrote", GOLD)).arrange(RIGHT, buff=1.2).move_to([0, -1.4, 0])
        self.show(g[0], g[1]); self.play(TransformFromCopy(VGroup(g[0], g[1]), g[2]), run_time=.9)
        self.say("Keputusannya mengejutkan. IB2 yang belajar dari kosong mendapat 0.583, setara guru dengan 0.580. Malah kawalan yang tidak diberi pembahagian guru pun lulus.")
        self.head("P15 · R4: semua model bertumpu di tempat yang sama", "ISING_B_RESULTS.md P15 · 15 pseudoword 50:50", "classical")
        f = self.bars([("IB2s, dari kosong", .583, GOLD), ("B2, guru", .580, CLS), ("IB2d0, distill", .569, CLS), ("M0, kawalan tanpa pecahan guru", .562, NON), ("R0, guru diputar 90°", .556, NON)], .75, y=1.9, w=6, labw=4.6, x=-1.8, ref=("rawak .5", .5))
        self.grow(*f[:2]); self.grow(*f[2:])
        self.say("Jadi pemindahan daripada guru tidak terbukti perlu. Dan satu teka-teki tertinggal: IB2 dari kosong gagal pada data synthetic, tetapi setara guru pada teks. Kenapa?")
        self.note("Teka-teki: gagal pada data buatan (.62–.66 lawan guru .81–.83), setara guru pada teks (.583 lawan .580)", GOLD, y=-2.6)
        self.say("Nombor synthetic dan nombor teks bukan ujian yang sama, jadi jangan dibandingkan terus. Yang menarik ialah perbezaan coraknya.")
