from kit import *


class S0701(Doc):
    chap = "Bab 7 · Training hibrid"

    def construct(self):
        self.head("Dua kembar: exact dan hybrid", "ISING_B_RESULTS.md P35–P37", ["classical", "thrml"])
        self.say("Seterusnya, bolehkah kita melatih model menggunakan sampel, dan bukan kiraan tepat? Kami bina dua kembar yang bermula dari checkpoint yang sama.")
        s = word("checkpoint sama", GOLD).move_to([0, 2.4, 0]); e = word("Exact: gradient dikira tepat", CLS, 23).move_to([-3.7, 1, 0]); h = word("Hybrid: gradient daripada sampel THRML", SIM, 23).move_to([3.2, 1, 0])
        self.show(s); self.play(GrowArrow(Arrow(s.get_bottom(), e.get_top(), color=CLS, buff=.1)), GrowArrow(Arrow(s.get_bottom(), h.get_top(), color=SIM, buff=.1)), FadeIn(e), FadeIn(h), run_time=.8)
        self.say("Gradient ialah arah untuk mengubah weight supaya loss turun. Kembar pertama mengiranya tepat. Kembar kedua menganggarnya daripada sampel spin. Kedua-duanya mengubah weight dengan optimizer klasik bernama Adam.")
        o = word("Adam klasik mengubah weight", CLS, 23).move_to([0, -.5, 0]); self.play(GrowArrow(Arrow(e.get_bottom(), o.get_top() + LEFT, color=CLS, buff=.1)), GrowArrow(Arrow(h.get_bottom(), o.get_top() + RIGHT, color=SIM, buff=.1)), FadeIn(o), run_time=.7)
        self.say("Jadi walaupun sampelnya datang daripada THRML, sebahagian kerja kekal pada komputer biasa. Itu sebabnya kami panggil hybrid.")
        self.note("Hybrid = sampling THRML + host klasik (normalizer, Adam, data)", SIM, y=-1.7)
        self.say("Tiga ujian kecil, G1 hingga G3, semuanya lulus. Pemetaan betul, hasil di laptop dan cloud sepadan, dan lima langkah Adam kekal dekat dengan jawapan tepat.")
        g = VGroup(*[VGroup(pill(a, OK, 20, OK), T(b, 20)).arrange(RIGHT, buff=.2) for a, b in [("P35 · G1", "pemetaan + gradient"), ("P36 · G2", "lokal = Modal, ~3.3×10⁻¹⁶"), ("P37 · G3", "5 langkah Adam")]]).arrange(RIGHT, buff=.5).move_to([0, -2.7, 0]); self.show(*g, lag=.3, rt=1.2)
        self.say("Kemudian P38, sambungan latihan pada teks. Sebelum sempat menguji hybrid, kembar exact sendiri menjadi lebih teruk selepas 16 langkah.")
        self.head("P38 dan P39: kembar yang tepat pun gagal", "ISING_B_RESULTS.md P38–P39 · WikiText-2 FIT, 3 seed", "classical")
        b = self.bars([("Seed 17", .011, BAD), ("Seed 29", .021, BAD), ("Seed 43", .019, BAD)], .03, y=1.9, h=.5, gap=.3, fmt="+{:.3f}", w=6); self.grow(*b)
        self.show(T("kenaikan dev loss selepas 16 langkah (lebih tinggi = lebih teruk)", 18, DIM).move_to([0, -.45, 0]))
        self.say("P39 mencari puncanya. Adam dimulakan dari kosong, dan minibatch terlalu kecil. Kedua-duanya membuat langkah awal terlalu liar. Puncanya resipi latihan, dan sampler tidak terlibat.")
        self.note("P38: p38_invalid → P39: p38b_explained. Sebab utama: reset Adam dan minibatch kecil.", OK, y=-1.4)


class S0702(Doc):
    chap = "Bab 7 · P40 hingga P45"

    def construct(self):
        self.head("P40–P42: satu window yang degil", "ISING_B_RESULTS.md P40–P42 · P40_CRITIC.md · P41_CRITIC.md", "thrml")
        self.say("P40 menjalankan 1,728 posterior. 1,726 converge. Dua sahaja tidak. Dan ada satu window dengan skor z sebanyak 9.4. Itu jauh daripada kebetulan.")
        r = self.table(["Run", "Soalan", "Hasil"], [
            ["P40", "Adakah semua posterior mixing?", "1,726/1,728 converge, tetapi satu window z = 9.4 → p40_mixing_fail"],
            ["P41", "Adakah permulaan chain bermasalah?", "Bias permulaan hilang. Lembah jarang hanya dikunjungi 0–2 daripada 32 chain"],
            ["P42", "Adakah peraturan sampler salah?", "184 ujian, |z| maks 2.97 → p42_invariant. Peraturan betul"]], [1.3, 4.6, 7.5], size=20)
        self.row(r[0])
        self.say("P41 membetulkan titik permulaan. Puncanya semakin jelas: ada lembah kecil yang sangat jarang dikunjungi.")
        self.row(r[1])
        self.say("P42 memeriksa peraturan sampler sendiri. 184 ujian, semuanya munasabah. Jadi peraturannya betul, cuma pergerakannya terlalu perlahan.")
        self.row(r[2]); self.note("Peraturan betul menjamin destinasi yang betul. Ia tidak menjamin kita sampai cepat.", GOLD, y=-2.6)
        self.say("Kenapa perlahan? Untuk menukar satu cue, enam daun mesti berubah bersama. Jika spin berubah satu demi satu, ia terpaksa mendaki bukit tenaga.")
        self.head("P43: balikkan seluruh kumpulan serentak", "ISING_B_RESULTS.md P43 · theory (involusi cluster flip)", ["thrml", "lean"])
        g = VGroup(*[spin(1, .3).move_to([-3.4 + 1.25 * math.cos(PI / 6 + i * PI / 3), .9 + 1.25 * math.sin(PI / 6 + i * PI / 3), 0]) for i in range(6)]); ed = VGroup(*[edge(g[i], g[j], LINE) for i in range(6) for j in range(i)])
        self.show(ed, g); self.show(T("satu demi satu: tenaga naik dahulu", 20, BAD, True).move_to([-3.4, -1, 0]))
        for i in (0, 1): self.play(Transform(g[i], spin(-1, .3).move_to(g[i])), run_time=.4)
        for i in (1, 0): self.play(Transform(g[i], spin(1, .3).move_to(g[i])), run_time=.35)
        self.say("P43 menambah langkah baharu: cluster flip. Enam daun dan spin pembantunya dibalikkan serentak, kemudian diterima atau ditolak mengikut peraturan Metropolis.")
        self.play(*[Transform(g[i], spin(-1, .3).move_to(g[i])) for i in range(6)], run_time=.7); self.show(T("semua serentak: terus ke lembah sebelah", 20, OK, True).move_to([-3.4, -1.5, 0]))
        b = self.bars([("sebelum, T1", 6.3, BAD), ("sebelum, T2", 5.2, BAD), ("sebelum, T3", 3.4, BAD), ("selepas, T1–T3", .25, OK)], 8, x=2.6, y=2.0, h=.42, gap=.28, w=3.2, labw=2.6, fmt="{:.2f}", size=18)
        self.show(T("|purata z|, makin kecil makin baik", 17, DIM).move_to([3.6, -1, 0])); self.grow(*b)
        self.say("Purata z turun daripada 6.3, 5.2 dan 3.4 kepada paling besar 0.25. Lean mengesahkan langkah balik itu memulangkan keadaan asal bila dibuat dua kali, satu syarat penting untuk kaedah ini.")
        self.say("P44 kemudian menguji 1,152 posterior sepanjang lapan update. Semuanya converge, dan verdictnya lulus.")
        self.note("P44: 1,152/1,152 converge · |z| maks 3.58 · τ ≤ 2.8 → p44_pass.   P45: errata dan peraturan fail-closed.", OK, y=-2.6)


class S0703(Doc):
    chap = "Bab 7 · G4-0"

    def construct(self):
        self.head("P46–P49: bersedia untuk run panjang", "ISING_B_RESULTS.md P46–P49 · P48_CRITIC.md", "thrml")
        self.say("Untuk latihan yang lebih panjang, kami perlukan kelajuan dan peraturan yang lebih ketat.")
        r = self.table(["Run", "Perubahan", "Hasil"], [["P46", "Bajet sampling dikurangkan (M3)", "z 3.66 lawan had 3.84: lulus nipis"], ["P47", "Simpan program yang telah dikompil", "9.9 kali lebih laju, 116 fixture sama bit demi bit"],
                        ["P48 a–c", "Percubaan 100 update", "Ralat 0/0 pada posterior ekstrem → p48_invalid"], ["P49", "Cuba platform cloud Extropic (L4)", "Tidak dapat berjalan kerana isu platform"]], [1.7, 5.2, 6.5], size=20)
        self.row(r[0]); self.row(r[1])
        self.say("P47 menjadikan run 9.9 kali lebih laju tanpa mengubah satu bit pun. Tetapi P48 gagal. Bila satu keadaan langsung tidak muncul dalam sampel, anggaran ralatnya menjadi sifar, dan pembahagian rosak.")
        self.row(r[2]); self.row(r[3])
        self.say("Satu pengajaran statistik datang daripada sini. Tidak nampak bukan bermaksud mustahil. Kalau peluang satu kejadian sangat kecil, sampel kosong memang dijangka.")
        self.note("P50–P50c: had atas Clopper–Pearson, status 'unresolved', dan peraturan fail-closed dibekukan sebelum run", GOLD, y=-2.3)
        self.say("P50 menulis semula peraturan. Setiap bacaan mesti lulus, atau ditanda unresolved secara terbuka. Kalau ada yang rosak, keseluruhan run gagal.")
        self.head("G4-0: 900 update tanpa tersasar", "G4_0_RUN2_RESULT.md · 6 Disember 2026", ["thrml", "classical"])
        self.say("Run pertama G4-0 dibatalkan kerana isu operasi. Run kedua selesai pada 6 Disember 2026: 300 update bagi setiap tiga seed, jumlahnya 900.")
        b = VGroup(*[VGroup(T(f"seed {s}", 20), Rectangle(width=8, height=.4, color=LINE), Rectangle(width=8, height=.4, stroke_width=0, fill_color=SIM, fill_opacity=.9), T("300/300", 20, INK, True)) for s in (17, 29, 43)])
        for i, x in enumerate(b):
            y = 2.1 - i * .65; x[0].move_to([-5.4, y, 0]); x[1].move_to([0, y, 0]); x[2].move_to([0, y, 0]); x[3].move_to([5, y, 0])
        self.play(*[FadeIn(x[:2]) for x in b], run_time=.4); self.play(*[GrowFromEdge(x[2], LEFT) for x in b], run_time=2); self.play(*[FadeIn(x[3]) for x in b], run_time=.3)
        self.say("Daripada 43,200 bacaan, 43,151 diuji. 36 tidak dapat dirungkai mengikut reka bentuk, dan 13 lagi turut unresolved. Verdict: lulus.")
        st = VGroup(*[VGroup(T(a, 34, c, True), T(d, 18, DIM)).arrange(DOWN, buff=.12) for a, d, c in [("43,151", "bacaan diuji", OK), ("36 + 13", "unresolved, dilaporkan", GOLD), ("3.14", "τ maksimum", SIM), ("g4_0_pass", "verdict beku", OK)]]).arrange(RIGHT, buff=1).move_to([0, -.9, 0]); self.show(*st, lag=.25, rt=1.4)
        self.say("Maksudnya, dalam simulator, latihan berasaskan sampel mengikuti kembar yang tepat. Ujian ini lemah untuk kesan yang sangat kecil. Dan ia tidak mengatakan apa-apa tentang makna perkataan atau chip sebenar.")
        self.note("Skop: kesetiaan trajektori dalam simulator. Tiada dakwaan semantik, tiada dakwaan chip. G4-1 ditahan.", SIM, y=-2.5)
