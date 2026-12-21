from kit import *


def star(cx, cy, r=1.15, rs=.24):
    """Satu cue: 6 daun yang saling bersambung (K6)."""
    lv = VGroup(*[spin(1 if i % 2 else -1, rs).move_to([cx + r * math.cos(PI / 6 + i * PI / 3), cy + r * math.sin(PI / 6 + i * PI / 3), 0]) for i in range(6)])
    inn = VGroup(*[edge(lv[i], lv[j], LINE, 1.6) for i in range(6) for j in range(i)])
    return lv, inn


class S0201(Doc):
    chap = "Bab 2 · Dari landscape ke Ising"

    def construct(self):
        self.head("Ising: tenaga daripada suis kecil", "report/GLOSSARY.md", "classical")
        self.say("Untuk membina lembah yang boleh dikira, kami guna model Ising. Bahan asasnya spin, iaitu suis yang hanya ada dua keadaan: tambah satu atau tolak satu.")
        a, b = spin(1, .5).move_to([-2, 1.2, 0]), spin(-1, .5).move_to([2, 1.2, 0])
        self.show(a, b, lag=.3); self.show(T("+1", 26, UP_C, True).next_to(a, DOWN), T("−1", 26, DN_C, True).next_to(b, DOWN))
        self.say("Bias menarik satu spin ke satu arah. Coupling menghubungkan dua spin. Coupling positif suka kedua-duanya sama. Coupling negatif suka mereka berlawanan.")
        j = Line(a.get_right(), b.get_left(), color=GOLD, stroke_width=6); self.play(Create(j), FadeIn(T("coupling J", 22, GOLD, True).move_to([0, 1.55, 0])))
        ar = Arrow([-3.6, 1.2, 0], [-2.6, 1.2, 0], color=CLS, buff=0); self.play(GrowArrow(ar), FadeIn(T("bias b", 22, CLS, True).next_to(ar, UP, buff=.1)))
        f = M(r"E(s)=-\sum_i b_i s_i-\sum_{i<j}J_{ij}s_is_j", 42).move_to([0, -.9, 0]); self.play(Write(f), run_time=.9)
        self.say("Daripada tenaga, kita dapat kebarangkalian. Ini hukum Boltzmann. Tenaga rendah lebih kerap dilawati, tetapi tenaga tinggi masih boleh berlaku.")
        g = M(r"p(s)=\frac{e^{-E(s)}}{Z},\qquad Z=\sum_{s'}e^{-E(s')}", 42).move_to([0, -2.2, 0]); self.play(Write(g), run_time=.9)
        self.say("Z dipanggil partition function. Ia jumlah semua kemungkinan, supaya kebarangkalian berjumlah satu. Ingat Z ini, sebab ia akan muncul sampai hujung cerita.")
        self.play(Indicate(g[0][10:], color=GOLD), run_time=1)
        self.say("Enam spin memberi 2 kuasa 6, iaitu 64 keadaan. Itu 64 konfigurasi untuk satu perkataan. Bukan 64 perkataan, dan bukan 64 makna.")
        self.head("Enam spin = 64 konfigurasi", "report/GLOSSARY.md", "illus")
        rng = np.random.default_rng(5); s = np.array([[1 if (i >> k) & 1 else -1 for k in range(6)] for i in range(64)])
        J = np.triu(rng.normal(0, .42, (6, 6)), 1); E = -(s @ J * s).sum(1) - s @ rng.normal(0, .25, 6); p = np.exp(-E); p /= p.sum()
        sp = VGroup(*[spin(1, .3) for _ in range(6)]).arrange(RIGHT, buff=.4).move_to([0, 2.2, 0]); self.show(sp)
        ba = VGroup(*[Rectangle(width=.15, height=max(.02, 2.8 * q / p.max()), stroke_width=0, fill_color=CLS, fill_opacity=.9).move_to([-6 + .19 * i, -2.5, 0], aligned_edge=DOWN) for i, q in enumerate(p)])
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in ba], lag_ratio=.01), run_time=1.2)
        self.show(T("kebarangkalian setiap konfigurasi (contoh)", 18, DIM).move_to([0, -2.85, 0]))
        for i in np.argsort(-p)[:3]:
            self.play(*[Transform(sp[k], spin(s[i, k], .3).move_to(sp[k])) for k in range(6)], ba[int(i)].animate.set_fill(GOLD), run_time=.45)
        self.say("Sebelum jalur utama, ada beberapa eksperimen awal. Text8 mengajar kami yang model vector biasa masih lebih kuat.")
        self.head("Eksperimen awal, November 2026", "TEXT8_LEXICAL_DEVELOPMENT_RESULTS.md · THRML_*_RESULTS.md · LEARNABLE_W_*", ["classical", "thrml"])
        r = self.table(["Run", "Soalan", "Hasil", "Pengajaran"], [
            ["Text8 lexical", "Ising lawan vector, 3 seed", "AUC Ising .640 · SGNS .690 · frequency .660", "Ada signal, tetapi baseline lebih kuat"],
            ["THRML 4-spin parity", "Adakah sampling ikut enumeration?", "109/120 observable lulus", "Kejadian jarang susah diukur"],
            ["THRML learned pair", "Tambah sampel 2000 → 8000", "gagal 9/30 → lulus 30/30", "Bajet sampel penting"],
            ["Learnable W", "Bolehkah kekuatan coupling dilatih?", "λ 0.8 → ~1.34 · loss ~1.08 → ~1.04", "Optimizer mahu coupling kuat"]], [2.7, 3.7, 4.1, 3.0])
        self.row(r[0])
        self.say("THRML ialah simulator daripada Extropic untuk spin seperti ini. Ujian empat spin menunjukkan kejadian yang jarang memang susah diukur melalui sampel.")
        self.row(r[1]); self.row(r[2])
        self.say("Dan bila kekuatan coupling dibenarkan belajar, optimizer sendiri menaikkannya. Petunjuk itu akan kembali sebentar lagi.")
        self.row(r[3])


class S0202(Doc):
    chap = "Bab 2 · Pintu awal P1–P9"

    def construct(self):
        self.head("Pintu pertama: buktikan dahulu pada data buatan", "SENSE_GATE_STAGE1_RESULTS.md", "classical")
        self.say("Kami letak satu peraturan. Sebelum menyentuh teks sebenar, model mesti membuktikan ia boleh memisahkan makna pada data synthetic, iaitu data buatan yang jawapannya kami tahu.")
        st = VGroup(word("synthetic", CLS), word("teks WikiText", GOLD), word("ujian tertutup", NON)).arrange(RIGHT, buff=1.4).move_to([0, 1.6, 0])
        ars = VGroup(*[Arrow(st[i].get_right(), st[i + 1].get_left(), buff=.1, color=DIM) for i in range(2)])
        gates = VGroup(*[pill("gate", OK, 14, OK).next_to(a, UP, buff=.05) for a in ars])
        self.show(st[0]); self.play(GrowArrow(ars[0]), FadeIn(gates[0]), FadeIn(st[1])); self.play(GrowArrow(ars[1]), FadeIn(gates[1]), FadeIn(st[2]))
        self.say("Setiap percubaan dinamakan P, singkatan kepada pindaan protokol. Kriteria lulus dibekukan sebelum run. Kami ulang dengan tiga seed, iaitu tiga titik mula rawak, supaya nasib tidak menipu.")
        sd = VGroup(*[VGroup(Circle(.45, color=GOLD).set_fill(PANEL, 1), T(str(s), 24, GOLD, True)) for s in (17, 29, 43)]).arrange(RIGHT, buff=.8).move_to([0, -.6, 0])
        self.show(*sd, lag=.3, rt=1); self.show(T("tiga seed yang sama dipakai hampir sepanjang projek", 20, DIM).move_to([0, -1.5, 0]))
        self.say("Run pertama, P1 hingga P3, gagal sepenuhnya. Critic, iaitu pengkritik bebas, mendapati objective kami sendiri memberi ganjaran kepada jawapan yang tidak nampak makna.")
        self.head("P1–P5: coupling mesti kuat sejak awal", "SENSE_GATE_STAGE1_RESULTS.md", "classical")
        r = self.table(["Run", "Apa yang diubah", "Hasil (daripada 3 seed)", "Makna"], [
            ["P1–P3 · v1", "600 update, topik eksklusif", "0/3 untuk semua arm", "Objective memilih penyelesaian buta-sense"],
            ["v2", "Topik dikongsi, 8 target", "D lulus 1/3 sahaja", "Reka bentuk sah, latihan belum cukup"],
            ["P4 · v2x6k", "Latih 10 kali lebih lama", "C 0/3 · D 1/3", "Loss rendah tidak menjamin sense"],
            ["P5 · histeresis λ", "λ awal 0.8 → 5.5", "C 3/3 · D 3/3, juga pada synthetic test", "Coupling kuat sejak awal elak basin buta-sense"]],
            [2.5, 3.6, 3.6, 3.8])
        self.row(r[0])
        self.say("Topik diubah, latihan dipanjangkan sepuluh kali ganda dalam P4. Masih tidak stabil. Ada model yang loss-nya lebih baik daripada jawapan yang betul, walaupun ia hampir tidak memisahkan makna.")
        self.row(r[1]); self.row(r[2])
        self.say("P5 mengubah satu perkara sahaja: kekuatan coupling bermula tinggi. Keputusannya enam daripada enam lulus, termasuk pada ujian synthetic yang dibuka sekali sahaja.")
        self.row(r[3])
        self.say("Pengajarannya, laluan latihan penting. Kalau coupling lemah pada awal, model terkunci dalam lembah yang salah.")
        self.play(Indicate(r[3], color=OK, scale_factor=1.02), run_time=1)
        self.say("Kemudian teks sebenar. Semuanya jadi lebih susah.")
        self.head("P6–P9: teks sebenar dan model rujukan", "SENSE_GATE_STAGE1_RESULTS.md · DUF_RESULTS.md · SENSE_B_RESULTS.md", "classical")
        r = self.table(["Run", "Apa yang diubah", "Hasil", "Makna"], [
            ["P6 · Stage 2", "Latih pada WikiText", "0/3 dan 0/3 · S .001–.046, gate .10", "Satu code memegang dua peranan"],
            ["P7 · D-u", "Asingkan code center dan cue", "0/3 · S .064 / .100 / .088", "Lebih dekat, tetapi masih gagal"],
            ["P8 · Du-f", "Prior penuh untuk frequency", "A1 lulus · AUC .515 lawan K-means .594", "Masalah frequency selesai, sense belum"],
            ["P9 · B2", "Mixture klasik dua sense", "R3 lulus 3/3 · AUC .81–.83", "Jadi model rujukan klasik"]], [2.3, 3.9, 4.0, 3.3])
        self.row(r[0])
        self.say("P6 gagal pada WikiText. P7 mengasingkan peranan perkataan di tengah dan perkataan konteks. P8 pula membetulkan kesan perkataan yang terlalu kerap muncul.")
        self.row(r[1]); self.row(r[2])
        self.say("P9 membina B2, model klasik dengan dua komponen makna bagi setiap perkataan. Ia lulus ujian synthetic, jadi kami guna B2 sebagai rujukan. Sekarang soalannya: bolehkah versi Ising buat perkara yang sama?")
        self.row(r[3])


class S0203(Doc):
    chap = "Bab 2 · Anatomi IB2"

    def construct(self):
        self.head("IB2: suis makna di dalam perkataan", "word_energy/ising_selector_b.py · ISING_B_RESULTS.md R1–R2", "illus")
        self.say("Model itu kami panggil IB2. Di tengahnya ada satu spin tersembunyi bernama selector. Anggap ia suis makna.")
        h = spin(1, .5).move_to([0, .6, 0]); self.show(h); lb = T("selector h", 22, GOLD, True).move_to([0, 1.45, 0]); self.show(lb)
        self.say("Setiap perkataan konteks, atau cue, diwakili oleh enam spin kecil yang kami panggil daun. Enam daun itu saling bersambung, dan suis menyentuh semuanya.")
        lv, inn = star(-4.2, .6); lv2, inn2 = star(4.2, .6)
        e = VGroup(*[Line(h.get_center(), x.get_center(), color=GOLD, stroke_width=1.8, z_index=-2) for x in [*lv, *lv2]])
        self.play(FadeIn(lv), FadeIn(lv2), Create(inn), Create(inn2), run_time=.9); self.play(Create(e), run_time=.8)
        self.say("Dua cue memberi satu tambah dua belas, iaitu 13 spin. Daripada tenaga graf ini, kita boleh kira peluang suis berada di atas atau di bawah.")
        self.show(T("cue 1 · 6 daun", 20, DIM).move_to([-4.2, -1.1, 0]), T("cue 2 · 6 daun", 20, DIM).move_to([4.2, -1.1, 0]))
        f = M(r"P(h=+1\mid \mathrm{cue})=\frac{e^{f_+}}{e^{f_+}+e^{f_-}}", 38).move_to([0, -2.3, 0]); self.play(Write(f))
        self.say("Contohnya perkataan bank. Kalau konteks ada river, suis condong ke satu arah. Kalau konteks ada money, suis condong ke arah lain.")
        a = T("river", 28, CLS, True).move_to([-4.2, 2.4, 0]); self.play(FadeIn(a), FadeOut(f), Transform(h, spin(1, .5).move_to(h)), run_time=.6)
        fr = Rectangle(width=4, height=.4, color=LINE).move_to([0, -2.3, 0])
        fl = Rectangle(width=3.3, height=.4, stroke_width=0, fill_color=UP_C, fill_opacity=.9).move_to(fr).align_to(fr, LEFT)
        self.show(fr, fl, T("kebarangkalian sense (ilustrasi)", 18, DIM).move_to([0, -2.85, 0]))
        b = T("money", 28, OK, True).move_to([-4.2, 2.4, 0]); self.wait(1.2)
        self.play(FadeOut(a), FadeIn(b), Transform(h, spin(-1, .5).move_to(h)), Transform(fl, Rectangle(width=.7, height=.4, stroke_width=0, fill_color=UP_C, fill_opacity=.9).move_to(fr).align_to(fr, LEFT)), run_time=.8)
        self.say("Tiga parameter mengawal kelakuan ini. a ialah tarikan biasa cue. Kappa ialah kekuatan pengaruh suis. Pi ialah kecenderungan suis sebelum melihat konteks.")
        self.head("Tiga tombol yang dilatih", "SENSE_MECHANISM_GATE_PROTOCOL.md P10", "classical")
        k = VGroup(*[VGroup(box(3.9, 2.6, c), M(s, 64, c), P(d, 3.4, 20, align=ORIGIN)) for s, d, c in
                     [("a", "tarikan biasa cue, tanpa melihat suis", CLS), (r"\kappa", "berapa kuat suis mengubah cue", GOLD), (r"\pi", "kecenderungan suis sebelum ada konteks", DN_C)]])
        for g in k:
            g[1].move_to(g[0].get_center() + UP * .55); g[2].move_to(g[0].get_center() + DOWN * .6)
        k.arrange(RIGHT, buff=.4).move_to([0, 1.1, 0])
        self.show(*k, lag=.5, rt=1.8)
        self.say("Cara menilai suis ini ialah AUC. 0.5 bermaksud meneka rawak. 1.0 bermaksud dua makna dipisahkan dengan sempurna. Label jawapan hanya dibuka semasa penilaian.")
        ln = NumberLine([.5, 1, .1], length=9, color=DIM, include_numbers=False).move_to([0, -1.6, 0])
        self.play(Create(ln), FadeIn(T("0.5 rawak", 20, BAD, True).next_to(ln.n2p(.5), DOWN)), FadeIn(T("1.0 sempurna", 20, OK, True).next_to(ln.n2p(1), DOWN)))
        self.say("Di sini juga Lean masuk. Lean ialah program komputer yang menyemak bukti matematik. Ia mengesahkan formula suis kami betul. Tetapi formula betul belum bermaksud model boleh belajar.")
        self.note("[Lean] star_marginal, star_posterior: formula suis sah.   [Ukur] Pembelajaran diuji berasingan.", OK)
