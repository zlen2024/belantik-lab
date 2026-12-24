from kit import *
from b04 import v1net


class S13(Doc):
    def construct(self):
        self.say("Jadi, adakah ini bukti bahawa chip lebih baik? Belum. Mari asingkan apa yang sudah disahkan dan apa yang belum.")
        self.title("Apa yang sudah disahkan?"); X = (-4.5, 0, 4.5); H = [T(s, 30, c, True).move_to([x, 2.4, 0]) for s, c, x in zip(("Matematik", "Simulator", "Chip Z1"), (BLUE_, PUR, DIM), X)]; F = [RoundedRectangle(width=4.1, height=4.6, corner_radius=.2, color=c, stroke_width=3).move_to([x, .5, 0]) for c, x in zip((BLUE_, PUR, LINE), X)]; self.show(*F, *H, rt=1.5, lag=.1)
        def put(x, *s): self.show(*[T(t, 23, c, b).move_to([x, 1.4 - .62 * i, 0]) for i, (t, c, b) in enumerate(s)], rt=self.left(.55, 4), lag=.5)
        self.say("Pertama, matematik. Skor dikira secara tepat dan disemak pada contoh kecil. Beberapa identiti dibuktikan dengan Lean, iaitu program yang memeriksa bukti.")
        put(X[0], ("kiraan tepat", INK, False), ("semakan contoh kecil", INK, False), ("bukti Lean", INK, False), ("disahkan", GRN, True))
        self.say("Kedua, simulator. Untuk v3, kami anggar overlap bank dan money melalui sampling THRML, dan hasilnya sepadan dengan kiraan tepat dalam ralat sampling. Tetapi itu satu pasangan sahaja, dan v4 belum diuji begitu.")
        put(X[1], ("v3, bank–money:", INK, False), ("tepat −.0066", INK, False), ("sampel −.0049 ± .0031", INK, False), ("satu pasangan sahaja", GOLD_, True)); self.src("v3: W2E_QWEN_DISTILL_RESULT.md · log overlap, ± ialah ralat piawai")
        self.say("Ketiga, chip sebenar. Belum diuji. Ketepatan field, gangguan daripada spin jiran, dan kos membaca hasil, semuanya masih soalan terbuka.")
        put(X[2], ("ketepatan field?", INK, False), ("gangguan jiran?", INK, False), ("kos bacaan?", INK, False), ("belum diuji", RED_, True))
        self.say("Ada satu lagi hakikat. Spin yang bebas sepenuhnya memang mudah dikira oleh komputer biasa, dan cosine biasa memberi skor yang hampir sama. Setakat ini, spin boleh membawa makna, tetapi belum memberi kelebihan.")
        self.wipe(); b = self.bars([("v4 asal, spin", 44.6, GRN), ("cosine biasa", 44.2, DIM)], 60, x=-1.6, y=1.3, w=6, fmt="{:.1f}", size=28); self.grow(*b, rt=1.5); self.wait(self.left(.5, 5)); self.show(T("Membawa makna: ya.   Kelebihan: belum.", 32, INK, True).move_to([0, -1.3, 0])); self.src("Purata 3 set akhir, 100 × Spearman · W2E_V4_FINAL_RESULT.md")
        self.say("Jangkaan kami, kelebihan chip lebih mungkin muncul bila banyak spin saling bersambung, sehingga kiraan tepat menjadi terlalu mahal. Dan itu membawa kita balik kepada soalan IB2.")
        self.wipe(); rng = np.random.default_rng(8); P = [np.array([x * 1.1 + rng.uniform(-.2, .2), y * 1.05 + rng.uniform(-.2, .2), 0]) for x in range(-4, 5) for y in range(-2, 3)]; N = VGroup(*[dot(rng.choice([-1, 1]), .17).move_to(p) for p in P]); self.play(FadeIn(N), run_time=.6); E = VGroup(*[ln(P[i], P[j], LINE, 2) for i in range(45) for j in range(i) if .5 < np.linalg.norm(P[i] - P[j]) < 1.75 and rng.random() < .55]); self.play(LaggedStart(*[Create(e) for e in E], lag_ratio=.02), run_time=self.left(.6, 5)); self.src("jangkaan, belum diuji")


class S14(Doc):
    def construct(self):
        self.say("Lihat semula perjalanan ini sebagai satu rangkaian yang berubah bentuk.")
        self.title("Dari IB2 ke v4"); g = group6(1.6, .28, seed=3); K = VGroup(*[ln(g[1][i], g[1][j], RED_, 2) for i in range(6) for j in range(i)]); self.play(FadeIn(g), Create(K), run_time=1.2)
        self.say("IB2: satu selector dengan banyak sambungan, dan ia perlukan spin pembantu untuk muat pada grid. v1: 21 kumpulan kecil tanpa segi tiga.")
        l = T("IB2", 36, PUR, True).move_to([0, -2.7, 0]); self.show(l, rt=.4); self.wait(self.left(.5, 6)); n = v1net().move_to([0, .3, 0]); l2 = T("v1", 36, BLUE_, True).move_to(l); self.play(FadeOut(K), ReplacementTransform(g, n), FadeOut(l), FadeIn(l2), run_time=1.6)
        self.say("v2, v3 dan v4: 900 spin bebas pada grid yang sama. Yang berubah ialah sumber pengetahuannya. Korpus dan kamus, kemudian guru Qwen, kemudian gabungan.")
        f = fmap(DATA["words"]["music"], 4.6).move_to([-3, .1, 0]); self.play(FadeOut(n, l2), FadeIn(f), run_time=1.2); L = [T(s, 29, c, True).move_to([.3, y, 0], aligned_edge=LEFT) for s, c, y in (("v2 : korpus + kamus", "#5A93D6", 1.3), ("v3 : guru Qwen", BLUE_, .2), ("v4 : gabungan + Google News", GRN, -.9))]; self.show(*L, rt=self.left(.75, 7), lag=.7); self.src("Peta: field sebenar v4 untuk music")
        self.say("Pelajaran terbesar kami: struktur yang cantik belum tentu membantu. Ukur dahulu, kemudian baru percaya.")
        self.wipe(); self.src(""); self.play(Write(T("Ukur dahulu, kemudian percaya.", 46, INK, True)), run_time=1.6)
        self.say("Langkah seterusnya, pulangkan sambungan sedikit demi sedikit, dan cari di mana ia benar-benar menambah makna. Selepas itu, barulah chip.")
        self.wipe(); Z = VGroup(*[dot((-1) ** (i // 3), .17) for i in range(40)]).arrange_in_grid(5, 8, buff=.6); self.play(FadeIn(Z), run_time=.5); E = VGroup(*[ln(Z[a], Z[b], PUR, 4) for a, b in ((9, 10), (10, 18), (18, 19), (20, 28), (28, 29), (13, 21), (21, 22), (26, 34), (34, 35), (3, 4), (4, 12))]); self.play(LaggedStart(*[Create(e) for e in E], lag_ratio=.4), run_time=self.left(.75, 7))
        self.say("Model v1 hingga v4 ada di Hugging Face, bersama nombor dan had setiap satu. Dan kalau anda baru bermula, ingat satu perkara: makna pun boleh disimpan dalam syiling yang berat sebelah.")
        self.wipe(); f = fmap(DATA["words"]["music"], 4).move_to([0, .5, 0]); self.play(FadeIn(f), FadeIn(wd("music", BLUE_, 36).move_to([0, 2.9, 0]))); self.show(T("huggingface.co/nel020513", 30, INK, True).move_to([0, -2.4, 0]))
