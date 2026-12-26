"""Energy along one path of single spin flips from valley 1 to valley 2, for two sentences. bank, plant, rock are successes and spring a failure, chosen after seeing the table; all 12 words are in the note."""
import sys; sys.argv = ["real.py", "none"]; from pathlib import Path
src = (Path(__file__).parent / "real.py").read_text(encoding="utf8").split("both = lambda")[0]; exec(src.replace("__file__", repr(str(Path(__file__).parent / "real.py"))))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; plt.rcParams["font.family"] = "Segoe UI"
E = table("reads", 1.25, 0); h = np.load(RUN / "real_s0.npz")["h"]; lab = P.clusters(0); K = 1.25; mE = E.mean(0); rn = np.linalg.norm(E[P.fit] - mE, axis=1).mean(); Gt = pool(E, P.ctx); mu = Gt.mean(0); cs = n(P.cm(Gt, lab) - mu) * rn; gx = 2 * (n(pool(E, CT) - mu) * rn).astype(np.float32); sg = np.sign(h + 1e-9); at = np.arctanh(sg * (1 - 1e-6)); dep = np.stack([[ev(h[:, j], at[:, k], K) for k in (0, 1)] for j in (0, 1)]); b = np.zeros((2, 12))
for _ in range(80): q = lse(dep + b[:, None]); b -= .5 * (q - q.mean(0))
lc = np.stack([ev(cs[who, k], gx, K) for k in (0, 1)]); lp = lc - lse(lc) + b[:, who]; T = n(E); fig, ax = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
for a, w in zip(ax.ravel(), ("bank", "plant", "rock", "spring")):
    i = WD.index(w); s = sg[i]; df = np.flatnonzero(s[0] != s[1]); o = df[np.argsort(abs(h[i, 0, df]) - abs(h[i, 1, df]))]; t = np.repeat(s[0][None], len(o) + 1, 0)
    for z, q in enumerate(o): t[z + 1:, q] = s[1][q]
    x = np.arctanh(t * (1 - 1e-6)); Lk = np.stack([ev(np.repeat(h[i, j][None], len(t), 0), x, K) for j in (0, 1)]); nn = []
    for k in (0, 1): S = T @ n(s[k]); S[~ok] = -9; S[wi[i]] = -9; nn.append(", ".join(str(words[z]) for z in np.argsort(-S)[:4]))
    lo = 0
    for k, c in ((0, "#1769C2"), (1, "#D95F02")): e = -lse(Lk + lp[:, 2 * i + k][:, None]); m = e.argmin(); a.plot(e, color=c, lw=2.5, marker="o", ms=3.5, label=PR[w][k]["sentence"]); a.plot(m, e[m], "*", ms=20, color=c, mec="k"); lo = min(lo, e.min())
    a.set_title(f"{w}" + ("  (gagal: kedua-dua ayat memilih lembah yang sama)" if w == "spring" else ""), fontsize=14); a.set_xticks([0, len(o)], [f"LEMBAH 1\n{nn[0]}", f"LEMBAH 2\n{nn[1]}"]); [z.set_ha(q) for z, q in zip(a.get_xticklabels(), ("left", "right"))]; a.set_ylabel("tenaga E (rendah = lebih sesuai)"); a.grid(alpha=.25); a.legend(fontsize=9.5, loc="upper center"); y0, y1 = a.get_ylim(); a.set_ylim(y0, y1 + .3 * (y1 - y0)); print(w, len(o), nn)
fig.suptitle("Satu perkataan, dua ayat: ayat menentukan lembah mana lebih dalam (tanda bintang)\nPaksi x: spin yang berbeza dibalikkan satu demi satu, sepanjang satu laluan. Field dilatih oleh sampel THRML (seed 0), tenaga dikira dengan formula tepat; simulator, bukan chip", fontsize=12.5); fig.savefig(H / "landscape_two_sentences.png", dpi=80)
