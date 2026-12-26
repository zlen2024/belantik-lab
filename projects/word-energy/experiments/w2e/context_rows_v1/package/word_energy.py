"""Word energy landscapes from an Ising model (NumPy only). One word = a field on 48 spins; words that earned it have two valleys and the sentence picks one.
  python word_energy.py                                   self-check: file hash, reference values, fixed examples
  python word_energy.py bank "they sat by the river"      valley, energies and nearest words
Energies use the exact formula of the simulated spin chain (lower = more compatible, dimensionless). This is not a chip measurement. Limits: README.md."""
import hashlib, re, sys; from pathlib import Path; import numpy as np
FILE = Path(__file__).with_name("word_energy_v1.npz"); LSB = 2. ** -13; K = 1.25; J = 1.
unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
def _logz(u):                                                                    # open chain of 16 hub spins
    W = np.exp(K * (np.array([[1., -1.], [-1., 1.]]) - 1)); s = lambda x: np.stack([np.zeros_like(x), x], -1); o = s(u[..., 0])
    for b in range(1, u.shape[-1]): m = o.max(-1, keepdims=True); o = m + np.log(np.exp(o - m) @ W) + s(u[..., b])
    return np.logaddexp(o[..., 0], o[..., 1])
class WordEnergy:
    def __init__(s, file=FILE):
        z = np.load(file); s.words = z["words"]; s.ix = {w: i for i, w in enumerate(s.words.tolist())}; s.E = z["table"] * LSB; s.ok, s.idf, s.f = z["known"], z["idf"], float(z["hub_field"]); s.mean = s.E.mean(0); s.T = unit(s.E - s.mean)
        s.two = {int(w): i for i, w in enumerate(z["two_words"])}; s.rows, s.ctx, s.mu = z["two_rows"] * LSB, z["context_rows"], z["context_mean"]; s.group = z["two_group"]; s.z0 = _logz(np.zeros(16) + s.f)
    def sentence(s, word, text): return [s.ix[w] for w in re.findall(r"[a-z]+", text.lower()) if w != word and s.ix.get(w, 0) >= 100 and s.ok[s.ix[w]]]
    def valley(s, word, text):
        """(k, scores): valley 0 or 1 for this sentence; None if the word has one landscape or no context word is known"""
        i = s.two.get(s.ix[word]); c = s.sentence(word, text)
        if i is None or not c: return None, None
        q = s.idf[c]; g = unit((q[:, None] * s.E[c]).sum(0) / q.sum() - s.mu[s.group[i]]); t = lambda x: np.tanh(unit(x) * .8 * 48 ** .5); a = (t(s.ctx[i]) * t(g)).sum(1); return int(a[1] > a[0]), a
    def fields(s, word, text=""): k, _ = s.valley(word, text); return s.E[s.ix[word]] if k is None else s.rows[s.two[s.ix[word]], k]
    def energy(s, h, t):
        """energy of field vector(s) t in the landscape of fields h; both (..., 48)"""
        u = np.log1p(np.tanh(J) * np.tanh(h) * np.tanh(t)); return s.z0 - _logz(u.reshape(*u.shape[:-1], 16, 3).sum(-1) + s.f)
    def nearest(s, word, text="", n=8):
        """lowest-energy known words"""
        h = s.fields(word, text); h = unit(h - (s.mean if s.valley(word, text)[0] is None else 0)) * .8 * 48 ** .5; e = s.energy(h, s.T * .8 * 48 ** .5); e[~s.ok] = 9; e[:100] = 9; e[s.ix[word]] = 9; o = np.argsort(e)[:n]; return [(str(s.words[j]), round(float(e[j]), 2)) for j in o]
def show(m, word, text):
    if word not in m.ix or not m.ok[m.ix[word]]: print(f"{word}: not in the 5,000-word table"); return
    k, a = m.valley(word, text); print(f"{word} | {text or '(no sentence)'}\n  {'one landscape' if k is None else f'valley {k + 1} (match {a[0]:.2f} / {a[1]:.2f})'}: " + ", ".join(f"{w} {e}" for w, e in m.nearest(word, text)))
if __name__ == "__main__":
    m = WordEnergy()
    if len(sys.argv) > 1: show(m, sys.argv[1].lower(), " ".join(sys.argv[2:])); sys.exit()
    h = hashlib.sha256(FILE.read_bytes()).hexdigest(); print("sha256", h, "words", int(m.ok.sum()), "with two valleys", len(m.two)); z = np.load(FILE); e = m.energy(m.E[z["check_i"]], m.E[z["check_j"]]); assert np.abs(e - z["check_e"]).max() < 1e-3, "energy differs from the training code"; print("energies match the training code")
    want = Path(__file__).with_name("SHA256").read_text().split()[0]; assert h == want, "file hash differs"; print("hash matches")
    for w, t in (("bank", "the bank raised interest on the loan"), ("bank", "they sat on the bank of the river"), ("rock", "the rock band released an album"), ("rock", "volcanic rock and stone"), ("spring", "flowers grow in spring after winter"), ("spring", "water from the hot spring flows")): show(m, w, t)
