"""Data for the energy-landscape page: the published HF model (seed 0), a 2-D word map, and check values."""
import sys, json, base64; from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent / "hf_release/word2energy"))
import numpy as np; from w2e import Word2Energy
m = Word2Energy(); K, f, tJ = m.cfg["K"], m.cfg["offset"], np.tanh(m.cfg["J"])
def logZ(u):  # chain of hubs: sum_y exp(K sum y y') prod e^{u y=+1}; u (..., 16)
    a = np.zeros(u.shape[:-1]); b = u[..., 0]
    for i in range(1, u.shape[-1]): a, b = np.logaddexp(a + K, b - K), np.logaddexp(a - K, b + K) + u[..., i]
    return np.logaddexp(a, b)
def E(prod): x = np.log1p(tJ * prod); return logZ(np.full(x.shape[:-1] + (16,), f)) - logZ(x.reshape(*x.shape[:-1], 16, 3).sum(-1) + f)
def pattern(w, t): return E(np.tanh(m.h[m.id(w)]) * t)            # E_w(t), t = +-1 context spins
def word(w): return E(np.tanh(m.h[m.id(w)]) * np.tanh(m.g))        # energy of every context word: -log mean exp(-E_w)
if __name__ == "__main__":
    r = np.random.default_rng(0)                                    # check the identity by drawing patterns
    for a, b in (("music", "song"), ("war", "army"), ("music", "army")):
        t = np.where(r.random((400000, 48)) < (1 + np.tanh(m.g[m.id(b)])) / 2, 1, -1); print(a, b, "sampled %.4f formula %.4f" % (-np.log(np.exp(-pattern(a, t)).mean()), word(a)[m.id(b)]))
    A = E(np.tanh(m.h[:, None]) * np.tanh(m.g[None, ::10])).mean(0) if False else np.mean([word(w) for w in m.words[::25]], 0)
    for w in "music war river team king doctor car food".split():
        e = word(w); print(w, "range %.2f %.2f" % (e.min(), e.max()), "| raw", [m.words[i] for i in np.argsort(e)[:9]], "| minus average", [m.words[i] for i in np.argsort(e - A)[:9]])
    from sklearn.manifold import TSNE; import time; q = time.time()
    p = TSNE(metric="cosine", init="random", perplexity=30, random_state=0, max_iter=750, n_jobs=6).fit_transform(m.vectors.astype(np.float32)); print("tsne", time.time() - q); np.save(H / "map.npy", p)
    for w in "music war river team king".split():
        i = m.id(w); print(w, [m.words[j] for j in np.argsort(((p - p[i]) ** 2).sum(1))[1:9]])
