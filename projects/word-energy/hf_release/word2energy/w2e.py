"""Word2Energy: 5,000 word embeddings trained with samples of coupled spins. Needs only NumPy and safetensors.

python w2e.py nearest music          words with the most similar embedding
python w2e.py compare music song     cosine similarity
python w2e.py pair music song        P(real pair), exact, averaged over the 16 hubs (first word, then context)
python w2e.py sample music song      the same number from block Gibbs samples of the 271-spin graph (NumPy, not a chip)
python w2e.py landscape music        deepest valleys in the energy landscape of one word
python w2e.py verify                 check files, graph and equations
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file

HERE = Path(__file__).resolve().parent


class Word2Energy:
    def __init__(self, folder=HERE):
        folder = Path(folder)
        self.cfg = json.loads((folder / "config.json").read_text(encoding="utf8"))
        self.words = json.loads((folder / "vocab.json").read_text(encoding="utf8"))
        self.graph = json.loads((folder / "graph.json").read_text(encoding="utf8"))
        self.index = {w: i for i, w in enumerate(self.words)}
        t = load_file(folder / "model.safetensors")
        self.h, self.g = (t[k].astype(np.float64) * self.cfg["unit"] for k in ("word_fields", "context_fields"))
        v = self.h + self.g                       # reading used in the evaluation: sum, centred, unit length
        v = v - v.mean(0)
        self.vectors = v / np.linalg.norm(v, axis=1, keepdims=True)

    def id(self, word):
        if word.lower() not in self.index:
            raise KeyError(f"'{word}' is not among the {len(self.words)} words")
        return self.index[word.lower()]

    def __getitem__(self, word):
        return self.vectors[self.id(word)]

    def compare(self, a, b):
        return float(self[a] @ self[b])

    def nearest(self, word, k=10):
        s = self.vectors @ self[word]
        s[self.id(word)] = -np.inf
        return [(self.words[i], float(s[i])) for i in np.argsort(-s)[:k]]

    def evidence(self, word, context):
        """u_b: what each hub learns from its three dimensions, plus the common offset."""
        x = np.log1p(np.tanh(self.cfg["J"]) * np.tanh(self.h[self.id(word)]) * np.tanh(self.g[self.id(context)]))
        return x.reshape(-1, 3).sum(1) + self.cfg["offset"]

    def hub_probabilities(self, word, context):
        """Exact P(y_b = +1) for the open chain of hubs (forward-backward)."""
        u, K = self.evidence(word, context), self.cfg["K"]
        W, w = np.exp(K * np.array([[1., -1.], [-1., 1.]])), np.stack([np.ones_like(u), np.exp(u)], 1)
        f, b = [w[0] / w[0].sum()], [np.ones(2)]
        for i in range(1, len(u)):
            x = (f[-1] @ W) * w[i]; f.append(x / x.sum())
            x = W @ (w[-i] * b[-1]); b.append(x / x.sum())
        p = np.array(f) * np.array(b[::-1])
        return p[:, 1] / p.sum(1)

    def pair(self, word, context):
        return float(self.hub_probabilities(word, context).mean())

    def _log_partition(self, u):
        """log sum_y exp(K sum_b y_b y_b+1) prod_b exp(u_b)^[y_b = +1], over the open chain of hubs."""
        K, a, b = self.cfg["K"], np.zeros(u.shape[:-1]), u[..., 0]
        for i in range(1, u.shape[-1]): a, b = np.logaddexp(a + K, b - K), np.logaddexp(a - K, b + K) + u[..., i]
        return np.logaddexp(a, b)

    def _landscape(self, word, x):
        u = np.log1p(np.tanh(self.cfg["J"]) * np.tanh(self.h[self.id(word)]) * x)
        u = u.reshape(*u.shape[:-1], -1, 3).sum(-1) + self.cfg["offset"]
        return self._log_partition(np.full(u.shape[-1], self.cfg["offset"])) - self._log_partition(u)

    def energy(self, word, t):
        """The energy embedding: E_word(t) for context spins t in {-1,+1}, shape (..., 48).
        Uses only the 48 word fields and the fixed graph. 0 is the level where random patterns have average weight."""
        t = np.asarray(t, float); assert t.shape[-1] == 48 and np.all(np.abs(t) == 1), "t must hold 48 values of -1 or +1"
        return self._landscape(word, t)

    def ground_state(self, word):
        """The pattern of lowest energy: every spin follows the sign of its word field."""
        return np.where(self.h[self.id(word)] < 0, -1, 1)

    def landscape(self, word):
        """Energy of all 5,000 words inside the landscape of `word`: -log mean exp(-E_word(t)), t drawn from each word's context fields.
        Low means the model expects the two words near each other in text, not that they are synonyms."""
        return self._landscape(word, np.tanh(self.g))

    def sample(self, word, context, chains=256, warm=1500, sweeps=1500, seed=0):
        """Two-colour block Gibbs on the full pairwise graph. Returns the sampled P(y_b = +1) of every hub."""
        N = self.graph["nodes"]; at = {n["name"]: i for i, n in enumerate(N)}; J = np.zeros((len(N), len(N)))
        for e in self.graph["edges"]: J[at[e["u"]], at[e["v"]]] = J[at[e["v"]], at[e["u"]]] = e["J"]
        i, c = self.id(word), self.id(context); aux = self.cfg["auxiliary_fields"]
        field = lambda n: self.h[i, int(n[1:])] if n[0] == "s" else self.g[c, int(n[1:])] if n[0] == "t" else aux[n[0]]
        f = np.array([field(n["name"]) for n in N]); colour = np.array([n["colour"] for n in N])
        r = np.random.default_rng(seed); x = np.where(r.random((chains, len(N))) < .5, 1., -1.)
        parts = [(np.flatnonzero(colour == k), J[:, colour == k]) for k in (0, 1)]; hubs = [at[f"y{b}"] for b in range(16)]; total = np.zeros(16)
        for t in range(warm + sweeps):
            for ids, Jk in parts: x[:, ids] = np.where(r.random((chains, len(ids))) < 1 / (1 + np.exp(-2 * (x @ Jk + f[ids]))), 1., -1.)
            if t >= warm: total += (x[:, hubs] > 0).mean(0)
        return total / sweeps


def verify(folder=HERE):
    for line in (Path(folder) / "SHA256SUMS").read_text().splitlines():
        want, name = line.split("  ")
        assert hashlib.sha256((Path(folder) / name).read_bytes()).hexdigest() == want, f"hash mismatch: {name}"
    m = Word2Energy(folder); G = m.graph; colour = {n["name"]: n["colour"] for n in G["nodes"]}
    assert m.h.shape == m.g.shape == (5000, 48) and len(m.words) == len(m.index) == 5000
    assert len(G["nodes"]) == 271 and len(G["edges"]) == 414 and all(colour[e["u"]] != colour[e["v"]] for e in G["edges"])
    J = {(e["u"], e["v"]): e["J"] for e in G["edges"]}; J |= {(v, u): j for (u, v), j in J.items()}; aux = m.cfg["auxiliary_fields"]
    logcosh = lambda x: np.logaddexp(x, -x) - np.log(2)
    for y in (1, -1):                              # sum out a, b, c of one dimension
        F = {(s, t): sum(logcosh(J[k + "0", "s0"] * s + J[k + "0", "t0"] * t + J.get((k + "0", "y0"), 0) * y + aux[k]) for k in "abc") for s in (1, -1) for t in (1, -1)}
        eff = (F[1, 1] + F[-1, -1] - F[1, -1] - F[-1, 1]) / 4
        assert abs(eff - (m.cfg["J"] if y > 0 else 0)) < 1e-6, eff
    print("ok: file hashes, 5,000 words, 271 spins, 414 couplings, two colours, gate gives J when y = +1 and 0 when y = -1")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("command", choices=("nearest", "compare", "pair", "sample", "landscape", "verify")); a.add_argument("words", nargs="*"); z = a.parse_args()
    if len(z.words) != dict(nearest=1, landscape=1, verify=0).get(z.command, 2): a.error("wrong number of words")
    if z.command == "verify": verify(); raise SystemExit
    m = Word2Energy()
    try:
        if z.command == "nearest": [print(f"{s:.3f}  {w}") for w, s in m.nearest(*z.words)]
        elif z.command == "landscape": e = m.landscape(*z.words); [print(f"{e[i]:+.3f}  {m.words[i]}") for i in np.argsort(e)[:10]]
        elif z.command == "compare": print(f"{m.compare(*z.words):.3f}")
        elif z.command == "pair": print(f"{m.pair(*z.words):.4f}   (0.17 = no evidence either way)")
        else: print(f"sampled {m.sample(*z.words).mean():.4f}   exact {m.pair(*z.words):.4f}")
    except KeyError as e: raise SystemExit(e.args[0])
