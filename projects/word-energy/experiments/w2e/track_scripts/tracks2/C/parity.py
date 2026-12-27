"""Parity: fit.run on chain.train's own pair arrays (old FIT, V = 1000) must reproduce chain.train; the stream sampler must match explicitly listed pairs."""
import fit as F, chain as CH, numpy as np
from pipe import Pairs
z = np.load("../sgns_spin_v1/runs/data.npz"); cf = [(0, .28), (1, .4)]
for arm in ("w2v", "own"):
    a, i = CH.train(z["fit_pairs"], z["noise"], cf, 24, arm, positives=100_000, log=lambda *a, **k: None); b, _, s = F.run(None, 1000, 24, arm, cf, 100_000, listed=(z["fit_pairs"], z["noise"])); print(arm, "max |diff|", float(abs(a - b).max()), "max |emb|", float(abs(a).max()), f"{i['seconds']:.1f}s vs {s:.1f}s")
P = Pairs(5000, part="dev"); s = np.asarray(P.s).astype(int); L = []
row = np.cumsum(s == 65534)
for o in range(1, 6): m = (s[:-o] < 5000) & (s[o:] < 5000) & (s[:-o] != s[o:]); assert (row[:-o][m] == row[o:][m]).all(); L += [s[:-o][m] * 5000 + s[o:][m], s[o:][m] * 5000 + s[:-o][m]]
L = np.concatenate(L); p = P.draw(np.random.default_rng(0), 400_000); assert np.isin(p[:, 0].astype(int) * 5000 + p[:, 1], L).all(); print("listed pairs", len(L), "pair_mass", P.pair_mass())
for k, x in (("centre", (L // 5000, p[:, 0])), ("context", (L % 5000, p[:, 1]))):
    e = np.bincount(x[0], minlength=5000) / len(L) * len(p); o = np.bincount(x[1], minlength=5000); m = e > 5; print(k, "chi2/df", round(float(((o - e)[m] ** 2 / e[m]).mean()), 3), int(m.sum()))
