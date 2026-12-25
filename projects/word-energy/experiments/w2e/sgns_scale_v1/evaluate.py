import numpy as np
import jax.numpy as jnp
import rw
from train import RUNS


def scores(emb, a, b, arm, K=.5, chunk=200_000):
    out = []
    for s in range(0, len(a), chunk):
        h, g = emb[0][a[s:s + chunk]], emb[1][b[s:s + chunk]]
        out.append(np.asarray((h * g).sum(-1) if arm == "w2v" else rw.readout(jnp.asarray(h), jnp.asarray(g), K, 4)))
    return np.concatenate(out)


def evaluate(emb, arm, split, K=.5, part=None):
    """part: 0 = TEST-A (even articles), 1 = TEST-B (odd)."""
    z = np.load(RUNS / "data.npz"); p, neg, doc = z[f"{split}_pairs"], z[f"{split}_neg"], z[f"{split}_doc"]
    if part is not None:
        m = doc % 2 == part; p, neg, doc = p[m], neg[m], doc[m]
    sp = scores(emb, p[:, 0], p[:, 1], arm, K); win = np.zeros(len(p))
    for k in range(neg.shape[1]):
        s = scores(emb, p[:, 0], neg[:, k], arm, K); win += (sp > s) + .5 * (sp == s)
    win /= neg.shape[1]
    return dict(win=win, auc=float(win.mean()), doc=doc)


def boot_ratio(num, den, doc, n=2000, seed=7):
    _, doc = np.unique(doc, return_inverse=True); k = doc.max() + 1; a, b = (np.bincount(doc, x - .5, k) for x in (num, den)); i = np.random.default_rng(seed).integers(0, k, (n, k))
    return [float(x) for x in np.percentile(a[i].sum(1) / b[i].sum(1), (2.5, 97.5))]
