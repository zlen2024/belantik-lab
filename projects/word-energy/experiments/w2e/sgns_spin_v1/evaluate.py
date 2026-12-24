"""Held-out scoring. Exact scores are used for evaluation only."""
import numpy as np
from data import OUT


def scores(emb, a, b, J):          # J=None -> dot product (Word2Vec)
    h, g = emb[0][a], emb[1][b]
    return (h * g).sum(-1) if J is None else np.log1p(np.tanh(J) * np.tanh(h) * np.tanh(g)).sum(-1)


def evaluate(emb, J, split):
    """win[i] = P(score(w,c) > score(w,c')) over negatives c' that follow the positives' own context frequencies."""
    z = np.load(OUT); p, neg, nn = z[f"{split}_pairs"], z[f"{split}_neg"], z[f"{split}_neg_noise"]
    sp = scores(emb, p[:, 0], p[:, 1], J)[:, None]; win = lambda n: (lambda s: ((sp > s) + .5 * (sp == s)).mean(1))(scores(emb, p[:, :1], n, J))
    loss = np.logaddexp(0, -sp[:, 0]) + np.logaddexp(0, scores(emb, p[:, :1], nn, J)).sum(1)
    return dict(win=win(neg), auc=float(win(neg).mean()), auc_noise=float(win(nn).mean()), loss=float(loss.mean()), doc=z[f"{split}_doc"])


def boot_ratio(num, den, doc, n=2000, seed=7):
    """95% article-bootstrap interval of mean(num-.5)/mean(den-.5); num and den are per-pair wins averaged over seeds."""
    k = doc.max() + 1; a, b = (np.bincount(doc, x - .5, k) for x in (num, den)); i = np.random.default_rng(seed).integers(0, k, (n, k))
    return [float(x) for x in np.percentile(a[i].sum(1) / b[i].sum(1), (2.5, 97.5))]
