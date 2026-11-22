"""Fit-only sense readouts and gate metrics shared by Stage 1 and Stage 2.

Ridge alpha 1.0, intercept, no tuning (SENSE_MECHANISM_GATE_PROTOCOL.md §5.3).
"""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.naive_bayes import MultinomialNB

from word_energy.star_posterior import between_window_tv, displaceable


def ridge_predict(train_x, train_y, test_x, standardize):
    train_x = np.asarray(train_x, np.float64); test_x = np.asarray(test_x, np.float64)
    if standardize:
        mu = train_x.mean(0); sd = np.maximum(train_x.std(0), 1e-6)
        train_x = (train_x-mu)/sd; test_x = (test_x-mu)/sd
    model = Ridge(alpha=1.0, fit_intercept=True, solver='lsqr', tol=1e-10, max_iter=10000).fit(train_x, train_y)
    return (model.predict(test_x) > .5).astype(np.int8)


def nb_predict(train_x, train_y, test_x):
    return MultinomialNB(alpha=1.0).fit(train_x, train_y).predict(test_x).astype(np.int8)


def balanced_accuracy(y, pred):
    rec = [float(np.mean(pred[y == c] == c)) for c in (0, 1) if np.any(y == c)]
    if len(rec) != 2:
        raise ValueError('both senses required')
    return sum(rec)/2


def cue_bag(cue_rows, vocab_size, normalise):
    x = np.zeros((len(cue_rows), vocab_size))
    for i, row in enumerate(cue_rows):
        row = [c for c in row if c >= 0]
        for c in row:
            x[i, c] += 1/len(row) if normalise else 1
    return x


def macro_sense(targets, features_fit, y_fit, features_eval, y_eval, predict):
    """Mean over polysemous targets of per-target balanced accuracy."""
    scores = {int(t): balanced_accuracy(y_eval[t], predict(features_fit[t], y_fit[t], features_eval[t])) for t in targets}
    return float(np.mean(list(scores.values()))), scores


def g2_selectivity(posteriors_by_target, poly, mono, seed, n_pairs=200):
    rng = np.random.default_rng(seed)
    per = {int(t): between_window_tv(posteriors_by_target[t], rng, n_pairs) for t in list(poly)+list(mono)}
    s_poly = float(np.median([per[int(t)] for t in poly])); s_mono = float(np.median([per[int(t)] for t in mono]))
    return {'S_poly': s_poly, 'S_mono': s_mono, 'pass': bool(s_poly >= .10 and s_poly >= 2*s_mono), 'per_target': per}


def g1_fraction(logits, g, targets):
    return float(np.mean(displaceable(np.asarray(logits)[list(targets)], g)))
