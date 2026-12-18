"""Full-vocabulary cross-entropy, calibration temperature and paired document-macro bootstrap."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from word_energy.w2e import model as M


def doc_macro(values: np.ndarray, doc: np.ndarray) -> np.ndarray:
    """Per-document mean of per-target values (documents sorted by id)."""
    ids, inv = np.unique(doc, return_inverse=True)
    return np.bincount(inv, weights=values) / np.bincount(inv)


def ce_per_pair(G: np.ndarray, log_f: np.ndarray, pairs: np.ndarray, T: float) -> np.ndarray:
    """CE of p_T(v|w) ∝ f_pair(v) exp(g/T) for each pair; cost O(V^2 + n)."""
    X = log_f[None, :] + G / T
    mx = X.max(axis=1, keepdims=True)
    lse = (np.log(np.exp(X - mx).sum(axis=1)) + mx[:, 0])
    return lse[pairs[:, 0]] - X[pairs[:, 0], pairs[:, 1]]


def fit_temperature(G, log_f, pairs, doc, lo=0.05, hi=50.0):
    f = lambda logT: float(doc_macro(ce_per_pair(G, log_f, pairs, np.exp(logT)), doc).mean())
    r = minimize_scalar(f, bounds=(np.log(lo), np.log(hi)), method="bounded", options={"xatol": 1e-4})
    return float(np.exp(r.x))


def unigram_ce(log_f, pairs, doc):
    return doc_macro(-log_f[pairs[:, 1]], doc)


def evaluate_arm(arm: str, p, arrays, T: float | None = None):
    """Returns dict with per-doc CE at T* (fit) and T=1, plus T*. If T given, no fitting."""
    G = np.asarray(M.g_matrix(arm, p))
    if not np.all(np.isfinite(G)):
        raise FloatingPointError("non-finite score matrix")
    log_f = np.log(arrays["f_pair"])
    pairs, doc = arrays["dev_pairs"], arrays["dev_doc"]
    T_star = fit_temperature(G, log_f, pairs, doc) if T is None else T
    return {"T": T_star, "ce_doc_T": doc_macro(ce_per_pair(G, log_f, pairs, T_star), doc),
            "ce_doc_T1": doc_macro(ce_per_pair(G, log_f, pairs, 1.0), doc)}


def paired_bootstrap(diff_doc: np.ndarray, n_boot: int = 10_000, key: int = 20261208):
    """diff_doc: [docs] (seed-averaged paired difference). Returns mean, L95, U95 (one-sided 95%)."""
    rng = np.random.default_rng(key)
    n = len(diff_doc)
    means = diff_doc[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    return {"mean": float(diff_doc.mean()), "L95": float(np.quantile(means, 0.05)), "U95": float(np.quantile(means, 0.95))}
