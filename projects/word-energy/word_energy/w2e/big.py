"""Large-vocabulary (WikiText-103, V=150k) arrays, chunked evaluation and synonym readouts for Word2Energy arms."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from word_energy.w2e import data as D

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/w2e/corpus103"


def build_arrays(n_undirected: int, seed: int = 17, n_dev: int = 100_000):
    z = np.load(OUT / "tokens.npz")
    ids, doc, dev = z["ids"], z["doc"], z["dev_token"]
    V = 150000
    tr = np.where(dev, -1, ids).astype(np.int32)
    dv = np.where(dev, ids, -1).astype(np.int32)
    wc = np.bincount(tr[tr >= 0], minlength=V).astype(np.int64)
    ti, tj = D.valid_pairs(tr, doc)
    di, dj = D.valid_pairs(dv, doc)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ti), size=n_undirected)
    a, b = tr[ti[pick]], tr[tj[pick]]
    train_pairs = np.concatenate([np.stack([a, b], 1), np.stack([b, a], 1)]).astype(np.int32)
    dp = rng.integers(0, len(di), size=n_dev // 2)
    da, db = dv[di[dp]], dv[dj[dp]]
    dev_pairs = np.concatenate([np.stack([da, db], 1), np.stack([db, da], 1)]).astype(np.int32)
    pc = np.bincount(train_pairs[:, 1], minlength=V).astype(np.float64)
    f_pair = (pc + 0.5) / (pc.sum() + 0.5 * V)
    nu = wc.astype(np.float64) ** 0.75
    nu /= nu.sum()
    return {"train_pairs": train_pairs, "dev_pairs": dev_pairs, "word_count": wc, "f_pair": f_pair, "nu": nu}, {
        "n_valid_undirected_train": int(len(ti)), "n_valid_undirected_dev": int(len(di)), "n_train_directed": int(len(train_pairs)),
        "unique_train_directed": int(len(np.unique(train_pairs[:, 0].astype(np.int64) * V + train_pairs[:, 1]))),
        "n_dev_directed": int(len(dev_pairs)), "pair_seed": seed}


# ------------------------------------------------------------------ evaluation (chunked; never builds V x V)
T_GRID = (0.75, 1.0, 2.0)


def load_panel():
    from word_energy.w2e import r0
    vocab = json.loads((OUT / "vocab150k.json").read_text())
    idx = {w: i for i, w in enumerate(vocab)}
    P = json.loads((ROOT / "experiments/w2e/vocabcov/panel.json").read_text())["panel"]
    panel = [{"anchor": p["anchor"], "tertile": p["tertile"], "gold_orig": p["gold"], "gold_in_vocab": [w for w in p["gold"] if w in idx]} for p in P]
    elig = [p for p in panel if p["anchor"] in idx and p["gold_in_vocab"]]
    return vocab, idx, elig


def _tables(arm, p):
    import jax.numpy as jnp
    from word_energy import w2e
    from word_energy.w2e import core, model as M
    spec = M.ARMS[arm]
    if spec.kind == "ising":
        V = p["h"].shape[0]
        J = M.word_J(spec, p, jnp.arange(V))
        logq, _ = core.log_q_table(p["h"], J)
        Mt = core.message_table(logq, M.lam_vec(p, spec.K, spec))
        return {"logq": logq, "M": Mt, "gamma": M.gamma(p)}
    return {}


def g_rows(arm, p, tab, rows):
    import jax.numpy as jnp
    from word_energy.w2e import core, model as M
    spec = M.ARMS[arm]
    rows = jnp.asarray(rows)
    if spec.kind == "ising":
        return np.asarray(tab["gamma"] * core.score_matrix(tab["logq"][rows], tab["M"]), dtype=np.float32)
    if spec.kind == "sgns_untied":
        return np.asarray(p["U"][rows] @ p["C"].T, dtype=np.float32)
    if spec.kind == "sgns_signed":
        return np.asarray((p["U"][rows] * jnp.asarray(M.SIGMA_SB11)) @ p["U"].T, dtype=np.float32)
    return np.asarray(p["U"][rows] @ p["U"].T, dtype=np.float32)


def similarity_readouts(arm, p, tab, a_idx):
    """Return {readout_name: [n_anchor, V] float scores}. Hellinger = cosine on sqrt q (unit vectors)."""
    from word_energy.w2e import model as M
    spec = M.ARMS[arm]
    out = {}
    if spec.kind == "ising":
        sq = np.sqrt(np.exp(np.asarray(tab["logq"], dtype=np.float64)))
        out["hellinger"] = (sq[a_idx] @ sq.T)
    else:
        U = np.asarray(p["U"], dtype=np.float64)
        U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
        out["cosine_U"] = U[a_idx] @ U.T
    out["raw_G"] = g_rows(arm, p, tab, a_idx).astype(np.float64)
    return out


def pair_ce(arm, p, tab, log_f, pairs, chunk=400):
    """Full-vocab CE for dev pairs at each T in T_GRID (float64 accumulation per chunk)."""
    ce = np.zeros((len(T_GRID), len(pairs)))
    order = np.argsort(pairs[:, 0], kind="stable")
    for s in range(0, len(pairs), chunk):
        sl = order[s:s + chunk]
        G = g_rows(arm, p, tab, pairs[sl, 0]).astype(np.float64)
        for ti, T in enumerate(T_GRID):
            X = log_f[None, :] + G / T
            mx = X.max(1, keepdims=True)
            lse = np.log(np.exp(X - mx).sum(1)) + mx[:, 0]
            ce[ti, sl] = lse - X[np.arange(len(sl)), pairs[sl, 1]]
    return ce
