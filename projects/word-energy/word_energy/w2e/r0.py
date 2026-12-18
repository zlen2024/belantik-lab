"""R0 retrieval audit on frozen Word2Energy checkpoints (prereg notes/W2E_R0_PREREG.md). No training."""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from word_energy.w2e import core, evaluate as E, experiment as X, model as M

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("B", "B_signed", "J0K11", "sgns_u6", "sgns_sb11")
DEMO = ("bank", "rock", "spring", "music")
SALT = "w2e-r0-2026|"
SWORDS = ROOT / "data/swords/swords-v1.1_dev.json.gz"
SWORDS_SHA = "bc3570786455a05f11fcb4fc7f54e117642d5fb5e98f19355028c5c7ee00c954"
BOOT_KEY, N_BOOT = 20261208, 10_000
SEL = ("lr_selection.json", "lr_selection_ab2.json")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selection(out: Path) -> dict:
    s = {}
    for f in SEL:
        s.update(json.loads((out / f).read_text()))
    return s


# ---------------------------------------------------------------- manifest
def freeze_manifest(out: Path, data_dir: Path, r0_dir: Path) -> dict:
    sel = selection(out)
    m = {"vocab_sha256": sha(data_dir / "vocab.json"), "data_manifest_sha256": sha(data_dir / "manifest.json"), "checkpoints": {}, "missing": []}
    for arm in ARMS:
        for seed in X.SEEDS:
            d = X.run_dir(out, arm, seed, sel[arm]["lr"])
            if not (d / "params.npz").exists() or not (d / "done.json").exists():
                m["missing"].append(f"{arm}_s{seed}")
                continue
            done = json.loads((d / "done.json").read_text())
            m["checkpoints"][f"{arm}_s{seed}"] = {"lr": sel[arm]["lr"], "T": done["T"], "ce_T": done["ce_T"], "params_sha256": sha(d / "params.npz"), "done_sha256": sha(d / "done.json"), "path": str(d.relative_to(ROOT))}
    present = {a for a in ARMS if all(f"{a}_s{s}" in m["checkpoints"] for s in X.SEEDS)}
    m["arms_used"] = [a for a in ARMS if a in present]
    r0_dir.mkdir(parents=True, exist_ok=True)
    (r0_dir / "manifest.json").write_text(json.dumps(m, indent=2, sort_keys=True))
    return m


# ---------------------------------------------------------------- panel
def build_panel(vocab: list[str], word_count: np.ndarray, swords_path: Path = SWORDS):
    if sha(swords_path) != SWORDS_SHA:
        raise ValueError("SWORDS dev SHA mismatch")
    d = json.loads(gzip.open(swords_path, "rb").read())
    idx = {w: i for i, w in enumerate(vocab)}
    lemma = {k: (t["extra"].get("coinco_lemma") or t["target"]).lower() for k, t in d["targets"].items()}
    pos = {k: t.get("pos") for k, t in d["targets"].items()}
    ctx_count = collections.Counter(lemma.values())
    best = collections.defaultdict(lambda: collections.defaultdict(float))
    for sid, s in d["substitutes"].items():
        ls = d["substitute_labels"].get(sid)
        if not ls:
            continue
        frac = sum(1 for x in ls if x == "TRUE") / len(ls)
        a, w = lemma[s["target_id"]], s["substitute"].lower()
        if w != a:
            best[a][w] = max(best[a][w], frac)
    anchors = {}
    for a, sub in best.items():
        gold = sorted(w for w, f in sub.items() if f >= 0.5)
        if gold:
            anchors[a] = gold
    in_vocab_anchors = {a: g for a, g in anchors.items() if a in idx}
    total_gold = sum(len(g) for g in in_vocab_anchors.values())
    covered_gold = sum(1 for g in in_vocab_anchors.values() for w in g if w in idx)
    eligible = {a: [w for w in g if w in idx] for a, g in in_vocab_anchors.items() if a not in DEMO and any(w in idx for w in g)}
    order = sorted(eligible, key=lambda a: (word_count[idx[a]], a))
    n = len(order)
    terciles = [order[: n // 3], order[n // 3: 2 * n // 3], order[2 * n // 3:]]
    pick = []
    for t, grp in enumerate(terciles):
        key = lambda a: hashlib.sha256((SALT + a).encode()).hexdigest()
        pick += [(a, t) for a in sorted(grp, key=key)[:20]]
    panel = [{"anchor": a, "tertile": t, "gold_orig": in_vocab_anchors[a], "gold_in_vocab": eligible[a], "pos": sorted({p for k, p in pos.items() if lemma[k] == a if p}),
              "contexts": ctx_count[a], "polysemous": ctx_count[a] >= 2} for a, t in pick]
    stats = {"swords_sha256": SWORDS_SHA, "anchors_with_gold": len(anchors), "in_vocab_anchors": len(in_vocab_anchors), "eligible_anchors": len(eligible),
             "tertile_sizes_eligible": [len(x) for x in terciles], "panel_size": len(panel), "gold_orig_total": total_gold, "gold_in_vocab_total": covered_gold,
             "gold_coverage_orig": covered_gold / total_gold if total_gold else float("nan"), "panel_gold_coverage_orig": (sum(len(p["gold_in_vocab"]) for p in panel) / max(1, sum(len([w for w in in_vocab_anchors[p["anchor"]]]) for p in panel))),
             "demo_excluded": list(DEMO), "salt": SALT}
    return panel, stats


def clusters(panel):
    """Connected components: gold sets overlap, or an anchor appears in another anchor's gold."""
    n = len(panel)
    parent = list(range(n))
    find = lambda i: i if parent[i] == i else find(parent[i])
    for i in range(n):
        for j in range(i + 1, n):
            a, b = panel[i], panel[j]
            if set(a["gold_in_vocab"]) & set(b["gold_in_vocab"]) or a["anchor"] in b["gold_orig"] or b["anchor"] in a["gold_orig"]:
                parent[find(i)] = find(j)
    roots = sorted({find(i) for i in range(n)})
    return [[i for i in range(n) if find(i) == r] for r in roots]


# ---------------------------------------------------------------- ranking primitives
def rank_rows(scores: np.ndarray, self_idx: np.ndarray | None = None, k: int | None = None):
    """Per row: candidate order, best first; ties by ascending index; self excluded. Returns [rows, V] order (self last)."""
    S = np.array(scores, dtype=np.float64)
    if self_idx is not None:
        S[np.arange(len(S)), self_idx] = -np.inf
    idx = np.arange(S.shape[1])
    return np.stack([np.lexsort((idx, -row)) for row in S])


def metrics_from_order(order, gold_sets, self_idx=None, k=10):
    """MRR@10 (reciprocal rank of first gold in top k), Hit@k, Recall@k per anchor."""
    mrr, hit, rec = [], [], []
    for r, gold in zip(order, gold_sets):
        top = r[:k]
        pos = [i for i, v in enumerate(top) if v in gold]
        mrr.append(1.0 / (pos[0] + 1) if pos else 0.0)
        hit.append(1.0 if pos else 0.0)
        rec.append(len(pos) / len(gold))
    return np.array(mrr), np.array(hit), np.array(rec)


def cluster_bootstrap(diff: np.ndarray, cl, n_boot=N_BOOT, key=BOOT_KEY):
    rng = np.random.default_rng(key)
    sums = np.array([diff[c].sum() for c in cl])
    sizes = np.array([len(c) for c in cl], dtype=float)
    m = len(cl)
    draws = rng.integers(0, m, size=(n_boot, m))
    means = sums[draws].sum(1) / sizes[draws].sum(1)
    return {"mean": float(diff.mean()), "L95": float(np.quantile(means, 0.05)), "U95": float(np.quantile(means, 0.95)), "n_clusters": m}


def decide_synonym_gate(n_anchors, coverage, hell_vs_raw, hell_vs_sgns):
    ok = lambda x: x is not None and np.isfinite(x)
    if not (ok(coverage) and ok(hell_vs_raw.get("L95")) and ok(hell_vs_sgns.get("L95"))):
        return "INCONCLUSIVE"
    if n_anchors < 60 or coverage < 0.8:
        return "INCONCLUSIVE"
    if hell_vs_raw["L95"] >= 0.03 and hell_vs_sgns["L95"] >= -0.03:
        return "GO"
    return "INCONCLUSIVE"


# ---------------------------------------------------------------- score matrices
def hellinger_sim(p, arm):
    spec = M.ARMS[arm]
    J = M.word_J(spec, p, jnp.arange(p["h"].shape[0]))
    logq, _ = core.log_q_table(p["h"], J)
    sq = np.sqrt(np.exp(np.asarray(logq)))
    return sq @ sq.T


def cosine_sim(U):
    U = np.asarray(U, dtype=np.float64)
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    return U @ U.T


def ppmi_cosine(arrays):
    V = len(arrays["f_pair"])
    C = np.zeros((V, V))
    np.add.at(C, (arrays["train_pairs"][:, 0], arrays["train_pairs"][:, 1]), 1.0)
    pw = C.sum(1, keepdims=True) / C.sum()
    pc = C.sum(0, keepdims=True) / C.sum()
    with np.errstate(divide="ignore"):
        P = np.maximum(np.log((C / C.sum()) / (pw * pc + 1e-300) + 1e-300), 0)
    return cosine_sim(P)


def pair_ranks(Sc, pairs):
    """Rank (1 = best) of target v among all V candidates for centre w; ties ascending index. Sc [V,V]."""
    V = Sc.shape[0]
    ranks = np.empty(len(pairs), dtype=np.int64)
    order_w = np.argsort(pairs[:, 0], kind="stable")
    pw = pairs[order_w, 0]
    bounds = np.searchsorted(pw, np.arange(V + 1))
    idx = np.arange(V)
    for w in range(V):
        sl = order_w[bounds[w]: bounds[w + 1]]
        if len(sl) == 0:
            continue
        o = np.lexsort((idx, -Sc[w]))
        inv = np.empty(V, dtype=np.int64)
        inv[o] = np.arange(1, V + 1)
        ranks[sl] = inv[pairs[sl, 1]]
    return ranks


def mrr10_doc_macro(ranks, doc):
    return E.doc_macro(np.where(ranks <= 10, 1.0 / ranks, 0.0), doc)
