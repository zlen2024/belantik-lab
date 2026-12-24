"""WikiText-2 pairs for the spin SGNS study. Only the 270 PW-TRAIN articles are tokenised.

The 60 holdout articles and the 270 PW-EVAL articles are filtered out by title hash before tokenisation. SemCor and the
stored GATE windows are never opened. Those 270 articles are split again by title hash into FIT / DEV / TEST.
"""
import hashlib, json, sys
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path.insert(0, str(ROOT))
V, WINDOW, T_SUB, SEED = 1000, 5, 1e-3, 20261224
N_FIT, N_DEV = 190, 30                       # the remaining 50 articles are TEST
MAX_EVAL, N_NEG_EVAL = 100_000, 20
OUT = HERE / "runs" / "data.npz"


def pw_train_articles():
    from scripts.audit_text8_canonical_evaluator import artifact_dir
    from scripts.build_sense_gate_windows import SOURCE_RUN
    from scripts.build_wikitext2_document_data import parse
    from word_energy.tracking import tracking_uri
    import mlflow
    from mlflow.tracking import MlflowClient
    mlflow.set_tracking_uri(tracking_uri())
    meta = json.loads((artifact_dir(MlflowClient(), SOURCE_RUN) / "config.json").read_text(encoding="utf8"))
    sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
    fit_h, hold_h = set(meta["fit_title_hashes"]), set(meta["holdout_title_hashes"])
    fit = [d for d in parse("train") if sha("spin8-holdout-v1:" + d["title"]) in fit_h]
    assert len(fit) == 540 and not any(sha("spin8-holdout-v1:" + d["title"]) in hold_h for d in fit)
    fit.sort(key=lambda d: sha("pseudoword-split-v1:" + d["title"]))
    return sorted(fit[:270], key=lambda d: sha("spin-sgns-v1:" + d["title"]))


def build():
    from scripts.build_wikitext2_document_data import TOK
    docs = [[TOK.findall(r.lower()) for r in d["rows"]] for d in pw_train_articles()]
    parts = dict(fit=docs[:N_FIT], dev=docs[N_FIT:N_FIT + N_DEV], test=docs[N_FIT + N_DEV:])
    count = Counter(w for d in parts["fit"] for r in d for w in r)
    words = sorted(count, key=lambda w: (-count[w], w))[:V]; idx = {w: i for i, w in enumerate(words)}
    c = np.array([count[w] for w in words], float); f = c / c.sum()
    keep = np.minimum(1, np.sqrt(T_SUB / f) + T_SUB / f)
    rng = np.random.default_rng(SEED); out, info = {}, {}
    for name, ds in parts.items():
        pairs, doc = [], []
        for di, d in enumerate(ds):
            for r in d:
                x = np.array([idx[w] for w in r if w in idx], int); x = x[rng.random(len(x)) < keep[x]]
                for o in range(1, WINDOW + 1):
                    a, b = x[:-o], x[o:]; m = a != b
                    pairs += [np.stack([a[m], b[m]], 1), np.stack([b[m], a[m]], 1)]; doc.append(np.full(2 * m.sum(), di))
        p, dc = np.concatenate(pairs).astype(np.int32), np.concatenate(doc).astype(np.int32)
        info[name] = dict(articles=len(ds), tokens=sum(len(r) for d in ds for r in d), directed_pairs=len(p))
        if name != "fit" and len(p) > MAX_EVAL:
            k = np.sort(rng.choice(len(p), MAX_EVAL, replace=False)); p, dc = p[k], dc[k]
        out[f"{name}_pairs"], out[f"{name}_doc"] = p, dc
        if name != "fit":     # negatives share the context-frequency distribution of the positives of the same split
            out[f"{name}_neg"] = p[rng.integers(0, len(p), (len(p), N_NEG_EVAL)), 1]
    q = c ** .75; out["noise"] = q / q.sum(); out["count"] = c; out["words"] = np.array(words)
    for name in ("dev", "test"):
        out[f"{name}_neg_noise"] = rng.choice(V, (len(out[f"{name}_pairs"]), 5), p=out["noise"]).astype(np.int32)
    OUT.parent.mkdir(exist_ok=True); np.savez_compressed(OUT, **out)
    info["sha256"] = hashlib.sha256(OUT.read_bytes()).hexdigest()
    info["coverage_top_words"] = float(c.sum() / sum(count.values()))
    (HERE / "data_manifest.json").write_text(json.dumps(info, indent=2)); print(json.dumps(info))


if __name__ == "__main__":
    build()
