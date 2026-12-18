"""Document-separated WikiText-2 development data for Word2Energy (new split; old splits are not reused).

Only data/wikitext2/train.parquet is read. The official validation article set (60 articles) was used for
earlier tuning, so it is excluded entirely; no blind final split exists in this corpus (see prereg note).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
TRAIN_SHA = "49280f3dd993cbdfd322186194133d5d1935f81e1c91064c239f2a70ebb02701"
HEAD = re.compile(r"^\s*=\s*([^=\n]+?)\s*=\s*$")
SECTION = re.compile(r"^\s*(?:=\s*){2,}[^=\n]+(?:\s*=\s*){2,}$")
TOK = re.compile(r"[a-z]+")
SPLIT_SEED = 52010
N_TRAIN_DOCS = 450
VOCAB = 2000
MIN_COUNT = 5
SOURCE = "Salesforce/wikitext wikitext-2-raw-v1 (CC-BY-SA-3.0, GFDL), official train parquet only"


def sha_array(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_articles(path: Path | None = None) -> list[dict]:
    path = path or ROOT / "data/wikitext2/train.parquet"
    if sha_file(path) != TRAIN_SHA:
        raise ValueError("source parquet SHA mismatch")
    rows = pq.read_table(path, columns=["text"]).column("text").to_pylist()
    docs, current = [], None
    for i, row in enumerate(rows):
        m = HEAD.match(row)
        if m and i > 0 and i + 1 < len(rows) and not rows[i - 1].strip() and not rows[i + 1].strip():
            if current is not None:
                docs.append(current)
            current = {"title": m.group(1).strip().casefold(), "rows": []}
        elif row.strip() and not SECTION.match(row):
            if current is None:
                raise ValueError("text before first article heading")
            current["rows"].append(row)
    if current is not None:
        docs.append(current)
    if len(docs) != 600 or len({d["title"] for d in docs}) != 600:
        raise ValueError(f"article boundary mismatch: {len(docs)}")
    return docs


def split_articles(docs: list[dict], seed: int = SPLIT_SEED, n_train: int = N_TRAIN_DOCS):
    order = sorted(range(len(docs)), key=lambda i: docs[i]["title"])
    perm = np.random.default_rng(seed).permutation(len(order))
    ranked = [order[i] for i in perm]
    return [docs[i] for i in ranked[:n_train]], [docs[i] for i in ranked[n_train:]]


def token_stream(docs, vocab: dict | None = None):
    """Flat token ids (-1 = OOV or row separator) and doc ids; raw words returned when vocab is None."""
    toks, doc = [], []
    for d, article in enumerate(docs):
        for row in article["rows"]:
            words = TOK.findall(row.lower())
            if not words:
                continue
            toks.extend(words if vocab is None else [vocab.get(w, -1) for w in words])
            toks.extend([-1, -1] if vocab is not None else ["<s>", "<s>"])
            doc.extend([d] * len(words) + [-1, -1])
    return toks, np.asarray(doc, dtype=np.int32)


def valid_pairs(ids: np.ndarray, doc: np.ndarray):
    """Undirected window pairs (i,i+1),(i,i+2) whose whole span is in-vocab; returns (i,j)."""
    ii, jj = [], []
    n = len(ids)
    for off in (1, 2):
        i = np.arange(n - off)
        ok = (ids[i] >= 0) & (ids[i + off] >= 0) & (doc[i] == doc[i + off]) & (doc[i] >= 0)
        if off == 2:
            ok &= ids[i + 1] >= 0
        ii.append(i[ok])
        jj.append(i[ok] + off)
    return np.concatenate(ii), np.concatenate(jj)


def build(n_undirected: int = 50_000, seed: int = 17):
    docs = parse_articles()
    train_docs, dev_docs = split_articles(docs)
    raw, _ = token_stream(train_docs)
    counts = Counter(w for w in raw if w != "<s>")
    vocab_words = sorted((w for w, c in counts.items() if c >= MIN_COUNT), key=lambda w: (-counts[w], w))[:VOCAB]
    if len(vocab_words) != VOCAB:
        raise ValueError("insufficient vocabulary")
    mapping = {w: i for i, w in enumerate(vocab_words)}
    tr_ids, tr_doc = token_stream(train_docs, mapping)
    dv_ids, dv_doc = token_stream(dev_docs, mapping)
    tr_ids, dv_ids = np.asarray(tr_ids, dtype=np.int32), np.asarray(dv_ids, dtype=np.int32)
    word_count = np.array([counts[w] for w in vocab_words], dtype=np.int64)
    ti, tj = valid_pairs(tr_ids, tr_doc)
    di, dj = valid_pairs(dv_ids, dv_doc)
    pick = np.random.default_rng(seed).integers(0, len(ti), size=n_undirected)
    a, b = tr_ids[ti[pick]], tr_ids[tj[pick]]
    train_pairs = np.concatenate([np.stack([a, b], 1), np.stack([b, a], 1)]).astype(np.int32)
    train_doc = np.concatenate([tr_doc[ti[pick]]] * 2).astype(np.int32)
    da, db = dv_ids[di], dv_ids[dj]
    dev_pairs = np.concatenate([np.stack([da, db], 1), np.stack([db, da], 1)]).astype(np.int32)
    dev_doc = np.concatenate([dv_doc[di]] * 2).astype(np.int32)
    pair_counts = np.bincount(train_pairs[:, 1], minlength=VOCAB).astype(np.float64)
    f_pair = (pair_counts + 0.5) / (pair_counts.sum() + 0.5 * VOCAB)
    nu = word_count.astype(np.float64) ** 0.75
    nu /= nu.sum()
    in_train = int((tr_ids >= 0).sum())
    raw_train = int((tr_doc >= 0).sum())
    in_dev = int((dv_ids >= 0).sum())
    raw_dev = int((dv_doc >= 0).sum())
    arrays = {
        "train_pairs": train_pairs, "train_doc": train_doc, "dev_pairs": dev_pairs, "dev_doc": dev_doc,
        "word_count": word_count, "f_pair": f_pair, "nu": nu,
    }
    manifest = {
        "source": SOURCE, "train_parquet_sha256": TRAIN_SHA, "split_seed": SPLIT_SEED,
        "n_train_articles": len(train_docs), "n_dev_articles": len(dev_docs),
        "train_title_hashes_sha256": hashlib.sha256("\n".join(sorted(d["title"] for d in train_docs)).encode()).hexdigest(),
        "dev_title_hashes_sha256": hashlib.sha256("\n".join(sorted(d["title"] for d in dev_docs)).encode()).hexdigest(),
        "title_overlap": len({d["title"] for d in train_docs} & {d["title"] for d in dev_docs}),
        "tokenisation": "lowercase [a-z]+; rows independent; no subsampling; window +-2, span fully in-vocab",
        "vocab_size": VOCAB, "vocab_min_count": MIN_COUNT, "vocab_train_only": True,
        "vocab_words_sha256": hashlib.sha256("\n".join(vocab_words).encode()).hexdigest(),
        "train_token_coverage": in_train / raw_train, "dev_token_coverage": in_dev / raw_dev,
        "coverage_threshold_90pct_met": bool(in_train / raw_train >= 0.9 and in_dev / raw_dev >= 0.9),
        "n_valid_undirected_train": int(len(ti)), "n_valid_undirected_dev": int(len(di)),
        "n_train_directed_positives": int(len(train_pairs)), "n_dev_directed_pairs": int(len(dev_pairs)),
        "n_dev_docs_with_pairs": int(len(np.unique(dev_doc))), "symmetrised": True,
        "f_pair_smoothing": "add-0.5", "noise": "unigram^.75 train, with replacement, accidental hits allowed",
        "pair_sample_seed": seed, "hashes": {k: sha_array(v) for k, v in arrays.items()},
        "blind_final_available": False,
        "limits": "development only; official validation excluded because used for earlier tuning; no blind split",
    }
    return arrays, manifest, vocab_words


def save(arrays, manifest, vocab_words, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "arrays.npz", **arrays)
    (out / "vocab.json").write_text(json.dumps(vocab_words), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def load(out: Path):
    with np.load(out / "arrays.npz") as z:
        arrays = {k: z[k] for k in z.files}
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    if {k: sha_array(v) for k, v in arrays.items()} != manifest["hashes"]:
        raise ValueError("dataset array hash mismatch")
    return arrays, manifest, json.loads((out / "vocab.json").read_text(encoding="utf-8"))


def noise_for_epoch(nu: np.ndarray, n: int, r: int, seed: int, epoch: int) -> np.ndarray:
    return np.random.default_rng([seed, 7919, epoch]).choice(len(nu), size=(n, r), p=nu).astype(np.int32)
