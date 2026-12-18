"""Seeded synthetic corpus in the same array schema as the real data (integration evidence only)."""
from __future__ import annotations

import numpy as np

from word_energy.w2e import data as wdata


def make_arrays(seed: int = 3, V: int = 60, topics: int = 5, docs: int = 80, doc_len: int = 200, n_pairs: int = 6000):
    rng = np.random.default_rng(seed)
    topic_of = np.arange(V) % topics
    zipf = 1.0 / (1 + np.arange(V)) ** 0.8
    ids, doc = [], []
    for d in range(docs):
        t = d % topics
        w = zipf * np.where(topic_of == t, 6.0, 1.0)
        w /= w.sum()
        ids.extend(rng.choice(V, size=doc_len, p=w))
        doc.extend([d] * doc_len)
    ids, doc = np.asarray(ids, np.int32), np.asarray(doc, np.int32)
    split = docs * 3 // 4
    tr = doc < split
    ti, tj = wdata.valid_pairs(np.where(tr, ids, -1), doc)
    di, dj = wdata.valid_pairs(np.where(~tr, ids, -1), doc)
    pick = rng.integers(0, len(ti), size=n_pairs // 2)
    a, b = ids[ti[pick]], ids[tj[pick]]
    train_pairs = np.concatenate([np.stack([a, b], 1), np.stack([b, a], 1)]).astype(np.int32)
    da, db = ids[di], ids[dj]
    dev_pairs = np.concatenate([np.stack([da, db], 1), np.stack([db, da], 1)]).astype(np.int32)
    dev_doc = np.concatenate([doc[di]] * 2).astype(np.int32)
    count = np.bincount(ids[tr], minlength=V).astype(np.int64) + 1
    pc = np.bincount(train_pairs[:, 1], minlength=V).astype(np.float64)
    f_pair = (pc + 0.5) / (pc.sum() + 0.5 * V)
    nu = count.astype(np.float64) ** 0.75
    nu /= nu.sum()
    arrays = {"train_pairs": train_pairs, "train_doc": np.concatenate([doc[ti[pick]]] * 2).astype(np.int32),
              "dev_pairs": dev_pairs, "dev_doc": dev_doc, "word_count": count, "f_pair": f_pair, "nu": nu}
    manifest = {"source": f"synthetic topic grammar seed={seed}", "vocab_size": V, "n_train_directed_positives": len(train_pairs),
                "n_dev_directed_pairs": len(dev_pairs), "synthetic": True, "hashes": {k: wdata.sha_array(v) for k, v in arrays.items()},
                "dev_token_coverage": 1.0, "train_token_coverage": 1.0, "limits": "synthetic integration evidence only"}
    return arrays, manifest, [f"w{i}" for i in range(V)]
