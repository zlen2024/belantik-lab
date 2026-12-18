"""Measure exact single-query retrieval latency on the shared local vocabulary."""
import json
import os
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "4"

import numpy as np
from word_energy.w2e import scale_selector as selector

OUT = ROOT / "experiments/w2e/corpus103"
SELECTOR = OUT / "runs/selector_128_s17_295ca5d31b73/fields.npz"
WORD2VEC = OUT / "word2vec300_standard/word2vec300.npz"
WORDS = ("shut", "teaching", "information", "price", "quick", "happy", "bank", "water")


def top10(scores, anchor):
    scores[anchor] = -np.inf
    cutoff = np.partition(scores, -10)[-10]
    higher = np.flatnonzero(scores > cutoff)
    tied = np.flatnonzero(scores == cutoff)[:10 - len(higher)]
    ids = np.r_[higher, tied]
    return ids[np.lexsort((ids, -scores[ids]))]


def bench(query, anchors, repetitions=1):
    query(anchors[0])
    samples = []
    for _ in range(repetitions):
        for a in anchors:
            start = perf_counter()
            query(a)
            samples.append((perf_counter() - start) * 1e3)
    return {"median_ms": float(np.median(samples)), "p90_ms": float(np.percentile(samples, 90)),
            "queries": len(samples), "raw_ms": samples}


def main():
    vocab = json.loads((OUT / "vocab150k.json").read_text())
    with np.load(WORD2VEC, allow_pickle=False) as x:
        widx = {w: i for i, w in enumerate(x["vocab"].tolist())}
        common = [i for i, w in enumerate(vocab) if w in widx]
        start = perf_counter()
        vectors = np.ascontiguousarray(x["vectors"][[widx[vocab[i]] for i in common]], dtype=np.float32)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    w2v_prepare = perf_counter() - start
    idx = {vocab[i]: j for j, i in enumerate(common)}
    anchors = [idx[w] for w in WORDS]
    with np.load(SELECTOR, allow_pickle=False) as x:
        fields = np.ascontiguousarray(x["fields"][common])

    start = perf_counter()
    cache = [selector.visible_sqrt(fields, b) for b in range(selector.BLOCKS)]
    h = fields[:, selector.VISIBLE:selector.SPINS].astype(np.float64)
    normalizer = .5 * np.logaddexp(h, -h)
    selector_prepare = perf_counter() - start

    def cached(a):
        scores = np.zeros(len(fields), dtype=np.float64)
        for table in cache:
            scores += np.log(np.maximum(table @ table[a], 1e-30))
        mid = (h + h[a]) * .5
        scores += (np.logaddexp(mid, -mid) - normalizer - normalizer[a]).sum(axis=-1)
        return top10(scores, a)

    def uncached(a):
        return top10(selector.similarity(fields, [a])[0], a)

    def word2vec(a):
        return top10(vectors @ vectors[a], a)

    np.testing.assert_array_equal(cached(anchors[0]), uncached(anchors[0]))
    results = {"threads_requested": 4, "batch_size": 1, "shared_candidates": len(common), "anchors": WORDS,
               "word2vec300": {**bench(word2vec, anchors, 4), "prepare_seconds": w2v_prepare,
                               "cache_bytes": vectors.nbytes},
               "selector_cached": {**bench(cached, anchors, 3), "prepare_seconds": selector_prepare,
                                   "cache_bytes": sum(t.nbytes for t in cache) + h.nbytes + normalizer.nbytes},
               "selector_current": bench(uncached, anchors)}
    target = SELECTOR.parent / "retrieval_latency.json"
    target.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
