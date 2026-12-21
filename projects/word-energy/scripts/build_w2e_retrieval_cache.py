"""Build a local float32 retrieval cache from Word2Energy v1 weights.

Each row contains sqrt probabilities for 21 modules (64 configurations each)
and two independent spins (two configurations each). The cache is derived from
the immutable checkpoint and is not part of the embedding weights.
"""
from pathlib import Path
import hashlib
import json
import os
import sys
import time

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "4"

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from word_energy.w2e.portable_embedding import EnergyEmbedding
from word_energy.tracking import sha256_file

MODEL = ROOT / "models/word2energy-v1"
CACHE = MODEL / "retrieval_cache.f32"
MANIFEST = MODEL / "retrieval_cache.json"
GRAY = [n ^ (n >> 1) for n in range(8)]
BITS = [tuple(1 if (n >> j) & 1 else -1 for j in (2, 1, 0)) for n in GRAY]
STATES = np.asarray([x + y for y in BITS for x in BITS], dtype=np.float64)
ROW_WIDTH = 21 * 64 + 4


def build() -> None:
    start = time.perf_counter()
    model = EnergyEmbedding(MODEL)
    weights = model.weights
    n = len(model.vocab)
    temp = CACHE.with_suffix(".tmp")
    output = np.memmap(temp, mode="w+", dtype="<f4", shape=(n, ROW_WIDTH))
    for lo in range(0, n, 2500):
        sl = slice(lo, min(n, lo + 2500))
        h = weights["visible_bias"][sl].astype(np.float64)
        j = weights["selector_coupling"][sl].astype(np.float64)
        a = weights["selector_bias"][sl].astype(np.float64)
        leaves = h[:, :126].reshape(-1, 21, 6)
        cond = j @ STATES.T + a[..., None]
        logits = leaves @ STATES.T + np.logaddexp(cond, -cond)
        p = np.exp(.5 * (logits - logsumexp(logits, axis=-1, keepdims=True)))
        free = h[:, 126:]
        free_lp = free[..., None] * np.array([-1., 1.]) - np.logaddexp(free, -free)[..., None]
        output[sl, :1344] = p.reshape(-1, 1344)
        output[sl, 1344:] = np.exp(.5 * free_lp).reshape(-1, 4)
        if lo % 25000 == 0:
            print(f"Built {sl.stop:,}/{n:,} rows", flush=True)
    output.flush()
    del output
    temp.replace(CACHE)
    manifest = {
        "format": "word2energy-retrieval-f32-v1", "rows": n, "columns": ROW_WIDTH,
        "dtype": "little-endian float32", "bytes": CACHE.stat().st_size,
        "source_model_sha256": sha256_file(MODEL / "model.safetensors"),
        "source_vocab_sha256": sha256_file(MODEL / "vocab.json"),
        "cache_sha256": sha256_file(CACHE),
        "seconds": time.perf_counter() - start,
        "distance": "negative log Bhattacharyya overlap summed across independent blocks",
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    build()
