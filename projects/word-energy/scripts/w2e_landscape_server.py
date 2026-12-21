"""Read-only local explorer for the exported Word2Energy v1 checkpoint."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from itertools import product
from pathlib import Path
import sys

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from word_energy.w2e.portable_embedding import EnergyEmbedding

MODEL = ROOT / "models/word2energy-v1"
UI = ROOT / "ui/landscape"
GRAY = [n ^ (n >> 1) for n in range(8)]
BITS = [tuple(1 if (n >> j) & 1 else -1 for j in (2, 1, 0)) for n in GRAY]
STATES = np.array([x + y for y in BITS for x in BITS], dtype=np.float64)
BLOCKS = 21


def word_statistics(model: EnergyEmbedding, word: str) -> dict:
    params = model.parameters(word)
    fields = params["visible_bias"].astype(np.float64)
    coupling = params["selector_coupling"].astype(np.float64)
    selector = params["selector_bias"].astype(np.float64)
    leaves = fields[:126].reshape(BLOCKS, 6)
    conditional = selector[:, None] + coupling @ STATES.T
    # F(v) = -log sum_h exp(-E(v,h)); the selector is exactly marginalized.
    negative_free_energy = leaves @ STATES.T + np.logaddexp(conditional, -conditional)
    log_prob = negative_free_energy - logsumexp(negative_free_energy, axis=1)[:, None]
    probability = np.exp(log_prob)
    relative_energy = -log_prob + log_prob.max(axis=1)[:, None]
    visible_mean = (probability @ STATES).reshape(-1)
    selector_mean = np.sum(probability * np.tanh(conditional), axis=1)
    free = fields[126:]
    free_log_prob = free[:, None] * np.array([-1., 1.]) - np.logaddexp(free, -free)[:, None]
    entropy = -np.sum(probability * log_prob, axis=1) / np.log(2.)
    mode = np.argmax(probability, axis=1)
    return {
        "word": word,
        "energy": relative_energy.reshape(BLOCKS, 8, 8),
        "negative_log_probability": (-log_prob).reshape(BLOCKS, 8, 8),
        "probability": probability.reshape(BLOCKS, 8, 8),
        "entropy": entropy,
        "mode": mode,
        "visible_mean": np.r_[visible_mean, np.tanh(free)],
        "selector_mean": selector_mean,
        "prob_flat": probability,
        "free_prob": np.exp(free_log_prob),
    }


def compare(model: EnergyEmbedding, words: list[str]) -> dict:
    stats = [word_statistics(model, w) for w in words]
    roots = np.sqrt(np.stack([s["prob_flat"] for s in stats]))
    free_roots = np.sqrt(np.stack([s["free_prob"] for s in stats]))
    block_bc = np.einsum("abc,dbc->adb", roots, roots)
    free_bc = np.einsum("abc,dbc->adb", free_roots, free_roots)
    block_distance = -np.log(np.clip(block_bc, 1e-300, 1.))
    distance = block_distance.sum(axis=-1) - np.log(np.clip(free_bc, 1e-300, 1.)).sum(axis=-1)
    distance = (distance + distance.T) / 2.
    np.fill_diagonal(distance, 0.)
    pair_count = max(1, len(words) * (len(words) - 1))
    variation = block_distance.sum(axis=(0, 1)) / pair_count
    result = []
    for stat in stats:
        result.append({key: value.tolist() if isinstance(value, np.ndarray) else value
                       for key, value in stat.items() if key not in {"prob_flat", "free_prob"}})
    return {"words": result, "distance": distance.tolist(),
            "hellinger": np.sqrt(-np.expm1(-distance)).tolist(),
            "block_variation": variation.tolist(), "recommended_block": int(np.argmax(variation)),
            "states": STATES.astype(int).reshape(8, 8, 6).tolist(),
            "axis_labels": ["".join("+" if s == 1 else "−" for s in row) for row in BITS]}


def create_app() -> Flask:
    model = EnergyEmbedding(MODEL)
    sorted_words = sorted(model.vocab)
    app = Flask(__name__, static_folder=None)

    @app.get("/")
    def index():
        return send_from_directory(UI, "index.html")

    @app.get("/api/info")
    def info():
        return jsonify(model.config)

    @app.get("/api/suggest")
    def suggest():
        term = request.args.get("q", "").strip().lower()[:100]
        if not term:
            return jsonify([])
        start = bisect_left(sorted_words, term)
        matches = [w for w in sorted_words[start:start + 30] if w.startswith(term)]
        return jsonify(matches[:8])

    @app.post("/api/compare")
    def compare_words():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("words"), list):
            return jsonify(error="Enter a list of words."), 400
        if len(payload["words"]) > 8 or any(not isinstance(w, str) or len(w) > 100 for w in payload["words"]):
            return jsonify(error="Enter up to eight words, each under 100 characters."), 400
        words = list(dict.fromkeys(w.strip().lower() for w in payload["words"] if w.strip()))
        if not words:
            return jsonify(error="Enter at least one word."), 400
        known = [w for w in words if w in model.index]
        missing = [w for w in words if w not in model.index]
        if not known:
            return jsonify(error="None of those words are in the v1 vocabulary.", missing=missing), 404
        result = compare(model, known)
        result["missing"] = missing
        return jsonify(result)

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    create_app().run(host="127.0.0.1", port=args.port, threaded=True, use_reloader=False)
