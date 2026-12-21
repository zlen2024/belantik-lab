"""Standalone loader for a Word2Energy v1 embedding export."""
from pathlib import Path
import json
import numpy as np
from safetensors.numpy import load_file


class EnergyEmbedding:
    def __init__(self, path):
        path = Path(path)
        self.config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        self.vocab = json.loads((path / "vocab.json").read_text(encoding="utf-8"))
        self.index = {word: i for i, word in enumerate(self.vocab)}
        self.weights = load_file(str(path / "model.safetensors"))
        self.graph = json.loads((path / "pair_graph.json").read_text(encoding="utf-8"))

    def parameters(self, word):
        """Return visible fields, selector fields and selector-leaf couplings."""
        i = self.index[word]
        return {name: self.weights[name][i].copy()
                for name in ("visible_bias", "selector_bias", "selector_coupling")}

    def energy(self, word, spins):
        """Dimensionless beta*E for a word, spin order 128 visible + 21 selector."""
        p = self.parameters(word)
        values = np.asarray(spins)
        if values.shape[-1] != 149 or not np.all((values == -1) | (values == 1)):
            raise ValueError("Expected 149 spins in {-1,+1}")
        visible, selector = values[..., :128], values[..., 128:]
        leaves = visible[..., :126].reshape(values.shape[:-1] + (21, 6))
        return -(visible @ p["visible_bias"] + selector @ p["selector_bias"]
                 + np.sum(leaves*p["selector_coupling"]*selector[..., :, None], axis=(-1, -2)))

    def pair_ising(self, left, right):
        """Pair-program parameters in logical order, with symmetric Ising J."""
        a, b = self.parameters(left), self.parameters(right)
        bias = np.concatenate([a["visible_bias"], a["selector_bias"],
                               b["visible_bias"], b["selector_bias"]])
        weights = np.concatenate([a["selector_coupling"].ravel(),
                                  b["selector_coupling"].ravel(),
                                  self.weights["cross_coupling"]])
        return {"bias": bias, "weights": weights, "edges": np.asarray(self.graph["edges"]),
                "coordinates": np.asarray(self.graph["coordinates"]), "beta": 1.,
                "color": np.asarray(self.graph["color"])}
