"""Export the existing v1 arrays to an Equinox checkpoint."""
from pathlib import Path
import sys
import equinox as eqx
import jax.numpy as jnp
import numpy as np
from safetensors.numpy import load_file


class WordEnergy(eqx.Module):
    visible_bias: jnp.ndarray
    selector_bias: jnp.ndarray
    selector_coupling: jnp.ndarray
    cross_coupling: jnp.ndarray
    pair_logit_bias: jnp.ndarray


def load_eqx(path):
    shapes = ((150000, 128), (150000, 21), (150000, 21, 6), (128,), (1,))
    template = WordEnergy(*(np.empty(shape, dtype=np.float32) for shape in shapes))
    model = eqx.tree_deserialise_leaves(str(path), template)
    return {name: np.asarray(getattr(model, name)) for name in WordEnergy.__annotations__}


def main():
    root = Path(__file__).resolve().parent
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "word2energy-v1.eqx"
    weights = load_file(str(root / "model.safetensors"))
    names = tuple(WordEnergy.__annotations__)
    model = WordEnergy(*(jnp.asarray(weights[n]) for n in names))
    with output.open("xb") as file:
        eqx.tree_serialise_leaves(file, model)
    restored = eqx.tree_deserialise_leaves(str(output), model)
    for name in names:
        np.testing.assert_array_equal(np.asarray(getattr(restored, name)), weights[name])
    print(f"Saved and verified {output}")


if __name__ == "__main__":
    main()
