"""Stage only the frozen WT103 training arrays for the SGNS GPU run."""
from pathlib import Path
import hashlib
import json

import numpy as np


def main():
    root = Path(__file__).resolve().parents[1] / "experiments/w2e/corpus103"
    source = root / "arrays10M.npz"
    target = root / "sgns_u100_train.npz"
    with np.load(source, allow_pickle=False) as data:
        np.savez(target, **{key: data[key] for key in ("train_pairs", "f_pair", "nu")})
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (source, target)}
    target.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest)


if __name__ == "__main__":
    main()
