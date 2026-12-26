"""Scores DEV for runs downloaded from Modal (.raw.txt -> .json)."""
import json, big as G, numpy as np
from pipe import dev_set
d, n, _ = dev_set(G.V)
for p in sorted((G.H / "runs").glob("reads*.raw.txt")):
    f = p.with_name(p.name.replace(".raw.txt", ".json"))
    if not f.exists(): i = json.loads(p.read_text()); i["dev"] = [float(G.auc(np.load(f.with_suffix(".npz"))["emb"][0], i, d, n).mean())]; f.write_text(json.dumps(i, indent=1)); print(f.stem, i["dev"])
