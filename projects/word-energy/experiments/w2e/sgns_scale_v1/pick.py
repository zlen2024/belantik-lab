"""python pick.py  -> lr of every arm on the new DEV: highest mean gain over seeds 0-2. Writes lr_choice.json. Says when the best lr is at an
edge of the grid that was trained (then train one more point). Never touches TEST."""
import json
from pathlib import Path
import numpy as np
import evaluate as E
HERE = Path(__file__).resolve().parent; MANY = HERE / "runs/many"; CACHE = HERE / "dev_scores.json"


def tag(i):
    return f"{i['arm']}_D{i['D']}" + ("" if i["arm"] == "w2v" else f"_K{i['K']}_J{i['J']}") + "_shuf" * i["shuffle"] + "_own" * (not i["shared"])


def table():
    """{tag: {lr: {seed: (file, index)}}}"""
    t = {}
    for f in sorted(MANY.glob("*.json")):
        if "limit" in f.name: continue
        i = json.loads(f.read_text())
        for n, (s, l) in enumerate(i["configs"]):
            d = t.setdefault(tag(i), {}).setdefault(float(l), {}); assert s not in d, (f.name, s, l); d[int(s)] = (f.with_suffix(".npz").name, n)
    return t


def emb(ref):
    return np.load(MANY / ref[0])["emb"][ref[1]]


if __name__ == "__main__":
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}; out = {}
    for k, lrs in table().items():
        arm = "w2v" if k.startswith("w2v") else "wheel"; K = float(k.split("_K")[1].split("_")[0]) if arm == "wheel" else .5; m = {}
        for l, seeds in lrs.items():
            if set(seeds) != {0, 1, 2}: continue
            for s, ref in seeds.items():
                key = f"{ref[0]}#{ref[1]}"
                if key not in cache:
                    e = emb(ref); cache[key] = E.evaluate(e, arm, "dev", K=K)["auc"] - .5 if np.isfinite(e).all() else -1.
            m[l] = [cache[f"{seeds[s][0]}#{seeds[s][1]}"] for s in (0, 1, 2)]
        CACHE.write_text(json.dumps(cache, indent=1)); b = max(m, key=lambda l: np.mean(m[l])); edge = b in (min(m), max(m)) and "shuf" not in k and "J0.0" not in k
        out[k] = dict(lr=b, dev_gain={str(l): m[l] for l in sorted(m)}, edge=edge); print(k, "lr", b, "EDGE" if edge else "", {l: round(float(np.mean(v)), 4) for l, v in sorted(m.items())}, flush=True)
    (HERE / "lr_choice.json").write_text(json.dumps(out, indent=1))
