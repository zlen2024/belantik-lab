"""Scores TEST-A ONCE (G6, G7, G9, controls). Refuses to run if the result exists or any arm is missing."""
import json
from pathlib import Path
import numpy as np
import evaluate as E, train as T
HERE = Path(__file__).resolve().parent; OUT = HERE / "test_a_result.json"; assert not OUT.exists(), "TEST-A already scored"
lr = lambda tag, D: json.loads((HERE / f"lr_{tag}_D{D}.json").read_text())["lr"]
arms = {}
for D in (8, 16, 32, 64):
    arms[f"w2v_D{D}"] = ("w2v", .5, [f"w2v_D{D}_s{s}_lr{lr('w2v', D)}" for s in range(3)]); arms[f"wheel_D{D}"] = ("wheel", .5, [f"wheel_D{D}_s{s}_K0.5_J1.0_lr{lr('wheel', D)}" for s in range(3)])
for D in (8, 32):
    arms[f"K0_D{D}"] = ("wheel", 0., [f"wheel_D{D}_s{s}_K0.0_J1.0_lr{lr('wheelK0', D)}" for s in range(3)]); arms[f"own_D{D}"] = ("wheel", .5, [f"wheel_D{D}_s{s}_K0.5_J1.0_own_lr{lr('wheelown', D)}" for s in range(3)])
    arms[f"shuffled_D{D}"] = ("wheel", .5, [f"wheel_D{D}_s{s}_K0.5_J1.0_shuf_lr{lr('wheel', D)}" for s in range(3)]); arms[f"J0_D{D}"] = ("wheel", .5, [f"wheel_D{D}_s{s}_K0.5_J0.0_lr{lr('wheel', D)}" for s in range(3)])
arms["sampled_D8"] = ("wheel", .5, [f"wheel_D8_s{s}_K0.5_J1.0_sampled_lr{lr('sampled', 8)}" for s in range(3)])
files = [T.RUNS / f"{f}.npz" for a in arms.values() for f in a[2]]; miss = [f.name for f in files if not f.exists()]; assert not miss, miss
W, res = {}, {}
for k, (arm, K, fs) in arms.items():
    r = [E.evaluate(np.load(T.RUNS / f"{f}.npz")["emb"], arm, "test", K=K, part=0) for f in fs]; doc = r[0]["doc"]
    W[k] = np.mean([x["win"] for x in r], 0); res[k] = dict(gain=float(W[k].mean() - .5), seeds=[x["auc"] - .5 for x in r]); print(k, res[k], flush=True)
def ratio(a, b): return dict(ratio=res[a]["gain"] / res[b]["gain"], ci95=E.boot_ratio(W[a], W[b], doc), per_seed=[x / y for x, y in zip(res[a]["seeds"], res[b]["seeds"])])
def diff(a, b, n=2000):
    _, i = np.unique(doc, return_inverse=True); k = i.max() + 1; s = np.bincount(i, W[a] - W[b], k); m = np.bincount(i, minlength=k); j = np.random.default_rng(7).integers(0, k, (n, k)); v = s[j].sum(1) / m[j].sum(1)
    return dict(diff=float((W[a] - W[b]).mean()), ci95=[float(x) for x in np.percentile(v, (2.5, 97.5))], per_seed=[x - y for x, y in zip(res[a]["seeds"], res[b]["seeds"])])
G6 = {f"D{D}": ratio(f"wheel_D{D}", f"w2v_D{D}") for D in (8, 16, 32, 64)}; G7 = ratio("sampled_D8", "wheel_D8"); G9 = diff("wheel_D32", "K0_D32")
ok = dict(G6=all(g["ratio"] >= .9 and min(g["per_seed"]) >= .8 for g in G6.values()) and G6["D8"]["ci95"][0] >= .85, G7=G7["ratio"] >= .9 and G7["ci95"][0] >= .85, G9=G9["ci95"][0] > 0 and min(G9["per_seed"]) > 0,
          controls=all(abs(res[f"{c}_D{D}"]["gain"]) <= .01 for c in ("shuffled", "J0") for D in (8, 32)))
OUT.write_text(json.dumps(dict(arms=res, G6=G6, G7=G7, sampled_over_w2v=ratio("sampled_D8", "w2v_D8"), G9=G9, K0_D8=diff("wheel_D8", "K0_D8"), passed=ok), indent=1)); print(json.dumps(dict(G6=G6, G7=G7, G9=G9, passed=ok), indent=1))
