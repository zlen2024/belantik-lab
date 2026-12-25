"""One-time scoring of the existing chain embeddings for word similarity. See PROTOCOL.md."""
import hashlib, json
from pathlib import Path
import numpy as np
from metric import *
H = Path(__file__).resolve().parent; C = H.parent / "sgns_chain_v1"; OUT = H / "result.json"; assert not OUT.exists(), "already scored"
S = json.loads((C / "old_dev_scores.json").read_text()); T = {}; F = {}
for p in sorted((C / "runs/many").glob("*.json")):
    i = json.loads(p.read_text())
    for n, (s, l) in enumerate(i["configs"]): T.setdefault((i["arm"], i["D"], i["K"] if i["arm"] != "w2v" else 1., i["J"], i["shuffle"]), {}).setdefault(l, {})[s] = (p.with_suffix(".npz"), n)
best = lambda a, D, K: float(max(S[f"{a}|{D}|{K}"], key=lambda l: np.mean(list(S[f"{a}|{D}|{K}"][l].values()))))
arms = {f"{a}_K{K}_D{D}": (a, D, K, 1., False, best(a, D, K)) for D in (24, 48) for a, K in (("w2v", 1.), ("own", 1.), ("own", 0.), ("sampled", 1.), ("sampled", 0.))}
arms |= {"J0_D24": ("sampled", 24, 1., 0., False, best("sampled", 24, 1.)), "shuffled_D24": ("sampled", 24, 1., 1., True, best("sampled", 24, 1.))}
Q = json.loads((C / "test_result.json").read_text())["arms"]; assert all(Q[k]["lr"] == a[5] for k, a in arms.items())
def cos(k, s):
    a = arms[k]; p, n = T[a[:5]][a[5]][s]; F[p.name] = hashlib.sha256(p.read_bytes()).hexdigest(); u = np.load(p)["emb"][n][0].astype(float); u /= np.linalg.norm(u, axis=1, keepdims=True); return u @ u.T
sims = {k: [cos(k, s) for s in range(3)] for k in arms}; ci = lambda d: [float(x) for x in np.percentile(d, (2.5, 97.5))]; res = {}
for name, kind, part in (("usage", "usage", 1), ("usage_raw", "usage", 0), ("men", "men", 1), ("men_raw", "men", 0)):
    m = Metric(kind, part); E, B, SD = {}, {}, {}
    for k, v in sims.items(): r = [m(x) for x in v]; SD[k] = [a for a, _ in r]; E[k] = float(np.mean(SD[k])); B[k] = np.mean([b for _, b in r], 0)
    o = dict(arms={k: dict(rho=E[k], ci95=ci(B[k]), seeds=SD[k]) for k in arms}, diff={}, ratio={})
    for D in (24, 48):
        for a, b in (("sampled_K1.0", "w2v_K1.0"), ("sampled_K1.0", "own_K1.0"), ("sampled_K1.0", "sampled_K0.0"), ("own_K1.0", "own_K0.0"), ("own_K1.0", "w2v_K1.0")):
            a, b = f"{a}_D{D}", f"{b}_D{D}"; o["diff"][f"{a} - {b}"] = dict(diff=E[a] - E[b], ci95=ci(B[a] - B[b]), per_seed=[x - y for x, y in zip(SD[a], SD[b])]); o["ratio"][f"{a} / {b}"] = dict(ratio=E[a] / E[b], ci95=ci(B[a] / B[b]))
    for b in ("J0_D24", "shuffled_D24"): a = "sampled_K1.0_D24"; o["diff"][f"{a} - {b}"] = dict(diff=E[a] - E[b], ci95=ci(B[a] - B[b]))
    res[name] = o
u, D48 = res["usage"], "sampled_K1.0_D48"; w = u["diff"][D48 + " - w2v_K1.0_D48"]["ci95"]; r = u["ratio"][D48 + " / w2v_K1.0_D48"]; c = u["diff"][D48 + " - sampled_K0.0_D48"]
ok = dict(M1=u["arms"][D48]["ci95"][0] > 0 and all(u["diff"][f"sampled_K1.0_D24 - {b}"]["ci95"][0] > 0 for b in ("J0_D24", "shuffled_D24")), M2=r["ratio"] >= .9 and r["ci95"][0] >= .8, M2_verdict="kalah" if w[1] < 0 else "menang" if w[0] > 0 else "tidak dapat dibezakan", M3=c["ci95"][0] > 0 and min(c["per_seed"]) > 0, M4=res["men"]["arms"][D48]["ci95"][0] > 0)
near = {q: {k: [WORDS[i] for i in np.argsort(-sims[k][0][IDX[q]]) if i != IDX[q]][:5] for k in ("w2v_K1.0_D48", D48)} | {"rujukan": [WORDS[i] for i in np.argsort(-REF[IDX[q]]) if i != IDX[q]][:5]} for q in "music war river team king church north film".split() if q in IDX}
OUT.write_text(json.dumps(dict(passed=ok, neighbours=near, results=res, weights_sha256=F), indent=1)); print(json.dumps(ok, indent=1))
for n in ("usage", "men", "usage_raw"):
    print("==", n); [print(f"{k:20s} {v['rho']:.3f} [{v['ci95'][0]:.3f} {v['ci95'][1]:.3f}]", np.round(v["seeds"], 3)) for k, v in res[n]["arms"].items()]
    [print(k, round(v["diff"], 4), np.round(v["ci95"], 4), np.round(v.get("per_seed", []), 4)) for k, v in res[n]["diff"].items()]; [print(k, round(v["ratio"], 3), np.round(v["ci95"], 3)) for k, v in res[n]["ratio"].items()]
for q, v in near.items(): print(q, v)
