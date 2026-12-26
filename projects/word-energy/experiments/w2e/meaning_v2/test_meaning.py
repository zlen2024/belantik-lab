"""One-time scoring. See PROTOCOL.md."""
import hashlib, json, numpy as np
from metric import *
S = H.parent / "sgns_vocab5k_v1"; OUT = H / "result.json"; assert not OUT.exists(), "already scored"; steps = json.loads((S / "test_result.json").read_text())["steps"]
key = dict(w2v=("w2v", 1., 1., False), exact_K125=("own", 1.25, 1., False), exact_K0=("own", 0., 1., False), spin_K125=("reads", 1.25, 1., False), spin_K0=("reads", 0., 1., False), J0=("reads", 1.25, 0., False), shuffled=("reads", 1.25, 1., True)); T = {}; F = {}
for p in sorted((S / "runs").glob("*.json")):
    i = json.loads(p.read_text())
    if i["arm"] == "surr": continue
    for a, k in key.items():
        if k == (i["arm"], i["K"], i["J"], i["shuffle"]) and i["step"] == steps[a]:
            for n, s in enumerate(i["seeds"]): T.setdefault(a, {})[s] = (p.with_suffix(".npz"), n)
assert all(set(T[a]) == ({0} if a in ("J0", "shuffled") else {0, 1, 2}) for a in key), T
def sim(a, s, how):
    p, n = T[a][s]; F[p.name] = hashlib.sha256(p.read_bytes()).hexdigest(); e = np.load(p)["emb"][n].astype(np.float32); u = e[0] if how == "B" else e[0] + e[1]; u = u - u.mean(0) if how == "A" else u; u /= np.linalg.norm(u, axis=1, keepdims=True); return u @ u.T
ci = lambda d: [float(x) for x in np.percentile(d, (2.5, 97.5))]; kinds = ("usage", "men", "simlex", "wordsim"); M = {k: Metric(k) for k in kinds}; P = {}
for a in key:
    for how in "AB":
        for s in sorted(T[a]):
            m = sim(a, s, how)
            for k in kinds: P.setdefault((k, how, a), []).append(M[k](m))
    print("scored", a, flush=True)
res = {}
for k in kinds:
    for how in "AB":
        E = {a: float(np.mean([x for x, _ in P[k, how, a]])) for a in key}; B = {a: np.mean([b for _, b in P[k, how, a]], 0) for a in key}; sd = {a: [x for x, _ in P[k, how, a]] for a in key}; o = dict(arms={a: dict(rho=E[a], ci95=ci(B[a]), seeds=sd[a]) for a in key}, diff={}, ratio={})
        for a, b in (("spin_K125", "w2v"), ("spin_K125", "exact_K125"), ("exact_K125", "w2v"), ("spin_K125", "spin_K0"), ("spin_K125", "J0"), ("spin_K125", "shuffled")): o["diff"][f"{a} - {b}"] = dict(diff=E[a] - E[b], ci95=ci(B[a] - B[b]), per_seed=[x - y for x, y in zip(sd[a], sd[b])]); o["ratio"][f"{a} / {b}"] = dict(ratio=E[a] / E[b], ci95=ci(B[a] / B[b]))
        res[f"{k}_{how}"] = o
u = res["usage_A"]; r = u["ratio"]["spin_K125 / w2v"]; c = u["diff"]["spin_K125 - spin_K0"]; ok = dict(N1=u["arms"]["spin_K125"]["ci95"][0] > 0 and all(u["diff"][f"spin_K125 - {b}"]["ci95"][0] > 0 for b in ("J0", "shuffled")), N2=r["ratio"] >= .9 and r["ci95"][0] >= .85, N3=c["ci95"][0] > 0 and min(c["per_seed"]) > 0, N4=res["men_A"]["arms"]["spin_K125"]["ci95"][0] > 0)
def verdict(k): d = [res[f"{k}_{x}"]["diff"]["spin_K125 - w2v"]["ci95"] for x in "AB"]; return "menang" if min(x[0] for x in d) > 0 else "kalah" if max(x[1] for x in d) < 0 else "tidak konsisten atau tidak dapat dibezakan"
near = {}
for a in ("w2v", "spin_K125"):
    m = sim(a, 0, "A")
    for q in "music war river team king church film doctor money red car happy".split():
        if q in IDX: near.setdefault(q, {})[a] = [WORDS[i] for i in np.argsort(-m[IDX[q]]) if i != IDX[q]][:6]
OUT.write_text(json.dumps(dict(passed=ok, verdict={k: verdict(k) for k in ("usage", "men")}, neighbours=near, results=res, pairs={k: len(M[k].i) for k in kinds}, weights_sha256=F), indent=1)); print(ok, {k: verdict(k) for k in ("usage", "men")})
for n, o in res.items():
    print("==", n, {a: round(v["rho"], 3) for a, v in o["arms"].items()})
    for d in ("spin_K125 - w2v", "spin_K125 - spin_K0"): v = o["diff"][d]; print("  ", d, round(v["diff"], 3), np.round(v["ci95"], 3), np.round(v["per_seed"], 3))
print(r); [print(q, v) for q, v in near.items()]
