"""Scores TEST-2 ONCE for D=24 and D=48. lr was chosen on the OLD v1 DEV (old_dev_scores.json). Lock first; nothing printed before the file exists."""
import hashlib, json, chain as C, rw, jax, jax.numpy as jnp, numpy as np
from pathlib import Path
from evaluate import boot_ratio
H = Path(__file__).resolve().parent; OUT, LOCK = H / "test_result.json", H / "test_opened.lock"; assert not OUT.exists() and not LOCK.exists(), "already opened"
S = json.loads((H / "old_dev_scores.json").read_text()); T = {}
for p in sorted((H / "runs/many").glob("*.json")):
    i = json.loads(p.read_text())
    for n, (s, l) in enumerate(i["configs"]): T.setdefault((i["arm"], i["D"], i["K"] if i["arm"] != "w2v" else 1., i["J"], i["shuffle"]), {}).setdefault(l, {})[s] = (p.with_suffix(".npz"), n)
best = lambda a, D, K: float(max(S[f"{a}|{D}|{K}"], key=lambda l: np.mean(list(S[f"{a}|{D}|{K}"][l].values()))))
arms = {f"{a}_K{K}_D{D}": (a, D, K, 1., False, best(a, D, K)) for D in (24, 48) for a, K in (("w2v", 1.), ("own", 1.), ("own", 0.), ("sampled", 1.), ("sampled", 0.))}
arms |= {"J0_D24": ("sampled", 24, 1., 0., False, best("sampled", 24, 1.)), "shuffled_D24": ("sampled", 24, 1., 1., True, best("sampled", 24, 1.))}
miss = [k for k, a in arms.items() if set(T.get(a[:5], {}).get(a[5], {})) != {0, 1, 2}]; assert not miss, miss
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); LOCK.write_text(json.dumps({str(p): sha(p) for p in [H / "runs/test2.npz", H / "chain.py", H / "test_final.py", H / "PROTOCOL.md", H / "old_dev_scores.json"] + sorted({T[a[:5]][a[5]][s][0] for a in arms.values() for s in range(3)})}, indent=1))
z = np.load(H / "runs/test2.npz"); P, N, doc = z["test_pairs"], z["test_neg"], z["test_doc"]; W, R = {}, {}
for k, (a, D, K, J, sh, lr) in arms.items():
    f = jax.jit(lambda h, g: (h * g).sum(1) if a == "w2v" else rw.marginals(rw.log_R(h, g, 3) + rw.field_f(D // 3, K), K).mean(1)); ws = []
    for s in range(3):
        p, n = T[a, D, K, J, sh][lr][s]; e = jnp.asarray(np.load(p)["emb"][n]); q = np.asarray(f(e[0][P[:, 0]], e[1][P[:, 1]])); w = 0.
        for j in range(N.shape[1]): t = np.asarray(f(e[0][P[:, 0]], e[1][N[:, j]])); w = w + (q > t) + .5 * (q == t)
        ws.append(w / N.shape[1])
    W[k] = np.mean(ws, 0); R[k] = dict(lr=lr, gain=float(W[k].mean() - .5), seeds=[float(w.mean() - .5) for w in ws]); print("scored", k, flush=True)
ratio = lambda a, b: dict(ratio=R[a]["gain"] / R[b]["gain"], ci95=boot_ratio(W[a], W[b], doc), per_seed=[x / y for x, y in zip(R[a]["seeds"], R[b]["seeds"])])
def diff(a, b, B=2000):
    _, i = np.unique(doc, return_inverse=True); k = i.max() + 1; s = np.bincount(i, W[a] - W[b], k); m = np.bincount(i, minlength=k); j = np.random.default_rng(7).integers(0, k, (B, k)); v = s[j].sum(1) / m[j].sum(1)
    return dict(diff=float((W[a] - W[b]).mean()), ci95=[float(x) for x in np.percentile(v, (2.5, 97.5))], per_seed=[x - y for x, y in zip(R[a]["seeds"], R[b]["seeds"])])
res = {}
for D in (24, 48):
    res[f"H1_sampled/exact_D{D}"] = ratio(f"sampled_K1.0_D{D}", f"own_K1.0_D{D}"); res[f"H2_chain_sampled_D{D}"] = diff(f"sampled_K1.0_D{D}", f"sampled_K0.0_D{D}"); res[f"H3_exact/w2v_D{D}"] = ratio(f"own_K1.0_D{D}", f"w2v_K1.0_D{D}")
    res[f"sampled/w2v_D{D}"] = ratio(f"sampled_K1.0_D{D}", f"w2v_K1.0_D{D}"); res[f"chain_exact_D{D}"] = diff(f"own_K1.0_D{D}", f"own_K0.0_D{D}")
big = all(R[f"{a}_K1.0_D{D}"]["gain"] >= .03 for a in ("own", "w2v") for D in (24, 48)); ok = {}
for k, v in res.items():
    if k[:2] in ("H1", "H3"): ok[k] = big and v["ratio"] >= .9 and v["ci95"][0] >= .85 and min(v["per_seed"]) >= .8
    if k[:2] == "H2": ok[k] = v["ci95"][0] > 0 and min(v["per_seed"]) > 0
ok["controls"] = max(abs(R[k]["gain"]) for k in ("J0_D24", "shuffled_D24")) <= .01
OUT.write_text(json.dumps(dict(passed=ok, results=res, arms=R), indent=1)); print(json.dumps(dict(passed=ok, results=res, gains={k: v["gain"] for k, v in R.items()}), indent=1))
