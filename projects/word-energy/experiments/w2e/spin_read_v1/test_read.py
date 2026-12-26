"""One-time test. See PROTOCOL.md."""
import hashlib, json, importlib.util
from search import *
sys.path.insert(0, str(H.parents[2])); import big as G, pipe
from titles import FILES, articles, h as th
from scripts.build_wikitext2_document_data import TOK
DRY = "--dry" in sys.argv; OUT, LOCK = H / "result.json", H / "opened.lock"; ND = S5 / "runs/data"
if DRY: OUT, LOCK = H / "runs/dry.json", H / "runs/dry.lock"
assert DRY or not (OUT.exists() or LOCK.exists()), "already opened"; sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
ms = importlib.util.spec_from_file_location("metric2", H.parent / "meaning_v2/metric.py"); mt = importlib.util.module_from_spec(ms); ms.loader.exec_module(mt)
NP, SW, NU, NQ, SEEDS = (2000, 64, 4000, 2, (0,)) if DRY else (40_000, 1024, 100_000, 50, (0, 1, 2))
if DRY: d, n, doc = pipe.dev_set(5000, NP, 4); tsha = "dev"
else:
    LOCK.write_text(json.dumps({p.name: sha(p) for p in (H / "PROTOCOL.md", H / "readout.py", H / "search.py", H / "test_read.py")} | {f"seed{s}": sha(S5 / f"runs/reads_D48_K1.25_J1.0_st-14.0_p4792320_s{s}.npz") for s in SEEDS}, indent=1))
    T = json.loads((ND / "split.json").read_text())["train"][-300:]; rank = {w: i for i, w in enumerate(np.load(ND / "vocab.npz")["words"].tolist())}; got = {t: [] for t in T}
    for p in FILES:
        for t, rows in articles(p):
            if t in got and len(rows) >= 5: got[t].extend(x for r in rows for x in [rank.get(w, 65535) for w in TOK.findall(r.lower())] + [65534])
    a = [np.array(got[t], np.uint16) for t in T]; assert all(map(len, a)); tsha = th(T); pipe.HERE = H / "runs"; [(np.concatenate(a).tofile(H / "runs/tok_test.bin"), np.save(H / "runs/art_test.npy", np.r_[0, np.cumsum([len(x) for x in a])]), np.savez(H / "runs/vocab.npz", count=np.load(ND / "vocab.npz")["count"]))]
    d, n, doc = pipe.dev_set(5000, NP, 4, part="test")
ci = lambda v: [float(x) for x in np.percentile(v, (2.5, 97.5))]; a, b = np.concatenate([d[:, 0]] * 5), np.concatenate([d[:, 1]] + [n[:, k] for k in range(4)]); N = len(d)
win = lambda s: np.mean([(s[:N] > s[k * N:(k + 1) * N]) + .5 * (s[:N] == s[k * N:(k + 1) * N]) for k in range(1, 5)], 0) - .5; _, ix = np.unique(doc, return_inverse=True); K = ix.max() + 1; B = np.random.default_rng(7).multinomial(K, np.ones(K) / K, 2000).astype(float); art = lambda w: B @ np.bincount(ix, w, K)
r = np.random.default_rng(2026); ui, uj = r.integers(0, 5000, (2, NU * 11 // 10)); k = ui != uj; ui, uj = np.minimum(ui, uj)[k][:NU], np.maximum(ui, uj)[k][:NU]; used = set(np.random.default_rng(22).choice(5000, 26, replace=False)); qs = np.array([q for q in r.permutation(5000) if q not in used][:NQ])
class Sub(mt.Metric):
    """usage metric restricted to a list of pairs"""
    def __init__(self, i, j): self.pair = (i, j, mt.REF[i, j]); o = mt.human; mt.human = lambda k: self.pair; super().__init__("sub"); mt.human = o; self.P, self.n, self.sy, self.yy = self.P[:1000].copy(), self.n[:1000], self.sy[:1000], self.yy[:1000]      # 1,000 draws: memory
    def __call__(self, x): return super().__call__(Flat(x))
class Flat:
    def __init__(self, x): self.x = x
    def __getitem__(self, k): return self.x
mt.V = 5000; men = mt.human("men"); 
class Men(Sub):
    def __init__(self): self.pair = men; o = mt.human; mt.human = lambda k: men; super(Sub, self).__init__("men"); mt.human = o
MU = None; R = dict(host=[], spin=[], w2v=[], usage_cos=[], usage_spin=[], men_cos=[], men_spin=[], recall=[]); near = {}; MM = Men(); chunks = np.array_split(np.arange(NU), 4 if not DRY else 1); MS = [Sub(ui[c], uj[c]) for c in chunks]
W2 = np.load(S5 / "runs/w2v_D48_K1.0_J1.0_st0.1_p4792320_s012.npz")["emb"]
for s in SEEDS:
    t = time.time(); raw = np.load(S5 / f"runs/reads_D48_K1.25_J1.0_st-14.0_p4792320_s{s}.npz")["emb"][0]; e = emb(s); key = jax.random.key(100 + s)
    R["host"].append(G.auc(raw, dict(arm="reads", K=1.25, D=48, step=-14.), d, n)); R["w2v"].append(G.auc(W2[s], dict(arm="w2v", K=1., D=48, step=.1), d, n)); R["spin"].append(win(sampled(key, e[0], e[1], a, b, SW)))
    U = fields(e); u = U / np.linalg.norm(U, axis=1, keepdims=True); f = jax.random.split(key, 4); x = sampled(f[1], U, U, ui, uj, SW).astype(np.float64); y = sampled(f[2], U, U, men[0], men[1], SW, B=1024).astype(np.float64)
    R["usage_spin"].append([m(x[c]) for m, c in zip(MS, chunks)]); R["usage_cos"].append([m((u[ui[c]] * u[uj[c]]).sum(1)) for m, c in zip(MS, chunks)]); R["men_spin"].append(MM(y)); R["men_cos"].append(MM((u[men[0]] * u[men[1]]).sum(1)))
    V5 = 5000; c1 = sampled(f[3], U, U, np.repeat(qs, V5), np.tile(np.arange(V5), NQ), 256).reshape(NQ, V5); c1[np.arange(NQ), qs] = -10 ** 9; top = np.argsort(-c1, 1, kind="stable")[:, :100]; Z = U * .5 / .8
    c2 = sampled(jax.random.fold_in(f[3], 9), Z, Z, np.repeat(qs, 100), top.ravel(), 256 if DRY else 8192, B=NQ * 100).reshape(NQ, 100); o = np.take_along_axis(top, np.argsort(-c2, 1, kind="stable"), 1); c = u[qs] @ u.T; c[np.arange(NQ), qs] = -9; tr = np.argsort(-c, 1)[:, :10]; R["recall"].append([len(set(p) & set(q[:10])) / 10 for p, q in zip(tr, o)])
    if s == 0: near = {mt.WORDS[q]: dict(spin=[mt.WORDS[i] for i in v[:6]], cosine=[mt.WORDS[i] for i in w[:6]]) for q, v, w in zip(qs[:12], o, tr)}
    print("seed", s, f"{time.time() - t:.0f}s", flush=True)
c0 = win(sampled(jax.random.key(77), emb(0)[0], emb(0)[1], a, b, 64 if DRY else 256, on=0.)); m = lambda k: np.mean(R[k], 0); g = {k: [float(w.mean()) for w in R[k]] for k in ("host", "spin", "w2v")}
us = {k: (np.mean([[p for p, _ in q] for q in R[k]]), np.mean([[b_ for _, b_ in q] for q in R[k]], (0, 1))) for k in ("usage_spin", "usage_cos")}; me = {k: (np.mean([p for p, _ in R[k]]), np.mean([b_ for _, b_ in R[k]], 0)) for k in ("men_spin", "men_cos")}; rec = np.mean(R["recall"], 0); rb = np.random.default_rng(3).choice(rec, (4000, len(rec))).mean(1)
res = dict(R1=dict(ratio=float(np.mean(g["spin"]) / np.mean(g["host"])), ci95=ci(art(m("spin")) / art(m("host"))), per_seed=[x / y for x, y in zip(g["spin"], g["host"])]), spin_over_w2v=dict(ratio=float(np.mean(g["spin"]) / np.mean(g["w2v"])), ci95=ci(art(m("spin")) / art(m("w2v")))), gains=g, R2=dict(usage_spin=float(us["usage_spin"][0]), usage_cosine=float(us["usage_cos"][0]), ratio=float(us["usage_spin"][0] / us["usage_cos"][0]), ci95=ci(us["usage_spin"][1] / us["usage_cos"][1]), men_spin=float(me["men_spin"][0]), men_spin_ci95=ci(me["men_spin"][1]), men_cosine=float(me["men_cos"][0])), R3=dict(recall10=float(rec.mean()), ci95=ci(rb), per_seed=np.mean(R["recall"], 1).tolist()), control=float(c0.mean()))
q = res; ok = dict(R1=q["R1"]["ratio"] >= .95 and q["R1"]["ci95"][0] >= .9 and min(q["R1"]["per_seed"]) >= .9, R2=q["R2"]["ratio"] >= .95 and q["R2"]["ci95"][0] >= .9 and q["R2"]["men_spin_ci95"][0] > 0, R3=q["R3"]["recall10"] >= .6 and q["R3"]["ci95"][0] >= .5, control=abs(q["control"]) <= .01)
OUT.write_text(json.dumps(dict(passed={k: bool(v) for k, v in ok.items()}, **res, articles=int(K), title_sha=tsha, neighbours=near), indent=1)); print(OUT.read_text())
