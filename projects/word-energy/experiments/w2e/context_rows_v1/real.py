"""Diagnostic, not a test: 12 real words and 24 sentences fixed by Track E before any output was seen (.tmp/tracks4/E/prereg.json). Same recipe as PROTOCOL.md.
Rule fixed before running: a chosen valley (or vector) is right if its mean cosine to this sentence's anchors exceeds that to the other sentence's anchors (shared anchors removed).
python real.py exact | job | sampled"""
from core import *; import panel as pn; mode = sys.argv[1]; PR = json.loads((H.parents[2] / ".tmp/tracks4/E/prereg.json").read_text())["words"]; ix = {w: i for i, w in enumerate(words.tolist())}; WD = list(PR); wi = np.array([ix[w] for w in WD])
class Real(Panel):
    def __init__(s):
        s.part = "real"; s.NP = len(WD); s.ban = wi; T = np.fromfile(W / "sgns_vocab5k_v1/runs/data/tok_train.bin", np.uint16); r = np.random.default_rng(21); c, p = [], []
        for k, w in enumerate(wi):
            hide = np.zeros(65536, bool); hide[w] = True; pos = r.permutation(np.flatnonzero(T == w))[:4000]; x, _ = pn.windows(T, pos, hide); x = x[pn.use_[x].sum(1) >= pn.MINCTX][:2000]; c.append(x); p += [k] * len(x)
        s.ctx = clean(np.concatenate(c).astype(int)); s.pair = np.array(p); s.fit = np.flatnonzero(ok & (np.arange(V) >= 100) & ~np.isin(np.arange(V), wi)); s.base = n(X[wi]); s.G200 = pool(p200, s.ctx); s.m200 = s.G200.mean(0)
P = Real(); print("contexts per word", np.bincount(P.pair).tolist())
CT = np.full((24, 16), V); A = []
for i, w in enumerate(WD):
    a = [set(ix[z] for z in q["anchors"] if z in ix) for q in PR[w]]
    for k, q in enumerate(PR[w]): c = [ix[z] for z in q["ctx"]]; CT[2 * i + k, :len(c)] = c; A.append((sorted(a[k] - a[1 - k]), sorted(a[1 - k] - a[k])))
who = np.repeat(np.arange(12), 2); right = lambda U, T: np.array([(T[a] @ u).mean() > (T[b] @ u).mean() for u, (a, b) in zip(U, A)])
def valley(h, E, K, lab, talk=False):
    mE = E.mean(0); rn = np.linalg.norm(E[P.fit] - mE, axis=1).mean(); Gt = pool(E, P.ctx); mu = Gt.mean(0); cs = n(P.cm(Gt, lab) - mu) * rn; gx = 2 * (n(pool(E, CT) - mu) * rn).astype(np.float32); sg = np.sign(h + 1e-9); at = np.arctanh(sg * (1 - 1e-6)); dep = np.stack([[ev(h[:, j], at[:, k], K) for k in (0, 1)] for j in (0, 1)]); b = np.zeros((2, 12))
    for _ in range(80): q = lse(dep + b[:, None]); b -= .5 * (q - q.mean(0))
    lc = np.stack([ev(cs[who, k], gx, K) for k in (0, 1)]); lp = lc - lse(lc); De = lse((lp + b[:, who])[:, None] + dep[:, :, who]); k = De.argmax(0); T = n(E); r = right(n(sg)[who, k], T); cn, _ = descend(h[who], lp + b[:, who], K)
    if talk:
        S = n(sg).reshape(24, 48) @ T.T; S[:, ~ok] = -9; S[np.arange(24), np.repeat(wi, 2)] = -9; nn = [[str(words[z]) for z in np.argsort(-S[q])[:6]] for q in range(24)]
        for i, w in enumerate(WD): print(f"  {w:7s} valley 1: {', '.join(nn[2 * i])} | valley 2: {', '.join(nn[2 * i + 1])} | chosen {k[2 * i] + 1},{k[2 * i + 1] + 1} right {r[2 * i]:d},{r[2 * i + 1]:d}")
    return r, cn, k, De
both = lambda r: int(r.reshape(12, 2).all(1).sum()); jobs = {}
for sd in (0, 1, 2):
    lab = P.clusters(sd); PT = P.protos(X, lab, P.base).reshape(24, -1); j = job(P, PT, sd)
    if mode == "job": k = f"real_rows_K1.25_s{sd}"; jobs.update({k + "|h": j["h"].astype(np.float32), k + "|v": j["v"].astype(np.uint16), k + "|y": j["y"].astype(np.uint8), k + "|E": tabint("reads", 1.25, sd).astype(np.int32)}); continue
    for tag, arm, tb, K in [("K1.25", "own", "reads", 1.25), ("K0", "own", "reads", 0.), ("K0 host average", "hostavg", "hostavg", 0.)] if mode == "exact" else [("K1.25 sampled", None, "reads", 1.25)]:
        E = table(tb, K, sd); h = (exact(j, E, K, arm) if arm else np.load(RUN / f"rows_real_rows_K1.25_s{sd}.npy") * LSB).reshape(12, 2, 48); r, cn, k, De = valley(h, E, K, lab, tag.startswith("K1.25") and sd == 0); print(f"seed {sd} valley {tag:16s} sentences right {r.sum()}/24, both {both(r)}/12, words whose choice moves {(k[::2] != k[1::2]).sum()}/12, >=2 minima {np.mean(cn >= 2):.2f}", flush=True)
    if mode == "sampled": np.savez(RUN / f"real_s{sd}.npz", h=h, De=De, k=k, r=r)
    c2 = n(P.cm(P.G200, lab) - P.m200); pk = np.einsum("nd,nkd->nk", n(pool(p200, CT) - P.m200), c2[who]).argmax(1); Es = table("reads", 1.25, sd); Es = Es - Es.mean(0)
    for tn, T in (("pca48", pca), ("spin", Es)):
        w1 = n(T[wi]); P2 = P.protos(T, lab, w1); r = right(P2[who, pk], n(T)); print(f"seed {sd} two vectors {tn:5s} right {r.sum()}/24, both {both(r)}/12 |", " ".join(f"addition x{l} right {(q := right(n(w1[who] + l * n(pool(T, CT))), n(T))).sum()}, both {both(q)};" for l in (.5, 1.)), flush=True)
if mode == "job": np.savez_compressed(RUN / "jobs_real.npz", **jobs); print("jobs written")
