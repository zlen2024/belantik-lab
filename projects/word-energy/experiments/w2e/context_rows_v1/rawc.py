"""RAW-C human relatedness (PROTOCOL_H.md).  python rawc.py build | jobs | check | score   (score opens the judgments, once)"""
import sys; mode_ = sys.argv[1]; sys.argv = ["rword.py", "none", "dev"]; from rword import *; from core import _z; import csv, re; cmd = mode_; VX = 30000; RC = RUN / "rawc"
_t = np.load(W / "sgns_distill_v1/runs/teacher.npz"); AW, AC = _z["words"][:VX], _z["count"][:VX]; assert (_t["words"] == AW).all(); okx = _t["gnews_ok"] & _t["v3_ok"]; IDX = np.log(cnt.sum() / AC).astype(np.float32); assert np.allclose(IDX[:V], IDF)
def teach():                                                                     # same transform as core.X, fitted on the 5,000 table words, applied to 30,000
    o = []
    for a in ("gnews", "v3"): x = d.unit(_t[a].astype(np.float32)); o.append(d.unit(x - x[:V][ok].mean(0)))
    x = np.concatenate(o, 1); x = (d.unit(x - x[:V][ok].mean(0)) * okx[:, None]).astype(np.float32); assert abs(x[:V] - X).max() < 1e-4; return x
XX = teach()
def extpca(k):                                                                   # the core PCA map, recovered by least squares on the table words, applied to all
    T = pcaT(k); A = np.c_[X, np.ones(V)]; M = np.linalg.lstsq(A[ok], T[ok], rcond=None)[0]; Y = (np.c_[XX, np.ones(VX)] @ M).astype(np.float32); assert abs(Y[:V][ok] - T[ok]).max() < 1e-2, abs(Y[:V][ok] - T[ok]).max(); return Y
def poolx(T, c): q = np.where(c >= 0, IDX[c], 0.)[..., None]; return ((q * T[c]).sum(1) / np.maximum(q.sum(1), 1e-9)).astype(np.float32)
def build():
    ix = {w: i for i, w in enumerate(AW.tolist())}; R_ = list(csv.DictReader(open(RC / "sentences_only.csv", encoding="utf8"))); T = np.fromfile(W / "sgns_vocab5k_v1/runs/data/tok_train.bin", np.uint16); r = np.random.default_rng(41); tid, ctx, pair, drop = [], [], [], []
    for s in sorted({x["string"].lower() for x in R_}):
        w = ix.get(s, -1)
        if w < 0 or not okx[w]: drop.append(s); continue
        hide = np.zeros(65536, bool); hide[w] = True; pos = r.permutation(np.flatnonzero(T == w))[:4000]; x, _ = pn.windows(T, pos, hide); x = x[pn.use_[x].sum(1) >= pn.MINCTX][:2000]
        if len(x) < 100: drop.append(f"{s}:{len(x)}"); continue
        pair += [len(tid)] * len(x); tid.append(w); ctx.append(x)
    pos_ = {AW[w]: i for i, w in enumerate(tid)}; rows_, wd, C_ = [], [], []
    for x in R_:
        s = x["string"].lower()
        if s not in pos_: continue
        c = [[ix[z] for z in re.findall(r"[a-z]+", x[k].lower()) if z not in (s, x["word"].lower()) and ix.get(z, 0) >= 100 and okx[ix[z]]] for k in ("sentence1", "sentence2")]
        if min(map(len, c)) and max(map(len, c)) <= 12: rows_.append(int(x["row"])); wd.append(pos_[s]); C_.append([(a + [-1] * 12)[:12] for a in c])
    C_ = np.array(C_); new = np.unique(C_[C_ >= V]); np.savez_compressed(RUN / "rawc.npz", words=np.array(tid), ctx=np.concatenate(ctx), pair=np.array(pair), row=np.array(rows_), wd=np.array(wd), C=C_, new=new); k = np.unique(wd)
    print(f"targets {len(tid)} (outside the table {sum(w >= V for w in tid)}), dropped {drop}; scored pairs {len(rows_)} of {len(R_)}, words {len(k)}, new context words {len(new)}, contexts min/median {np.bincount(pair).min()}/{int(np.median(np.bincount(pair)))}, words per sentence {np.bincount((C_ >= 0).sum(-1).ravel()).tolist()}")
class RH(Panel):
    def __init__(s):
        z = np.load(RUN / "rawc.npz"); s.part = "rawc"; s.w, s.pair, s.row, s.wd, s.C, s.new = [z[k] for k in ("words", "pair", "row", "wd", "C", "new")]; s.NP = len(s.w); s.ban = s.w[s.w < V]; s.ctx = clean(z["ctx"].astype(int)); s.fit = np.flatnonzero(ok & (np.arange(V) >= 100) & ~np.isin(np.arange(V), s.ban)); s.base = n(XX[s.w]); s.G200 = pool(p200, s.ctx); s.m200 = s.G200.mean(0)
def jobsd(P, sd): return job(P, np.concatenate([tg(P, P.clusters(sd)), tg(P, rnd(P, sd)), n(XX[P.new])]), sd)
def split(P, h, E): a = 2 * P.NP; e = np.zeros((VX, 48), np.float32); e[:V] = E; e[P.new] = h[2 * a:]; return h[:a].reshape(-1, 2, 48), h[a:2 * a].reshape(-1, 2, 48), e
def valley(P, H2, E, Ex, K, lab):
    """similarity of the word's landscape in the two sentences: cosine of the depth-weighted mean valley. Same chooser as PROTOCOL_R."""
    mE = E.mean(0); rn = np.linalg.norm(E[P.fit] - mE, axis=1).mean(); Gt = pool(E, P.ctx); mu = Gt.mean(0); cs = n(P.cm(Gt, lab) - mu) * rn; sg = np.sign(H2 + 1e-9); at = np.arctanh(sg * (1 - 1e-6)); dep = np.stack([[ev(H2[:, j], at[:, k], K) for k in (0, 1)] for j in (0, 1)]); b = np.zeros((2, P.NP)); w = P.wd; m = []
    for _ in range(80): q = lse(dep + b[:, None]); b -= .5 * (q - q.mean(0))
    for i in (0, 1): g = 2 * (n(poolx(Ex, P.C[:, i]) - mu) * rn).astype(np.float32); lc = np.stack([ev(cs[w, k], g, K) for k in (0, 1)]); De = lse((lc - lse(lc) + b[:, w])[:, None] + dep[:, :, w]); q = np.exp(De - lse(De)); m.append((q[..., None] * n(sg)[w].transpose(1, 0, 2)).sum(0))
    return (n(m[0]) * n(m[1])).sum(1)
def rivals_h(P, sd, E, Ex):
    O, w, cos = {}, P.wd, lambda a, b: (n(a) * n(b)).sum(1); lab = P.clusters(sd); X48, X200 = extpca(48), extpca(200); c2 = n(P.cm(P.G200, lab) - P.m200); A = [np.einsum("nd,nkd->nk", n(poolx(X200, P.C[:, i]) - P.m200), c2[w]) for i in (0, 1)]; mE = E.mean(0)
    for tn, T, w1 in (("pca48", X48, n(X48[P.w])), ("spin", np.where(abs(Ex).sum(1, keepdims=True) > 0, Ex - mE, 0), None)):
        T0 = T[:V]; mu = pool(T0, P.ctx).mean(0); g = [n(poolx(T, P.C[:, i]) - mu) for i in (0, 1)]; O[f"context only {tn}"] = cos(*g)
        if w1 is None: continue
        P2 = P.protos(T0, lab, w1)
        for be in (5, 10, 20, 1e4): v = [(lambda s: s[:, None] * P2[w, 0] + (1 - s[:, None]) * P2[w, 1])(1 / (1 + np.exp(-np.clip(be * (a[:, 0] - a[:, 1]), -50, 50)))) for a in A]; O[f"two vectors {tn} b{be:g}"] = cos(*v)
        for l in (1, 2, 4): O[f"addition {tn} x{l}"] = cos(w1[w] + l * g[0], w1[w] + l * g[1])
    return O
if __name__ == "__main__":
    if cmd == "build": build(); sys.exit()
    P = RH()
    if cmd == "jobs":
        o = {}
        for sd in range(3): j = jobsd(P, sd); k = f"rawc_rows_K1.25_s{sd}"; o.update({k + "|h": j["h"].astype(np.float32), k + "|v": j["v"].astype(np.uint16), k + "|y": j["y"].astype(np.uint8), k + "|E": tabint("reads", 1.25, sd).astype(np.int32)})
        np.savez_compressed(RUN / "jobs_rawc.npz", **o); print("rows per job", len(j["h"]))
    else:
        S = {}
        for sd in range(3):
            E = table("reads", 1.25, sd); hs = {"exact": exact(jobsd(P, sd), E, 1.25)}; f = RUN / f"rows_rawc_rows_K1.25_s{sd}.npy"; hs |= {"sampled": np.load(f) * LSB} if f.exists() else {}
            for t, h in hs.items():
                a, b, Ex = split(P, h, E); S.setdefault("valley " + t, []).append(valley(P, a, E, Ex, 1.25, P.clusters(sd))); S.setdefault("random " + t, []).append(valley(P, b, E, Ex, 1.25, rnd(P, sd)))
                T5 = n(E[np.flatnonzero(ok)] - E.mean(0)); C5 = n(X[np.flatnonzero(ok)]); u = n(Ex[P.new] - E.mean(0)) @ T5.T; v = n(XX[P.new]) @ C5.T; print(f"seed {sd} {t}: new-word rows, correlation with teacher cosine {np.mean([np.corrcoef(p, q)[0, 1] for p, q in zip(u, v)]):.3f}, finite {np.isfinite(h).all()}", flush=True)
            [S.setdefault(k, []).append(v) for k, v in rivals_h(P, sd, E, Ex).items()]
        S = {k: np.array(v) for k, v in S.items()}; print("score spread (sd)", {k: round(float(v.std(1).mean()), 3) for k, v in S.items()})
        if cmd == "check": print("judgments not opened"); sys.exit()
        lock = RUN / "rawc_opened.lock"; assert not lock.exists() and "valley sampled" in S; lock.write_text(time.ctime()); from scipy.stats import rankdata
        Q = list(csv.DictReader(open(RC / "JUDGMENTS_SCORE_ONLY.csv", encoding="utf8"))); Q = [Q[i] for i in P.row]; y = np.array([float(q["mean_relatedness"]) for q in Q]); S["BERT (published)"] = -np.array([[float(q["distance_bert"]) for q in Q]] * 3); S["ELMo (published)"] = -np.array([[float(q["distance_elmo"]) for q in Q]] * 3)
        wd = P.wd; U_ = np.unique(wd); ii = [np.flatnonzero(wd == u) for u in U_]; g = np.random.default_rng(0); BS = [np.concatenate([ii[j] for j in g.integers(0, len(U_), len(U_))]) for _ in range(4000)]
        rho = lambda a, b: (lambda p, q: 0. if p.std() < 1e-12 or q.std() < 1e-12 else np.corrcoef(p, q)[0, 1])(rankdata(np.round(a, 7)), rankdata(b)); cen = lambda x: x - (np.bincount(wd, x) / np.maximum(np.bincount(wd), 1))[wd]; keep = {}
        def both(s): return np.array([[f(s_, i) for s_ in s] for i in [np.arange(len(y))] + BS for f in (lambda s_, i: rho(s_[i], y[i]),)]), np.array([[rho(cen(s_)[i], cen(y)[i]) for s_ in s] for i in [np.arange(len(y))] + BS])
        for k, s in S.items(): one = k.startswith(("BERT", "ELMo")) or np.allclose(s[0], s[1]); keep[k] = both(s[:1] if one else s)
        st = lambda z: dict(rho=round(float(z[0].mean()), 4), ci=np.percentile(z[1:].mean(1), (2.5, 97.5)).round(4).tolist(), seeds=z[0].round(4).tolist()); df = lambda a, b, j: st(keep[a][j].mean(1, keepdims=True) - keep[b][j].mean(1, keepdims=True)); R = {k: dict(all=st(v[0]), within_word=st(v[1])) for k, v in keep.items()}; M = "valley sampled"
        G = dict(H1=R[M]["all"], H2=df(M, "random sampled", 0), H3=R[M]["within_word"], H4_separate=df(M, "context only spin", 0)); G["H1"] = dict(G["H1"], ok=G["H1"]["rho"] >= .1 and G["H1"]["ci"][0] > 0 and min(G["H1"]["seeds"]) > 0)
        for k in ("H2", "H3", "H4_separate"): G[k] = dict(G[k], ok=G[k]["ci"][0] > 0)
        old = set(np.load(RUN / "rword_test.npz")["words"]) | set(np.load(RUN / "rword_dev.npz")["words"]) | {w for p in ("dev", "test") for x in json.loads((RUN / f"{p}_pairs_SCORE_ONLY.json").read_text()) for w in np.flatnonzero(np.isin(words, x["words"]))}; m = ~np.isin(P.w[wd], list(old)); G["PASS H1-H3"] = all(G[k]["ok"] for k in ("H1", "H2", "H3")); G["H1 without words used before"] = dict(pairs=int(m.sum()), rho=round(float(np.mean([rho(s[m], y[m]) for s in S[M]])), 4))
        G["H1 table words only"] = (lambda q: dict(pairs=int(q.sum()), rho=round(float(np.mean([rho(s[q], y[q]) for s in S[M]])), 4)))((P.C < V).all((1, 2)) & (P.w[wd] < V)); (H / "result_h.json").write_text(json.dumps(dict(pairs=len(y), words=len(U_), gates=G, methods=R), indent=1)); [print(k, v) for k, v in G.items()]; [print(f"  {k:24s} all {v['all']['rho']:+.3f} {v['all']['ci']}  within word {v['within_word']['rho']:+.3f} {v['within_word']['ci']}") for k, v in R.items()]
