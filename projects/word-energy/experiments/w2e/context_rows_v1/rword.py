"""Real words, no human labels (PROTOCOL_R.md).  python rword.py build dev|test ; eval dev|test SEED [sampled] ; jobs test ; combine dev|test"""
import sys; from core import *; import panel as pn, hashlib; cmd, part = sys.argv[1:3]
def build(part):
    J = [w for p in ("dev", "test") for x in json.loads((RUN / f"{p}_pairs_SCORE_ONLY.json").read_text()) for w in x["words"]] + list(json.loads((H.parents[2] / ".tmp/tracks4/E/prereg.json").read_text())["words"]); ban = set(J) | (set(np.load(RUN / "rword_test.npz")["words"].tolist()) if part == "test2" else set()); hs = lambda w: int(hashlib.sha256(("rword-v1:" + w).encode()).hexdigest()[:12], 16); W_ = [i for i in range(300, V) if ok[i] and str(words[i]) not in ban and i not in ban and len(str(words[i])) > 2]; W_ = [i for i in sorted(W_, key=lambda i: hs(str(words[i]))) if (hs(str(words[i])) % 100 < 25) == (part == "dev")]
    N = dict(dev=100, test=300, test2=300)[part]; T = np.fromfile(W / "sgns_vocab5k_v1/runs/data/tok_train.bin", np.uint16); R, art, _, _ = pn.reserved(part); r = np.random.default_rng([31, part != "dev"] + [2] * (part == "test2")); w_, tr, tp, L, Rr, Fa, ep = [], [], [], [], [], [], []; skip = 0; end = np.r_[art[1:], len(R)]; us = pn.use_
    for w in W_:
        if len(w_) == N: break
        hide = np.zeros(65536, bool); hide[w] = True; pos = r.permutation(np.flatnonzero(T == w))[:4000]; x, _ = pn.windows(T, pos, hide); x = x[us[x].sum(1) >= pn.MINCTX][:2000]; q = r.permutation(np.flatnonzero(R == w))
        if len(x) < 500 or len(q) < 8: skip += 1; continue
        y, _ = pn.windows(R, q, hide); g = (us[y[:, :8]].sum(1) >= 3) & (us[y[:, 8:]].sum(1) >= 3); q, y = q[g], y[g]; a = np.searchsorted(art, q, "right") - 1; f = np.sort(np.unique(a, return_index=True)[1]); q, y, a = q[f], y[f], a[f]; far, keep = [], []
        for i in range(len(q)):
            if len(keep) == 16: break
            dd = r.permutation(np.r_[-400:-99, 100:401])[:60] + q[i]; dd = dd[(dd >= art[a[i]]) & (dd < end[a[i]])]
            if not len(dd): continue
            v, _ = pn.windows(R, dd, hide); k = np.flatnonzero((us[v[:, :8]].sum(1) >= 3) & (R[dd] != pn.EOR))
            if len(k): far.append(v[k[0], :8]); keep.append(i)
        if len(keep) < 8: skip += 1; continue
        k = len(w_); w_.append(w); tr.append(x); tp += [k] * len(x); L.append(y[keep, :8]); Rr.append(y[keep, 8:]); Fa.append(np.stack(far)); ep += [k] * len(keep)
    np.savez_compressed(RUN / f"rword_{part}.npz", words=np.array(w_), ctx=np.concatenate(tr), pair=np.array(tp), left=np.concatenate(L), right=np.concatenate(Rr), far=np.concatenate(Fa), ev=np.array(ep)); print(part, "words", len(w_), "skipped", skip, "scoring sentences", len(ep), "training contexts", len(tp), round(time.time() - t0), "s")
class RP(Panel):
    def __init__(s, part):
        z = np.load(RUN / f"rword_{part}.npz"); s.part = "rword_" + part; s.w = z["words"]; s.NP = len(s.w); s.ban = s.w; s.ctx, s.pair, s.ev = clean(z["ctx"].astype(int)), z["pair"], z["ev"]; s.Lf, s.Rt, s.Fr = [clean(z[k].astype(int)) for k in ("left", "right", "far")]; s.fit = np.flatnonzero(ok & (np.arange(V) >= 100) & ~np.isin(np.arange(V), s.w)); s.base = n(X[s.w]); s.G200 = pool(p200, s.ctx); s.m200 = s.G200.mean(0); s.same = s.ev[:, None] == s.ev[None]; np.fill_diagonal(s.same, False)
    def U(s, v, Rn): S = v @ Rn.T; d_ = np.diag(S)[:, None]; u = (((d_ > S) + .5 * (d_ == S)) * s.same).sum(1) / s.same.sum(1); return np.bincount(s.ev, u, s.NP) / np.bincount(s.ev, minlength=s.NP)
rnd = lambda P, sd: np.random.default_rng([sd, 9]).integers(0, 2, len(P.pair)); tg = lambda P, lab: P.protos(X, lab, P.base).reshape(-1, X.shape[1])
def chooser(P, H2, E, K, lab):
    mE = E.mean(0); rn = np.linalg.norm(E[P.fit] - mE, axis=1).mean(); Gt = pool(E, P.ctx); mu = Gt.mean(0); cs = n(P.cm(Gt, lab) - mu) * rn; sg = np.sign(H2 + 1e-9); at = np.arctanh(sg * (1 - 1e-6)); dep = np.stack([[ev(H2[:, j], at[:, k], K) for k in (0, 1)] for j in (0, 1)]); b = np.zeros((2, P.NP))
    for _ in range(80): q = lse(dep + b[:, None]); b -= .5 * (q - q.mean(0))
    def pick(c): g = 2 * (n(pool(E, c) - mu) * rn).astype(np.float32); lc = np.stack([ev(cs[P.ev, k], g, K) for k in (0, 1)]); return lse((lc - lse(lc) + b[:, P.ev])[:, None] + dep[:, :, P.ev]).argmax(0)
    return pick, n(sg), n(pool(E, P.Rt) - mu)
if __name__ == "__main__":
    if cmd == "build": build(part)
    elif cmd == "jobs":
        P = RP(part); o = {}; pre = "rword2" if part == "test2" else "rword"
        for sd in range(3):
            for kind, lab in (("rows", P.clusters(sd)), ("random", rnd(P, sd))): j = job(P, tg(P, lab), sd); k = f"{pre}_{kind}_K1.25_s{sd}"; o.update({k + "|h": j["h"].astype(np.float32), k + "|v": j["v"].astype(np.uint16), k + "|y": j["y"].astype(np.uint8), k + "|E": tabint("reads", 1.25, sd).astype(np.int32)})
        np.savez_compressed(RUN / f"jobs_{pre}.npz", **o); print("jobs", len(o) // 4)
    elif cmd == "eval":
        sd = int(sys.argv[3]); smp = len(sys.argv) > 4; P = RP(part); lab, rl = P.clusters(sd), rnd(P, sd); E = table("reads", 1.25, sd); O = {}; j, jr = job(P, tg(P, lab), sd), job(P, tg(P, rl), sd); I = P.ev; got = lambda k: np.load(RUN / f"rows_rword_{k}_K1.25_s{sd}.npy") * LSB
        A = [("exact", exact(j, E, 1.25), 1.25, lab), ("random exact", exact(jr, E, 1.25), 1.25, rl), ("K0 rows on K1.25 table", exact(j, E, 0.), 0., lab)] + ([("sampled", got("rows"), 1.25, lab), ("random sampled", got("random"), 1.25, rl)] if smp else [])
        for tag, h, K, lb in A:
            pick, sv, Rn = chooser(P, h.reshape(P.NP, 2, 48), E, K, lb); k, kf = pick(P.Lf), pick(P.Fr); m = np.bincount(I, k, P.NP) / np.bincount(I, minlength=P.NP); O[tag] = P.U(sv[I, k], Rn); O[tag + "|far"] = P.U(sv[I, kf], Rn); O[tag + "|minority"] = np.minimum(m, 1 - m); print(f"{tag:26s} U {O[tag].mean():.4f} far {O[tag + '|far'].mean():.4f} words with minority >= .2: {np.mean(O[tag + '|minority'] >= .2):.2f}  {time.time() - t0:.0f}s", flush=True)
        c2 = n(P.cm(P.G200, lab) - P.m200); pk = lambda c: np.einsum("nd,nkd->nk", n(pool(p200, c) - P.m200), c2[I]).argmax(1)
        for tn, T in (("spin", E - E.mean(0)), ("pca48", pca)):
            w1 = n(T[P.w]); P2 = P.protos(T, lab, w1); mu = pool(T, P.ctx).mean(0); Rn = n(pool(T, P.Rt) - mu); g, gf = [n(pool(T, c) - mu) for c in (P.Lf, P.Fr)]; f = {f"two vectors {tn}": (P2[I, pk(P.Lf)], P2[I, pk(P.Fr)]), f"context only {tn}": (g, gf)} | {f"addition {tn} x{l}": (w1[I] + l * g, w1[I] + l * gf) for l in (1, 2, 4)}
            for k, (a, b) in f.items(): O[k] = P.U(a, Rn); O[k + "|far"] = P.U(b, Rn); print(f"{k:26s} U {O[k].mean():.4f} far {O[k + '|far'].mean():.4f}", flush=True)
        np.savez(RUN / f"rword_eval_{part}_s{sd}.npz", **O); print(round(time.time() - t0), "s")
    else:
        Z = [np.load(RUN / f"rword_eval_{part}_s{i}.npz") for i in range(3)]; a = lambda k: np.array([z[k] for z in Z]); N = a("exact").shape[1]; g = np.random.default_rng(0).integers(0, N, (10000, N)); M, Q = ("sampled", "random sampled") if part == "test" else ("exact", "random exact")
        def st(x): m = x.mean(0); return dict(mean=round(float(m.mean()), 4), ci=np.percentile(m[g].mean(1), (2.5, 97.5)).round(4).tolist(), seeds=x.mean(1).round(4).tolist())
        R = {}; x = st(a(M) - .5); R["R1"] = dict(x, ok=x["mean"] >= .03 and x["ci"][0] > 0 and min(x["seeds"]) > 0); x = st(a(M) - a(M + "|far")); R["R2"] = dict(x, ok=x["ci"][0] > 0); x = st(a(M) - a(Q)); R["R3"] = dict(x, ok=x["ci"][0] > 0); m = (a(M + "|minority") >= .2).mean(1); R["R4"] = dict(words=m.round(3).tolist(), ok=bool(m.mean() >= .5))
        ad = [f"addition spin x{l}" for l in (1, 2, 4)]; lam = max(ad, key=lambda k: a(k).mean()) if part == "dev" else json.loads((H / "result_r_dev.json").read_text())["addition"]; x = st(a(M) - a(lam)); R["R5 separate"] = dict(x, rival=lam, ok=x["ci"][0] > 0); R["PASS R1-R4"] = all(R[f"R{i}"]["ok"] for i in (1, 2, 3, 4)); x = st(a("exact") - a("K0 rows on K1.25 table")); R["chain in row training"] = x
        if part == "test": R["sampled over exact"] = round(float((a("sampled").mean() - .5) / (a("exact").mean() - .5)), 4)
        T = {k: st(a(k) - .5) for k in Z[0].files if "minority" not in k}; (H / f"result_r_{part}.json").write_text(json.dumps(dict(words=N, gates=R, addition=lam, U_minus_half=T), indent=1)); [print(k, v) for k, v in R.items()]; [print(f"  {k:32s}", v) for k, v in T.items()]
