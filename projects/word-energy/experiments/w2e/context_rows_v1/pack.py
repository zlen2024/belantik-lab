"""python pack.py plan | dev | tau | jobs | score GROUP... | combine   (PROTOCOL_P.md)"""
import sys; av = sys.argv[1:]; sys.argv = ["rword.py", "none", "dev"]; from rword import *; sys.path.insert(0, str(W / "spin_read_v1")); import readout as ro
U_ = lambda x: (n(x) * .8 * 48 ** .5).astype(np.float32); hp = lambda w: int(hashlib.sha256(("pack-v1:" + str(w)).encode()).hexdigest()[:12], 16); E = table("reads", 1.25, 0); GS = 300
def plan():
    """word groups by hash; first group(s) hold the unused DEV-3 / TEST-3 words"""
    J = {w for p in ("dev", "test") for x in json.loads((RUN / f"{p}_pairs_SCORE_ONLY.json").read_text()) for w in x["words"]} | set(json.loads((H.parents[2] / ".tmp/tracks4/E/prereg.json").read_text())["words"]); used = {i for i in range(V) if str(words[i]) in J}
    for f in ("rword_dev", "rword_test", "rword_test2", "rawc"): used |= set(np.load(RUN / f"{f}.npz")["words"].tolist())
    T = np.fromfile(W / "sgns_vocab5k_v1/runs/data/tok_train.bin", np.uint16); c = np.bincount(T, minlength=65536); A = sorted([i for i in range(300, V) if ok[i] and len(str(words[i])) > 2 and c[i] >= 500], key=lambda i: hp(words[i])); dv = lambda i: hp(words[i]) % 100 < 25; fr = [i for i in A if i not in used]; d3 = [i for i in fr if dv(i)][:200]; t3 = [i for i in fr if not dv(i)][:600]; s = set(d3) | set(t3); rest = [i for i in A if i not in s]; G = [d3, t3[:300], t3[300:]] + [rest[k:k + GS] for k in range(0, len(rest), GS)]
    (RUN / "pack_groups.json").write_text(json.dumps([[int(i) for i in g] for g in G])); print("eligible words", len(A), "unused", len(fr), "groups", [len(g) for g in G])
def build(g):
    f = RUN / f"pack_g{g}.npz"
    if f.exists(): return
    ws = json.loads((RUN / "pack_groups.json").read_text())[g]; T = np.fromfile(W / "sgns_vocab5k_v1/runs/data/tok_train.bin", np.uint16); st = np.load(W / "sgns_vocab5k_v1/runs/data/art_train.npy"); held = np.random.default_rng(51).integers(0, 5, len(st) + 1) == 0; r = np.random.default_rng([61, g]); us = pn.use_; part = {0: "dev", 1: "test", 2: "test"}.get(g)
    if part: R, art, _, _ = pn.reserved(part); end = np.r_[art[1:], len(R)]
    w_, tr, tp, HL, HR, hi, L, Rr, Fa, ep = [[] for _ in range(10)]
    def half(S, q, a, m, w):                                                    # up to m occurrences from different articles with context on both sides
        q = r.permutation(q); hide = np.zeros(65536, bool); hide[w] = True; y, _ = pn.windows(S, q, hide); u = (us[y[:, :8]].sum(1) >= 3) & (us[y[:, 8:]].sum(1) >= 3); q, y = q[u], y[u]; f_ = np.sort(np.unique(np.searchsorted(a, q, "right"), return_index=True)[1])[:m]; return q[f_], y[f_], hide
    for w in ws:
        pos = np.flatnonzero(T == w); hd = held[np.searchsorted(st, pos, "right") - 1]; _, hy, hide = half(T, pos[hd], st, 32, w); x, _ = pn.windows(T, r.permutation(pos[~hd])[:4000], hide); x = x[us[x].sum(1) >= pn.MINCTX][:2000]
        if len(x) < 400 or len(hy) < 12: continue
        if part:
            q, y, _ = half(R, np.flatnonzero(R == w), art, 24, w); a = np.searchsorted(art, q, "right") - 1; fr, kp = [], []
            for i in range(len(q)):
                dd = r.permutation(np.r_[-400:-99, 100:401])[:60] + q[i]; dd = dd[(dd >= art[a[i]]) & (dd < end[a[i]])]
                if not len(dd) or len(kp) == 16: continue
                v, _ = pn.windows(R, dd, hide); k = np.flatnonzero((us[v[:, :8]].sum(1) >= 3) & (R[dd] != pn.EOR))
                if len(k): fr.append(v[k[0], :8]); kp.append(i)
            if len(kp) < 8: continue
            L.append(y[kp, :8]); Rr.append(y[kp, 8:]); Fa.append(np.stack(fr)); ep += [len(w_)] * len(kp)
        tr.append(x); tp += [len(w_)] * len(x); HL.append(hy[:, :8]); HR.append(hy[:, 8:]); hi += [len(w_)] * len(hy); w_.append(w)
    cat = lambda z: np.concatenate(z) if z else np.zeros((0, 8), np.uint16); np.savez_compressed(f, words=np.array(w_), ctx=cat(tr), pair=np.array(tp), hl=cat(HL), hr=cat(HR), hi=np.array(hi), left=cat(L), right=cat(Rr), far=cat(Fa), ev=np.array(ep, int)); print("group", g, "words", len(w_), "of", len(ws), "held", len(hi), "scoring", len(ep), f"{time.time() - t0:.0f}s", flush=True)
class PG(Panel):
    def __init__(s, g):
        z = np.load(RUN / f"pack_g{g}.npz"); s.part = f"pack{g}"; s.g = g; s.z = {k: z[k] for k in z.files if k not in ("ctx",)}; s.w = z["words"]; s.NP = len(s.w); s.ban = s.w; s.ctx, s.pair = clean(z["ctx"].astype(int)), z["pair"]; s.fit = np.flatnonzero(ok & (np.arange(V) >= 100) & ~np.isin(np.arange(V), s.w)); s.base = n(X[s.w]); s.G200 = pool(p200, s.ctx); s.m200 = s.G200.mean(0); s.Gt = pool(E, s.ctx); s.mu = s.Gt.mean(0)
    def lab(s, kind="rows"): return s.clusters(0) if kind == "rows" else rnd(s, 0)
    def C(s, lab): return U_(s.cm(s.Gt, lab) - s.mu).reshape(-1, 48)
    def fld(s, c): return U_(pool(E, clean(c.astype(int))) - s.mu)
def Uw(I, NP, vec, Rn):                                                        # vec(i) similarity to right halves of the same word
    a, b = np.nonzero(I[:, None] == I[None]); s = vec(a, b); S = np.full((len(I), len(I)), np.nan, np.float32); S[a, b] = s; dg = np.diag(S)[:, None]; sm = (I[:, None] == I[None]); np.fill_diagonal(sm, False); u = np.nansum(((dg > S) + .5 * (dg == S)) * sm, 1) / sm.sum(1); return np.bincount(I, u, NP) / np.bincount(I, minlength=NP)
def valleyU(P, C, Hr, I, L_, R_, rd): i = np.arange(len(I)); x = rd(C, L_, np.r_[2 * I, 2 * I + 1], np.r_[i, i], 0); k = (x[len(i):] > x[:len(i)]).astype(int); return Uw(I, P.NP, lambda a, b: rd(Hr, R_, 2 * I[a] + k[a], b, 1), R_)
EX = lambda A, B, i, j, q: ro.exact(A, B, i, j)
def held(P, Hr): z = P.z; return valleyU(P, P.C(P.lab()), Hr, z["hi"], P.fld(z["hl"]), P.fld(z["hr"]), EX) - .5
def allU(P, h, hr, rd):
    z = P.z; I = z["ev"]; L_, R_, F_ = [P.fld(z[k]) for k in ("left", "right", "far")]; O = dict(held=held(P, U_(h))); O["rows"] = valleyU(P, P.C(P.lab()), U_(h), I, L_, R_, rd); O["far"] = valleyU(P, P.C(P.lab()), U_(h), I, F_, R_, rd); O["random"] = valleyU(P, P.C(P.lab("random")), U_(hr), I, L_, R_, rd); O["exact read"] = valleyU(P, P.C(P.lab()), U_(h), I, L_, R_, EX); O["context only"] = Uw(I, P.NP, lambda a, b: rd(L_, R_, a, b, 1), R_)
    cu, hu = n(P.C(P.lab())), n(h); k = np.einsum("nd,nkd->nk", L_, cu.reshape(-1, 2, 48)[I]).argmax(1); O["plain cosine, no spins"] = Uw(I, P.NP, lambda a, b: (hu[2 * I[a] + k[a]] * R_[b]).sum(1), R_)
    P2 = P.protos(pca, P.lab(), n(pca[P.w])); c2 = n(P.cm(P.G200, P.lab()) - P.m200); mp = pool(pca, P.ctx).mean(0); pr = n(pool(pca, clean(z["right"].astype(int))) - mp); k2 = np.einsum("nd,nkd->nk", n(pool(p200, clean(z["left"].astype(int))) - P.m200), c2[I]).argmax(1); O["two vectors pca48"] = Uw(I, P.NP, lambda a, b: (P2[I[a], k2[a]] * pr[b]).sum(1), pr); return O
def st(x, g=np.random.default_rng(0)): b = x[g.integers(0, len(x), (10000, len(x)))].mean(1); return dict(mean=round(float(x.mean()), 4), ci=np.percentile(b, (2.5, 97.5)).round(4).tolist(), words=len(x))
def gap(a, b, g=np.random.default_rng(1)): d_ = a[g.integers(0, len(a), (10000, len(a)))].mean(1) - b[g.integers(0, len(b), (10000, len(b)))].mean(1); return dict(mean=round(float(a.mean() - b.mean()), 4), ci=np.percentile(d_, (2.5, 97.5)).round(4).tolist())
def gates(O, tau): e = O["held"] > tau; r = O["rows"] - .5; p1, p2 = st(r[e]), gap(r[e], r[~e]) if 0 < e.sum() < len(e) else dict(mean=0, ci=[-1, 1]); q = {k: st((O["rows"] - O[k])[e]) for k in ("random", "far")}; return dict(eligible=round(float(e.mean()), 3), P1=dict(p1, ok=p1["mean"] >= .04 and p1["ci"][0] > 0), P2=dict(p2, ok=p2["ci"][0] > 0), P3=dict(q, ok=all(v["ci"][0] > 0 for v in q.values())))
if __name__ == "__main__":
    c = av[0]
    if c == "plan": plan()
    elif c == "build": [build(int(g)) for g in av[1:]]
    elif c == "prep":                                                           # integer jobs for the sampled runs of these groups
        for g in map(int, av[1:]):
            build(g); P = PG(g)
            for k in (("rows", "random") if g in (1, 2) else ("rows",)): j = job(P, tg(P, P.lab(k)), 100); nm = f"pack_{k}_K1.25_s{g}"; np.savez_compressed(RUN / f"job_{nm}.npz", **{f"{nm}|h": j["h"].astype(np.float32), f"{nm}|v": j["v"].astype(np.uint16), f"{nm}|y": j["y"].astype(np.uint8)}); print("job", nm, len(j["h"]), f"{time.time() - t0:.0f}s", flush=True)
    elif c == "jobs":
        import rowarms; o = {}
        for a in rowarms.ARMS["pack"]: nm = rowarms.name("pack", a); z = np.load(RUN / f"job_{nm}.npz"); o.update({k: z[k] for k in z.files} | {nm + "|E": tabint("reads", 1.25, 0).astype(np.int32)})
        np.savez(RUN / "jobs_pack.npz", **o); print("jobs", len(o) // 4, "rows", sum(len(v) for k, v in o.items() if k.endswith("|h")))
    elif c == "dev":
        build(0); P = PG(0); h, hr = [exact(job(P, tg(P, P.lab(k)), 100), E, 1.25) for k in ("rows", "random")]; O = allU(P, h, hr, EX); np.savez(RUN / "pack_dev.npz", **O); print({k: round(float(v.mean()), 4) for k, v in O.items()}, "corr held/test", round(float(np.corrcoef(O["held"], O["rows"])[0, 1]), 3), f"{time.time() - t0:.0f}s")
        R = {str(t): gates(O, t) for t in (0., .02, .04)}; [print(t, v) for t, v in R.items()]; good = [t for t in R if R[t]["P1"]["ok"] and R[t]["P2"]["ok"]]; tau = max(good, key=lambda t: R[t]["eligible"]) if good else None; (H / "result_p_dev.json").write_text(json.dumps(dict(tau=tau, words=len(O["rows"]), gates=R), indent=1)); print("TAU", tau)
    elif c == "score":                                                           # one group; 0 = DEV-3 check of sampled rows, 1/2 = TEST-3 (opened once)
        g = int(av[1]); P = PG(g); h, hr = [np.load(RUN / f"rows_pack_{k}_K1.25_s{g}.npy") * LSB if (RUN / f"rows_pack_{k}_K1.25_s{g}.npy").exists() else None for k in ("rows", "random")]
        if g == 0: z = P.z; r = valleyU(P, P.C(P.lab()), U_(h), z["ev"], P.fld(z["left"]), P.fld(z["right"]), EX); x = np.load(RUN / "pack_dev.npz")["rows"]; o = dict(sampled=float(r.mean()), exact=float(x.mean()), ratio=float((r.mean() - .5) / (x.mean() - .5)), finite=bool(np.isfinite(h).all())); (RUN / "pack_ratio.json").write_text(json.dumps(o)); print(o); sys.exit()
        assert json.loads((RUN / "pack_ratio.json").read_text())["ratio"] >= .9; lk = RUN / f"pack_test{g}_opened.lock"; assert not lk.exists(); lk.write_text(time.ctime()); key = jax.random.key(2000 + g); q = [0]
        def rd(A, B, i, j, w): q[0] += 1; return ro.sampled(jax.random.fold_in(key, q[0]), A, B, i, j, (1024, 256)[w]).astype(float)
        O = allU(P, h, hr, rd); np.savez(RUN / f"pack_test{g}.npz", **O); print(g, {k: round(float(v.mean()), 4) for k, v in O.items()}, f"{time.time() - t0:.0f}s")
    elif c == "held":
        for g in map(int, av[1:]): P = PG(g); h = np.load(RUN / f"rows_pack_rows_K1.25_s{g}.npy"); assert abs(h).max() < 2 ** 16; mc = P.C(P.lab()).reshape(-1, 2, 48); np.savez(RUN / f"pack_final{g}.npz", words=P.w, h=h.reshape(-1, 2, 48), C=mc, mu=P.mu, held=held(P, U_(h * LSB))); print("held", g, len(P.w), f"{time.time() - t0:.0f}s", flush=True)
