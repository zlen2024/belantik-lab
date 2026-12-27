"""Track B: teacher pair sampler + own copy of the loop. python b.py OUT 'json list of configs' (time guard 270 s; finished configs are appended to OUT.jsonl)"""
import os, sys, json, time; os.environ.setdefault("NB", "8"); T0 = time.time()
from pathlib import Path; import numpy as np, big, rw, blocks as B, jax, jax.numpy as jnp
from pipe import Pairs, dev_set
from scipy.stats import rankdata
HB = Path(r"C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks3/B"); V, KN, BT, CH, c = 5000, 5, 1024, 40, 3
z = np.load(HB.parents[2] / "experiments/w2e/sgns_distill_v1/runs/teacher.npz"); T, ok = {}, np.ones(V, bool)
unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
raw = {t: z[t][:V].astype(np.float32) for t in ("gnews", "v3", "sgns300")}
for t in raw: ok &= z[t + "_ok"][:V]
for t, x in raw.items(): x = unit(x); T[t] = unit(x - x[ok].mean(0)) * ok[:, None]         # teacher cosine: unit rows, mean-centred, unit again
words = z["words"][:V]; r = np.random.default_rng(20261226); q = r.permutation(np.flatnonzero(ok)); A, C = np.sort(q[:500]), np.sort(q[500:750]); inC = np.zeros(V, bool); inC[C] = 1; inA = np.zeros(V, bool); inA[A] = 1
iu = np.triu_indices(500, 1); P = Pairs(V); D0, N0, _ = dev_set(V); D0, N0 = D0[:30000], N0[:30000, :5]
CC = np.flatnonzero(ok & ~inC); rk = lambda x: (lambda y: (y - y.mean()) / y.std())(rankdata(x)); AR = CC[::5]
def cosm(t):
    """a teacher name, or a sum such as gnews+v3 = mean of z-scored cosines"""
    n = t.split("+"); s = 0
    for a in n: s = s + T[a] @ T[a].T / (1 if len(n) == 1 else SD[a] * len(n))
    return s
SD = {t: float((T[t][CC[::3]] @ T[t][CC[1::3]].T).std()) for t in T}
def top(S, k): i = np.argpartition(-S, k, 1)[:, :k]; return i
REF = {}
for t in T: S = T[t][A] @ T[t][A].T; Sc = T[t][C] @ T[t][CC].T; Sf = T[t][AR] @ T[t].T; Sf[:, ~ok | inC] = -9; Sf[np.arange(len(AR)), AR] = -9; S2 = S.copy(); np.fill_diagonal(S2, -9); REF[t] = (rk(S[iu]), top(S2, 10), rk(Sc.ravel()), top(Sf, 10))
rec = lambda a, b: float(np.mean([len(set(x) & set(y)) / a.shape[1] for x, y in zip(a, b)]))
def fidelity(E, centre=True):
    x = unit(E.astype(np.float32)); x = unit(x - x[ok].mean(0)) if centre else x; S = x[A] @ x[A].T; a = rk(S[iu]); np.fill_diagonal(S, -9); t1 = top(S, 10); ac = rk((x[C] @ x[CC].T).ravel()); Sf = x[AR] @ x.T; Sf[:, ~ok | inC] = -9; Sf[np.arange(len(AR)), AR] = -9; t2 = top(Sf, 10); o = {}
    for t, (ra, rt, rc, rf) in REF.items(): o[t] = [round(float(v), 4) for v in ((a * ra).mean(), rec(rt, t1), (ac * rc).mean(), rec(rf, t2))]
    s = (x[D0[:, 0]] * x[D0[:, 1]]).sum(1)[:, None]; n = np.einsum("id,ikd->ik", x[D0[:, 0]], x[N0]); o["cosgain"] = round(float(((s > n) + .5 * (s == n)).mean() - .5), 4); return o     # per teacher: Spearman AxA, recall@10 AxA, Spearman C x rest, recall@10 all
class Teach:
    """k neighbours a word, softmax(cos/tau); tau in units of the SD of all cosines"""
    def __init__(s, t, k=50, tau=1., pw=.75, neg="marg", csls=0, **_):
        S = cosm(t); s.sd = SD.get(t, 1.); S /= s.sd
        if csls: rr = np.sort(np.partition(S, V - 11, 1)[:, -11:], 1)[:, :10].mean(1); S = S - csls * .5 * (rr[:, None] + rr[None])
        s.S = S; bad = ~ok | inC; M = S.copy(); M[bad] = -99; M[:, bad] = -99; np.fill_diagonal(M, -99); M[np.ix_(A, A)] = -99; s.i = top(M, k).astype(np.int32); v = np.take_along_axis(M, s.i, 1); p = np.exp((v - v.max(1, keepdims=True)) / tau); p[v < -50] = 0; p[bad] = 0; d = p.sum(1, keepdims=True); p = p / np.maximum(d, 1e-9)
        pc = P.count ** pw * ~bad; pc /= pc.sum(); s.pcdf = np.cumsum(pc); s.pcdf[-1] = 1; s.k = k; s.cdf = (np.cumsum(p, 1).clip(0, 1) + np.arange(V)[:, None]).ravel(); pv = np.bincount(s.i.ravel(), (p * pc[:, None]).ravel(), V); m = (pc + pv) / 2; s.m = m; s.eff = float(np.exp(-(p * np.log(p + 1e-12)).sum(1)[~bad].mean()))
        nz = {"marg": m, "noise": P.noise * ~bad, "marg75": m ** .75, "unif": 1. * ~bad}[neg]; s.ncdf = np.cumsum(nz / nz.sum()); s.ncdf[-1] = 1; s.hub = float(pv.max() / pv[~bad].mean())
    def draw(s, r, n):
        w = np.searchsorted(s.pcdf, r.random(n), "right").clip(0, V - 1); j = np.searchsorted(s.cdf, w + r.random(n) * .999999, "right").clip(0, len(s.cdf) - 1); v = s.i.ravel()[j]; sw = r.random(n) < .5; return np.stack([np.where(sw, v, w), np.where(sw, w, v)], 1).astype(np.int32)
    def neg(s, r, sh): return np.searchsorted(s.ncdf, r.random(sh), "right").clip(0, V - 1).astype(np.int32)
FN = {}
def step_fn(arm, K, J, sym):
    if (arm, K, J, sym) in FN: return FN[arm, K, J, sym]
    rw.J = J; rw.field_f(16, K); g0 = B.w2v_grad(B.OFFSET) if arm == "w2v" else rw.own_grad(K, c)
    def f(p, a):
        w, x, l, y, k, S = a; h, g = p[0][w], p[-1][x]
        d = big.surr(k, h, g, y, K, S)[0].astype(jnp.float32) * l if arm == "surr" else -l * jnp.concatenate(g0(None, h, g, y), 1)
        return ((p[0].at[w].add(d[:, :48]).at[x].add(d[:, 48:]),) if sym else (p[0].at[w].add(d[:, :48]), p[1].at[x].add(d[:, 48:]))), None
    g = jax.jit(lambda p, a: jax.lax.scan(f, p, a)[0]); FN[arm, K, J, sym] = g; return g
def train(cf):
    arm, pos, K, J, sym, mix, seed, lr = cf["arm"], cf.get("pos", 8e5), cf.get("K", 1.25), cf.get("J", 1.), cf.get("sym", 0), cf.get("mix", 0.), cf.get("seed", 0), cf["lr"]
    t = Teach(**{k: cf[k] for k in ("t", "k", "tau", "pw", "neg", "csls") if k in cf}) if mix < 1 else None; soft = cf.get("soft"); Q = int(pos) // (BT * CH); f = step_fn(arm, K, J, sym); r0 = np.random.default_rng([seed, 1]); p = tuple(jnp.asarray(r0.normal(0, .1, (V, 48)), jnp.float32) for _ in range(1 if sym else 2)); keys = jax.random.split(jax.random.key(4000 + seed), Q * CH); Ss = big.S_of(Q)
    for q in range(Q):
        r = np.random.default_rng([seed, 7, q]); n = CH * BT; y = np.broadcast_to(np.arange(6) == 0, (n, 6)).astype(np.float32)
        if t: a = t.draw(r, n); x = np.concatenate([a[:, 1:], t.neg(r, (n, KN))], 1); w = a[:, 0]
        if t and soft:     # half list pairs, half noise pairs; the label bit is 1 with probability sigmoid((cos/SD - b)/s)
            w = np.repeat(w[:, None], 6, 1); a2 = t.draw(r, n * 3).reshape(n, 3, 2); w[:, 3:] = a2[..., 0]; x[:, 3:] = a2[..., 1]; held = (inA[w] & inA[x]) | (w == x); x = np.where(held, t.i[w, 0], x); pr = 1 / (1 + np.exp(-(t.S[w, x] - soft[0]) / soft[1])); y = (r.random(pr.shape) < pr).astype(np.float32)   # held-out pairs are replaced by the first listed neighbour of w
        else: w = None if t is None else np.repeat(w[:, None], 6, 1)
        if mix > 0:
            m = r.random(n) < mix; a = P.draw(r, n); wc = np.repeat(a[:, :1], 6, 1); xc = np.concatenate([a[:, 1:], P.negatives(r, (n, KN))], 1); yc = np.broadcast_to(np.arange(6) == 0, (n, 6)).astype(np.float32)
            w, x, y = (wc, xc, yc) if t is None else (np.where(m[:, None], wc, w), np.where(m[:, None], xc, x), np.where(m[:, None], yc, y))
        l = np.full(CH, lr * int(Ss[0]) * 0 + lr, np.float32) if arm == "surr" else lr * np.clip(1 - (q * CH + np.arange(CH)) / (Q * CH), 1e-3, 1).astype(np.float32); sh = lambda u: u.reshape(CH, -1)
        p = jax.block_until_ready(f(p, (sh(w).astype(np.int32), sh(x).astype(np.int32), l, sh(y), keys[q * CH:(q + 1) * CH], jnp.full(CH, float(Ss[q]), jnp.float32))))
    E = np.stack([np.asarray(p[0]), np.asarray(p[-1])]); return E, t
def modelgain(E, arm, K=1.25, J=1.):
    rw.J = 1. if arm == "w2v" else J; i = dict(arm="w2v" if arm == "w2v" else "own", K=K, D=48, step=0); return round(float(big.auc(E, i, D0, N0).mean()), 4)
def report(cf, E, t=None, s=0.):
    o = dict(cf=cf, A=fidelity(E.sum(0)), B=fidelity(E[0])["cosgain"], raw=fidelity(E.sum(0), False)); o["gain"] = modelgain(E, cf["arm"], cf.get("K", 1.25), cf.get("J", 1.)) if cf["arm"] in ("w2v", "own", "surr") else None; o["max"] = round(float(abs(E).max()), 2); o["sec"] = round(s, 1)
    if t: o.update(eff=round(t.eff, 1), hub=round(t.hub, 1))
    return o
def show(o): f = lambda d: " ".join(f"{t[:2]}[" + " ".join(f"{v:.3f}" for v in d[t]) + "]" for t in T); print(json.dumps(o["cf"]).replace('"', ""), "| gain", o["gain"], "cos", o["A"]["cosgain"], "|", f(o["A"]), "| eff", o.get("eff"), "hub", o.get("hub"), "max", o["max"], o["sec"], "s", flush=True)
if __name__ == "__main__":
    out = HB / (sys.argv[1] + ".jsonl"); a = sys.argv[2]; cfs = json.loads(Path(HB / a).read_text() if a.endswith(".json") else a); done = {json.dumps(json.loads(l)["cf"], sort_keys=True) for l in open(out)} if out.exists() else set(); last = 0
    print("ok", ok.sum(), "SD", {t: round(v, 4) for t, v in SD.items()}, "setup", round(time.time() - T0, 1), flush=True)
    for cf in cfs:
        if json.dumps(cf, sort_keys=True) in done: continue
        if time.time() - T0 + last * 1.15 > 275: print("TIME, not run:", cf); break
        t1 = time.time(); E, t = train(cf); s = time.time() - t1; o = report(cf, E, t, s); open(out, "a").write(json.dumps(o) + "\n"); show(o); last = time.time() - t1
        if cf.get("save"): np.save(HB / (cf["save"] + ".npy"), E.astype(np.float16))
