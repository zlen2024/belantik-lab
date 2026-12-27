"""Label options: exact enumeration on D=6 (2 wheels), then THRML on D=48. python fix.py R"""
import json, sys, itertools; from tea import *
import big as G, rw, eng, rw_fast as F, readout as RD, jax, jax.numpy as jnp
R = int(sys.argv[1]); K = 1.25; c = 3; out = {}
# --- 1. brute force over s, t, y (2^14 states)
r = np.random.default_rng(0); D, M = 6, 2; h, g = r.normal(0, .6, (2, 5, D)); hT, gT = r.normal(0, .8, (2, 5, D)); f = rw.field_f(M, K)
X = np.array(list(itertools.product((-1, 1), repeat=2 * D + M)), np.float64); s, t, y = X[:, :D], X[:, D:2 * D], X[:, 2 * D:]; on = np.repeat(y > 0, c, 1)
def joint(h, g, shift=0.):
    e = s @ h + t @ g + (on * (s * t * 1. - np.log(np.cosh(1.)))).sum(1) + (y > 0) @ np.broadcast_to(f + shift, (M,)) + K * y[:, 0] * y[:, 1]; w = np.exp(e - e.max()); return w / w.sum()
def lp(h, g, yy, shift=0.): return np.log(joint(h, g, shift)[(y == yy).all(1)].sum())
def fd(L, h, g):
    o = []
    for v in (h, g):
        for d in range(D): v[d] += 1e-5; a = L(h, g); v[d] -= 2e-5; b = L(h, g); v[d] += 1e-5; o.append((a - b) / 2e-5)
    return np.array(o)
def rule(h, g, L, shift=0.):
    w = joint(h, g, shift); z = np.concatenate([s, t], 1); P = w @ (y > 0); q = []
    for b in range(M):
        a = [(w[m] @ z[m]) / w[m].sum() for m in (y[:, b] > 0, y[:, b] < 0)]; e = np.zeros(2 * D); k = np.r_[b * c:b * c + c]; k = np.r_[k, k + D]; e[k] = (a[0] - a[1])[k]; q.append((P[b] - np.broadcast_to(L, (M,))[b]) * e)
    return sum(q)
Y = [np.array(a) for a in itertools.product((-1, 1), repeat=M)]; err = dict(soft=[], hub=[], tilt=[])
for i in range(5):
    p = r.random(); a, b = h[i].copy(), g[i].copy(); one = np.ones(M)
    err["soft"].append(abs(fd(lambda h, g: -p * lp(h, g, one) - (1 - p) * lp(h, g, -one), a, b) - rule(a, b, p)).max())
    wT = joint(hT[i], gT[i]); pT = [wT[(y == q).all(1)].sum() for q in Y]; err["hub"].append(abs(fd(lambda h, g: -sum(u * lp(h, g, q) for u, q in zip(pT, Y)), a, b) - rule(a, b, wT @ (y > 0))).max())
    z = r.normal(); err["tilt"].append(abs(fd(lambda h, g: -.5 * lp(h, g, one, -z / M) - .5 * lp(h, g, -one, -z / M), a, b) - rule(a, b, .5, -z / M)).max())
out["enumeration_max_error"] = {k: float(max(v)) for k, v in err.items()}; print(json.dumps(out), flush=True)
# --- 2. THRML, D = 48, trained fields; half the pairs from the teacher's neighbour distribution
D, M, n, S = 48, 16, 384, 512; T, ok = load(); e = np.stack([pca(T, ok)] * 2) * .5 * D ** .5; Pn = noise(); r = np.random.default_rng(5); w = r.choice(np.flatnonzero(ok), n); s_ = T[w] @ T.T / .05; s_[:, ~ok] = -np.inf; s_[np.arange(n), w] = -np.inf; PT = np.exp(s_ - s_.max(1, keepdims=True)); PT /= PT.sum(1, keepdims=True)
x = np.array([r.choice(V, p=PT[i].astype(float) / PT[i].astype(float).sum()) if i % 2 else r.choice(np.flatnonzero(ok)) for i in range(n)]); I = np.arange(n); p = PT[I, x] / (PT[I, x] + 5 * Pn[x]); out["p_quantiles"] = np.quantile(p, [.1, .25, .5, .75, .9]).round(3).tolist()
J_ = lambda a: jnp.asarray(a, jnp.float32); h, g = J_(e[0][w]), J_(e[1][x]); f = rw.field_f(M, K); L0 = rw.log_R(h, g, c); P = np.asarray(rw.marginals(L0 + f, K)); a, b, t_ = np.tanh(np.asarray(h)), np.tanh(np.asarray(g)), np.tanh(1.); z = 1 + t_ * a * b; dE = np.concatenate([(a + t_ * b) / z - a, (b + t_ * a) / z - b], 1); up = lambda q: np.tile(np.repeat(np.broadcast_to(q.reshape(n, -1), (n, M)), c, 1), 2)
pc = pca(T, ok); fl = lambda u: u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9) * .5 * D ** .5; hT, gT = J_(fl(pc)[w]), J_(fl(pc)[x]); PTh = np.asarray(rw.marginals(rw.log_R(hT, gT, c) + f, K))
zt = np.clip(np.log(p / (1 - p)), -8, 8); fs = 300 ** .5 * .8
def tilt_reads(key):
    """free phase with hub field f=0 and the teacher log-odds subtracted: one addition per pair"""
    q = rw.field_f; o = rw.node_fields; rw.node_fields = lambda c_, L, M_, K_, h_, g_: o(c_, L, M_, K_, h_, g_).at[:, 5 * D:5 * D + M].add(J_(-f / 2 - zt[:, None] / M / 2))
    try: return G.hub_reads(key, M, K, h, g)
    finally: rw.node_fields = o
Ptl = np.asarray(rw.marginals(L0 - J_(zt)[:, None] / M, K))
with eng.patched(True, True):
    F1 = jax.jit(lambda k: G.hub_reads(k, M, K, h, g)); F2 = jax.jit(lambda k: G.hub_reads(k, M, K, hT, gT)); F3 = jax.jit(tilt_reads); Dl = jax.jit(lambda k: jnp.round((F.clamped_moments(jax.random.fold_in(k, 0), h, g, True, 32, S) - F.clamped_moments(jax.random.fold_in(k, 1), h, g, False, 0, S)) * S).astype(jnp.int32))
    ks = [jax.random.split(q, 4) for q in jax.random.split(jax.random.key(3), R)]; nS, nT, nZ, De = [np.stack([np.asarray(fn(q[j])) for q in ks]) for j, fn in enumerate((F1, F2, F3, Dl))]
    ov = {}
    for m in (4,):
        rep = 8 * R + 64; fo = RD.make(300, m); hh, gg = np.tile(T[w] * fs, (rep, 1)), np.tile(T[x] * fs, (rep, 1)); q = np.concatenate([np.asarray(fo(jax.random.key(100 * m + i), J_(hh[i:i + 12288]), J_(gg[i:i + 12288]))) for i in range(0, len(hh), 12288)]).reshape(rep, n); th = np.quantile(q[8 * R:], 5 / 6 if False else .7); bt = q > th; ov[m] = (bt[:8 * R].reshape(R, 8, n).sum(1), bt[8 * R:].mean(0)); cs = (T[w] * T[x]).sum(1); o = np.log((ov[m][1] * 64 + .5) / (64.5 - ov[m][1] * 64)); k = (ov[m][1] > .02) & (ov[m][1] < .98); out[f"overlap_m{m}"] = dict(theta=float(th), tau_eff=float(1 / np.polyfit(cs[k], o[k], 1)[0]), corr_logit_cos=float(np.corrcoef(cs[k], o[k])[0, 1]))
rr = np.random.default_rng(9); U = rr.random; B = lambda q, k: rr.binomial(8, np.broadcast_to(q, (R,) + k)); p1 = p[:, None]
opt = {"a1 bit/pasangan (=pasangan guru keras)": (8 * (U((R, n, 1)) < p1), p1), "a2 bit/hub": (8 * (U((R, n, M)) < p1), p1), "a3 bit/bacaan": (B(p1, (n, 1)), p1), "a4 bit/bacaan/hub": (B(p1, (n, M)), p1), "b1 round(8p)": (np.round(8 * p1)[None], p1), "b2 floor(8p+U)": (np.floor(8 * p1 + U((R, n, 1))), p1), "c1 hub guru THRML": (nT, PTh), "d tilt logit, label 4/8": (np.full((1, n, 1), 4), None)}
opt |= {f"c2 overlap THRML m={m}": (v[0][:, :, None], v[1][:, None]) for m, v in ov.items()}; opt["ref p tepat (host darab)"] = (8 * p1[None], p1)
rows = {}
for k, (L, tgt) in opt.items():
    N_, P_ = (nZ, Ptl) if tgt is None else (nS, P); tg = .5 if tgt is None else tgt; ex = (up(P_ - tg) * dE); v = np.repeat(np.broadcast_to(N_ - L, (R, n, M)), c, 2); est = np.concatenate([v, v], 2) * De / 8 / S; sl = (est * ex).sum((1, 2)) / (ex ** 2).sum(); er = ((est - ex) ** 2).mean()
    rows[k] = dict(slope=round(float(sl.mean()), 3), se=round(float(sl.std(ddof=1) / R ** .5), 3), resid_bias=round(float((np.broadcast_to(N_ - L, (R, n, M)) / 8 - (P_ - tg)).mean()), 4), noise_var=float(er), signal=float((ex ** 2).mean()), nv_over_signal=round(float(er / (ex ** 2).mean()), 2), label_var=round(float((np.broadcast_to(L / 8 - tg, (R, n, M)) ** 2).mean()), 4), adds=round(float(abs(np.broadcast_to(N_ - L, (R, n, M))).mean()), 2)); print(k, rows[k], flush=True)
ex = up(P - p1) * dE; vD = ((De / S - dE) ** 2).mean((0,)); out["parts(ref target)"] = dict(hub=float((np.repeat(np.tile(((nS / 8 - P) ** 2).mean(0), 1), c, 1).repeat(1, 0) * dE[:, :D] ** 2).mean()), delta=float((up(P - p1) ** 2 * vD).mean())); out["rows"] = rows; out["hub_slope_student"] = float(((nS / 8).mean(0) * (P - P.mean())).sum() / ((P - P.mean()) ** 2).sum()); out["hub_slope_teacher"] = float(((nT / 8).mean(0) * (PTh - PTh.mean())).sum() / ((PTh - PTh.mean()) ** 2).sum())
(C / "runs/fix_warm.json").write_text(json.dumps(out, indent=1)); print(json.dumps({k: v for k, v in out.items() if k != "rows"}))
