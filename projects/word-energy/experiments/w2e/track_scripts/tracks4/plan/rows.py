"""Exact probe: 200 sense rows trained FROM RANDOM by the existing distill pair rule (exact gradient, arm own), table frozen. Targets: label-free teacher prototypes. Whole-K pipelines."""
import sys, os; from pathlib import Path; T4 = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(T4 / "D"))
from rivals import *
W1 = W / "sgns_distill_v1/runs"; tab = {k: (lambda e: e * (2. ** -13 if abs(e).max() > 50 else 1))(np.load(W1 / f"final_reads_K{k}_J1.0_gnews+v3_s0.npy").astype(np.float32)) for k in (1.25, 0.)}
X = X.astype(np.float32); rn_ = {k: np.linalg.norm(v[fit] - v.mean(0), axis=1).mean() for k, v in tab.items()}
f = alc(MC["pca48"], X); Gp = pool(pca, ctx); gp = pool(pca, CW); lse = lambda a: np.logaddexp(a[0], a[1]); G = {k: pool(v, ctx) for k, v in tab.items()}; g = {k: pool(v, CW) for k, v in tab.items()}
fl = {k: rw.field_f(16, k) for k in tab}
def L(h, x, K): fr = fl[K]; return rw.logZ(rw.log_R(h, x, C) + fr, K) - rw.logZ(jnp.zeros(16) + fr, K)
LJ = jax.jit(L, static_argnums=2); ev = lambda h, x, K: np.asarray(LJ(jnp.asarray(h, jnp.float32), jnp.asarray(x, jnp.float32), K))
own = {k: rw.own_grad(k, C) for k in tab}; ban = np.r_[PA, PB]
def train(PT, K, seed, steps=240, B_=8, lr=None):
    lr = lr or (.8 if K else .4); r = np.random.default_rng([seed, 5]); Y = PT @ X.T / SD; Y[:, ~ok] = -99; Y[np.arange(len(Y))[:, None], np.r_[PA, PB][None]] = -99; nb = np.argsort(-Y, 1)[:, :300]; q = np.exp((np.take_along_axis(Y, nb, 1) - np.take_along_axis(Y, nb[:, :1], 1)) / 2); q /= q.sum(1, keepdims=True); cd = np.cumsum(q, 1); R_ = len(PT); h = jnp.asarray(r.normal(0, .1, (R_, 48)), jnp.float32); E_ = jnp.asarray(tab[K]); al = np.setdiff1d(np.flatnonzero(ok), ban)
    v1 = np.stack([(r.random((R_, 1)) > cd).sum(1).clip(0, 299) for _ in range(steps * B_ // 2)], 1); v1 = np.take_along_axis(nb, v1, 1); v2 = r.choice(al, v1.shape); v = np.concatenate([v1.reshape(R_, steps, -1), v2.reshape(R_, steps, -1)], 2); y = 1 / (1 + np.exp(-(np.take_along_axis(Y, v.reshape(R_, -1), 1) - 2) / .7)).reshape(v.shape)
    @jax.jit
    def go(h, v, y, l):
        def st(h, a): vv, yy, ll = a; d = own[K](None, jnp.repeat(h, B_, 0), E_[vv.ravel()], yy.ravel().astype(h.dtype))[0]; return h - ll * d.reshape(R_, B_, 48).sum(1), None
        return jax.lax.scan(st, h, (v, y, l))[0]
    return np.asarray(go(h, jnp.asarray(v.transpose(1, 0, 2)), jnp.asarray(y.transpose(1, 0, 2), jnp.float32), jnp.asarray(np.clip(1 - np.arange(steps) / steps, 1e-2, 1) * lr, jnp.float32)))
ri = np.random.default_rng(3); a_, b_ = ri.choice(np.flatnonzero(ok), (2, 200000)); SD = float((X[a_] * X[b_])[a_ != b_].sum(1).std())
def descend(H2, lp, K, starts=48, seed=0):   # local minima of -log sum_k p_k exp L(h_k,t): count + deepest pattern; H2 (n,2,48), lp (2,n)
    r = np.random.default_rng(seed); N = len(H2); T = np.concatenate([r.choice([-1., 1.], (N, starts, 48)), np.sign(H2 + 1e-9)], 1).astype(np.float32); FL = jnp.asarray(1 - 2 * np.eye(48), jnp.float32); Hj = jnp.asarray(H2, jnp.float32); lj = jnp.asarray(lp.T, jnp.float32); a = np.tanh(rw.J)
    def F(t): x = jnp.log1p(a * jnp.tanh(Hj)[:, None, :] * t[:, :, None, :]) if t.ndim == 3 else None; u = x.reshape(*x.shape[:-1], 16, 3).sum(-1) + fl[K]; return jax.nn.logsumexp(rw.logZ(u, K) + lj[:, None], -1)
    Fj = jax.jit(F); st = jax.jit(lambda t: (lambda tt, f0: (lambda f1: jnp.where((f1.max(-1) > f0 + 1e-5)[..., None], jnp.take_along_axis(tt, f1.argmax(-1)[..., None, None], 2)[:, :, 0], t))(F(tt.reshape(N, -1, 48)).reshape(N, -1, 48)))(t[:, :, None] * FL, F(t)))
    T = jnp.asarray(T)
    for i in range(60):
        T2 = st(T)
        if bool((T2 == T).all()): break
        T = T2
    v = np.asarray(Fj(T)); T = np.asarray(T); cntm = np.array([len(np.unique(t, axis=0)) for t in T]); return cntm, T[np.arange(N), v.argmax(1)], i
if __name__ == "__main__":
    lb = Q["pca200"]; mm = lambda Z, lab: np.stack([[Z[(pair == i) & (lab == k)].mean(0) for k in (0, 1)] for i in range(NP)]); ALL = {}; Tt = n(X); ctX = Tt[Cd]
    for cond in ("occ", "mean"):
        acc = {}; st_ = []
        for sd in (0, 1, 2):
            PF = f(mm(Gp, lb[sd]).reshape(-1, 48)).reshape(NP, 2, -1); D_ = PF - PF.mean(1, keepdims=True); mean = PF.mean(1) if cond == "occ" else (X[PA] + X[PB]) / 2
            PT = n(PF) if cond == "occ" else n(n(mean)[:, None] + D_ / np.linalg.norm(D_, axis=-1, keepdims=True).mean()); one = n(mean)
            for K in (1.25, 0.):
                H2 = train(PT.reshape(NP * 2, -1), K, sd).reshape(NP, 2, 48); H1 = train(one, K, sd); mE = tab[K].mean(0); JE = tab[K][Cd]; cs = n(mm(G[K], lb[sd]) - G[K].mean(0)) * rn_[K]; gx = (n(g[K] - G[K].mean(0)) * rn_[K]).astype(np.float32); co = {s_: np.stack([ev((H2[pid, k] * s_)[:, None], JE, K) for k in (0, 1)]) for s_ in (.5, .7, 1.)}
                for nm, pr in (("", slice(None)), (" SHUFFLED", perm)):
                    gr = {}; gs = {}
                    for x in (.5, 1, 2, 3, 5):
                        for tag, hs, xx, gg in (("ctx", cs, gx, gr), ("same", H2, g[K], gs)):
                            lc = np.stack([ev(hs[pid, k], x * xx[pr], K) for k in (0, 1)]); lp = lc - lse(lc)
                            for s_, q in co.items(): gg[(x, s_)] = per(lse(lp[:, :, None] + q))
                    acc.setdefault(f"{cond} trained rows K={K}, context rows select{nm}", {})[sd] = cross(gr); acc.setdefault(f"{cond} trained rows K={K}, same rows select{nm}", {})[sd] = cross(gs)
                acc.setdefault(f"{cond} trained ONE row K={K}, no context", {})[sd] = cross({s_: per(ev((H1[pid] * s_)[:, None], JE, K)) for s_ in (.5, .7, 1.)})
                nt = n(tab[K] - mE)[Cd]; sel = n(mm(Gp, lb[sd]) - Gp.mean(0))[pid]; a = (sel * n(gp - Gp.mean(0))[:, None]).sum(-1)
                acc.setdefault(f"{cond} trained rows K={K}, cosine + host softmax", {})[sd] = cross({b: per(np.einsum("nd,nkd->nk", soft(a, b) * n(H2 - mE)[pid, 0] + (1 - soft(a, b)) * n(H2 - mE)[pid, 1], nt)) for b in BE})
                if sd == 0 and cond == "mean":
                    np.savez(T4 / f"plan/rows_{cond}_K{K}.npz", H2=H2, cs=cs, H1=H1); sub = np.flatnonzero(np.arange(len(pid)) % 8 == 0); lc = np.stack([ev(cs[pid, k], 2 * gx, K) for k in (0, 1)]); lp = (lc - lse(lc))[:, sub]; hs = np.stack([ev(cs[pid, k], 2 * gx[perm], K) for k in (0, 1)]); ls = (hs - lse(hs))[:, sub]; z_ = np.log(.5) * np.ones_like(lp); o_ = {}
                    for nm, l_ in (("sentence", lp), ("shuffled", ls), ("no context", z_)): cn, tb, it = descend(H2[pid[sub]], l_, K); ne = np.einsum("nd,nkd->nk", tb, n(tab[K])[Cd[sub]][:, :20]).argmax(1); o_[nm] = tb; print(f"  VALLEYS K={K} {nm:11s} minima median {np.median(cn)} share>=2 {np.mean(cn >= 2):.3f} max {cn.max()} | deepest named true {np.mean(ne < 10):.3f} steps {it}")
                    print("  deepest valley differs from no-context", np.mean((o_["sentence"] != o_["no context"]).any(1)).round(3), "sign(h1) v sign(h2) differing spins", (np.sign(H2[:, 0]) != np.sign(H2[:, 1])).sum(1).mean(), flush=True)
            sel = n(mm(Gp, lb[sd]) - Gp.mean(0))[pid]; a = (sel * n(gp - Gp.mean(0))[:, None]).sum(-1); acc.setdefault(f"{cond} full teacher prototypes + host softmax", {})[sd] = cross({b: per(np.einsum("nd,nkd->nk", soft(a, b) * PT[pid, 0] + (1 - soft(a, b)) * PT[pid, 1], ctX)) for b in BE})
        for k, v in acc.items(): avg(k, [v[x][0] for x in (0, 1, 2)]); print("      chosen", v[0][1])
        b = RES[f"{cond} trained rows K=1.25, context rows select"]
        for k in acc: x = (b - RES[k])[:, :2].mean(1); q_ = ci(x); print(f"  K=1.25 ctx-select minus {k:58s} {x[has].mean():+.3f} [{q_[0]:+.3f},{q_[1]:+.3f}]")
        print(round(time.time() - t0), "s", flush=True)
    np.savez(T4 / "plan/res_rows.npz", **RES)
