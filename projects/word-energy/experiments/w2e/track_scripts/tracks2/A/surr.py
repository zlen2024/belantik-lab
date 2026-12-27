"""SURROGATE training (exact means + noise of the measured size; hub bits drawn from the exact hub chain). Not THRML training.
python surr.py D "seeds" "lrs" scheme ...   OLD v1 DEV gain, exact readout. Data/init/lr schedule as chain.train."""
import sys, time, traceback, chain, jax, jax.numpy as jnp, numpy as np, rw
D, seeds, lrs, names = int(sys.argv[1]), [int(s) for s in sys.argv[2].split(",")], [float(x) for x in sys.argv[3].split(",")], sys.argv[4:]
c, K, V, KN, BT = 3, 1., 1000, 5, 256; M = D//c; fld = rw.field_f(M, K); T1 = float(np.tanh(1.)); TH = 75.; TS = 1.35   # tau hub, tau spin
z = np.load("../sgns_spin_v1/runs/data.npz"); fit, noise = z["fit_pairs"], z["noise"]; dv, dn = z["dev_pairs"], z["dev_neg"]
rep = lambda a: jnp.tile(jnp.repeat(a, c, 1), (1, 2)); N01 = jax.random.normal
def hubs(k, u):
    """Exact joint sample of the hub chain. (N, M) in {0,1}."""
    W = jnp.exp(K*(jnp.array([[1., -1.], [-1., 1.]])-1)); fw = [jax.nn.softmax(jnp.stack([0*u[:, 0], u[:, 0]], -1))]
    for b in range(1, M): v = (fw[-1] @ W)*jax.nn.softmax(jnp.stack([0*u[:, b], u[:, b]], -1)); fw.append(v/v.sum(-1, keepdims=True))
    r = jax.random.uniform(k, u.shape); y = [r[:, -1] < fw[-1][:, 1]]
    for b in range(M-2, -1, -1):
        w = fw[b]*jnp.where(y[0][:, None], W[:, 1], W[:, 0]); y.insert(0, r[:, b]*w.sum(-1) < w[:, 1])
    return jnp.stack(y, 1).astype(u.dtype)
def grad(name, k, h, g, l, sc):
    """sc: current lr factor (used by the integer schemes only)."""
    k = jax.random.split(k, 8); th, tg = jnp.tanh(h), jnp.tanh(g); q = 1+T1*th*tg; on, off = jnp.concatenate([(th+T1*tg)/q, (tg+T1*th)/q], 1), jnp.concatenate([th, tg], 1); d = on-off
    u = rw.log_R(h, g, c)+fld; P = rw.marginals(u, K); L = l[:, None]; e = P-L
    if name == "w2v": return jnp.concatenate(chain.B.w2v_grad(chain.B.OFFSET)(None, h, g, l), 1)
    if name == "exact": return rep(e)*d
    kind, *a = name.split(":"); a = [int(x) for x in a]; vs = lambda m, S: jnp.sqrt(((1-m*m)/S).clip(0)); hub = lambda S: jnp.sqrt((P*(1-P)).clip(0)*TH/S)*N01(k[0], P.shape)
    dh = lambda A, B: d+vs(on, A/TS*2)*N01(k[1], d.shape)-vs(off, B*2.)*N01(k[2], d.shape)
    if kind == "blk":   # n hub snapshots, each gates its own block of the clamped phases (totals a[0]/a[1])
        y = sum(hubs(q, u) for q in jax.random.split(k[3], a[2]))/a[2]-L; return rep(y)*d+jnp.sqrt(rep(abs(y)))*(dh(a[0], a[1])-d)
    if kind == "prod": return rep(e+hub(a[2]))*dh(a[0], a[1])
    if kind in ("tern", "ternsign", "ternint"):
        n = a[2]; y = sum(hubs(q, u) for q in jax.random.split(k[3], n))/n-L; x = dh(a[0], a[1])
        if kind == "ternsign": return rep(jnp.sign(y))*jnp.sign(x)*.1
        if kind == "ternint":   # raw count difference with S -> S*sc sweeps; table LSB fixed (lr/S); returned value already contains the decay
            S = a[0]*sc; x = d+vs(on, S/TS*2)*N01(k[1], d.shape)-vs(off, S*2)*N01(k[2], d.shape); return rep(y)*jnp.round(x*S)/S
        return rep(y)*x
    mm = rep(jnp.where(L > 0, 1-P, P)); mf = rep(P)*on+(1-rep(P))*off; LL = L > 0; ml, mn = jnp.where(LL, on, off), jnp.where(LL, off, on); S = a[0]
    base = rep(e+hub(S))*d
    F1, C1 = 1-mf**2, 1-ml**2      # coefficients = tau fitted on meas.log (D=24 trained + early)
    v = dict(contr=6.1*(F1+C1), contrcrn=2.6*(F1+C1), contrdir=6.2*F1+.65*C1, gate=mm*11*(1-mn**2+C1), gatemean=mm*10.5*(1-mn**2)+mm**2*.65*C1)[kind]/S
    out = base+jnp.sqrt(v.clip(0))*N01(k[4], d.shape)
    return out
def lrsched(name, steps):
    s = (1-np.arange(steps)/steps).clip(1e-3); return 2.**np.round(np.log2(s)).clip(-4) if "ternint" in name or name.endswith("@p2") else s
def train(name, s, lr, mult):
    steps = 600_000*mult//BT; r = np.random.default_rng([s, 2]); pos = fit[r.integers(0, len(fit), (steps, BT))]; neg = r.choice(V, (steps, BT, KN), p=noise)
    w = np.repeat(pos[..., :1], KN+1, 2).reshape(steps, -1); x = np.concatenate([pos[..., 1:], neg], 2).reshape(steps, -1); lab = jnp.tile(jnp.arange(KN+1) == 0, BT).astype(jnp.float32); p0 = np.random.default_rng([s, 1]).normal(0, .1, (2, V, D)).astype(np.float32); sc = jnp.asarray(lrsched(name, steps), jnp.float32); nm = name.replace("@p2", "")
    def step(p, a):
        w_, x_, s_, k = a; G = grad(nm, k, p[0][w_], p[1][x_], lab, s_); return (p[0].at[w_].add(-lr*s_*G[:, :D]), p[1].at[x_].add(-lr*s_*G[:, D:])), None
    if name not in RUN: RUN[name] = 1
    return jax.jit(lambda p, a: jax.lax.scan(step, p, a)[0])((jnp.asarray(p0[0]), jnp.asarray(p0[1])), (w, x, sc, jax.random.split(jax.random.key(1000+s), steps)))
RUN = {}; scf = jax.jit(lambda a, b: rw.marginals(rw.log_R(a, b, c)+fld, K).mean(1))
def gain(e, dot=False):
    f = lambda a, b: (e[0][a]*e[1][b]).sum(1) if dot else np.asarray(scf(e[0][a], e[1][b])); s = f(dv[:, 0], dv[:, 1]); return float(np.mean([((s > t)+.5*(s == t)).mean() for t in (f(dv[:, 0], dn[:, k]) for k in range(min(5, dn.shape[1])))]))-.5
for name in names:
    nm, mult = (name.split("*")+["1"])[:2]
    for lr in lrs:
      try:
        t = time.time(); v = [np.asarray(train(nm, s, lr, int(mult))) for s in seeds]; G = [gain(e, nm == 'w2v') for e in v]; print(f"D={D} s{sys.argv[2]} {name:22s} lr {lr:<5} gain {np.mean(G):.4f} {[round(x, 4) for x in G]} rms {float((v[0][0]**2).mean()**.5):.2f} {time.time()-t:.0f}s", flush=True)
      except Exception: traceback.print_exc()
