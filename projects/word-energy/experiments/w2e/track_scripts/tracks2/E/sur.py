"""SURROGATE training (not spin training): exact own-error gradient + noise and bias of a schedule. V=1000, c=3, K=1, 3 seeds.
python sur.py D positives lr "name:S_on,S_off,bias,slope,n_eff[,offshare]" ...   name exact|w2v need no numbers. Scores: OLD v1 DEV, first 10 negatives."""
import sys, json, time, os; sys.path[:0] = [".", "../../../.tmp/tracks2/E"]
import chain as C, rw, jax, jax.numpy as jnp, numpy as np
c, V, KN, BT, K = 3, 1000, 5, 256, 1.
z = np.load("../sgns_spin_v1/runs/data.npz"); T = np.tanh(1.)

def fb(u):
    """log-free forward/backward messages of the open hub chain. u (N, M) -> marginals P(+1), and right messages for sampling."""
    M = u.shape[1]; W = jnp.array([[1., np.exp(-2 * K)], [np.exp(-2 * K), 1.]], jnp.float32); w = jnp.stack([jax.nn.sigmoid(-u), jax.nn.sigmoid(u)], -1)      # (N, M, 2)
    B = [jnp.ones_like(w[:, 0])]
    for b in range(M - 1, 0, -1): v = (w[:, b] * B[0]) @ W; B.insert(0, v / v.sum(1, keepdims=True))
    A = w[:, 0]; P = []
    for b in range(M):
        if b: A = (A @ W) * w[:, b]; A = A / A.sum(1, keepdims=True)
        q = A * B[b]; P.append(q[:, 1] / q.sum(1))
    return jnp.stack(P, 1), [w[:, b] * B[b] for b in range(M)], W

def draw(key, wb, W, n):
    """n independent exact samples of the hub vector: (n, N, M)."""
    M, N = len(wb), wb[0].shape[0]; U = jax.random.uniform(key, (M, n, N)); y = U[0] < wb[0][:, 1] / wb[0].sum(1); out = [y]
    for b in range(1, M):
        p1 = jnp.where(y, W[1, 1], W[0, 1]) * wb[b][:, 1]; p0 = jnp.where(y, W[1, 0], W[0, 0]) * wb[b][:, 0]; y = U[b] * (p0 + p1) < p1; out.append(y)
    return jnp.stack(out, -1)

def grad_fn(D, sp):
    M = D // c; fld = rw.field_f(M, K)
    if sp: S_on, S_off, bias, slope, ne = sp[:5]; share = len(sp) > 5 and sp[5]; n = int(np.ceil(ne - 1e-9)); m = n - 1
    if sp and m: al = float(np.roots([m + m * m, -2 * m, 1 - 1 / ne]).real.max()) if ne < n else 1 / n; wt = jnp.array([al] * m + [1 - m * al], jnp.float32)
    elif sp: wt = jnp.ones(1)
    def f(key, h, g, l):
        th, tg = jnp.tanh(h), jnp.tanh(g); q = 1 + T * th * tg; ms, mt = (th + T * tg) / q, (tg + T * th) / q
        P, wb, W = fb(jnp.log(q).reshape(-1, M, c).sum(-1) + fld)
        if not sp: r = jnp.repeat(P - l[:, None], c, 1); return r * (ms - th), r * (mt - tg)
        k = jax.random.split(key, 4); Y = draw(k[0], wb, W, n); Ph = jnp.tensordot(wt, Y.astype(jnp.float32), 1) + bias + (slope - 1) * (P - P.mean())
        cov = (T + th * tg) / q - ms * mt; vs, vt = (1 - ms ** 2).clip(1e-9), (1 - mt ** 2).clip(1e-9); lam = (cov ** 2 / (vs * vt)).clip(0, .9999)
        a = jnp.sqrt(vs * (1 + lam) / (1 - lam) / 2 / S_on); Cn = cov / (1 - lam) / S_on; e = jax.random.normal(k[1], (4, *h.shape)); bt = Cn / a
        es, et = a * e[0], bt * e[0] + jnp.sqrt((vt * (1 + lam) / (1 - lam) / 2 / S_on - bt ** 2).clip(0)) * e[1]
        if share: eo = jnp.repeat(e[2].reshape(-1, KN + 1, D)[:, 0], KN + 1, 0) / np.sqrt(share)              # one off phase per centre word, budget x share
        else: eo = e[2]
        os_, ot = jnp.sqrt((1 - th ** 2) / 2 / S_off) * eo, jnp.sqrt((1 - tg ** 2) / 2 / S_off) * e[3]
        r = jnp.repeat(Ph - l[:, None], c, 1); return r * (ms + es - th - os_), r * (mt + et - tg - ot)
    return f

def w2v(key, h, g, l):
    r = (jax.nn.sigmoid((h * g).sum(1) - np.log(5)) - l)[:, None]; return r * g, r * h

def train(D, positives, lr, sp, seeds=(0, 1, 2), limit=None):
    steps = positives // BT; S = len(seeds); w = np.empty((steps, S, BT * (KN + 1)), np.uint16); x = np.empty_like(w); fit = z["fit_pairs"]; P0 = []
    for i, s in enumerate(seeds):
        r = np.random.default_rng([s, 2]); pos = fit[r.integers(0, len(fit), (steps, BT))]; neg = r.choice(V, (steps, BT, KN), p=z["noise"])
        w[:, i] = np.repeat(pos[..., :1], KN + 1, 2).reshape(steps, -1) + i * V; x[:, i] = np.concatenate([pos[..., 1:], neg], 2).reshape(steps, -1) + i * V
        P0.append(np.random.default_rng([s, 1]).normal(0, .1, (2, V, D)).astype(np.float32))
    w, x = w.reshape(steps, -1), x.reshape(steps, -1); lrs = (lr * (1 - np.arange(steps) / steps).clip(1e-3)).astype(np.float32); lab = jnp.tile(jnp.arange(KN + 1) == 0, BT * S).astype(jnp.float32)
    G = w2v if sp == "w2v" else grad_fn(D, sp)
    def step(p, a):
        w_, x_, l_, k = a; dh, dg = G(k, p[0][w_], p[1][x_], lab); return (p[0].at[w_].add(-l_ * dh), p[1].at[x_].add(-l_ * dg)), None
    run = jax.jit(lambda p, a: jax.lax.scan(step, p, a)[0]); p = tuple(jnp.asarray(np.concatenate([q[i] for q in P0])) for i in (0, 1)); keys = jax.random.split(jax.random.key(77), steps); end = limit or steps
    for a in range(0, end, 500): s = slice(a, min(a + 500, end)); p = run(p, (w[s], x[s], jnp.asarray(lrs[s]), keys[s]))
    return np.stack([np.asarray(q).reshape(S, V, D) for q in p], 1)

def gain(e, w2):
    d, n = z["dev_pairs"], z["dev_neg"]; D = e.shape[-1]; f = jax.jit(lambda a, b: (a * b).sum(1) if w2 else fb(jnp.log(1 + T * jnp.tanh(a) * jnp.tanh(b)).reshape(-1, D // c, c).sum(-1) + rw.field_f(D // c, K))[0].mean(1))
    s = f(e[0][d[:, 0]], e[1][d[:, 1]]); return float(np.mean([float(((s > t) + .5 * (s == t)).mean()) for t in (f(e[0][d[:, 0]], e[1][n[:, k]]) for k in range(10))])) - .5

if __name__ == "__main__":
    D, pos = int(sys.argv[1]), int(sys.argv[2]); out = open("../../../.tmp/tracks2/E/sur.jsonl", "a")
    for lr in map(float, sys.argv[3].split(",")):
        for a in sys.argv[4:]:
            t = time.time(); nm, _, v = a.partition(":"); sp = "w2v" if nm == "w2v" else tuple(float(q) for q in v.split(",")) if v else None
            E = train(D, pos, lr, sp); g = [gain(q, nm == "w2v") for q in E]
            print(f"D={D} pos={pos} lr={lr} {a}: {np.mean(g):.4f}", [round(q, 4) for q in g], "%.0fs" % (time.time() - t), flush=True); out.write(json.dumps(dict(D=D, pos=pos, lr=lr, name=nm, spec=v, gains=g)) + "\n"); out.flush()
