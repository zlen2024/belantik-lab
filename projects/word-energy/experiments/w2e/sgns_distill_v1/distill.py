"""Teach a coupled spin graph which words belong together. One table of fields: one word = one energy landscape.
Start: random numbers. The teacher only chooses word pairs and gives an integer target 0..8 for the 8 hub reads of that pair:
  p = sigmoid((cos/SD - b)/s), target = floor(8p + u). Increment = -(reads - target) * (count_on - count_off): integers only.
Arms: reads (THRML samples) | surr (exact moments + modelled count noise, planning only) | own (exact gradient) | w2v (dot product, same pairs).
10% of word pairs (symmetric hash) are never trained on.   python distill.py '{"arm":"own","lr":0.4,...}' ..."""
import os, sys, json, time; os.environ["NB"] = "8"
from pathlib import Path; H = Path(__file__).resolve().parent; sys.path[:0] = [str(H), str(H.parent / "sgns_vocab5k_v1")]
import big, numpy as np, jax, jax.numpy as jnp; from big import rw, eng, B, F, c
R, G, CH = 8, 6144, 40                                              # reads, pairs per update, updates per chunk
unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
DEF = dict(arm="own", V=5000, D=48, K=1.25, J=1., seed=0, lr=.4, pairs=4.9e6, b=2., s=.7, k=300, tau=1., teacher="gnews", shuffle=0, half=.5, hold=1)

class Teacher:
    def __init__(s, X, ok, cf):
        V = len(X); s.V, s.cf = V, cf; X = unit(X - X[ok].mean(0)) * ok[:, None]
        if cf["shuffle"]: q = np.flatnonzero(ok); X = X.copy(); X[q] = X[np.random.default_rng(1).permutation(q)]
        s.X = X; s.ids = np.flatnonzero(ok); r = np.random.default_rng(3); a, b = r.choice(s.ids, (2, 200000)); s.sd = float((X[a] * X[b])[a != b].sum(1).std()); k = cf["k"]; s.i = np.zeros((V, k), np.int32); pr = np.zeros((V, k))
        for o in range(0, V, 1000):
            C = X[o:o + 1000] @ X.T / s.sd; C[:, ~ok] = -99; C[np.arange(len(C)), np.arange(o, o + len(C))] = -99; i = np.argpartition(-C, k, 1)[:, :k]; v = np.take_along_axis(C, i, 1); s.i[o:o + 1000] = i; p = np.exp((v - v.max(1, keepdims=True)) / cf["tau"]); pr[o:o + 1000] = p / p.sum(1, keepdims=True)
        s.cdf = (np.cumsum(pr, 1).clip(0, 1) + np.arange(V)[:, None]).ravel()
    def draw(s, seed, q):
        r = np.random.default_rng([seed, 7, q]); n = G * CH; m = int(G * s.cf["half"]); w = r.choice(s.ids, n); x = r.choice(s.ids, n)
        z = s.i.ravel()[np.searchsorted(s.cdf, w + r.random(n) * .999999, "right").clip(0, s.i.size - 1)]; x = np.where(np.tile(np.arange(G) < m, CH), z, x); sw = r.random(n) < .5; w, x = np.where(sw, x, w), np.where(sw, w, x)
        y = np.floor(R / (1 + np.exp(-((s.X[w] * s.X[x]).sum(1) / s.sd - s.cf["b"]) / s.cf["s"])) + r.random(n)); m = (w != x) & ~(held(w, x) if s.cf["hold"] else False)
        return [a.reshape(CH, G) for a in (w.astype(np.int32), x.astype(np.int32), y.astype(np.int32), m)]
def held(a, b): lo, hi = np.minimum(a, b).astype(np.uint64), np.maximum(a, b).astype(np.uint64); return ((lo * np.uint64(2654435761) ^ hi * np.uint64(40503) * np.uint64(97)) * np.uint64(11400714819323198485) >> np.uint64(40)) % np.uint64(10) == 0

def sampled(key, h, g, y, K, S):
    k = jax.random.split(key, 3); n = big.hub_reads(k[2], h.shape[1] // c, K, h, g, R); d = F.clamped_moments(k[0], h, g, True, 32, S) - F.clamped_moments(k[1], h, g, False, 0, S)
    r = jnp.repeat(n - y[:, None], c, 1); return -jnp.concatenate([r, r], 1) * jnp.round(d * S).astype(jnp.int32)
def exact_delta(h, g, y, K, average):
    """exact increment; average=True: the host replaces each hub's P(y_b=+1) by the mean over hubs (the critic's cheap alternative to a chain)"""
    M = h.shape[1] // c; P = rw.marginals(rw.log_R(h, g, c) + rw.field_f(M, K), K); P = jnp.broadcast_to(P.mean(1, keepdims=True), P.shape) if average else P
    a, b, t = jnp.tanh(h), jnp.tanh(g), np.tanh(rw.J); z = 1 + t * a * b; r = jnp.repeat(P - y[:, None], c, 1); return jnp.concatenate([r * ((a + t * b) / z - a), r * ((b + t * a) / z - b)], 1)
def train(T, cf, part=None, limit=None, log=print):
    arm, D, K, V = cf["arm"], cf["D"], cf["K"], cf["V"]; Q = int(cf["pairs"]) // (G * CH); ints = arm in ("reads", "surr"); lsb = 2. ** cf["lr"] if ints else None; rw.J = cf["J"]; rw.field_f(D // c, K); Ss = big.S_of(Q); q0 = 0
    p = np.random.default_rng([cf["seed"], 1]).normal(0, .1, (V, D)); p = np.round(p / lsb).astype(np.int32) if ints else p.astype(np.float32)
    if part and part.exists():
        with np.load(part) as u: p, q0 = u["p"], int(u["q"])
    g0 = None if ints else B.w2v_grad(B.OFFSET) if arm == "w2v" else rw.own_grad(K, c); keys = jax.random.split(jax.random.key(4000 + cf["seed"]), Q * CH)
    def make(S):
        def f(p, a):
            w, x, y, m, l, k = a; h, g = p[w], p[x]
            if ints: d = (sampled(k, h * lsb, g * lsb, y, K, S) if arm == "reads" else big.surr(k, h * lsb, g * lsb, y / R, K, S)[0]) * m[:, None]
            elif arm == "hostavg": d = -l * exact_delta(h, g, y / R, K, True) * m[:, None]
            else: d = -l * jnp.concatenate(g0(None, h, g, y / R), 1) * m[:, None]
            return p.at[w].add(d[:, :D]).at[x].add(d[:, D:]), None
        return jax.jit(lambda p, a: jax.lax.scan(f, p, a)[0])
    fs = {}; p = jnp.asarray(p); t0 = time.time(); end = min(limit or Q, Q)
    with eng.patched(True, True):
        for q in range(q0, end):
            S = int(Ss[q]) if ints else 0; lr = np.zeros(CH) if ints else cf["lr"] * np.clip(1 - (q * CH + np.arange(CH)) / (Q * CH), 1e-3, 1)
            p = jax.block_until_ready(fs.setdefault(S, make(S))(p, (*T.draw(cf["seed"], q), jnp.asarray(lr, jnp.float32), keys[q * CH:(q + 1) * CH])))
            if part and ((q + 1) % 4 == 0 or q + 1 == end): t = part.with_name("tmp_" + part.name); np.savez(t, p=np.asarray(p), q=q + 1); os.replace(t, part)
            if arm == "reads" and (q - q0) % 4 == 0: e = (time.time() - t0) / (q + 1 - q0); log(f"{q + 1}/{Q} S={S} left {e * (end - q - 1) / 60:.0f} min", flush=True)
    rw.J = 1.; return np.asarray(p), dict(cf, seconds=round(time.time() - t0, 1), device=str(jax.devices()[0]))
def fields(p, cf): return p.astype(np.float32) * (2. ** cf["lr"] if cf["arm"] in ("reads", "surr") else 1)
def fidelity(E, X, n=500):
    """held-out pairs only: Spearman with the teacher cosine, and overlap of the 10 nearest among held-out candidates"""
    q = np.random.default_rng(3).choice(np.flatnonzero(np.linalg.norm(X, axis=1) > 0), n, replace=False); E = unit(E - E.mean(0)); a, b = [], []; rk = lambda v: np.argsort(np.argsort(v))
    for i in q: m = held(np.full(len(X), i), np.arange(len(X))); m[i] = 0; m = np.flatnonzero(m); s, t = E[m] @ E[i], X[m] @ X[i]; a.append(np.corrcoef(rk(s), rk(t))[0, 1]); b.append(len(set(np.argsort(-s)[:10]) & set(np.argsort(-t)[:10])) / 10)
    return float(np.mean(a)), float(np.mean(b))
def rows(name, V):
    z = np.load(H / "runs/teacher.npz"); n = name.split("+"); ok = np.all([z[a + "_ok"][:V] for a in n], 0); X = [unit(z[a][:V].astype(np.float32)) for a in n]; return np.concatenate([unit(x - x[ok].mean(0)) for x in X], 1), ok
if __name__ == "__main__":
    import refs; t0 = time.time(); last = 0
    for a in sys.argv[1:]:
        cf = dict(DEF, **json.loads(a))
        if time.time() - t0 + last > 270: print("not run", a); continue
        t1 = time.time(); X, ok = rows(cf["teacher"], cf["V"]); T = Teacher(X, ok, cf); p, i = train(T, cf); E = fields(p, cf); i["judge_dev"] = float(refs.gain(E, refs.load(cf["V"], "dev")).mean()); T0 = unit(X - X[ok].mean(0)) * ok[:, None]; i["rho"], i["r10"] = fidelity(E, T0); i["max"] = float(abs(E).max()); i["a"] = a
        with open(H / "runs/dev.jsonl", "a") as f: f.write(json.dumps(i) + "\n")
        print(a, f"| judge {i['judge_dev']:.4f} rho {i['rho']:.3f} r10 {i['r10']:.3f} max {i['max']:.2f} {i['seconds']}s", flush=True); last = time.time() - t1
        if "save" in cf: np.save(H / f"runs/{cf['save']}.npy", E)
