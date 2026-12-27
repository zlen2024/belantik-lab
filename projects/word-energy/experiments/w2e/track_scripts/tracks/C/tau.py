"""Hub tau on the FULL graph (gadget auxiliaries; hub links direct or through relays) by two-colour Gibbs in JAX, field-only start. Not THRML.
python tau.py emb.npy c topo K L sweeps      L = links per hub-hub edge (1 direct, 3 = 2 relays, 2 = 1 relay: hubs then share a colour)."""
import sys, json, time
import jax, jax.numpy as jnp, numpy as np
import rw, learn as T, graphs as G
def full(D, c, topo, K, L):
    M = D // c; E = []; w = []; Q = rw.Q; W = {"a": {"s": Q["al"], "t": Q["al"], "y": Q["ay"]}, "b": {"s": Q["al"], "t": Q["al"], "y": -Q["ay"]}, "c": {"s": Q["e"], "t": -Q["e"]}}
    for i in range(D):
        for u, v in G.gadget_edges(i, f"y{i // c}"): E.append((u, v)); w.append(W[u[0]][v[0]])
    if K:
        kl = float(np.arctanh(np.tanh(K) ** (1 / L)))
        for a, b in T.edges(topo, M):
            ch = [f"y{a}"] + [f"r{a}_{b}_{k}" for k in range(L - 1)] + [f"y{b}"]; E += list(zip(ch, ch[1:])); w += [kl] * L
    names = [f"s{i}" for i in range(D)] + [f"t{i}" for i in range(D)] + [f"{k}{i}" for i in range(D) for k in "abc"] + [f"y{b}" for b in range(M)]; names += sorted({n for e in E for n in e} - set(names))
    col = {}
    adj = {n: [] for n in names}
    for a, b in E: adj[a].append(b); adj[b].append(a)
    for r in names:
        if r in col: continue
        col[r] = 0; st = [r]
        while st:
            u = st.pop()
            for v in adj[u]:
                if v not in col: col[v] = 1 - col[u]; st.append(v)
                assert col[v] != col[u], "not two-colourable"
    ix = {n: i for i, n in enumerate(names)}; n = len(names); A = np.zeros((n, n), np.float32)
    for (a, b), x in zip(E, w): A[ix[a], ix[b]] = A[ix[b], ix[a]] = x
    return names, A, np.array([col[n] for n in names]), max(map(len, adj.values())), len(E)
def tau_of(y):
    z = y - y.mean(0); v = (z * z).mean(); t = 1.             # per-pair mean removed over a long run
    for l in range(1, len(y) // 5):
        r = (z[l:] * z[:-l]).mean() / v
        if r < .03: break
        t += 2 * r
    return float(t)
def pairs(emb, N, seed=1):
    """half DEV positives, half their first negatives: both kinds of evidence."""
    i = np.random.default_rng(seed).choice(len(T.d), N, replace=False); a = T.d[i, 0]; b = np.where(np.arange(N) % 2, T.d[i, 1], T.dn[i, 0]); return jnp.asarray(emb[0][a]), jnp.asarray(emb[1][b])
def measure(emb, c, topo, K, L, sweeps, N=96, warm=300):
    D = emb.shape[-1]; M = D // c; h, g = pairs(emb, N); names, A, col, deg, ne = full(D, c, topo, K, L); n = len(names); Q = rw.Q
    _, YT, lw, f = T.model(D, c, topo, K, ""); ex = np.asarray(jax.nn.softmax(lw(h, g), -1) @ YT.T)
    aux = jnp.tile(jnp.array([Q["a0"], -Q["a0"], 0.]), (N, D)); fy = jnp.full((N, M), f / 2 + c * (-.5 * np.log(np.cosh(rw.J)) + Q["yb"]))
    F = jnp.concatenate([h, g, aux, fy, jnp.zeros((N, n - 5 * D - M))], 1).astype(jnp.float32); A = jnp.asarray(A); m = [jnp.asarray(col == p) for p in (0, 1)]
    def body(s, k):
        U = jax.random.uniform(k, s.shape)
        for q in m: s = jnp.where(q, 2. * (U < jax.nn.sigmoid(2 * (F + s @ A))) - 1, s)
        return s, s[:, 5 * D:5 * D + M] > 0
    s = -jnp.ones_like(F); y = np.asarray(jax.jit(lambda s, k: jax.lax.scan(body, s, jax.random.split(k, warm + sweeps))[1])(s, jax.random.key(0)))[warm:].astype(np.float32)
    P = y.mean(0); pb = y.mean(-1)
    r = dict(D=D, c=c, topo=topo, K=K, L=L, spins=n, edges=ne, degree=deg, tau_hub=round(tau_of(y), 1), tau_Pbar=round(tau_of(pb), 1), var_Pbar=round(float(pb.var(0).mean()), 4), sweeps=sweeps,
             Pbar_rms_err=round(float(((P - ex).mean(-1) ** 2).mean() ** .5), 4), slope=round(float(np.polyfit(ex.mean(-1), P.mean(-1), 1)[0]), 3))
    r["noise_32"] = round(float(np.sqrt(np.mean([(pb[i:i + 32].mean(0) - ex.mean(-1)) ** 2 for i in range(0, sweeps - 32, 32)]))), 3)
    return r
if __name__ == "__main__":
    emb = np.load(sys.argv[1]); L, sw = int(sys.argv[5]), int(sys.argv[6])
    r = measure(emb, int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), L, sw); r["emb"] = sys.argv[1].split("/")[-1]; print(json.dumps(r)); open("../../../.tmp/tracks/C/tau.jsonl", "a").write(json.dumps(r) + "\n")
