"""Track D library. Panel = probe3 DEV panel, rebuilt with the same random stream. Learning uses tok_train only; true identities are used to score."""
import sys, os, time, json; from pathlib import Path; t0 = time.time()
H = Path(__file__).resolve().parent; P = H.parents[2]; W = P / "experiments/w2e"; sys.path[:0] = [str(W / "sgns_distill_v1"), str(W / "landscape_v1")]
from landscape import *; import refs, distill as d; H = Path(__file__).resolve().parent
jax.config.update("jax_enable_x64", False)
def lad(hc, gc, h, g, K):
    M = h.shape[-1] // C; f = rw.field_f(2 * M, K); a = rw.log_R(hc, gc, C); b = rw.log_R(h, g, C)
    u = lambda x: jnp.stack(jnp.broadcast_arrays(a, x), -1).reshape(*jnp.broadcast_shapes(a.shape, b.shape)[:-1], 2 * M) + f
    return rw.logZ(u(b), K) - rw.logZ(u(jnp.zeros_like(b)), K)
def shared(hc, gc, h, g, K):
    M = h.shape[-1] // C; f = rw.field_f(M, K); a = rw.log_R(hc, gc, C); b = rw.log_R(h, g, C); a = jnp.broadcast_to(a, b.shape); return rw.logZ(a + b + f, K) - rw.logZ(a + f, K)
LF, SF = jax.jit(lad, static_argnums=4), jax.jit(shared, static_argnums=4)
V = 5000; Dt = W / "sgns_vocab5k_v1/runs/data"
E = np.load(W / "sgns_distill_v1/runs/final_reads_K1.25_J1.0_gnews+v3_s0.npy").astype(np.float32); E = E * (2. ** -13 if abs(E).max() > 50 else 1)
X, ok = d.rows("gnews+v3", V); X = d.unit(X - X[ok].mean(0)) * ok[:, None]; z = np.load(Dt / "vocab.npz"); words = z["words"][:V]; cnt = z["count"][:V]
S = np.asarray(np.memmap(Dt / "tok_dev.bin", np.uint16, "r")).astype(int)
r = np.random.default_rng(0); mid = [i for i in range(300, 3000) if ok[i] and len(words[i]) > 3]; nn = np.argsort(-(X @ X.T) - 0, 1)[:, 1:11]
cN = np.bincount(S[S < V], minlength=V); cand = [i for i in mid if cN[i] >= 8]; r.shuffle(cand); pairs = []
while len(cand) > 1 and len(pairs) < 150:
    a = cand.pop(); j = next((k for k in range(len(cand) - 1, -1, -1) if X[a] @ X[cand[k]] < .05 and not set(nn[a]) & set(nn[cand[k]])), None)
    if j is None: continue
    pairs.append((a, cand.pop(j)))
where = {}; [where.setdefault(x, []).append(i) for i, x in enumerate(S) if x < V]
IDF = np.log(cnt.sum() / cnt).astype(np.float32); idf = lambda c: IDF[c]; rows = []
for a, b in pairs:
    for s, o in ((a, b), (b, a)):
        for p in r.permutation(where[s])[:4]:
            w = S[max(0, p - 8):p + 9]; l = [x for x in w if 100 <= x < V and ok[x] and x not in (s, o)]
            if len(l) < 3: continue
            l = np.array(l); near = np.setdiff1d(nn[l[np.argsort(-np.log(cnt.sum() / cnt[l]))[:3]]].ravel(), np.r_[nn[s], nn[o], s, o]); near = r.permutation(near)[:10]
            if len(near) < 10: continue
            rows.append((s, o, l, near))
s = np.array([x[0] for x in rows]); o = np.array([x[1] for x in rows]); Cd = np.stack([np.r_[nn[x[0]], nn[x[1]], x[3]] for x in rows]); perm = r.permutation(len(rows))
OLD = os.environ.get("PANEL", "C") == "old"; MCF = H / "mean_ctx.npz"
if not OLD:                                        # Track C clean DEV panel; key and pair words are used to score (and to build the given-mean field) only
    sys.path.insert(0, str(H.parent / "C")); import load as LC; DC = LC.dev(); EV = DC["ev"]; KY = DC["key"]; pairs = [None] * len(DC["pairs"]); W2I = {w: i for i, w in enumerate(words)}
    for x in DC["pairs"]: pairs[x["pair"]] = tuple(W2I[w] for w in x["words"])
    s, o = KY["orig"].astype(int).T; Cd = KY["cand"].astype(int); clean = lambda c: np.where((c >= 100) & (c < V) & np.r_[ok, np.zeros(65536 - V, bool)][c], c, V).astype(int); perm = np.random.default_rng(13).permutation(len(s)); H = H / "panelC"; H.mkdir(exist_ok=True)
    if not (H / "occ.npz").exists():
        q0 = np.argsort(DC["tr"]["pair"], kind="stable"); sd0 = np.load(HC := str(Path(LC.__file__).parent / "dev_train_key_SCORE_ONLY.npz"))["side"]; np.savez(H / "occ.npz", ctx=clean(DC["tr"]["ctx"].astype(int))[q0].astype(np.uint16), pair=DC["tr"]["pair"][q0].astype(np.uint8), isA_SCORE_ONLY=(sd0 == 0)[q0])
Cd = np.c_[Cd, s, o]
first = {a: i for i, (a, _) in enumerate(pairs)} | {b: i for i, (_, b) in enumerate(pairs)}; pid = np.array([first[x] for x in s]); isA = np.array([pairs[p][0] == x for p, x in zip(pid, s)])
NP = len(pairs); PA, PB = np.array(pairs).T; fold = np.random.default_rng(77).permutation(NP) % 2     # halves of the DEV pairs
E0 = E - E.mean(0); std = E0.std()
def pcaT(D): q = refs.pca(X.astype(np.float64), D, .5).astype(np.float32); return q * std / q.std()
pca = pcaT(48); n = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
CW = np.full((len(s), 17), V)
if OLD: [CW.__setitem__((i, slice(0, len(x[2]))), x[2]) for i, x in enumerate(rows)]
else: CW[:, :16] = clean(EV['ctx'].astype(int))
def pool(T, ctx):                                  # ctx (n, L) word ids, V = empty; idf weighted mean
    T1 = np.r_[T, np.zeros((1, T.shape[1]), T.dtype)]; q = np.r_[IDF, 0.].astype(np.float32); out = np.zeros((len(ctx), T.shape[1]), np.float32); m = np.zeros(len(ctx), np.float32)
    for k in range(ctx.shape[1]): c = ctx[:, k]; out += q[c][:, None] * T1[c]; m += q[c]
    return out / np.maximum(m, 1e-9)[:, None]
def per(sc):                                       # pairs x (SENSE, TOPIC, original word A v B)
    g, b_, c_ = sc[:, :10, None], sc[:, None, 10:20], sc[:, None, 20:30]; f = lambda y: np.bincount(pid, ((g > y) + .5 * (g == y)).mean((1, 2)), NP) / np.maximum(np.bincount(pid, minlength=NP), 1); ab = ((sc[:, 30] > sc[:, 31]) + .5 * (sc[:, 30] == sc[:, 31]))[:, None, None]; return np.stack([f(b_), f(c_), np.bincount(pid, ab[:, 0, 0], NP) / np.maximum(np.bincount(pid, minlength=NP), 1)], 1)
has = np.bincount(pid, minlength=NP) > 0; B = np.random.default_rng(5).choice(np.flatnonzero(has), (4000, has.sum()))
def ci(x): m = x[B].mean(1); return np.percentile(m, [2.5, 97.5])
def cross(grid):                                   # {setting: per-array}; setting chosen by M on the other half
    ks = list(grid); A = np.stack([grid[k] for k in ks]); out = np.zeros((NP, 3)); ch = []
    for f in (0, 1): i = int(A[:, (fold != f) & has][..., :2].mean((1, 2)).argmax()); out[fold == f] = A[i][fold == f]; ch.append(ks[i])
    return out, ch
def show(name, p, ch=""): m = p[:, :2].mean(1); a = p[has]; q, t = ci(m), ci(p[:, 0]); print(f"{name:44s} SENSE {a[:, 0].mean():.3f} [{t[0]:.3f},{t[1]:.3f}] TOPIC {a[:, 1].mean():.3f} M {a[:, :2].mean():.3f} [{q[0]:.3f},{q[1]:.3f}] AB {a[:, 2].mean():.3f} {ch}", flush=True)
