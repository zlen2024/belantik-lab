"""G2 feasibility on DEV real words (rows trained exactly, seed 0): can a chain of 16 selector spins z choose the row instead of the host?
z_b = +1 selects row 1, -1 row 2. z_b couples to the 3 s spins of its wheel with (m1-m2)/2; copies are linked through one relay. Fixed kill rules (critic, before this run): mean |p - host| <= .02, copies disagree <= 5%.
Reference: exact transfer matrix over (y_b, z_b). Sampler: THRML IsingSamplingProgram, started from all +1 and all -1. Logical graph only: not placed on Z1.  python g2.py"""
import sys; sys.argv = ["rword.py", "none", "dev"]
from rword import *; import jax, jax.numpy as jnp, itertools; from thrml import SpinNode, Block, SamplingSchedule, sample_states; from thrml.models import IsingEBM, IsingSamplingProgram
from scipy.special import logsumexp; LS = lambda a: logsumexp(a, axis=0)
sd, K, M, NC = 0, 1.25, 16, 64; P = RP("dev"); lab = P.clusters(sd); E = table("reads", K, sd); H2 = exact(job(P, tg(P, lab), sd), E, K).reshape(P.NP, 2, 48)
mE = E.mean(0); rn = np.linalg.norm(E[P.fit] - mE, axis=1).mean(); Gt = pool(E, P.ctx); mu = Gt.mean(0); cs = n(P.cm(Gt, lab) - mu) * rn; first = np.unique(P.ev, return_index=True)[1][:NC]; w = P.ev[first]; g = 2 * (n(pool(E, P.Lf[first]) - mu) * rn); m1, m2 = cs[w, 0], cs[w, 1]
host = 1 / (1 + np.exp(ev(m2, g.astype(np.float32), K) - ev(m1, g.astype(np.float32), K))); print("host p(row 1): spread", np.percentile(host, (5, 25, 50, 75, 95)).round(3))
N, ED, W_, col, S = rw.graph(3, 2, M, K); ix = {q: i for i, q in enumerate(N)}; base = np.array(rw.node_fields(3, 2, M, K, ((m1 + m2) / 2).astype(np.float32), g.astype(np.float32))).astype(float); lc = lambda x: np.log(np.cosh(x)); zb = -.5 * (lc(m1) - lc(m2)).reshape(NC, M, 3).sum(2); D = (m1 - m2) / 2
n0 = len(N); zi = [n0 + b for b in range(M)]; ri = [n0 + M + b for b in range(M - 1)]; edges = [tuple(e) for e in ED.tolist()] + [(ix[f"s{3 * b + i}"], zi[b]) for b in range(M) for i in range(3)] + [q for b in range(M - 1) for q in ((zi[b], ri[b]), (ri[b], zi[b + 1]))]; tot = n0 + 2 * M - 1
adj = [[] for _ in range(tot)]; [(adj[a].append(b), adj[b].append(a)) for a, b in edges]; c2 = -np.ones(tot, int)
for r in range(tot):
    if c2[r] < 0:
        c2[r] = 0; st = [r]
        while st:
            a = st.pop()
            for b in adj[a]:
                if c2[b] < 0: c2[b] = 1 - c2[a]; st.append(b)
                assert c2[b] != c2[a], "not two-colourable"
print("spins", tot, "edges", len(edges), "max degree", max(map(len, adj)), "| not placed on Z1")
def refer(kr):
    """exact: P(z chain agrees at +1), mean P(z_b=+1), disagreement between ends, by transfer over (y,z); y link K, z link via relay"""
    kz = np.arctanh(np.tanh(kr) ** 2); yz = list(itertools.product((1, -1), (1, -1))); wd = {tuple(e): x for e, x in zip(ED.tolist(), W_)}; cf = np.array(list(itertools.product((1, -1), repeat=5))); L = np.zeros((NC, M, 4))
    for b in range(M):
        for d in range(3 * b, 3 * b + 3):
            nm = [ix[f"{q}{d}"] for q in "stabc"]; e0 = base[:, nm] @ cf.T; pe = np.zeros(32)
            for (u, v), x in wd.items():
                if u in nm and v in nm: pe += x * cf[:, nm.index(u)] * cf[:, nm.index(v)]
            for q, (y, z) in enumerate(yz):
                yf = np.zeros(32)
                for (u, v), x in wd.items():
                    if ix[f"y{b}"] in (u, v): o = v if u == ix[f"y{b}"] else u; yf += x * y * cf[:, nm.index(o)] if o in nm else 0
                L[:, b, q] += LS((e0 + pe + yf + z * D[:, d][:, None] * cf[:, 0]).T)
        for q, (y, z) in enumerate(yz): L[:, b, q] += y * base[:, ix[f"y{b}"]] + z * zb[:, b]
    T = np.array([[K * a[0] * b[0] + kz * a[1] * b[1] for b in yz] for a in yz]); F = [L[:, 0]]; B = [np.zeros((NC, 4))]
    for b in range(1, M): F.append(L[:, b] + np.stack([LS((F[-1] + T[:, q]).T) for q in range(4)], 1))
    for b in range(M - 1, 0, -1): B.append(np.stack([LS((B[-1] + L[:, b] + T[q]).T) for q in range(4)], 1))
    B = B[::-1]; pr = []
    for b in range(M): x = F[b] + B[b]; x = np.exp(x - LS(x.T)[:, None]); pr.append(x[:, 0] + x[:, 2])
    dis = [];
    for b in range(M - 1): j = F[b][:, :, None] + T + (L[:, b + 1] + B[b + 1])[:, None]; j = np.exp(j - LS(j.reshape(NC, -1).T)[:, None, None]); s_ = np.array([a[1] for a in yz]); dis.append((j * (s_[:, None] != s_)).sum((1, 2)))
    return np.array(pr).T, np.array(dis).T
nodes = [SpinNode() for _ in range(tot)]; blocks = [Block([nodes[i] for i in np.flatnonzero(c2 == k)]) for k in (0, 1)]; En = [(nodes[a], nodes[b]) for a, b in edges]; zB = Block([nodes[i] for i in zi]); out = {}
def run(kr, warm, ns, th):
    bi = np.zeros((NC, tot)); bi[:, :n0] = base; bi[:, zi] = zb; ww = np.concatenate([np.tile(W_, (NC, 1)), D, np.full((NC, 2 * M - 2), kr)], 1)
    def one(key, b, w_, s0): p = IsingSamplingProgram(IsingEBM(nodes, En, b, w_, jnp.array(1.)), blocks, []); return sample_states(key, p, SamplingSchedule(warm, ns, th), [jnp.full(int((c2 == k).sum()), s0) for k in (0, 1)], [], [zB])[0]
    ks = jax.random.split(jax.random.key(int(kr * 100)), 2 * NC); s0 = jnp.array([True] * NC + [False] * NC); return np.asarray(jax.jit(jax.vmap(one))(ks, jnp.asarray(np.r_[bi, bi], jnp.float32), jnp.asarray(np.r_[ww, ww], jnp.float32), s0)).reshape(2, NC, ns, M)
for kr in (1., 1.5, 2., 2.5, 3., 5.):
    pe, de = refer(kr); t = time.time(); z = run(kr, 1024, 1024, 8); ps = z.mean((2, 3)); maj = z.mean(3) > .5; fl = (maj[:, :, 1:] != maj[:, :, :-1]).mean() / 8
    o = dict(exact_vs_host=abs(pe.mean(1) - host).mean(), exact_link_disagree=de.mean(), exact_any_break_upper=min(1, de.sum(1).mean()), sampled_vs_exact=abs(ps.mean(0) - pe.mean(1)).mean(), sampled_vs_host=abs(ps.mean(0) - host).mean(), start_gap=abs(ps[0] - ps[1]).mean(), copies_minority=np.minimum(z.mean(3), 1 - z.mean(3)).mean(), flips_per_1000_sweeps=1000 * fl, choice_agrees=((ps.mean(0) > .5) == (host > .5)).mean()); out[kr] = {k: round(float(v), 4) for k, v in o.items()}; print("relay link", kr, out[kr], f"{time.time() - t:.0f}s", flush=True)
(H / "result_g2.json").write_text(json.dumps(dict(cases=NC, spins=tot, edges=len(edges), max_degree=max(map(len, adj)), sampler="THRML 0.1.4 IsingSamplingProgram, warm-up 1024 sweeps, 1024 reads x 8, two starts", results=out), indent=1))
