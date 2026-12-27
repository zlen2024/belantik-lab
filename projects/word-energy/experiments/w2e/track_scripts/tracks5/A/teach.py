"""Track A: teacher weights and flattening on the 30,168-word vocabulary. DEV sets only. Writes scores.npz, grid.json."""
import json, hashlib, time; from pathlib import Path; import numpy as np; from scipy.stats import spearmanr, rankdata
P = Path("C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy"); O = P/".tmp/tracks5/A"; R = P/"experiments/w2e/sim9_v1/runs"; t0 = time.time()
un = lambda x: x/np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
z = np.load(R/"src.npz"); w = z["words"].tolist(); ix = {x: i for i, x in enumerate(w)}; base = int(z["base"]); N = len(w); D = []
for n in ("mturk287", "simverb"):
    q = [l.split("\t") for l in (P/f"data/similarity_v4/clean/dev_{n}.tsv").read_text(encoding="utf8").splitlines()]; k = [(ix[a], ix[b], float(g)) for a, b, g in q if a in ix and b in ix]; D.append([np.array(c) for c in zip(*k)]); print(n, "file", len(q), "covered", len(k), "both frequent", sum(a < base and b < base for a, b, _ in k), flush=True)
B, sl, c = [], [], 0
for k in ("gnews", "v3", "wide"): x = un(z[k].astype(np.float32)); x = un(x - x.mean(0)); B.append(x); sl.append(slice(c, c+x.shape[1])); c += x.shape[1]
A = np.concatenate(B, 1); del B, x; m = A.mean(0); G = (A.T @ A).astype(np.float64) - N*np.outer(m, m).astype(np.float64); print("gram", G.shape, f"{time.time()-t0:.0f}s", flush=True)
use = np.unique(np.concatenate([np.r_[a, b] for a, b, _ in D])); pos = np.full(N, -1); pos[use] = np.arange(len(use)); names, sims = [], [[], []]
def add(name, X):
    X = un(X); names.append(name)
    for j, (a, b, g) in enumerate(D): sims[j].append((X[pos[a]]*X[pos[b]]).sum(1).astype(np.float32))
    print(name, " ".join(f"{100*spearmanr(sims[j][-1], D[j][2]).statistic:.2f}" for j in (0, 1)), flush=True)
def scal(wt): return np.concatenate([np.full(s.stop-s.start, a) for s, a in zip(sl, wt)])/np.sqrt(sum(a*a for a in wt))
def eig(wt): d = scal(wt); e, v = np.linalg.eigh(G*d[:, None]*d[None]); return d, np.sqrt(np.maximum(e[::-1], 1e-9)), v[:, ::-1]
def full(d, s, v, k, p): X = np.empty((N, k), np.float32); T = (d[:, None]*v[:, :k]*(s[:k]/s[0])**(p-1)).astype(np.float32); X[:] = (A - m) @ T; return un(X)
def save(f, X): np.savez(O/f, words=np.array(w), X=X.astype(np.float16)); print(f, X.shape, "sha256", hashlib.sha256((O/f).read_bytes()).hexdigest(), flush=True)
W = [(1,1,.7),(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,.4),(1,0,.7),(1,0,1),(0,1,.7),(1,.5,.7),(1,1.5,.7),(1,1,.4),(1,1,1)]; dom = set()
for wt in W:
    d, s, v = eig(wt); Y = ((A[use]-m)*d) @ v; r = int((s > 1e-3*s[0]).sum()); key = "w"+"/".join(map(str, wt))
    add(key+" raw", A[use]*d)
    grid = [(k, p) for k in (200, 300, 400, 500) for p in (.25, .5, .75, 1)] + [(k, p) for k in (96, 144, 192) for p in (.25, .5, .75, 1)] if wt in ((1,1,.7),(1,0,.7)) else [(300, .5)]
    for k, p in grid:
        if k <= r: add(f"{key} r{k} p{p}", Y[:, :k]*(s[:k]/s[0])**(p-1))
    if wt == (1,1,.7): X = full(d, s, v, 300, .5); T = np.load(R/"teacher_default.npz")["X"].astype(np.float32); i = np.random.default_rng(0).integers(0, N, (2, 5000)); print("check vs teacher_default: max |cos diff|", np.abs((X[i[0]]*X[i[1]]).sum(1)-(T[i[0]]*T[i[1]]).sum(1)).max(), flush=True); del X, T
    if wt == (1,0,.7): save("teacher_nov3.npz", full(d, s, v, 300, .5))
F = un(z["v4"].astype(np.float32)); add("v4 fields", F[use]); print("done", f"{time.time()-t0:.0f}s")
np.savez(O/"scores.npz", names=np.array(names), s0=np.array(sims[0]), s1=np.array(sims[1]), g0=D[0][2], g1=D[1][2], a0=D[0][0], b0=D[0][1], a1=D[1][0], b1=D[1][1], base=base)
