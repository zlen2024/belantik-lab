"""Reference scores on the DEV judge (gain = AUC - .5 per query, macro mean)."""
import json, sys; from pathlib import Path; import numpy as np
H = Path(__file__).resolve().parent; S = H.parent / "sgns_vocab5k_v1/runs"; un = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
def load(V, part): assert part == "dev" or "--open-test" in sys.argv; return json.loads((H / f"runs/judge_{part}_V{V}.json").read_text())
def gain(X, Q, centre=True):
    X = un(X - X.mean(0) if centre else X); o = []
    for q in Q: s = X[q["gold"]] @ X[q["q"]]; n = X[np.array(q["neg"])] @ X[q["q"]]; o.append(np.mean((s[:, None] > n) + .5 * (s[:, None] == n)) - .5)
    return np.array(o)
def pca(T, D, p=1.): X = un(T - T.mean(0)); X = X - X.mean(0); w, v = np.linalg.eigh(X.T @ X); v = v[:, ::-1][:, :D]; return (X @ v) * w[::-1][:D] ** ((p - 1) / 2)
if __name__ == "__main__":
    z = np.load(H / "runs/teacher.npz"); r = np.random.default_rng(1)
    for V in (5000, 20000):
        Q = load(V, "dev"); sh = lambda n, x, c=True: print(f"V={V} {n:32s} {gain(x, Q, c).mean():.4f}", flush=True)
        for t in ("gnews", "v3"):
            T = z[t][:V].astype(np.float32); sh(t + " teacher", un(T))
            for D in (48, 96): [sh(f"{t} PCA-{D} power {p}", pca(T, D, p)) for p in (1., .5, 0.)]
        sh("shuffled teacher", un(z["gnews"][:V].astype(np.float32))[r.permutation(V)])
        if V == 5000:
            for s in range(3): e = np.load(S / f"reads_D48_K1.25_J1.0_st-14.0_p4792320_s{s}.npz")["emb"][0] * 2. ** -14; sh(f"from-scratch spin, seed {s}", (e[0] + e[1]).astype(np.float32))
            e = np.load(S / "w2v_D48_K1.0_J1.0_st0.1_p4792320_s012.npz")["emb"]; [sh(f"from-scratch Word2Vec, seed {s}", (e[s][0] + e[s][1])) for s in range(3)]
