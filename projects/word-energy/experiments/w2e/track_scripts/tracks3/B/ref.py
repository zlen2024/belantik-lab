import sys; sys.path.insert(0, r"C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks3/B")
from b import *
R = Path("runs"); out = open(HB / "ref.jsonl", "w")
def go(n, arm, E, **k): o = report(dict(arm=arm, n=n, **k), E); out.write(json.dumps(o) + "\n"); show(o); print("   raw", {t: o["raw"][t] for t in T}, o["raw"]["cosgain"], "B cos", o["B"], flush=True)
for t in T:
    X = T[t]; go(t + " full", "teacher", np.stack([X, X * 0])); U, s, W = np.linalg.svd(X[ok], full_matrices=False); Y = np.zeros((V, 48), np.float32); Y[ok] = U[:, :48] * s[:48]; go(t + " PCA48", "pca", np.stack([Y, Y * 0]))
S = np.concatenate([T[t] / np.sqrt(SD[t]) for t in ("gnews", "v3")], 1); U, s, W = np.linalg.svd(S[ok], full_matrices=False); Y = np.zeros((V, 48), np.float32); Y[ok] = U[:, :48] * s[:48]; go("gnews+v3 PCA48", "pca", np.stack([Y, Y * 0]))
E = np.load(R / "reads_D48_K1.25_J1.0_st-14.0_p4792320_s0.npz")["emb"][0] * 2. ** -14; go("scratch THRML 4.8M", "own", E)
E = np.load(R / "w2v_D48_K1.0_J1.0_st0.1_p4792320_s012.npz")["emb"][0]; go("scratch w2v 4.8M", "w2v", E)
E = np.load(R / "own_D48_K1.25_J1.0_st0.2_p4792320_s012.npz")["emb"][0]; go("scratch own 4.8M", "own", E)
