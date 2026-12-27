import numpy as np; from scipy.stats import spearmanr; from pathlib import Path
O = Path(__file__).parent; R = O.parents[2]/"experiments/w2e/sim9_v1/runs"; s = np.load(O/"scores.npz")
for f in (O/"teacher_nov3.npz", R/"teacher_default.npz"):
    z = np.load(f); X = z["X"].astype(np.float32); print(f.name, X.shape, z["X"].dtype, "finite", np.isfinite(X).all(), "norm", np.linalg.norm(X, axis=1).min().round(4), np.linalg.norm(X, axis=1).max().round(4), "words ok", (z["words"] == np.load(R/"src.npz")["words"]).all(), [round(100*spearmanr((X[s[f"a{j}"]]*X[s[f"b{j}"]]).sum(1), s[f"g{j}"]).statistic, 2) for j in (0, 1)])
