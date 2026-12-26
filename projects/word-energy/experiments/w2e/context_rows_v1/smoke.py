from core import *; import rowtrain as rt
P = Panel("dev"); O = {}
for sd in (0, 1):
    lab = P.clusters(sd); j = job(P, P.protos(X, lab, P.base).reshape(-1, X.shape[1]), sd)
    for K in (1.25, 0.):
        j["E"] = tabint("reads", K, sd); h, i = rt.run(j, K, sd, "surr", log=lambda *a, **k: None); print("SURROGATE", i); score(P, O, f"surr K{K} s{sd}", h.reshape(P.NP, 2, 48) * LSB, table("reads", K, sd), K, lab, minima=False)
    zz = np.load(RUN / f"d1_s{sd}.npz"); print("ratio surrogate/exact V2", (O[f"valley surr K1.25 s{sd}|v2"].mean() / zz["valley K1.25|v2"].mean()).round(3))
