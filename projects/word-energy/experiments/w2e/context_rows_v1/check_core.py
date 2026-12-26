from core import *
P = Panel("dev"); lab = P.clusters(1); z = np.load(RUN / "d1_s1.npz"); O = {}; j = job(P, P.protos(X, lab, P.base).reshape(-1, X.shape[1]), 1)
E = table("reads", 1.25, 1); h = exact(j, E, 1.25).reshape(P.NP, 2, 48); print("rows max diff from D1", abs(h - z["K1.25|H2"]).max()); score(P, O, "K1.25", h, E, 1.25, lab); print("v2 diff", abs(O["valley K1.25|v2"] - z["valley K1.25|v2"]).max(), "M diff", abs(O["K1.25|M rows"] - z["K1.25|M rows"][:, :2]).max()); print(round(time.time() - t0), "s")
