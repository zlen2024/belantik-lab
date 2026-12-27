import sys; sys.path.insert(0, __file__.rsplit("\\",1)[0].rsplit("/",1)[0]); from lib import *
V = 2000; u, ok = teacher(V); print("ok", [int(T["gnews_ok"][:m].sum()) for m in (2000, 5000, 20000)], "seconds are per fit")
P = Joint(V); print("neff neighbours", np.median(np.exp(-(P.L.p * np.log(P.L.p)).sum(1))), "max noise", (P.noise / P.noise.sum()).max() * V)
U, S, W = np.linalg.svd(u, full_matrices=False); x = (U * S)[:, :48]; log(x="svd48", V=V, **evaluate((x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9),) * 2, "cos", V)); log(x="teacher", V=V, **evaluate((u, u), "cos", V))
for arm, lr in (("w2v", .1), ("w2v", .2), ("own", .2), ("own", .4), ("own", .8)):
    p, i = fit(P, init(V), 480 * V, lr, arm); log(x="lr", V=V, per=480, arm=arm, lr=lr, mx=round(float(abs(p[0]).max()), 2), **i, **evaluate(p, arm, V))
