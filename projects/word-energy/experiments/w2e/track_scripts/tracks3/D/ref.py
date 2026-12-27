import sys; sys.path.insert(0, __file__.replace("\\", "/").rsplit("/",1)[0]); from lib import *
for V in (5000, 20000):
    u, ok = teacher(V); w, Q = np.linalg.eigh(u.T @ u); x = u @ Q[:, -48:]; x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9); log(x="svd48", V=V, **evaluate((x, x), "cos", V))
    for al in (0., 1.):
        P = Joint(V, al); r = np.random.default_rng(0)
        for b in (1024, 4096, 16384): z = [P.batch(r, b) for _ in range(5)]; print("collide", V, al, b, "max times a centre row", np.mean([np.bincount(a[:, 0]).max() for a, _ in z]), "max times a context row", np.mean([np.bincount(c_.ravel()).max() for _, c_ in z]), flush=True)
    if V == 5000: e = np.load(G.H / "runs/own_D48_K1.25_J1.0_st0.2_p4792320_s012.npz")["emb"][0]; log(x="scratch-corpus", V=V, arm="own", per=958, seed=0, **evaluate((e[0], e[1]), "own", V))
