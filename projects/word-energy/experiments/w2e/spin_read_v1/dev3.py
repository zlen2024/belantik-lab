from search import *
U = fields(emb(0)); qs = np.random.default_rng(22).choice(5000, 26, replace=False); D = U.shape[1]; key = jax.random.key(5)
a, b = np.repeat(qs, 5000), np.tile(np.arange(5000), 26); me = 99. * (qs[:, None] == np.arange(5000))
c1, top, o = search(key, U, qs); print("scale .8 two stage", recall(U, qs, o)[0], flush=True)
for sc in (.8, .5, .35):
    W = U * sc / .8; ex = np.argsort(-exact(W, W, a, b).reshape(26, 5000) + me, 1); r = [recall(U, qs, ex)[0]]
    for s2 in (8192, 32768):
        c = sampled(jax.random.fold_in(key, s2), W, W, np.repeat(qs, 100), top.ravel(), s2, B=2600).reshape(26, 100); r.append(recall(U, qs, np.take_along_axis(top, np.argsort(-c, 1, kind="stable"), 1))[0])
    print("second-stage scale", sc, "ceiling / 8192 / 32768", np.round(r, 3), flush=True)
