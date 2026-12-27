import sys; sys.path[:0] = [".", "../../../.tmp/tracks2/E"]
import sur, chain2 as Q, numpy as np
for kw in (dict(J=0.), dict(shuffle=True, K=0.), dict(light=False)):
    got = []; E, i = Q.train(sur.z["fit_pairs"], sur.z["noise"], [(0, .2), (1, .2)], 24, limit=6, save=lambda e, s: got.append((e.shape, s)), log=lambda *a, **k: None, **kw); print(kw, E.shape, np.isfinite(E).all(), got[-1], "%.2f s/update" % i["s_per_update"], flush=True)
