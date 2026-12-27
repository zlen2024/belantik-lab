"""Frozen core, new words learn from pairs with core AND new words. args: V V0 core_per per[,..] lr[,..]"""
import sys; sys.path.insert(0, __file__.replace("\\", "/").rsplit("/",1)[0]); from lib import *
a = sys.argv[1:]; V, V0, cp = map(int, a[:3]); q = np.load(HERE / f"core_own_{V0}_{cp}_0.8_0.npz")["p"]; J = Joint(V); R = Rare(V, V0, J); R.L = Lists(V, R.rows, V, f"V{V}r{V0}")
for n in map(int, a[3].split(",")):
    for lr in map(float, a[4].split(",")): p = tuple(np.concatenate([y, z[V0:]]) for y, z in zip(q, init(V))); p, i = fit(R, p, n * len(R.rows), lr, seed=50, frozen=V0); log(x="staged-mix", V=V, V0=V0, core_per=cp, per=n, arm="own", lr=lr, seed=0, total=cp * V0 + i["pos"], **i, **evaluate(p, "own", V))
