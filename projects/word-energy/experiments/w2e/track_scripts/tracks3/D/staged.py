"""args: V V0 core_per core_lr rare_per[,..] rare_lr[,..] ft_per arm seed"""
import sys; sys.path.insert(0, __file__.replace("\\", "/").rsplit("/",1)[0]); from lib import *
a = sys.argv[1:]; V, V0, cp, clr = int(a[0]), int(a[1]), int(a[2]), float(a[3]); ns = [int(x) for x in a[4].split(",")]; lrs = [float(x) for x in a[5].split(",")]; ft = int(a[6]); arm = a[7] if len(a) > 7 else "own"; s = int(a[8]) if len(a) > 8 else 0
core = Joint(V0); f = HERE / f"core_{arm}_{V0}_{cp}_{clr}_{s}.npz"
if f.exists(): q = np.load(f)["p"]
else: q, i = fit(core, init(V0, s), cp * V0, clr, arm, seed=s); np.savez(f, p=np.stack(q)); log(x="core", V=V0, per=cp, arm=arm, lr=clr, seed=s, **i, **evaluate(q, arm, V0))
R = Rare(V, V0, core); J = Joint(V)
for n in ns:
    for lr in lrs:
        p = tuple(np.concatenate([y, z[V0:]]) for y, z in zip(q, init(V, s))); p, i = fit(R, p, n * len(R.rows), lr, arm, seed=s + 50, frozen=V0); o = dict(V=V, V0=V0, core_per=cp, per=n, arm=arm, lr=lr, seed=s, total=cp * V0 + i["pos"]); log(x="staged", **o, mx=round(float(abs(p[0]).max()), 2), **i, **evaluate(p, arm, V))
        if ft: p, i = fit(J, p, ft * V, .3, arm, seed=s + 90); log(x="staged+ft", ft=ft, **{**o, "total": o["total"] + i["pos"]}, **i, **evaluate(p, arm, V))
