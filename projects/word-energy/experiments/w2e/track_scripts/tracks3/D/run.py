"""args: V per[,per] lr[,lr] arm[,arm] batch[,batch] alpha[,alpha] seed[,seed]"""
import sys; sys.path.insert(0, __file__.replace("\\", "/").rsplit("/",1)[0]); from lib import *
a = sys.argv[1:]; V = int(a[0]); L = lambda i, f, d: [f(x) for x in a[i].split(",")] if len(a) > i else d
for al in L(5, float, [0.]):
    P = Joint(V, al)
    for arm in L(3, str, ["own"]):
        for b in L(4, int, [1024]):
            for n in L(1, int, []):
                for lr in L(2, float, []):
                    for s in L(6, int, [0]): p, i = fit(P, init(V, s), n * V, lr, arm, b, s, lsb=lr if arm == "surr" else -14); log(x="joint", V=V, per=n, arm=arm, lr=lr, batch=b, alpha=al, seed=s, mx=round(float(abs(p[0]).max()), 2), **i, **evaluate(p, arm, V))
