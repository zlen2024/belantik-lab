"""train_many must equal train.py for the arms without sampling noise (short runs, 100 updates)."""
import numpy as np, train as T, train_many as TM
z = np.load("runs/data.npz")
for arm, kw in (("w2v", {}), ("wheel", {}), ("wheel", dict(shuffle=True)), ("wheel", dict(J=0.)), ("wheel", dict(K=0.)), ("wheel", dict(shared=False))):
    a = np.stack([T.train(arm, 8, lr, s, positives=25_600, **kw)[0] for s, lr in ((0, .28), (1, .4))]); b, _ = TM.train_many(z["fit_pairs"], z["noise"], [(0, .28), (1, .4)], 8, arm, positives=25_600, log=lambda *a, **k: None, **kw)
    print(arm, kw, "max |diff| %.1e" % abs(a - b).max(), "movement %.2f" % abs(a - np.stack([T.init(0, 8), T.init(1, 8)])).max(), flush=True)
