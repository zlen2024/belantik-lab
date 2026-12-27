"""End to end on a tiny table: real THRML agreement training against the exact rule, and the coupling-off control. No real words."""
import run, bal, sim, arms as A, numpy as np, sys
X = np.random.default_rng(0).normal(size=(500, 8)).astype(np.float32); Y = A.cen(X)
for n, k in (("agr0.5_0.5", dict(lr=.5)), ("agree:sampled", dict(lr=-21)), ("agree:sampled", dict(lr=-21, J=0.))):
    cf = dict(sim.DEF, update=n, s=1.2, seed=1, D=24, k=40, K=0., G=128, CH=10, pairs=128 * 10 * 60, **k); p, i = sim.train(sim.Teacher(X, np.zeros((0, 2)), cf), cf, log=lambda *a, **k: 0); E = sim.fields(p, i); print(n, k, i["status"], "rho %.3f" % run.fid(E, Y, 150, 3)[0][:, 0].mean(), "max", i["max_field"], i["seconds"], "s", flush=True)
