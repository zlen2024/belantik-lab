"""What does the hub chain add under the pooled rule? DEV only, exact moments, V 5,000, D 96, target = teacher PCA 300 p .5 (as plan/f.log). Same pairs, same lr for every arm.
chain  : r = mean_b P(y_b=+1) from the K = 1.25 chain (the plan's main rule)
lut    : NO chain. K = 0 hub mean -> 1-D host lookup g(h(mean)); g = response of the K = 1.25 chain to equal evidence in every hub. Nothing is fitted.
lutn   : the same, but the K = 0 mean is a count of 32 hubs x 8 reads (binomial noise)
blind  : the hub is never read, r = mean target - target
usage: pool_ctl.py arm:seed[:lr] ..."""
import os, sys, time
os.environ["TW"] = "300,.5"; A = sys.argv[1:]; sys.argv = sys.argv[:1]
sys.path.insert(0, "C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks5/plan")
import stu, distill as d, numpy as np, jax, jax.numpy as jnp
from big import rw, c
M = 32; K1 = 1.25; rw.J = 1.; f0, f1 = rw.field_f(M, 0.), rw.field_f(M, K1); x = np.linspace(-6, 6, 1201)
gx = np.asarray(rw.marginals(jnp.tile(jnp.asarray(x, jnp.float32)[:, None], (1, M)) + f1, K1).mean(1)); s0 = 1 / (1 + np.exp(-(x + f0))); i = 600
print(f"f0 {f0:.3f} f1 {f1:.3f} | at no evidence: chain dP/du {(gx[i+5]-gx[i-5])/(x[i+5]-x[i-5]):.3f}, no chain {(s0[i+5]-s0[i-5])/(x[i+5]-x[i-5]):.3f}", flush=True)
orig = d.exact_delta; mode = "chain"

def delta(h, g, y, K, average):
    if mode == "chain": return orig(h, g, y, K1, True)
    p = jax.nn.sigmoid(rw.log_R(h, g, c) + f0).mean(1)
    if mode == "lutn":
        k = jax.random.fold_in(jax.random.key(7), jnp.sum(jnp.abs(h) * 100).astype(jnp.int32)); n = M * 8
        p = jnp.clip(jnp.round(n * p + jnp.sqrt(n * p * (1 - p)) * jax.random.normal(k, p.shape)), 1, n - 1) / n
    P = jnp.full(len(h), y.mean()) if mode == "blind" else jnp.interp(jnp.log(p) - jnp.log1p(-p) - f0, jnp.asarray(x, jnp.float32), jnp.asarray(gx, jnp.float32))
    a, b, t = jnp.tanh(h), jnp.tanh(g), np.tanh(rw.J); z = 1 + t * a * b; r = (P - y)[:, None]
    return jnp.concatenate([r * ((a + t * b) / z - a), r * ((b + t * a) / z - b)], 1)

d.exact_delta = delta; t0 = time.time(); last = 0
for a in A:
    mode, s, *l = a.split(":")
    if time.time() - t0 + last > 215: print("not run", a); continue
    cf = dict(d.DEF, V=5000, tau=2, arm="hostavg", D=96, lr=float(l[0]) if l else .4, seed=int(s)); t1 = time.time()
    p, _ = d.train(d.Teacher(stu.X, stu.ok, cf), cf); last = time.time() - t1; stu.rep(a, d.fields(p, cf), last)
