"""Surrogate: hub error from n INDEPENDENT joint draws of all hubs (exact distribution, enumeration), moments exact. n = S_free / tau.
python noise.py D c seeds "topo:K:rule:n,..." lrs     n=0 exact"""
import sys, json, time
import jax, jax.numpy as jnp, numpy as np
import learn as T
OUT = "../../../.tmp/tracks/C/noise.jsonl"
def run(D, c, topo, K, rule, n, seed, lrs):
    w, x, p0, steps = T.data(seed, D); M, YT, lw, f = T.model(D, c, topo, K, ""); sched = jnp.asarray((1 - np.arange(steps) / steps).clip(1e-3), jnp.float32); lab = T.lab; Y = YT.T; Tj = float(np.tanh(T.J))
    def one(lr):
        def st(p, a):
            w_, x_, s, k = a; h, g = p[0][w_], p[1][x_]; a_ = lw(h, g); cs = jnp.cumsum(jax.nn.softmax(a_, -1), -1)
            if n: P = Y[(cs[:, None] < jax.random.uniform(k, (len(h), n, 1))).sum(-1).clip(0, len(Y) - 1)].mean(1)
            else: P = jax.nn.softmax(a_, -1) @ Y
            if rule == "pool": P = jnp.repeat(P.mean(-1, keepdims=True), M, 1)
            th, tg = jnp.tanh(h), jnp.tanh(g); q = 1 + Tj * th * tg; r = jnp.repeat(P - lab[:, None], c, 1)
            return jnp.stack([p[0].at[w_].add(-lr * s * r * ((th + Tj * tg) / q - th)), p[1].at[x_].add(-lr * s * r * ((tg + Tj * th) / q - tg))]), None
        return jax.lax.scan(st, p0, (w, x, sched, jax.random.split(jax.random.key(seed + 7), steps)))[0]
    one = jax.jit(one); sc = jax.jit(lambda h, g: (jax.nn.softmax(lw(h, g), -1) @ Y).mean(-1)); out = []
    for lr in lrs:
        p = one(jnp.float32(lr)); ff = lambda a, b: np.concatenate([np.asarray(sc(p[0][a[i:i + 20000]], p[1][b[i:i + 20000]])) for i in range(0, len(a), 20000)])
        s = ff(T.d[:, 0], T.d[:, 1]); out.append(round(float(np.mean([((s > t) + .5 * (s == t)).mean() for t in (ff(T.d[:, 0], T.dn[:, k]) for k in range(5))])) - .5, 4))
    return out
if __name__ == "__main__":
    D, c = int(sys.argv[1]), int(sys.argv[2]); lrs = [float(a) for a in sys.argv[5].split(",")]
    for spec in sys.argv[4].split(","):
        topo, K, rule, n = spec.split(":")
        for seed in map(int, sys.argv[3].split(",")):
            t = time.time(); o = run(D, c, topo, float(K), rule, int(n), seed, lrs); open(OUT, "a").write(json.dumps(dict(D=D, c=c, topo=topo, K=float(K), rule=rule, n=int(n), seed=seed, **{str(l): v for l, v in zip(lrs, o)})) + "\n"); print(D, spec, seed, dict(zip(lrs, o)), f"{time.time()-t:.0f}s", flush=True)
